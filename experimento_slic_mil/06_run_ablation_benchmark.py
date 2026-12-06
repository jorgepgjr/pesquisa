"""Unattended SLIC Ablation + 5-Family MIL 5-Fold Cross-Validation Benchmark.

Stage A: Extract 3 additional SLIC ablation representations (preserving existing Baseline
         and SLIC-500 centroid_crop untouched):
           - slic_500_masked_bbox (n_segments=500, mode=masked_bbox)
           - slic_1000_centroid   (n_segments=1000, mode=centroid_crop)
           - slic_1500_centroid   (n_segments=1500, mode=centroid_crop)

Stage B: Run leak-free 5-Fold Stratified Patient-Grouped Cross-Validation across all
         5 representations x 5 MIL families (ABMIL, CLAM-SB, DTFD-MIL, TransMIL, MambaMIL),
         caching every completed (model, representation) pair incrementally to JSON.

Stage C: Generate outputs/ablation_benchmark/ablation_report.md (including full parameters
         table), benchmark_results.csv, pareto_auc_vs_instances.png, and heatmap_matrix_auc.png.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config
from mil_models import MODEL_METADATA, ModelFamily, build_mil_model


@dataclass(frozen=True)
class RepresentationSpec:
    key: str
    display_name: str
    features_dir: Path
    kind: str  # "baseline" or "slic"
    mode: str
    n_segments: int | None


REPRESENTATIONS: list[RepresentationSpec] = [
    RepresentationSpec(
        key="baseline_grid",
        display_name="Baseline (Grade Fixa 224x224)",
        features_dir=config.FEATURES_BASELINE_DIR,
        kind="baseline",
        mode="uniform_grid",
        n_segments=None,
    ),
    RepresentationSpec(
        key="slic_500_centroid",
        display_name="SLIC-500 (centroid_crop)",
        features_dir=config.FEATURES_SLIC_DIR,
        kind="slic",
        mode="centroid_crop",
        n_segments=500,
    ),
    RepresentationSpec(
        key="slic_500_masked_bbox",
        display_name="SLIC-500 (masked_bbox)",
        features_dir=config.DATA_DIR / "features_slic_500_masked_bbox",
        kind="slic",
        mode="masked_bbox",
        n_segments=500,
    ),
    RepresentationSpec(
        key="slic_1000_centroid",
        display_name="SLIC-1000 (centroid_crop)",
        features_dir=config.DATA_DIR / "features_slic_1000_centroid",
        kind="slic",
        mode="centroid_crop",
        n_segments=1000,
    ),
    RepresentationSpec(
        key="slic_1500_centroid",
        display_name="SLIC-1500 (centroid_crop)",
        features_dir=config.DATA_DIR / "features_slic_1500_centroid",
        kind="slic",
        mode="centroid_crop",
        n_segments=1500,
    ),
]

DEFAULT_MODELS: list[ModelFamily] = ["abmil", "clam_sb", "dtfd", "transmil", "mambamil"]
BENCHMARK_OUT_DIR: Path = config.OUTPUTS_DIR / "ablation_benchmark"


def _load_slic_module():
    module_path = config.BASE_DIR / "03_extract_slic_superpixels.py"
    spec = importlib.util.spec_from_file_location("slic_extract_mod", module_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def run_stage_a_extractions(reps: list[RepresentationSpec]) -> None:
    """Extract any missing SLIC ablation representations and validate all .pt files."""
    slic_mod = _load_slic_module()
    splits_df = pd.read_csv(config.SPLITS_CSV)
    expected_n = len(splits_df)

    for rep in reps:
        existing = list(rep.features_dir.glob("*.pt")) if rep.features_dir.exists() else []
        if rep.kind == "baseline":
            if len(existing) < expected_n:
                raise FileNotFoundError(
                    f"Baseline features incomplete ({len(existing)}/{expected_n}) in {rep.features_dir}."
                )
            print(f"[Stage A] {rep.key}: already complete ({len(existing)}/{expected_n} .pt files).")
            continue

        if len(existing) >= expected_n:
            print(f"[Stage A] {rep.key}: already complete ({len(existing)}/{expected_n} .pt files).")
        else:
            print(
                f"\n[Stage A] Extracting {rep.key} "
                f"(mode={rep.mode}, n_segments={rep.n_segments}) -> {rep.features_dir}"
            )
            slic_mod.run_slic_extraction(
                splits_csv=config.SPLITS_CSV,
                raw_wsi_dir=config.RAW_WSI_DIR,
                output_dir=rep.features_dir,
                visual_dir=None,  # Keep existing outputs/visual_slic untouched
                mode=rep.mode,
                n_segments=rep.n_segments or config.SLIC_N_SEGMENTS,
                overwrite=False,
                pretrained=True,
            )

        # Quick integrity validation on all extracted .pt files
        counts = []
        for row in splits_df.itertuples(index=False):
            pt = rep.features_dir / f"{row.slide_id}.pt"
            assert pt.exists(), f"Missing {pt}"
            d = torch.load(pt, map_location="cpu", weights_only=False)
            feats = d["features"]
            assert feats.ndim == 2 and feats.shape[0] > 0 and feats.shape[1] == config.FEATURE_DIM
            assert torch.isfinite(feats).all(), f"Non-finite features in {pt}"
            counts.append(int(feats.shape[0]))
        arr = np.asarray(counts, dtype=np.float64)
        print(
            f"[Stage A OK] {rep.key}: {len(arr)} slides verified | "
            f"mean={arr.mean():.1f} ± {arr.std():.1f} instances (min={int(arr.min())}, max={int(arr.max())})"
        )
        _clear_device_cache(torch.device(config.DEVICE))


def load_all_bags_spatially_sorted(
    splits_df: pd.DataFrame,
    features_dir: Path,
) -> list[dict[str, Any]]:
    """Load all slide bags, sorting each bag spatially by (y, x) for sequence-aware MIL models."""
    bags: list[dict[str, Any]] = []
    for row in splits_df.itertuples(index=False):
        slide_id = str(row.slide_id)
        pt_path = features_dir / f"{slide_id}.pt"
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        feats: torch.Tensor = data["features"].float()
        coords = data.get("coords")

        # Deterministic spatial sort by (y_bucket, x) so TransMIL PPEG & MambaMIL see coherent locality
        if coords is not None and len(coords) == len(feats):
            coords_np = coords.detach().cpu().numpy().astype(np.float64)
            y_vals = coords_np[:, 1]
            x_vals = coords_np[:, 0]
            # Lexicographic sort: primary y, secondary x
            order = np.lexsort((x_vals, y_vals))
            feats = feats[torch.from_numpy(order).long()].contiguous()

        bags.append(
            {
                "slide_id": slide_id,
                "patient_id": str(row.patient_id),
                "label": str(row.label),
                "label_idx": int(row.label_idx),
                "features": feats,
                "n_instances": int(feats.shape[0]),
                "extraction_time_sec": float(data.get("extraction_time_sec", 0.0)),
            }
        )
    return bags


@torch.no_grad()
def evaluate_fold_bags(
    model: nn.Module,
    bags: list[dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
    measure_timing: bool = False,
) -> dict[str, Any]:
    """Evaluate a MIL model on a list of bags and return loss, probs, preds, and metrics."""
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    y_probs: list[np.ndarray] = []
    slide_ids: list[str] = []
    inf_ms: list[float] = []

    if measure_timing and bags:
        _ = model(bags[0]["features"].to(device))
        _sync_device(device)

    for bag in bags:
        feats = bag["features"].to(device)
        target = torch.tensor([bag["label_idx"]], dtype=torch.long, device=device)
        if measure_timing:
            _sync_device(device)
            t0 = time.perf_counter()
            logits, _ = model(feats)
            _sync_device(device)
            inf_ms.append((time.perf_counter() - t0) * 1000.0)
        else:
            logits, _ = model(feats)

        loss = criterion(logits, target)
        total_loss += float(loss.item())
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        y_true.append(bag["label_idx"])
        y_pred.append(int(np.argmax(probs)))
        y_probs.append(probs)
        slide_ids.append(bag["slide_id"])

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    y_prob_arr = np.asarray(y_probs, dtype=np.float64)

    if len(np.unique(y_true_arr)) == len(config.CLASSES):
        auc_macro = float(
            roc_auc_score(
                y_true_arr,
                y_prob_arr,
                multi_class="ovr",
                average="macro",
                labels=list(range(len(config.CLASSES))),
            )
        )
    else:
        auc_macro = float("nan")

    return {
        "loss": total_loss / max(1, len(bags)),
        "auc_roc_macro": auc_macro,
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "mean_inference_ms": float(np.mean(inf_ms)) if inf_ms else 0.0,
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
        "y_prob": y_prob_arr,
        "slide_ids": slide_ids,
    }


def make_inner_train_val_split(
    trainval_indices: np.ndarray,
    labels: np.ndarray,
    val_per_class: int = 2,
    seed: int = config.SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic stratified inner train/val split from outer train+val indices."""
    rng = np.random.default_rng(seed)
    inner_train: list[int] = []
    inner_val: list[int] = []

    for cls_idx in sorted(np.unique(labels[trainval_indices])):
        cls_members = trainval_indices[labels[trainval_indices] == cls_idx].copy()
        rng.shuffle(cls_members)
        n_val = min(val_per_class, max(1, len(cls_members) // 4))
        inner_val.extend(cls_members[:n_val].tolist())
        inner_train.extend(cls_members[n_val:].tolist())

    return np.asarray(inner_train, dtype=np.int64), np.asarray(inner_val, dtype=np.int64)


def run_5fold_cv(
    family: ModelFamily,
    rep: RepresentationSpec,
    bags: list[dict[str, Any]],
    n_splits: int = 5,
    epochs: int = config.MIL_EPOCHS,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Run leak-free 5-Fold Stratified Patient-Grouped CV for one (family, representation) pair."""
    device = torch.device(config.DEVICE)
    labels = np.asarray([b["label_idx"] for b in bags], dtype=np.int64)
    patients = np.asarray([b["patient_id"] for b in bags])

    # Confirm 1 slide per patient so StratifiedKFold guarantees zero patient leakage
    assert len(np.unique(patients)) == len(patients), "Expected 1 slide per patient for StratifiedKFold"

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_aucs: list[float] = []
    fold_baccs: list[float] = []
    fold_f1s: list[float] = []
    fold_inf_ms: list[float] = []
    fold_train_sec: list[float] = []

    oof_true: list[int] = []
    oof_pred: list[int] = []
    oof_probs: list[np.ndarray] = []

    t_pair_start = time.perf_counter()

    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(np.zeros(len(bags)), labels), start=1):
        fold_seed = seed + fold_idx * 100
        config.set_seed(fold_seed)

        inner_train_idx, inner_val_idx = make_inner_train_val_split(
            trainval_idx, labels, val_per_class=2, seed=fold_seed
        )

        # Strict patient isolation check
        p_tr = set(patients[inner_train_idx])
        p_va = set(patients[inner_val_idx])
        p_te = set(patients[test_idx])
        assert p_tr.isdisjoint(p_va) and p_tr.isdisjoint(p_te) and p_va.isdisjoint(p_te)

        train_bags = [bags[i] for i in inner_train_idx]
        val_bags = [bags[i] for i in inner_val_idx]
        test_bags = [bags[i] for i in test_idx]

        # Balanced class weights from inner train split
        tr_y = np.asarray([b["label_idx"] for b in train_bags], dtype=np.int64)
        w_np = compute_class_weight(
            class_weight="balanced",
            classes=np.arange(len(config.CLASSES)),
            y=tr_y,
        )
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(w_np, dtype=torch.float32, device=device))

        model = build_mil_model(family=family).to(device)
        lr = 1e-4 if family in ("transmil", "mambamil") else config.MIL_LR
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.MIL_WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        best_val_auc = -1.0
        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None

        rng = np.random.default_rng(fold_seed)
        t_fold = time.perf_counter()

        for _epoch in range(1, epochs + 1):
            model.train()
            order = rng.permutation(len(train_bags))

            for idx in order:
                bag = train_bags[int(idx)]
                feats = bag["features"].to(device)
                target = torch.tensor([bag["label_idx"]], dtype=torch.long, device=device)

                optimizer.zero_grad(set_to_none=True)
                loss, _ = model.compute_loss(feats, target, criterion)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            scheduler.step()

            val_res = evaluate_fold_bags(model, val_bags, criterion, device, measure_timing=False)
            v_auc = val_res["auc_roc_macro"]
            v_loss = val_res["loss"]
            if np.isnan(v_auc):
                v_auc = -1.0

            improved = (v_auc > best_val_auc + 1e-6) or (
                abs(v_auc - best_val_auc) <= 1e-6 and v_loss < best_val_loss
            )
            if improved or best_state is None:
                best_val_auc = v_auc
                best_val_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        fold_train_sec.append(time.perf_counter() - t_fold)

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        test_res = evaluate_fold_bags(model, test_bags, criterion, device, measure_timing=True)

        fold_aucs.append(float(test_res["auc_roc_macro"]))
        fold_baccs.append(float(test_res["balanced_accuracy"]))
        fold_f1s.append(float(test_res["macro_f1"]))
        fold_inf_ms.append(float(test_res["mean_inference_ms"]))

        oof_true.extend(test_res["y_true"].tolist())
        oof_pred.extend(test_res["y_pred"].tolist())
        oof_probs.append(test_res["y_prob"])

        del model, optimizer, scheduler, best_state
        _clear_device_cache(device)

    oof_true_arr = np.asarray(oof_true, dtype=np.int64)
    oof_pred_arr = np.asarray(oof_pred, dtype=np.int64)
    oof_prob_arr = np.concatenate(oof_probs, axis=0)

    oof_auc = float(
        roc_auc_score(
            oof_true_arr,
            oof_prob_arr,
            multi_class="ovr",
            average="macro",
            labels=list(range(len(config.CLASSES))),
        )
    )
    oof_bacc = float(balanced_accuracy_score(oof_true_arr, oof_pred_arr))
    oof_f1 = float(f1_score(oof_true_arr, oof_pred_arr, average="macro", zero_division=0))

    inst_counts = np.asarray([b["n_instances"] for b in bags], dtype=np.float64)
    ext_times = np.asarray([b["extraction_time_sec"] for b in bags], dtype=np.float64)
    total_sec = time.perf_counter() - t_pair_start

    return {
        "model": family,
        "model_name": MODEL_METADATA[family]["display_name"],
        "representation": rep.key,
        "representation_name": rep.display_name,
        "mode": rep.mode,
        "n_segments_target": rep.n_segments,
        "n_folds": n_splits,
        "epochs": epochs,
        "device": config.get_device_description(),
        "fold_auc_mean": float(np.nanmean(fold_aucs)),
        "fold_auc_std": float(np.nanstd(fold_aucs)),
        "fold_bacc_mean": float(np.mean(fold_baccs)),
        "fold_bacc_std": float(np.std(fold_baccs)),
        "fold_f1_mean": float(np.mean(fold_f1s)),
        "fold_f1_std": float(np.std(fold_f1s)),
        "oof_auc_roc_macro": oof_auc,
        "oof_balanced_accuracy": oof_bacc,
        "oof_macro_f1": oof_f1,
        "mean_instances": float(inst_counts.mean()),
        "std_instances": float(inst_counts.std()),
        "mean_extraction_sec": float(ext_times.mean()),
        "mean_inference_ms": float(np.mean(fold_inf_ms)),
        "mean_fold_train_sec": float(np.mean(fold_train_sec)),
        "total_cv_sec": float(total_sec),
        "per_fold_aucs": fold_aucs,
        "per_fold_baccs": fold_baccs,
        "per_fold_f1s": fold_f1s,
        "status": "ok",
    }


def plot_benchmark_visuals(
    df: pd.DataFrame,
    out_dir: Path,
    reps: list[RepresentationSpec],
    models: list[ModelFamily],
) -> tuple[Path, Path]:
    """Generate Pareto AUC vs. Instances plot and MIL Family x Representation heatmap matrix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ok_df = df[df["status"] == "ok"].copy()

    # 1. Pareto plot: Mean Instances / WSI vs. 5-Fold OOF AUC-ROC
    pareto_path = out_dir / "pareto_auc_vs_instances.png"
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    markers = {"abmil": "o", "clam_sb": "s", "dtfd": "^", "transmil": "D", "mambamil": "P"}

    for family in models:
        sub = ok_df[ok_df["model"] == family].sort_values("mean_instances")
        if sub.empty:
            continue
        ax.plot(
            sub["mean_instances"],
            sub["oof_auc_roc_macro"],
            marker=markers.get(family, "o"),
            linewidth=2.0,
            markersize=8,
            label=MODEL_METADATA[family]["display_name"],
        )

    # Annotate representation x-positions on top
    rep_x = ok_df.groupby("representation")[["mean_instances"]].mean()
    for rep in reps:
        if rep.key in rep_x.index:
            xv = float(rep_x.loc[rep.key, "mean_instances"])
            ax.axvline(xv, color="gray", linestyle=":", alpha=0.45)
            ax.text(
                xv,
                1.015,
                rep.key.replace("_", "\n"),
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#333333",
                transform=ax.get_xaxis_transform(),
            )

    ax.set_xlabel("Média de Instâncias por WSI (menor = maior compressão)", fontsize=11)
    ax.set_ylabel("AUC-ROC Macro OvR (5-Fold Out-of-Fold, 36 WSIs)", fontsize=11)
    ax.set_title("Trade-off Desempenho vs. Compressão de Instâncias (5 Famílias MIL)", fontsize=12, pad=28)
    ax.set_ylim(0.5, 1.03)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(pareto_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Heatmap Matrix: 5 MIL Families x 5 Representations (AUC-ROC & Balanced Accuracy)
    heatmap_path = out_dir / "heatmap_matrix_auc.png"
    rep_order = [r.key for r in reps if r.key in ok_df["representation"].values]
    rep_labels = [next(r.display_name for r in reps if r.key == k) for k in rep_order]
    model_order = [m for m in models if m in ok_df["model"].values]
    model_labels = [MODEL_METADATA[m]["display_name"] for m in model_order]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), dpi=150)
    for ax, col, title in [
        (axes[0], "oof_auc_roc_macro", "5-Fold OOF AUC-ROC (Macro OvR)"),
        (axes[1], "oof_balanced_accuracy", "5-Fold OOF Balanced Accuracy"),
    ]:
        pivot = ok_df.pivot(index="model", columns="representation", values=col)
        pivot = pivot.reindex(index=model_order, columns=rep_order)
        mat = pivot.to_numpy(dtype=np.float64)
        im = ax.imshow(mat, cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(rep_order)))
        ax.set_xticklabels(rep_labels, rotation=25, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(model_order)))
        ax.set_yticklabels(model_labels, fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                txt = f"{val:.3f}" if np.isfinite(val) else "N/A"
                color = "black" if (np.isfinite(val) and val >= 0.80) else "white"
                ax.text(c_i, r_i, txt, ha="center", va="center", color=color, fontweight="bold", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Benchmark Comparativo: 5 Famílias MIL × Representação Espacial (TCGA-RCC, 36 WSIs)", fontsize=13)
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return pareto_path, heatmap_path


def write_ablation_report(
    results: list[dict[str, Any]],
    reps: list[RepresentationSpec],
    models: list[ModelFamily],
    out_dir: Path,
    n_splits: int,
    epochs: int,
) -> Path:
    """Write outputs/ablation_benchmark/ablation_report.md and benchmark_results.csv."""
    df = pd.DataFrame(results)
    csv_path = out_dir / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)

    pareto_path, heatmap_path = plot_benchmark_visuals(df, out_dir, reps, models)
    ok_df = df[df["status"] == "ok"].copy()

    # Baseline reference instance count for compression %
    base_rows = ok_df[ok_df["representation"] == "baseline_grid"]
    base_inst = float(base_rows["mean_instances"].iloc[0]) if not base_rows.empty else 0.0

    lines: list[str] = [
        "# Relatório de Ablação SLIC & Benchmark das 5 Famílias MIL (5-Fold Cross-Validation)",
        "",
        "## 1. Parâmetros do Experimento e Explicação",
        "",
        "| Categoria | Parâmetro | Valor Utilizado | Explicação Simples |",
        "| :--- | :--- | :---: | :--- |",
        f"| **Dataset** | `TCGA-RCC` | `36` lâminas (`12`/classe, `1`/paciente) | Subtipos `KIRC`, `KIRP` e `KICH` com zero vazamento de pacientes entre *folds*. |",
        f"| **Validação** | `5-Fold Stratified CV` | `{n_splits}` folds (+ val interno `2`/classe) | Todas as 36 lâminas são avaliadas fora da amostra (*out-of-fold*), eliminando a alta variância de um split único de 6 lâminas. |",
        f"| **Extrator** | `ResNet-50 (layer3)` | `1024-d` (congelada, ImageNet) | Mesmo extrator fixo em todas as representações e famílias MIL (teste A/B controlado). |",
        f"| **Ordenação Espacial** | `Sort (y, x)` | Ativado em todas as *bags* | Ordena patches/superpixels por coordenadas espaciais para preservar vizinhança no `TransMIL` (PPEG 2D) e `MambaMIL`. |",
        f"| **Representações** | `Baseline + 4 SLIC` | `Grid`, `SLIC-500 (centroid/masked)`, `SLIC-1000`, `SLIC-1500` | Testa tanto o modo de recorte (`centroid_crop` vs. `masked_bbox`) quanto a granularidade (`500`, `1000`, `1500`). |",
        f"| **Famílias MIL** | `5 arquiteturas` | `ABMIL`, `CLAM-SB`, `DTFD-MIL`, `TransMIL`, `MambaMIL` | Avalia se os ganhos/trade-offs do SLIC se mantêm entre diferentes paradigmas de agregação MIL. |",
        f"| **Treinamento** | `Épocas / Otimizador / Scheduler` | `{epochs}` / `AdamW` / `CosineAnnealingLR` | `lr=2e-4` (ABMIL/CLAM/DTFD) e `lr=1e-4` (TransMIL/MambaMIL), `weight_decay=1e-4`, `grad_clip=5.0`, `CrossEntropyLoss` balanceada. |",
        f"| **Hardware** | `Dispositivo` | `{config.get_device_description()}` | Execução acelerada em GPU local com limpeza periódica de cache entre *folds*. |",
        "",
        "### Resumo das 5 Famílias MIL Avaliadas",
        "",
        "| Família | Referência | Mecanismo Principal |",
        "| :--- | :--- | :--- |",
    ]
    for fam in models:
        meta = MODEL_METADATA[fam]
        lines.append(f"| **{meta['display_name']}** | {meta['reference']} | {meta['description']} |")

    lines.extend(
        [
            "",
            "## 2. Compressão e Tempo de Extração por Representação",
            "",
            "| Representação | Modo | Instâncias / WSI (Média ± DP) | Redução vs. Baseline | Tempo Médio Extração / WSI |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for rep in reps:
        sub = ok_df[ok_df["representation"] == rep.key]
        if sub.empty:
            continue
        r0 = sub.iloc[0]
        m_inst = float(r0["mean_instances"])
        s_inst = float(r0["std_instances"])
        red = ((base_inst - m_inst) / base_inst * 100.0) if base_inst > 0 else 0.0
        ratio = (base_inst / m_inst) if m_inst > 0 else 1.0
        red_str = "Referência (0%)" if rep.key == "baseline_grid" else f"**{red:+.1f}%** ({ratio:.2f}×)"
        lines.append(
            f"| **{rep.display_name}** | `{rep.mode}` | {m_inst:.1f} ± {s_inst:.1f} | {red_str} | {float(r0['mean_extraction_sec']):.2f} s |"
        )

    lines.extend(
        [
            "",
            "## 3. Tabela Consolidada 5-Fold Cross-Validation (5 Famílias MIL × 5 Representações)",
            "",
            "| Família MIL | Representação | OOF AUC-ROC (36 WSIs) | Fold AUC (Média ± DP) | OOF Bal. Acc | OOF Macro F1 | Inferência (ms/WSI) | Treino/Fold (s) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for fam in models:
        for rep in reps:
            match = ok_df[(ok_df["model"] == fam) & (ok_df["representation"] == rep.key)]
            if match.empty:
                continue
            r = match.iloc[0]
            lines.append(
                f"| **{r['model_name']}** | {r['representation_name']} | "
                f"**{r['oof_auc_roc_macro']:.4f}** | "
                f"{r['fold_auc_mean']:.4f} ± {r['fold_auc_std']:.4f} | "
                f"{r['oof_balanced_accuracy']:.4f} | {r['oof_macro_f1']:.4f} | "
                f"{r['mean_inference_ms']:.2f} ms | {r['mean_fold_train_sec']:.1f} s |"
            )

    lines.extend(
        [
            "",
            "## 4. Melhor Representação por Família MIL (por OOF AUC-ROC)",
            "",
            "| Família MIL | Melhor Representação | OOF AUC-ROC | OOF Bal. Acc | Redução de Instâncias |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for fam in models:
        sub = ok_df[ok_df["model"] == fam]
        if sub.empty:
            continue
        best = sub.sort_values(["oof_auc_roc_macro", "oof_balanced_accuracy"], ascending=False).iloc[0]
        red = ((base_inst - float(best["mean_instances"])) / base_inst * 100.0) if base_inst > 0 else 0.0
        lines.append(
            f"| **{best['model_name']}** | {best['representation_name']} | "
            f"**{best['oof_auc_roc_macro']:.4f}** | {best['oof_balanced_accuracy']:.4f} | {red:+.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 5. Gráficos e Dados Exportados",
            f"- **Dados tabulares:** `{csv_path.name}`",
            f"- **Curva Pareto (AUC vs. Instâncias):** `{pareto_path.name}`",
            f"- **Matriz Comparativa (Heatmap):** `{heatmap_path.name}`",
            "",
        ]
    )

    report_path = out_dir / "ablation_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SLIC ablation extractions + 5-Family MIL 5-Fold CV benchmark."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(DEFAULT_MODELS),
        default=list(DEFAULT_MODELS),
        help="MIL model families to benchmark.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of stratified CV folds (default: 5).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.MIL_EPOCHS,
        help="Training epochs per fold (default: 40).",
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip Stage A extractions (assume all feature folders already exist).",
    )
    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help="Ignore cached CV results and recompute all (model, representation) pairs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    BENCHMARK_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = BENCHMARK_OUT_DIR / "results_cache.json"

    t_global = time.perf_counter()
    print(
        f"=== Unattended SLIC Ablation + 5-Family MIL Benchmark ===\n"
        f"Device: {config.get_device_description()} | Folds: {args.n_splits} | Epochs: {args.epochs}\n"
        f"Models: {', '.join(args.models)}\n"
        f"Representations: {', '.join(r.key for r in REPRESENTATIONS)}"
    )

    # Stage A: SLIC ablation extractions
    if not args.skip_extraction:
        run_stage_a_extractions(REPRESENTATIONS)

    # Load existing cache if resumable
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists() and not args.overwrite_cache:
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached = loaded
                print(f"[Resume] Loaded {len(cached)} cached (model, representation) result(s).")
        except Exception:
            cached = {}

    # Stage B: 5-Fold CV across all representations and models
    splits_df = pd.read_csv(config.SPLITS_CSV)
    total_pairs = len(REPRESENTATIONS) * len(args.models)
    done_pairs = 0

    for rep in REPRESENTATIONS:
        print(f"\n--- Loading spatially sorted bags for [{rep.key}] ---")
        bags = load_all_bags_spatially_sorted(splits_df, rep.features_dir)

        for family in args.models:
            done_pairs += 1
            pair_key = f"{family}__{rep.key}"
            if pair_key in cached and cached[pair_key].get("status") == "ok":
                r = cached[pair_key]
                print(
                    f"  [{done_pairs:02d}/{total_pairs}] [CACHED] {family:9s} × {rep.key:22s} | "
                    f"OOF AUC={r['oof_auc_roc_macro']:.4f} | OOF BalAcc={r['oof_balanced_accuracy']:.4f}"
                )
                continue

            print(
                f"  [{done_pairs:02d}/{total_pairs}] Running {family:9s} × {rep.key:22s} "
                f"({args.n_splits}-Fold × {args.epochs} ep)...",
                flush=True,
            )
            try:
                res = run_5fold_cv(
                    family=family,
                    rep=rep,
                    bags=bags,
                    n_splits=args.n_splits,
                    epochs=args.epochs,
                    seed=config.SEED,
                )
                cached[pair_key] = res
                cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
                print(
                    f"    [OK] OOF AUC={res['oof_auc_roc_macro']:.4f} "
                    f"(fold={res['fold_auc_mean']:.4f}±{res['fold_auc_std']:.4f}) | "
                    f"OOF BalAcc={res['oof_balanced_accuracy']:.4f} | "
                    f"OOF F1={res['oof_macro_f1']:.4f} | "
                    f"inf={res['mean_inference_ms']:.2f} ms | "
                    f"cv_time={res['total_cv_sec']:.1f} s",
                    flush=True,
                )
            except Exception as exc:
                print(f"    [ERROR] Failed {pair_key}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
                cached[pair_key] = {
                    "model": family,
                    "model_name": MODEL_METADATA[family]["display_name"],
                    "representation": rep.key,
                    "representation_name": rep.display_name,
                    "status": f"error: {exc}",
                }
                cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
                _clear_device_cache(torch.device(config.DEVICE))

        del bags
        _clear_device_cache(torch.device(config.DEVICE))

    # Stage C: Final consolidated report & figures
    ordered_results = [
        cached[f"{fam}__{rep.key}"]
        for fam in args.models
        for rep in REPRESENTATIONS
        if f"{fam}__{rep.key}" in cached
    ]
    report_path = write_ablation_report(
        results=ordered_results,
        reps=REPRESENTATIONS,
        models=args.models,
        out_dir=BENCHMARK_OUT_DIR,
        n_splits=args.n_splits,
        epochs=args.epochs,
    )
    elapsed_min = (time.perf_counter() - t_global) / 60.0
    print(f"\n=== ALL DONE in {elapsed_min:.1f} min! Report saved to: {report_path} ===")


if __name__ == "__main__":
    main()
