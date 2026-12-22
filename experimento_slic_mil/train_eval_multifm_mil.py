"""Canonical 10-Fold StratifiedGroupKFold MIL Benchmark across FMs & Spatial Representations.

Designed for unattended GPU execution (e.g. Freya RTX 4090 inside tmux):
  - Generates and persists a single canonical `splits_10fold.csv` grouped strictly by
    `patient_id` (zero patient leakage across train/val/test on every fold).
  - Reuses the exact same `splits_10fold.csv` across `grid` (Baseline), `slic`, and `isec`
    so paired fold-by-fold Wilcoxon signed-rank tests are mathematically exact.
  - Keeps pre-loaded bags in compact float16 in CPU RAM (casts to float32 per bag on GPU),
    avoiding OOM even for 897-slide Grid + Virchow2 (2560-d) cohorts.
  - Trains & evaluates all 5 MIL families (`abmil`, `clam_sb`, `dtfd`, `transmil`, `mambamil`)
    recording AUC-ROC (primary), AUPRC, Macro F1, Balanced Accuracy, mean bag size N,
    peak VRAM (GB), training sec/epoch, and inference ms/slide.
  - Fully resumable via incremental JSON cache + live `status.json` + Markdown report.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight

import config
from fm_extractors import ALL_FM_NAMES, FM_REGISTRY
from mil_models import MODEL_METADATA, ModelFamily, build_mil_model

ALL_MIL_MODELS: tuple[ModelFamily, ...] = ("abmil", "clam_sb", "dtfd", "transmil", "mambamil")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def smb_retry(fn, desc: str = "SMB I/O", max_retries: int = 8, base_sleep: float = 5.0):
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except OSError as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            wait = min(60.0, base_sleep * (2 ** min(attempt - 1, 4)))
            print(f"  [WARN] Transient {desc} error ({attempt}/{max_retries}): {exc} — retry in {wait:.0f}s", flush=True)
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def atomic_json_save(payload: Any, dest: Path) -> None:
    def _do() -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(dest)

    smb_retry(_do, desc=f"json.save({dest.name})")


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


# ---------------------------------------------------------------------------
# Canonical leak-free StratifiedGroupKFold split generation / loading
# ---------------------------------------------------------------------------


def load_or_create_splits(
    manifest_csv: Path,
    splits_csv: Path,
    n_folds: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Create or reuse deterministic patient-grouped StratifiedGroupKFold splits."""
    if splits_csv.is_file():
        df = pd.read_csv(splits_csv)
        if "fold" in df.columns and int(df["fold"].nunique()) == n_folds:
            print(f"[Splits] Reusing canonical {n_folds}-fold splits: {splits_csv} ({len(df)} slides)", flush=True)
            return df

    df = pd.read_csv(manifest_csv).copy()
    # Deterministic sort before StratifiedGroupKFold so fold assignment is 100% reproducible
    df = df.sort_values(["patient_id", "slide_id"]).reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold_idx, (_, test_idx) in enumerate(
        sgkf.split(df, df["label_idx"].to_numpy(), groups=df["patient_id"].to_numpy())
    ):
        df.loc[test_idx, "fold"] = fold_idx

    assert (df["fold"] >= 0).all(), "Unassigned slides in StratifiedGroupKFold!"

    # Verify zero patient overlap across folds
    patient_folds = df.groupby("patient_id")["fold"].nunique()
    assert int(patient_folds.max()) == 1, "Patient leakage detected across CV folds!"

    splits_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(splits_csv, index=False)
    print(
        f"[Splits] Created canonical {n_folds}-fold StratifiedGroupKFold splits: "
        f"{splits_csv} ({len(df)} slides, {df['patient_id'].nunique()} unique patients)",
        flush=True,
    )
    return df


# ---------------------------------------------------------------------------
# Compact float16 bag loading (spatially sorted by (y, x))
# ---------------------------------------------------------------------------


def load_bags_for_pair(
    splits_df: pd.DataFrame,
    features_dir: Path,
    expected_dim: int,
) -> list[dict[str, Any]]:
    """Load all slides for one (method, fm) pair into CPU RAM in compact float16."""
    bags: list[dict[str, Any]] = []
    missing: list[str] = []

    for row in splits_df.itertuples(index=False):
        slide_id = str(row.slide_id)
        pt_path = features_dir / f"{slide_id}.pt"
        if not pt_path.is_file():
            missing.append(slide_id)
            continue

        data = smb_retry(
            lambda p=pt_path: torch.load(p, map_location="cpu", weights_only=False),
            desc=f"torch.load({pt_path.name})",
        )
        feats: torch.Tensor = data["features"]
        if feats.ndim != 2 or feats.shape[0] == 0 or feats.shape[1] != expected_dim:
            raise ValueError(
                f"Invalid feature shape in {pt_path}: {tuple(feats.shape)}, expected (*, {expected_dim})"
            )

        coords = data.get("coords")
        if coords is not None and len(coords) == len(feats):
            coords_np = coords.detach().cpu().numpy().astype(np.float64)
            order = np.lexsort((coords_np[:, 0], coords_np[:, 1]))
            feats = feats[torch.from_numpy(order).long()]

        # Keep in compact float16 on CPU RAM; cast to float32 per bag on GPU
        feats = feats.to(dtype=torch.float16).contiguous()

        bags.append(
            {
                "slide_id": slide_id,
                "patient_id": str(row.patient_id),
                "label": str(row.label),
                "label_idx": int(row.label_idx),
                "fold": int(row.fold),
                "features": feats,
                "n_instances": int(feats.shape[0]),
                "extraction_time_sec": float(data.get("extraction_time_sec", 0.0)),
            }
        )

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)}/{len(splits_df)} .pt files in {features_dir} "
            f"(first 5: {missing[:5]})"
        )

    return bags


# ---------------------------------------------------------------------------
# Metrics (Binary & Multiclass: AUC-ROC, AUPRC, Macro F1, Balanced Accuracy)
# ---------------------------------------------------------------------------


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
) -> dict[str, float]:
    """Compute AUC-ROC, AUPRC, Macro F1, and Balanced Accuracy cleanly for binary or multiclass."""
    y_pred = np.argmax(y_prob, axis=1)
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    if num_classes == 2:
        pos_probs = y_prob[:, 1]
        auc = float(roc_auc_score(y_true, pos_probs)) if len(np.unique(y_true)) == 2 else float("nan")
        auprc = float(average_precision_score(y_true, pos_probs)) if len(np.unique(y_true)) == 2 else float("nan")
    else:
        present = np.unique(y_true)
        if len(present) == num_classes:
            auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            y_bin = label_binarize(y_true, classes=list(range(num_classes)))
            auprc = float(average_precision_score(y_bin, y_prob, average="macro"))
        else:
            # Degenerate tiny fold fallback: average over present classes
            y_bin = label_binarize(y_true, classes=list(range(num_classes)))
            aucs, aprs = [], []
            for c in present:
                if len(np.unique(y_bin[:, c])) == 2:
                    aucs.append(float(roc_auc_score(y_bin[:, c], y_prob[:, c])))
                    aprs.append(float(average_precision_score(y_bin[:, c], y_prob[:, c])))
            auc = float(np.mean(aucs)) if aucs else float("nan")
            auprc = float(np.mean(aprs)) if aprs else float("nan")

    return {
        "auc_roc": auc,
        "auprc": auprc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bacc,
    }


@torch.no_grad()
def evaluate_bags(
    model: nn.Module,
    bags: list[dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    measure_timing: bool = False,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_probs: list[np.ndarray] = []
    slide_ids: list[str] = []
    inf_ms: list[float] = []

    if measure_timing and bags:
        _ = model(bags[0]["features"].to(device=device, dtype=torch.float32))
        _sync_device(device)

    for bag in bags:
        feats = bag["features"].to(device=device, dtype=torch.float32)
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
        y_probs.append(probs)
        slide_ids.append(bag["slide_id"])

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_probs, dtype=np.float64)
    metrics = compute_classification_metrics(y_true_arr, y_prob_arr, num_classes)
    metrics["loss"] = total_loss / max(1, len(bags))
    metrics["mean_inference_ms"] = float(np.mean(inf_ms)) if inf_ms else 0.0
    metrics["y_true"] = y_true_arr
    metrics["y_prob"] = y_prob_arr
    metrics["slide_ids"] = slide_ids
    return metrics


# ---------------------------------------------------------------------------
# Train + evaluate 1 fold & full K-fold CV for one (method, fm, mil_family)
# ---------------------------------------------------------------------------


def train_eval_one_fold(
    family: ModelFamily,
    in_dim: int,
    num_classes: int,
    train_bags: list[dict[str, Any]],
    val_bags: list[dict[str, Any]],
    test_bags: list[dict[str, Any]],
    fold_seed: int,
    epochs: int,
    patience: int,
    min_epochs: int,
    device: torch.device,
) -> dict[str, Any]:
    config.set_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = build_mil_model(
        family=family,
        in_dim=in_dim,
        hidden_dim=config.MIL_HIDDEN_DIM,
        attn_dim=config.MIL_ATTN_DIM,
        num_classes=num_classes,
        dropout=config.MIL_DROPOUT,
    ).to(device)

    lr = 1e-4 if family in ("transmil", "mambamil") else 2e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.MIL_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    train_labels = np.array([b["label_idx"] for b in train_bags], dtype=np.int64)
    present_cls = np.unique(train_labels)
    weights = np.ones(num_classes, dtype=np.float32)
    if len(present_cls) > 1:
        cw = compute_class_weight("balanced", classes=present_cls, y=train_labels)
        for c, w in zip(present_cls, cw):
            weights[int(c)] = float(w)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    best_score = -1.0
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    epoch_times: list[float] = []

    t_train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = rng.permutation(len(train_bags))

        for idx in order:
            bag = train_bags[int(idx)]
            feats = bag["features"].to(device=device, dtype=torch.float32)
            target = torch.tensor([bag["label_idx"]], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(feats, target, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        scheduler.step()
        _sync_device(device)
        epoch_times.append(time.perf_counter() - t_ep)

        val_res = evaluate_bags(model, val_bags, criterion, device, num_classes, measure_timing=False)
        val_auc = val_res["auc_roc"]
        val_loss = val_res["loss"]

        improved = False
        if not np.isnan(val_auc):
            if val_auc > best_score + 1e-4 or (abs(val_auc - best_score) <= 1e-4 and val_loss < best_val_loss):
                improved = True
        elif val_loss < best_val_loss:
            improved = True

        if improved:
            best_score = val_auc if not np.isnan(val_auc) else best_score
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch >= min_epochs and epochs_no_improve >= patience:
            break

    train_sec = time.perf_counter() - t_train_start
    if best_state is not None:
        model.load_state_dict(best_state)

    test_res = evaluate_bags(model, test_bags, criterion, device, num_classes, measure_timing=True)
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3))
        if device.type == "cuda"
        else 0.0
    )

    del model, optimizer, scheduler, best_state
    _clear_device_cache(device)

    return {
        "auc_roc": test_res["auc_roc"],
        "auprc": test_res["auprc"],
        "macro_f1": test_res["macro_f1"],
        "balanced_accuracy": test_res["balanced_accuracy"],
        "mean_inference_ms": test_res["mean_inference_ms"],
        "train_sec": train_sec,
        "epochs_run": len(epoch_times),
        "mean_epoch_sec": float(np.mean(epoch_times)),
        "peak_vram_gb": peak_vram_gb,
        "y_true": test_res["y_true"],
        "y_prob": test_res["y_prob"],
        "slide_ids": test_res["slide_ids"],
    }


def run_kfold_cv(
    method: str,
    fm: str,
    family: ModelFamily,
    bags: list[dict[str, Any]],
    n_folds: int,
    num_classes: int,
    in_dim: int,
    epochs: int,
    patience: int,
    min_epochs: int,
    seed: int,
    device: torch.device,
    oof_out_path: Path,
) -> dict[str, Any]:
    """Run full K-fold CV (fold k = test, fold (k+1)%K = val, rest = train)."""
    t_cv = time.perf_counter()

    per_fold_aucs: list[float] = []
    per_fold_auprcs: list[float] = []
    per_fold_f1s: list[float] = []
    per_fold_baccs: list[float] = []
    per_fold_epoch_secs: list[float] = []
    per_fold_inf_ms: list[float] = []
    per_fold_vram: list[float] = []

    oof_y_true: list[np.ndarray] = []
    oof_y_prob: list[np.ndarray] = []
    oof_slide_ids: list[str] = []

    for fold_k in range(n_folds):
        val_fold = (fold_k + 1) % n_folds
        test_bags = [b for b in bags if b["fold"] == fold_k]
        val_bags = [b for b in bags if b["fold"] == val_fold]
        train_bags = [b for b in bags if b["fold"] not in (fold_k, val_fold)]

        # Strict zero-leakage assertion on every fold
        tr_p = {b["patient_id"] for b in train_bags}
        va_p = {b["patient_id"] for b in val_bags}
        te_p = {b["patient_id"] for b in test_bags}
        assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p), (
            f"Patient overlap in fold {fold_k}!"
        )

        res = train_eval_one_fold(
            family=family,
            in_dim=in_dim,
            num_classes=num_classes,
            train_bags=train_bags,
            val_bags=val_bags,
            test_bags=test_bags,
            fold_seed=seed + fold_k * 100,
            epochs=epochs,
            patience=patience,
            min_epochs=min_epochs,
            device=device,
        )

        per_fold_aucs.append(float(res["auc_roc"]))
        per_fold_auprcs.append(float(res["auprc"]))
        per_fold_f1s.append(float(res["macro_f1"]))
        per_fold_baccs.append(float(res["balanced_accuracy"]))
        per_fold_epoch_secs.append(float(res["mean_epoch_sec"]))
        per_fold_inf_ms.append(float(res["mean_inference_ms"]))
        per_fold_vram.append(float(res["peak_vram_gb"]))

        oof_y_true.append(res["y_true"])
        oof_y_prob.append(res["y_prob"])
        oof_slide_ids.extend(res["slide_ids"])

    total_cv_sec = time.perf_counter() - t_cv
    y_true_all = np.concatenate(oof_y_true, axis=0)
    y_prob_all = np.concatenate(oof_y_prob, axis=0)
    oof_metrics = compute_classification_metrics(y_true_all, y_prob_all, num_classes)

    oof_out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        oof_out_path,
        slide_ids=np.asarray(oof_slide_ids),
        y_true=y_true_all,
        y_prob=y_prob_all,
    )

    inst_counts = np.array([b["n_instances"] for b in bags], dtype=np.float64)
    return {
        "method": method,
        "fm": fm,
        "embed_dim": in_dim,
        "model_family": family,
        "model_display": MODEL_METADATA[family]["display_name"],
        "n_folds": n_folds,
        "n_slides": len(bags),
        "fold_auc_mean": float(np.nanmean(per_fold_aucs)),
        "fold_auc_std": float(np.nanstd(per_fold_aucs)),
        "fold_auprc_mean": float(np.nanmean(per_fold_auprcs)),
        "fold_auprc_std": float(np.nanstd(per_fold_auprcs)),
        "fold_f1_mean": float(np.nanmean(per_fold_f1s)),
        "fold_f1_std": float(np.nanstd(per_fold_f1s)),
        "fold_bacc_mean": float(np.nanmean(per_fold_baccs)),
        "fold_bacc_std": float(np.nanstd(per_fold_baccs)),
        "oof_auc_roc": float(oof_metrics["auc_roc"]),
        "oof_auprc": float(oof_metrics["auprc"]),
        "oof_macro_f1": float(oof_metrics["macro_f1"]),
        "oof_balanced_accuracy": float(oof_metrics["balanced_accuracy"]),
        "mean_instances": float(inst_counts.mean()),
        "std_instances": float(inst_counts.std()),
        "peak_vram_gb": float(np.max(per_fold_vram)) if per_fold_vram else 0.0,
        "mean_epoch_sec": float(np.mean(per_fold_epoch_secs)),
        "mean_inference_ms": float(np.mean(per_fold_inf_ms)),
        "total_cv_sec": float(total_cv_sec),
        "per_fold_aucs": per_fold_aucs,
        "per_fold_auprcs": per_fold_auprcs,
        "per_fold_f1s": per_fold_f1s,
        "per_fold_baccs": per_fold_baccs,
        "completed_at_utc": utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# Report generation + paired Wilcoxon tests (when >=2 methods exist)
# ---------------------------------------------------------------------------


def write_outputs(results_by_key: dict[str, dict[str, Any]], out_dir: Path, cohort: str) -> None:
    if not results_by_key:
        return

    rows = list(results_by_key.values())
    df = pd.DataFrame(rows).sort_values(["method", "fm", "model_family"]).reset_index(drop=True)
    df.to_csv(out_dir / "benchmark_10fold_results.csv", index=False)

    lines = [
        f"# Benchmark MIL 10-Fold (`StratifiedGroupKFold`) — `{cohort}`",
        "",
        f"- **Atualizado em (UTC):** `{utc_now_iso()}`",
        f"- **Experimentos concluídos:** `{len(df)}`",
        "",
        "## Resultados Consolidados (Média ± DP entre Folds + Out-of-Fold)",
        "",
        "| Método | FM | MIL | AUC-ROC (Folds) | OOF AUC | AUPRC (Folds) | Macro F1 | Bal. Acc | Instâncias ($\\bar{N}$) | VRAM Pico | Inf. (ms) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in df.itertuples(index=False):
        lines.append(
            f"| `{r.method}` | `{r.fm}` | **{r.model_display}** | "
            f"**{r.fold_auc_mean:.4f} ± {r.fold_auc_std:.4f}** | {r.oof_auc_roc:.4f} | "
            f"{r.fold_auprc_mean:.4f} ± {r.fold_auprc_std:.4f} | "
            f"{r.fold_f1_mean:.4f} ± {r.fold_f1_std:.4f} | "
            f"{r.fold_bacc_mean:.4f} ± {r.fold_bacc_std:.4f} | "
            f"{r.mean_instances:.0f} ± {r.std_instances:.0f} | "
            f"{r.peak_vram_gb:.2f} GB | {r.mean_inference_ms:.2f} ms |"
        )

    # Automatic paired Wilcoxon test vs. `grid` baseline whenever other methods exist
    methods_present = sorted(df["method"].unique().tolist())
    if "grid" in methods_present and len(methods_present) > 1:
        lines.extend(
            [
                "",
                "## Teste Pareado de Wilcoxon (Fold-a-Fold AUC-ROC vs. Baseline `grid`)",
                "",
                "| Comparação | FM | MIL | Δ AUC Médio | p-valor (Wilcoxon) | Redução de Instâncias |",
                "| :--- | :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for m in methods_present:
            if m == "grid":
                continue
            for fm in sorted(df["fm"].unique().tolist()):
                for fam in ALL_MIL_MODELS:
                    k_base = f"grid|{fm}|{fam}"
                    k_prop = f"{m}|{fm}|{fam}"
                    if k_base not in results_by_key or k_prop not in results_by_key:
                        continue
                    a = np.asarray(results_by_key[k_base]["per_fold_aucs"], dtype=np.float64)
                    b = np.asarray(results_by_key[k_prop]["per_fold_aucs"], dtype=np.float64)
                    diff = b - a
                    if np.allclose(diff, 0.0):
                        pval = 1.0
                    else:
                        _, pval = wilcoxon(b, a, zero_method="wilcox", alternative="two-sided")
                    red_pct = (
                        1.0
                        - results_by_key[k_prop]["mean_instances"]
                        / max(1.0, results_by_key[k_base]["mean_instances"])
                    ) * 100.0
                    lines.append(
                        f"| `{m}` vs `grid` | `{fm}` | **{MODEL_METADATA[fam]['display_name']}** | "
                        f"{diff.mean():+.4f} | `{float(pval):.4f}` | **-{red_pct:.1f}%** |"
                    )

    (out_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Canonical 10-Fold StratifiedGroupKFold MIL benchmark across FMs & representations."
    )
    parser.add_argument("--cohort", type=str, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--features-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits-csv", type=Path, default=None)
    parser.add_argument("--methods", nargs="+", default=["grid"])
    parser.add_argument("--fms", nargs="+", choices=list(ALL_FM_NAMES), default=["uni", "uni2_h", "virchow2"])
    parser.add_argument("--models", nargs="+", choices=list(ALL_MIL_MODELS), default=list(ALL_MIL_MODELS))
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_csv = args.splits_csv or (out_dir / f"splits_{args.n_folds}fold.csv")
    cache_path = out_dir / "benchmark_cache.json"
    status_path = out_dir / "status.json"

    splits_df = load_or_create_splits(
        manifest_csv=args.manifest,
        splits_csv=splits_csv,
        n_folds=args.n_folds,
        seed=args.seed,
    )
    num_classes = int(splits_df["label_idx"].nunique())
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    results_by_key: dict[str, dict[str, Any]] = {}
    if cache_path.is_file() and not args.overwrite:
        results_by_key = json.loads(cache_path.read_text(encoding="utf-8"))

    total_jobs = len(args.methods) * len(args.fms) * len(args.models)
    done_jobs = sum(
        1
        for m in args.methods
        for fm in args.fms
        for fam in args.models
        if f"{m}|{fm}|{fam}" in results_by_key
    )
    t_start = time.time()
    session_done = 0

    def _save_status(state: str, current_job: str | None) -> None:
        elapsed = max(1.0, time.time() - t_start)
        avg_sec = (elapsed / session_done) if session_done > 0 else None
        rem = max(0, total_jobs - done_jobs)
        eta_min = (rem * avg_sec / 60.0) if avg_sec is not None else None
        atomic_json_save(
            {
                "cohort": args.cohort,
                "state": state,
                "updated_at_utc": utc_now_iso(),
                "jobs_done": done_jobs,
                "jobs_total": total_jobs,
                "percent_jobs": round(done_jobs / max(1, total_jobs) * 100.0, 2),
                "current_job": current_job,
                "avg_sec_per_job": round(avg_sec, 1) if avg_sec is not None else None,
                "eta_minutes": round(eta_min, 1) if eta_min is not None else None,
                "device": str(device),
                "n_folds": args.n_folds,
            },
            status_path,
        )

    print(
        f"[{args.cohort}] Starting {args.n_folds}-Fold MIL benchmark on {device} | "
        f"{done_jobs}/{total_jobs} jobs cached | methods={args.methods} | fms={args.fms} | models={args.models}",
        flush=True,
    )
    _save_status("running", None)

    for method in args.methods:
        for fm in args.fms:
            pending_models = [
                fam for fam in args.models if f"{method}|{fm}|{fam}" not in results_by_key
            ]
            if not pending_models:
                print(f"  [SKIP] {method} | {fm}: all {len(args.models)} MIL models already cached.", flush=True)
                continue

            feat_dir = args.features_root / method / fm
            in_dim = FM_REGISTRY[fm].embed_dim
            print(f"\n[LOAD] Loading {len(splits_df)} bags for {method}/{fm} (D={in_dim}) from {feat_dir}...", flush=True)
            t_load = time.perf_counter()
            bags = load_bags_for_pair(splits_df, feat_dir, expected_dim=in_dim)
            print(
                f"       Loaded {len(bags)} bags in {time.perf_counter() - t_load:.1f}s "
                f"(mean N={np.mean([b['n_instances'] for b in bags]):.1f})",
                flush=True,
            )

            for fam in pending_models:
                key = f"{method}|{fm}|{fam}"
                _save_status("running", key)
                print(f"  [TRAIN] {key} ({args.n_folds}-Fold, max {args.epochs} epochs)...", flush=True)
                oof_path = out_dir / "oof_preds" / f"{method}_{fm}_{fam}.npz"
                res = run_kfold_cv(
                    method=method,
                    fm=fm,
                    family=fam,
                    bags=bags,
                    n_folds=args.n_folds,
                    num_classes=num_classes,
                    in_dim=in_dim,
                    epochs=args.epochs,
                    patience=args.patience,
                    min_epochs=args.min_epochs,
                    seed=args.seed,
                    device=device,
                    oof_out_path=oof_path,
                )
                results_by_key[key] = res
                done_jobs += 1
                session_done += 1

                atomic_json_save(results_by_key, cache_path)
                write_outputs(results_by_key, out_dir, args.cohort)
                _save_status("running", None)

                print(
                    f"    [OK] {key} | AUC={res['fold_auc_mean']:.4f}±{res['fold_auc_std']:.4f} "
                    f"(OOF={res['oof_auc_roc']:.4f}) | AUPRC={res['fold_auprc_mean']:.4f} | "
                    f"F1={res['fold_f1_mean']:.4f} | BAcc={res['fold_bacc_mean']:.4f} | "
                    f"VRAM={res['peak_vram_gb']:.2f}GB | {res['total_cv_sec']:.1f}s",
                    flush=True,
                )

            del bags
            _clear_device_cache(device)

    _save_status("completed", None)
    write_outputs(results_by_key, out_dir, args.cohort)
    print(f"\n[{args.cohort}] Benchmark COMPLETED ({done_jobs}/{total_jobs}) -> {out_dir / 'benchmark_report.md'}", flush=True)


if __name__ == "__main__":
    main()
