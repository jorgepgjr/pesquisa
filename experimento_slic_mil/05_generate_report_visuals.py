"""Phase 5b: Consolidate Baseline vs. SLIC metrics into results_summary.md and generate attention heatmaps.

Produces:
  1. outputs/results_summary.md — comparative table, instance compression rate, and per-slide test breakdown.
  2. outputs/heatmaps/{slide_id}_heatmap_comparison.png — side-by-side WSI Original,
     ABMIL Baseline Attention Heatmap, and ABMIL SLIC Attention Heatmap (percentile-normalized).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import openslide
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from skimage.segmentation import find_boundaries

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config
from feature_extractor import load_low_res_and_tissue_mask, resolve_slide_path


def _load_abmil_class():
    """Import GatedABMIL dynamically from 04_train_eval_mil.py."""
    module_path = Path(__file__).resolve().parent / "04_train_eval_mil.py"
    spec = importlib.util.spec_from_file_location("train_eval_mil_mod", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.GatedABMIL


def percentile_normalize(scores: np.ndarray) -> np.ndarray:
    """Map attention weights to [0, 1] percentile ranks for bag-size-invariant visualization."""
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)
    ranks = rankdata(scores, method="average")
    return ((ranks - 1.0) / float(n - 1)).astype(np.float32)


def load_trained_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    """Load a trained GatedABMIL checkpoint for attention extraction."""
    GatedABMIL = _load_abmil_class()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = GatedABMIL(
        in_dim=int(cfg.get("in_dim", config.FEATURE_DIM)),
        hidden_dim=int(cfg.get("hidden_dim", config.MIL_HIDDEN_DIM)),
        attn_dim=int(cfg.get("attn_dim", config.MIL_ATTN_DIM)),
        num_classes=int(cfg.get("num_classes", len(config.CLASSES))),
        dropout=float(cfg.get("dropout", config.MIL_DROPOUT)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_and_get_attention(
    model: torch.nn.Module,
    features: torch.Tensor,
    device: torch.device,
) -> tuple[str, float, np.ndarray]:
    """Return predicted class name, predicted probability, and raw attention weights [N]."""
    logits, attn = model(features.float().to(device))
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    pred_idx = int(np.argmax(probs))
    return config.IDX_TO_CLASS[pred_idx], float(probs[pred_idx]), attn.cpu().numpy()


def render_baseline_attention_map(
    rgb_low: np.ndarray,
    coords_20x: np.ndarray,
    patch_size: int,
    attn_pct: np.ndarray,
    downsample_20x: float,
    downsample_low_x: float,
    downsample_low_y: float,
    alpha_blend: float = 0.55,
) -> np.ndarray:
    """Overlay percentile-normalized Baseline grid attention scores onto low-res WSI."""
    h_low, w_low = rgb_low.shape[:2]
    heat = np.full((h_low, w_low), np.nan, dtype=np.float32)

    scale_x = downsample_20x / downsample_low_x
    scale_y = downsample_20x / downsample_low_y

    for (x20, y20), score in zip(coords_20x, attn_pct):
        x0 = max(0, int(np.floor(x20 * scale_x)))
        y0 = max(0, int(np.floor(y20 * scale_y)))
        x1 = min(w_low, max(x0 + 1, int(np.ceil((x20 + patch_size) * scale_x))))
        y1 = min(h_low, max(y0 + 1, int(np.ceil((y20 + patch_size) * scale_y))))
        heat[y0:y1, x0:x1] = float(score)

    return _blend_heatmap(rgb_low, heat, alpha_blend=alpha_blend)


def render_slic_attention_map(
    rgb_low: np.ndarray,
    labels_map: np.ndarray,
    label_ids: np.ndarray,
    attn_pct: np.ndarray,
    alpha_blend: float = 0.58,
) -> np.ndarray:
    """Overlay percentile-normalized SLIC superpixel attention scores onto low-res WSI."""
    h_low, w_low = rgb_low.shape[:2]
    if labels_map.shape[:2] != (h_low, w_low):
        labels_resized = cv2.resize(
            labels_map.astype(np.int32),
            (w_low, h_low),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        labels_resized = labels_map

    heat = np.full((h_low, w_low), np.nan, dtype=np.float32)
    for sp_id, score in zip(label_ids, attn_pct):
        heat[labels_resized == int(sp_id)] = float(score)

    blended = _blend_heatmap(rgb_low, heat, alpha_blend=alpha_blend)

    # Draw subtle dark boundaries between active superpixels for anatomical readability
    boundaries = find_boundaries(labels_resized, mode="inner")
    blended[boundaries] = (blended[boundaries].astype(np.float32) * 0.55).astype(np.uint8)
    return blended


def _blend_heatmap(
    rgb_low: np.ndarray,
    heat_map: np.ndarray,
    alpha_blend: float = 0.55,
    cmap_name: str = "turbo",
) -> np.ndarray:
    """Blend a [0, 1] heatmap (with NaN outside foreground) over an RGB uint8 image."""
    cmap = matplotlib.colormaps[cmap_name]
    valid = ~np.isnan(heat_map)
    out = rgb_low.astype(np.float32).copy()

    if np.any(valid):
        colored = (cmap(np.clip(heat_map[valid], 0.0, 1.0))[:, :3] * 255.0).astype(np.float32)
        out[valid] = (1.0 - alpha_blend) * out[valid] + alpha_blend * colored

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def generate_test_heatmaps(
    splits_df: pd.DataFrame,
    raw_wsi_dir: Path = config.RAW_WSI_DIR,
    features_baseline_dir: Path = config.FEATURES_BASELINE_DIR,
    features_slic_dir: Path = config.FEATURES_SLIC_DIR,
    checkpoints_dir: Path = config.CHECKPOINTS_DIR,
    heatmaps_dir: Path = config.HEATMAPS_DIR,
) -> list[Path]:
    """Generate comparative Baseline vs. SLIC attention heatmaps for every slide in the test set."""
    heatmaps_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(config.DEVICE)

    baseline_model = load_trained_model(checkpoints_dir / "abmil_baseline_best.pt", device)
    slic_model = load_trained_model(checkpoints_dir / "abmil_slic_best.pt", device)

    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    saved_paths: list[Path] = []

    for row in test_df.itertuples(index=False):
        slide_id = str(row.slide_id)
        true_label = str(row.label)
        slide_path = resolve_slide_path(raw_wsi_dir, str(row.filename))

        base_data = torch.load(
            features_baseline_dir / f"{slide_id}.pt", map_location="cpu", weights_only=False
        )
        slic_data = torch.load(
            features_slic_dir / f"{slide_id}.pt", map_location="cpu", weights_only=False
        )

        with openslide.OpenSlide(str(slide_path)) as slide:
            low_data = load_low_res_and_tissue_mask(slide)

        base_pred, base_prob, base_attn = predict_and_get_attention(
            baseline_model, base_data["features"], device
        )
        slic_pred, slic_prob, slic_attn = predict_and_get_attention(
            slic_model, slic_data["features"], device
        )

        base_pct = percentile_normalize(base_attn)
        slic_pct = percentile_normalize(slic_attn)

        base_overlay = render_baseline_attention_map(
            rgb_low=low_data.rgb_low,
            coords_20x=base_data["coords"].numpy(),
            patch_size=int(base_data.get("patch_size", config.PATCH_SIZE)),
            attn_pct=base_pct,
            downsample_20x=float(base_data.get("downsample_20x", low_data.downsample_20x)),
            downsample_low_x=low_data.downsample_low_x,
            downsample_low_y=low_data.downsample_low_y,
        )

        labels_map = slic_data["labels_map"]
        if "label_ids" in slic_data:
            label_ids = slic_data["label_ids"].numpy()
        else:
            unique_ids = np.unique(labels_map)
            label_ids = unique_ids[unique_ids > 0]

        slic_overlay = render_slic_attention_map(
            rgb_low=low_data.rgb_low,
            labels_map=labels_map,
            label_ids=label_ids,
            attn_pct=slic_pct,
        )

        fig, axes = plt.subplots(1, 3, figsize=(20, 6.5), dpi=150)
        axes[0].imshow(low_data.rgb_low)
        axes[0].set_title(f"WSI Original\n{slide_id}\nClasse Real: {true_label}", fontsize=10)
        axes[0].axis("off")

        axes[1].imshow(base_overlay)
        axes[1].set_title(
            f"ABMIL Baseline (Grade Fixa)\nN={len(base_attn)} patches | "
            f"Pred: {base_pred} ({base_prob:.2%})",
            fontsize=10,
        )
        axes[1].axis("off")

        axes[2].imshow(slic_overlay)
        axes[2].set_title(
            f"ABMIL SLIC ({slic_data.get('mode', config.EXTRACTION_MODE)})\n"
            f"M={len(slic_attn)} superpixels | Pred: {slic_pred} ({slic_prob:.2%})",
            fontsize=10,
        )
        axes[2].axis("off")

        sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(vmin=0, vmax=100))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.015, pad=0.02)
        cbar.set_label("Percentil de Atenção ABMIL (%)", fontsize=9)

        out_path = heatmaps_dir / f"{slide_id}_heatmap_comparison.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


def build_results_summary_markdown(
    baseline_metrics: dict[str, Any],
    slic_metrics: dict[str, Any],
    splits_df: pd.DataFrame,
    visual_slic_dir: Path = config.VISUAL_SLIC_DIR,
    heatmaps_dir: Path = config.HEATMAPS_DIR,
) -> str:
    """Format the final comparative results summary Markdown report."""
    b_inst = float(baseline_metrics["mean_instances_per_wsi"])
    s_inst = float(slic_metrics["mean_instances_per_wsi"])
    compression_pct = ((b_inst - s_inst) / b_inst * 100.0) if b_inst > 0 else 0.0
    compression_ratio = (b_inst / s_inst) if s_inst > 0 else 0.0

    b_inf = float(baseline_metrics["mean_inference_time_ms"])
    s_inf = float(slic_metrics["mean_inference_time_ms"])
    speedup_inf = (b_inf / s_inf) if s_inf > 0 else 0.0

    b_ext = float(baseline_metrics.get("mean_extraction_time_sec", 0.0))
    s_ext = float(slic_metrics.get("mean_extraction_time_sec", 0.0))

    delta_auc = slic_metrics["test_auc_roc_macro"] - baseline_metrics["test_auc_roc_macro"]
    delta_bacc = (
        slic_metrics["test_balanced_accuracy"] - baseline_metrics["test_balanced_accuracy"]
    )
    delta_f1 = slic_metrics["test_macro_f1"] - baseline_metrics["test_macro_f1"]

    split_counts = splits_df["split"].value_counts().to_dict()
    visual_files = sorted(p.name for p in visual_slic_dir.glob("*.png"))
    heatmap_files = sorted(p.name for p in heatmaps_dir.glob("*.png"))

    extraction_mode = str(slic_metrics.get("extraction_mode", config.EXTRACTION_MODE))
    device_desc = str(slic_metrics.get("device", config.get_device_description()))
    seed_val = baseline_metrics.get("seed", config.SEED)
    epochs_val = baseline_metrics.get("epochs", config.MIL_EPOCHS)

    lines = [
        "# Relatório Comparativo — TCGA-RCC: Grade Fixa (Baseline) vs. SLIC Superpixels em Gated ABMIL",
        "",
        "## 1. Configuração Experimental e Parâmetros Utilizados",
        "",
        "| Categoria | Parâmetro | Valor Utilizado | Explicação Simples |",
        "| :--- | :--- | :---: | :--- |",
        f"| **Dataset** | `CLASSES` | `{', '.join(config.CLASSES)}` | Os 3 subtipos de carcinoma renal do TCGA-RCC (`KIRC` = células claras, `KIRP` = papilar, `KICH` = cromófobo). |",
        f"| **Dataset** | `SAMPLES_PER_CLASS` | `{config.SAMPLES_PER_CLASS}` (total: `{len(splits_df)}`) | Quantidade de lâminas baixadas por classe, garantindo estritamente 1 lâmina por paciente. |",
        f"| **Dataset** | `Splits (train / val / test)` | `{split_counts.get('train', 0)} / {split_counts.get('val', 0)} / {split_counts.get('test', 0)}` (`{int(config.TRAIN_RATIO*100)}%/{int(config.VAL_RATIO*100)}%/{int(config.TEST_RATIO*100)}%`) | Divisão estratificada por classe e agrupada por `patient_id` (zero vazamento de pacientes entre splits). |",
        f"| **Dataset** | `MIN / MAX_FILE_SIZE` | `{config.MIN_FILE_SIZE_BYTES // (1024**2)} MB – {config.MAX_FILE_SIZE_BYTES // (1024**2)} MB` | Faixa de tamanho usada na API do GDC (ordenada do menor para o maior) para manter o piloto viável. |",
        f"| **Reprodutibilidade** | `SEED` | `{seed_val}` | Semente fixa aplicada em Python, NumPy e PyTorch para resultados reprodutíveis em ambos os pipelines. |",
        f"| **WSI & Baseline** | `TARGET_MAGNIFICATION` | `{config.TARGET_MAGNIFICATION:g}x` | Nível de zoom em que os recortes celulares são extraídos da WSI para alimentar a rede neural. |",
        f"| **WSI & Baseline** | `PATCH_SIZE` | `{config.PATCH_SIZE}×{config.PATCH_SIZE}` px | Dimensão quadrada de entrada de cada patch enviado à ResNet-50 (tanto no Baseline quanto no SLIC). |",
        f"| **WSI & Baseline** | `TISSUE_THRESHOLD` | `{config.TISSUE_THRESHOLD:.0%}` | Fração mínima de tecido na máscara HSV/Otsu para um patch da grade fixa ser mantido (descarta fundo branco). |",
        f"| **WSI & Baseline** | `BACKGROUND_COLOR` | `RGB {config.BACKGROUND_COLOR}` | Cor cinza-claro de fundo usada para preencher bordas (padding) ou pixels externos ao polígono no `masked_bbox`. |",
        f"| **SLIC** | `SLIC_MAGNIFICATION` | `{config.SLIC_MAGNIFICATION:g}x` | Baixa resolução usada para segmentar os superpixels sem estourar memória RAM, antes de projetar para `20x`. |",
        f"| **SLIC** | `SLIC_N_SEGMENTS` | `{config.SLIC_N_SEGMENTS}` | Número alvo aproximado de superpixels espalhados dentro da máscara de tecido da lâmina. |",
        f"| **SLIC** | `SLIC_COMPACTNESS` | `{config.SLIC_COMPACTNESS:g}` | Equilíbrio entre regularidade espacial (mais alto = formas mais quadradas) e aderência às bordas de cor (mais baixo = mais orgânico). |",
        f"| **SLIC** | `SLIC_MIN_AREA_RATIO` | `{config.SLIC_MIN_AREA_RATIO:.0%}` | Descarta fragmentos residuais cuja área seja menor que 15% da área mediana dos superpixels da lâmina. |",
        f"| **SLIC** | `EXTRACTION_MODE` | `{extraction_mode}` | Estratégia para converter o superpixel em `224×224`: `centroid_crop` recorta ao redor do centroide em `20x`; `masked_bbox` mascara a bounding box e redimensiona. |",
        f"| **Feature Extractor** | `Backbone` | `ResNet-50 (ImageNet, layer3)` | Rede pré-treinada congelada (`.eval()`, sem gradientes), truncada no 3º bloco residual + pooling global. |",
        f"| **Feature Extractor** | `FEATURE_DIM` | `{config.FEATURE_DIM}` | Tamanho do vetor numérico (embedding) gerado para cada patch ou superpixel. |",
        f"| **Hardware** | `DEVICE / BATCH / WORKERS` | `{device_desc}` / `{config.BATCH_SIZE}` / `{config.NUM_WORKERS}` | Dispositivo detectado automaticamente, tamanho de lote na extração e threads paralelas de leitura no OpenSlide. |",
        f"| **ABMIL** | `MIL_HIDDEN_DIM` | `{config.MIL_HIDDEN_DIM}` | Dimensão da camada linear de projeção (`1024 → 512` + `ReLU`) que comprime os embeddings antes da atenção. |",
        f"| **ABMIL** | `MIL_ATTN_DIM` | `{config.MIL_ATTN_DIM}` | Dimensão interna dos ramos de *Gated Attention* ($V$ `tanh` e $U$ `sigmoid`, `512 → 256 → 1`). |",
        f"| **ABMIL** | `MIL_DROPOUT` | `{config.MIL_DROPOUT}` | Taxa de *dropout* (25%) aplicada após a projeção para reduzir *overfitting* em coortes pequenas. |",
        f"| **ABMIL** | `MIL_EPOCHS` | `{epochs_val}` | Quantidade total de épocas de treinamento sobre o conjunto `train` (melhor checkpoint salvo por maior `val` AUC-ROC). |",
        f"| **ABMIL** | `Otimizador / LR / WD` | `AdamW` / `{config.MIL_LR:.0e}` / `{config.MIL_WEIGHT_DECAY:.0e}` | Algoritmo de atualização de pesos, taxa de aprendizado (*learning rate*) e regularização L2 (*weight decay*). |",
        "| **ABMIL** | `Função de Perda` | `CrossEntropyLoss (balanceada)` | Entropia cruzada multiclasse ponderada inversamente pela frequência de cada classe no conjunto de treino. |",
        "",
        "## 2. Tabela Comparativa Final (Conjunto de Teste)",
        "",
        "| Métrica | Baseline (Grade Fixa 224x224) | Proposta (SLIC Superpixels) | Diferença (SLIC vs. Baseline) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **AUC-ROC (Macro OvR)** | {baseline_metrics['test_auc_roc_macro']:.4f} | "
        f"{slic_metrics['test_auc_roc_macro']:.4f} | {delta_auc:+.4f} |",
        f"| **Balanced Accuracy** | {baseline_metrics['test_balanced_accuracy']:.4f} | "
        f"{slic_metrics['test_balanced_accuracy']:.4f} | {delta_bacc:+.4f} |",
        f"| **Macro F1-Score** | {baseline_metrics['test_macro_f1']:.4f} | "
        f"{slic_metrics['test_macro_f1']:.4f} | {delta_f1:+.4f} |",
        f"| **Val AUC-ROC (Melhor Época)** | {baseline_metrics['best_val_auc_roc_macro']:.4f} "
        f"(ep. {baseline_metrics['best_epoch']}) | {slic_metrics['best_val_auc_roc_macro']:.4f} "
        f"(ep. {slic_metrics['best_epoch']}) | "
        f"{slic_metrics['best_val_auc_roc_macro'] - baseline_metrics['best_val_auc_roc_macro']:+.4f} |",
        f"| **Média de Instâncias / WSI** | {b_inst:.1f} ± {baseline_metrics['std_instances_per_wsi']:.1f} | "
        f"{s_inst:.1f} ± {slic_metrics['std_instances_per_wsi']:.1f} | "
        f"**{compression_pct:+.1f}% redução** ({compression_ratio:.2f}x) |",
        f"| **Tempo Médio de Extração / WSI (s)** | {b_ext:.2f} s | {s_ext:.2f} s | "
        f"{s_ext - b_ext:+.2f} s |",
        f"| **Tempo Médio de Inferência ABMIL / WSI (ms)** | {b_inf:.2f} ms | {s_inf:.2f} ms | "
        f"{speedup_inf:.2f}x |",
        "",
        "## 3. Análise da Taxa de Compressão de Instâncias",
        f"- O pipeline **Baseline (Grade Fixa)** gerou em média **{b_inst:.1f}** patches por WSI.",
        f"- O pipeline **SLIC Superpixels** gerou em média **{s_inst:.1f}** superpixels por WSI.",
        f"- Isso representa uma redução média de **{compression_pct:.1f}%** no tamanho das *bags* "
        f"(fator de compressão de **{compression_ratio:.2f}x**), impactando diretamente o custo "
        "de memória e o tempo de agregação no ABMIL.",
        "",
        "## 4. Predições Individuais no Conjunto de Teste",
        "",
        "| Slide ID | Paciente | Real | Pred Baseline | Pred SLIC | N Baseline | M SLIC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    slic_by_slide = {p["slide_id"]: p for p in slic_metrics.get("test_predictions", [])}
    for b_pred in baseline_metrics.get("test_predictions", []):
        sid = b_pred["slide_id"]
        s_pred = slic_by_slide.get(sid, {})
        lines.append(
            f"| `{sid}` | `{b_pred['patient_id']}` | {b_pred['true_label']} | "
            f"{b_pred['pred_label']} | {s_pred.get('pred_label', 'N/A')} | "
            f"{b_pred['n_instances']} | {s_pred.get('n_instances', 'N/A')} |"
        )

    lines.extend(
        [
            "",
            "## 5. Artefatos Visuais Gerados",
            f"- **Sobreposições SLIC (`outputs/visual_slic/`):** {len(visual_files)} arquivo(s)",
            f"- **Mapas de Atenção Comparativos (`outputs/heatmaps/`):** {len(heatmap_files)} arquivo(s)",
            "",
        ]
    )
    return "\n".join(lines)


def run_report_and_visuals(
    splits_csv: Path = config.SPLITS_CSV,
    raw_wsi_dir: Path = config.RAW_WSI_DIR,
    features_baseline_dir: Path = config.FEATURES_BASELINE_DIR,
    features_slic_dir: Path = config.FEATURES_SLIC_DIR,
    checkpoints_dir: Path = config.CHECKPOINTS_DIR,
    visual_slic_dir: Path = config.VISUAL_SLIC_DIR,
    heatmaps_dir: Path = config.HEATMAPS_DIR,
    results_summary_md: Path = config.RESULTS_SUMMARY_MD,
) -> Path:
    """Generate test heatmaps and write outputs/results_summary.md."""
    if not splits_csv.exists():
        raise FileNotFoundError(f"splits.csv not found at {splits_csv}")

    base_metrics_path = checkpoints_dir / "metrics_baseline.json"
    slic_metrics_path = checkpoints_dir / "metrics_slic.json"
    if not base_metrics_path.exists() or not slic_metrics_path.exists():
        raise FileNotFoundError(
            "Both metrics_baseline.json and metrics_slic.json are required. "
            "Run 04_train_eval_mil.py for --experiment baseline and --experiment slic first."
        )

    splits_df = pd.read_csv(splits_csv)
    baseline_metrics = json.loads(base_metrics_path.read_text(encoding="utf-8"))
    slic_metrics = json.loads(slic_metrics_path.read_text(encoding="utf-8"))

    print("[Report] Generating comparative attention heatmaps for test slides...")
    heatmap_paths = generate_test_heatmaps(
        splits_df=splits_df,
        raw_wsi_dir=raw_wsi_dir,
        features_baseline_dir=features_baseline_dir,
        features_slic_dir=features_slic_dir,
        checkpoints_dir=checkpoints_dir,
        heatmaps_dir=heatmaps_dir,
    )
    print(f"[Report] Generated {len(heatmap_paths)} heatmap comparison image(s) in {heatmaps_dir}")

    report_md = build_results_summary_markdown(
        baseline_metrics=baseline_metrics,
        slic_metrics=slic_metrics,
        splits_df=splits_df,
        visual_slic_dir=visual_slic_dir,
        heatmaps_dir=heatmaps_dir,
    )
    results_summary_md.parent.mkdir(parents=True, exist_ok=True)
    results_summary_md.write_text(report_md, encoding="utf-8")
    print(f"[Report] Wrote final summary report to {results_summary_md}\n")
    print(report_md)
    return results_summary_md


def main() -> None:
    run_report_and_visuals()


if __name__ == "__main__":
    main()
