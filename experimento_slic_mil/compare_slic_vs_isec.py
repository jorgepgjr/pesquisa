"""Generate side-by-side visual comparisons of SLIC vs. ISEC superpixels on TCGA-RCC WSIs.

Uses the exact same low-resolution (~1.25x) image and HSV/Otsu tissue mask for both
algorithms on the 6 visual sample slides (2 KIRC, 2 KIRP, 2 KICH), producing:
  1. outputs/visual_isec_vs_slic/{label}_{patient_id}_slic_vs_isec.png
     (Row 1: Full WSI Original | SLIC | ISEC; Row 2: Zoomed dense-tissue detail crop)
  2. outputs/visual_isec_vs_slic/overview_slic_vs_isec_by_class.png
     (1 representative slide per class: KIRC, KIRP, KICH across Original | SLIC | ISEC)
  3. outputs/visual_isec_vs_slic/slic_vs_isec_stats.md
     (Summary table of superpixel counts, area distributions, and runtimes)

Usage:
    uv run python compare_slic_vs_isec.py
    uv run python compare_slic_vs_isec.py --per-class 2 --f-order 11 --step 0.05 --nit 6
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import openslide
import pandas as pd
from skimage.measure import regionprops
from skimage.segmentation import mark_boundaries

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import config
from feature_extractor import load_low_res_and_tissue_mask, resolve_slide_path
from isec_lib import isec


def _load_slic_module():
    module_path = config.BASE_DIR / "03_extract_slic_superpixels.py"
    spec = importlib.util.spec_from_file_location("slic_cmp_mod", module_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def pick_zoom_window(
    tissue_mask: np.ndarray,
    crop_size: int = 420,
) -> tuple[int, int, int, int]:
    """Pick a dense interior tissue crop [y0, y1, x0, x1] in low-res coordinates."""
    h, w = tissue_mask.shape
    eff = min(crop_size, h, w)
    mask_u8 = tissue_mask.astype(np.uint8)
    if int(mask_u8.sum()) == 0:
        cy, cx = h // 2, w // 2
    else:
        dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
        cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)

    y0 = max(0, min(h - eff, int(cy) - eff // 2))
    x0 = max(0, min(w - eff, int(cx) - eff // 2))
    return y0, y0 + eff, x0, x0 + eff


def filter_labels_by_min_area(
    labels_map: np.ndarray,
    min_area_ratio: float = config.SLIC_MIN_AREA_RATIO,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Apply the same area >= min_area_ratio * median_area filter used in SLIC."""
    props = regionprops(labels_map)
    if not props:
        return np.zeros_like(labels_map, dtype=np.int32), 0, np.zeros(0, dtype=np.float64)

    areas = np.array([p.area for p in props], dtype=np.float64)
    min_area = min_area_ratio * float(np.median(areas))
    keep_ids = np.array([p.label for p in props if p.area >= min_area], dtype=np.int32)
    kept_areas = np.array([p.area for p in props if p.area >= min_area], dtype=np.float64)

    if len(keep_ids) == 0:
        best = max(props, key=lambda p: p.area)
        keep_ids = np.array([best.label], dtype=np.int32)
        kept_areas = np.array([float(best.area)], dtype=np.float64)

    lut = np.zeros(int(labels_map.max()) + 1, dtype=np.int32)
    lut[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
    filtered = lut[labels_map]
    return filtered, len(keep_ids), kept_areas


def render_overlay(
    rgb_low: np.ndarray,
    labels_map: np.ndarray,
    color: tuple[float, float, float],
    outline_color: tuple[float, float, float],
) -> np.ndarray:
    """Render thick superpixel boundaries over rgb_low."""
    return mark_boundaries(
        rgb_low.astype(np.float32) / 255.0,
        labels_map,
        color=color,
        outline_color=outline_color,
        mode="thick",
    )


def save_slide_comparison(
    rgb_low: np.ndarray,
    slic_overlay: np.ndarray,
    isec_overlay: np.ndarray,
    zoom_box: tuple[int, int, int, int],
    info: dict[str, Any],
    out_path: Path,
) -> None:
    """Save 2x3 figure: full WSI (Original | SLIC | ISEC) + zoomed dense-tissue detail."""
    y0, y1, x0, x1 = zoom_box

    fig, axes = plt.subplots(2, 3, figsize=(19, 12), dpi=150)
    fig.patch.set_facecolor("white")

    # Row 0: Full WSI at ~1.25x
    axes[0, 0].imshow(rgb_low)
    rect = patches.Rectangle(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        linewidth=2.2,
        edgecolor="yellow",
        facecolor="none",
    )
    axes[0, 0].add_patch(rect)
    axes[0, 0].set_title(
        f"(a) WSI Original (~{config.SLIC_MAGNIFICATION}x)\n"
        f"{info['label']} | {info['patient_id']} ({rgb_low.shape[1]}×{rgb_low.shape[0]} px)",
        fontsize=10.5,
        fontweight="bold",
    )

    axes[0, 1].imshow(slic_overlay)
    axes[0, 1].set_title(
        f"(b) SLIC (n_segments={info['slic_target']}, compactness={config.SLIC_COMPACTNESS:g})\n"
        f"M = {info['slic_valid']} superpixels | {info['slic_time_sec']:.2f}s | "
        f"área med={info['slic_area_med']:.0f} px",
        fontsize=10.5,
        fontweight="bold",
    )

    axes[0, 2].imshow(isec_overlay)
    axes[0, 2].set_title(
        f"(c) ISEC (f_order={info['isec_f_order']}, step={info['isec_step']}, nit={info['isec_nit']})\n"
        f"M = {info['isec_valid']} válidos (raw={info['isec_raw']}) | {info['isec_time_sec']:.2f}s | "
        f"área med={info['isec_area_med']:.0f} px",
        fontsize=10.5,
        fontweight="bold",
    )

    # Row 1: Zoomed detail crop inside tissue
    axes[1, 0].imshow(rgb_low[y0:y1, x0:x1])
    axes[1, 0].set_title(f"Detalhe Tecido — Original ({x1-x0}×{y1-y0} px)", fontsize=10)

    axes[1, 1].imshow(slic_overlay[y0:y1, x0:x1])
    axes[1, 1].set_title("Detalhe Tecido — SLIC (contornos compactos)", fontsize=10)

    axes[1, 2].imshow(isec_overlay[y0:y1, x0:x1])
    axes[1, 2].set_title("Detalhe Tecido — ISEC (contornos por densidade de bordas)", fontsize=10)

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"Comparação Visual SLIC vs. ISEC — {info['label']} | {info['slide_id']}",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_overview_grid(
    examples: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Save 3x3 overview comparing 1 slide per class across Original | SLIC | ISEC."""
    if not examples:
        return
    n_rows = len(examples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(18, 5.5 * n_rows), dpi=150)
    fig.patch.set_facecolor("white")
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (info, rgb_low, slic_ov, isec_ov) in enumerate(examples):
        axes[r, 0].imshow(rgb_low)
        axes[r, 0].set_title(
            f"{info['label']} — {info['patient_id']}\nOriginal (~{config.SLIC_MAGNIFICATION}x)",
            fontsize=10.5,
            fontweight="bold",
        )
        axes[r, 1].imshow(slic_ov)
        axes[r, 1].set_title(
            f"SLIC (M={info['slic_valid']} | {info['slic_time_sec']:.2f}s)",
            fontsize=10.5,
            fontweight="bold",
        )
        axes[r, 2].imshow(isec_ov)
        axes[r, 2].set_title(
            f"ISEC (M={info['isec_valid']} | {info['isec_time_sec']:.2f}s)",
            fontsize=10.5,
            fontweight="bold",
        )
        for c in range(3):
            axes[r, c].axis("off")

    fig.suptitle(
        "Comparativo Visual por Classe: WSI Original vs. SLIC vs. ISEC (TCGA-RCC)",
        fontsize=14,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare SLIC vs. ISEC superpixels visually on TCGA-RCC WSIs."
    )
    parser.add_argument("--per-class", type=int, default=2, help="Slides per class (default: 2).")
    parser.add_argument("--slic-segments", type=int, default=config.SLIC_N_SEGMENTS)
    parser.add_argument("--f-order", type=int, default=11, help="ISEC filter order (default: 11).")
    parser.add_argument("--step", type=float, default=0.05, help="ISEC threshold step (default: 0.05).")
    parser.add_argument("--nit", type=int, default=6, help="ISEC iterations (default: 6).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUTS_DIR / "visual_isec_vs_slic",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    slic_mod = _load_slic_module()
    splits_df = pd.read_csv(config.SPLITS_CSV)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected_chunks = [
        splits_df[splits_df["label"] == cls_name].head(args.per_class)
        for cls_name in config.CLASSES
    ]
    selected_df = pd.concat(selected_chunks, ignore_index=True)

    isec_segmenter = isec(f_order=args.f_order, step=args.step, nit=args.nit)
    stats_rows: list[dict[str, Any]] = []
    overview_by_class: dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = {}

    print(
        f"[Compare] Running SLIC (n={args.slic_segments}) vs. ISEC "
        f"(f_order={args.f_order}, step={args.step}, nit={args.nit}) "
        f"on {len(selected_df)} slides..."
    )

    for row in selected_df.itertuples(index=False):
        slide_id = str(row.slide_id)
        patient_id = str(row.patient_id)
        label = str(row.label)
        slide_path = resolve_slide_path(config.RAW_WSI_DIR, str(row.filename))

        with openslide.OpenSlide(str(slide_path)) as slide:
            low_data = load_low_res_and_tissue_mask(slide)

        # 1. Run SLIC
        t0 = time.perf_counter()
        slic_labels, slic_specs = slic_mod.compute_slic_superpixels(
            rgb_low=low_data.rgb_low,
            tissue_mask=low_data.tissue_mask,
            downsample_low_x=low_data.downsample_low_x,
            downsample_low_y=low_data.downsample_low_y,
            downsample_20x=low_data.downsample_20x,
            n_segments=args.slic_segments,
            compactness=config.SLIC_COMPACTNESS,
            min_area_ratio=config.SLIC_MIN_AREA_RATIO,
        )
        slic_time = time.perf_counter() - t0
        slic_areas = np.array([p.area for p in regionprops(slic_labels)], dtype=np.float64)

        # 2. Run ISEC on exact same rgb_low and tissue_mask
        t0 = time.perf_counter()
        isec_raw_labels, isec_raw_count = isec_segmenter.segment_labels(
            low_data.rgb_low, tissue_mask=low_data.tissue_mask
        )
        isec_labels, isec_valid_count, isec_areas = filter_labels_by_min_area(
            isec_raw_labels, min_area_ratio=config.SLIC_MIN_AREA_RATIO
        )
        isec_time = time.perf_counter() - t0

        info = {
            "label": label,
            "patient_id": patient_id,
            "slide_id": slide_id,
            "low_shape": f"{low_data.rgb_low.shape[1]}x{low_data.rgb_low.shape[0]}",
            "slic_target": args.slic_segments,
            "slic_valid": len(slic_specs),
            "slic_time_sec": slic_time,
            "slic_area_med": float(np.median(slic_areas)) if len(slic_areas) else 0.0,
            "slic_area_max": float(np.max(slic_areas)) if len(slic_areas) else 0.0,
            "isec_f_order": args.f_order,
            "isec_step": args.step,
            "isec_nit": args.nit,
            "isec_raw": isec_raw_count,
            "isec_valid": isec_valid_count,
            "isec_time_sec": isec_time,
            "isec_area_med": float(np.median(isec_areas)) if len(isec_areas) else 0.0,
            "isec_area_max": float(np.max(isec_areas)) if len(isec_areas) else 0.0,
        }
        stats_rows.append(info)

        slic_ov = render_overlay(
            low_data.rgb_low, slic_labels, color=(0.0, 0.9, 0.2), outline_color=(0.0, 0.25, 0.05)
        )
        isec_ov = render_overlay(
            low_data.rgb_low, isec_labels, color=(0.0, 0.75, 1.0), outline_color=(0.0, 0.15, 0.35)
        )
        zoom_box = pick_zoom_window(low_data.tissue_mask, crop_size=420)

        out_png = args.output_dir / f"{label}_{patient_id}_slic_vs_isec.png"
        save_slide_comparison(low_data.rgb_low, slic_ov, isec_ov, zoom_box, info, out_png)

        if label not in overview_by_class:
            overview_by_class[label] = (info, low_data.rgb_low, slic_ov, isec_ov)

        print(
            f"  [OK] {label:4s} | {patient_id} ({info['low_shape']}) | "
            f"SLIC: M={info['slic_valid']} ({slic_time:.2f}s, med={info['slic_area_med']:.0f}) | "
            f"ISEC: M={info['isec_valid']} (raw={isec_raw_count}, {isec_time:.2f}s, "
            f"med={info['isec_area_med']:.0f}, max={info['isec_area_max']:.0f})"
        )

    ordered_overview = [overview_by_class[c] for c in config.CLASSES if c in overview_by_class]
    overview_path = args.output_dir / "overview_slic_vs_isec_by_class.png"
    save_overview_grid(ordered_overview, overview_path)

    # Save concise Markdown table
    md_lines = [
        "# Comparativo SLIC vs. ISEC (Segmentação de Superpixels em ~1.25x)",
        "",
        f"- **SLIC:** `n_segments={args.slic_segments}`, `compactness={config.SLIC_COMPACTNESS}`, `min_area_ratio={config.SLIC_MIN_AREA_RATIO}`",
        f"- **ISEC:** `f_order={args.f_order}`, `step={args.step}`, `nit={args.nit}`, `min_area_ratio={config.SLIC_MIN_AREA_RATIO}`",
        "",
        "| Classe | Paciente | Dimensão (~1.25x) | SLIC (M válidos) | SLIC Tempo | SLIC Área Med. | ISEC (M válidos / raw) | ISEC Tempo | ISEC Área Med. (Máx.) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in stats_rows:
        md_lines.append(
            f"| **{r['label']}** | `{r['patient_id']}` | `{r['low_shape']}` | "
            f"{r['slic_valid']} | {r['slic_time_sec']:.2f}s | {r['slic_area_med']:.0f} px | "
            f"{r['isec_valid']} / {r['isec_raw']} | {r['isec_time_sec']:.2f}s | "
            f"{r['isec_area_med']:.0f} px ({r['isec_area_max']:.0f}) |"
        )
    md_path = args.output_dir / "slic_vs_isec_stats.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved 6 comparison PNGs, overview grid ({overview_path.name}), and {md_path.name}")


if __name__ == "__main__":
    main()
