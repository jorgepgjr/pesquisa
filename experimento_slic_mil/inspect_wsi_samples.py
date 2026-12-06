"""Standalone visual inspection tool for sampling downloaded TCGA-RCC WSIs across classes and zooms.

Reads data/splits.csv, samples slides from each class (KIRC, KIRP, KICH), picks a dense
tissue region automatically (avoiding white background), and saves:
  1. outputs/sample_inspection/{label}_{patient_id}_zooms.png
     (Global thumbnail with ROI box + 5x, 10x, and 20x crops centered on the same tissue spot)
  2. outputs/sample_inspection/overview_by_class.png
     (Single summary grid comparing 1 slide of each class across Global, 5x, 10x, and 20x)

Usage:
    uv run python inspect_wsi_samples.py
    uv run python inspect_wsi_samples.py --per-class 3 --crop-size 512
    uv run python inspect_wsi_samples.py --slide-id TCGA-A3-3346-01Z-00-DX1...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import openslide
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import config
from feature_extractor import (
    load_low_res_and_tissue_mask,
    read_region_at_magnification,
    resolve_slide_path,
)

CLASS_DESCRIPTIONS: dict[str, str] = {
    "KIRC": "KIRC — Clear Cell RCC",
    "KIRP": "KIRP — Papillary RCC",
    "KICH": "KICH — Chromophobe RCC",
}


def pick_dense_tissue_point(tissue_mask: np.ndarray) -> tuple[float, float]:
    """Select (x_low, y_low) inside the densest interior tissue region using distance transform."""
    mask_u8 = tissue_mask.astype(np.uint8)
    if int(mask_u8.sum()) == 0:
        h, w = tissue_mask.shape
        return w / 2.0, h / 2.0

    # Distance transform finds the deepest interior tissue point (far from background edges)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    y_idx, x_idx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(x_idx), float(y_idx)


def extract_multizoom_views(
    slide_path: Path,
    zooms: tuple[float, ...] = (5.0, 10.0, 20.0),
    crop_size: int = 512,
) -> dict[str, object]:
    """Extract low-res thumbnail and concentric multi-zoom RGB crops around a dense tissue point."""
    with openslide.OpenSlide(str(slide_path)) as slide:
        low_data = load_low_res_and_tissue_mask(slide)
        cx_low, cy_low = pick_dense_tissue_point(low_data.tissue_mask)

        # Convert focal point to level-0 coordinates
        cx0 = cx_low * low_data.downsample_low_x
        cy0 = cy_low * low_data.downsample_low_y
        base_mag = low_data.base_magnification

        crops: dict[float, np.ndarray] = {}
        box_sizes_low: dict[float, tuple[float, float]] = {}

        for mag in zooms:
            ds_mag = max(1.0, base_mag / mag)
            cx_mag = cx0 / ds_mag
            cy_mag = cy0 / ds_mag
            half = crop_size / 2.0

            crop_rgb = read_region_at_magnification(
                slide=slide,
                x20=cx_mag - half,
                y20=cy_mag - half,
                width_20x=crop_size,
                height_20x=crop_size,
                downsample_20x=ds_mag,
                bg_color=config.BACKGROUND_COLOR,
            )
            crops[mag] = crop_rgb

            # Footprint of this crop in low-res thumbnail pixels
            box_w_low = (crop_size * ds_mag) / low_data.downsample_low_x
            box_h_low = (crop_size * ds_mag) / low_data.downsample_low_y
            box_sizes_low[mag] = (box_w_low, box_h_low)

        return {
            "rgb_low": low_data.rgb_low,
            "cx_low": cx_low,
            "cy_low": cy_low,
            "base_magnification": base_mag,
            "slide_dimensions": low_data.slide_dimensions,
            "level_count": slide.level_count,
            "crops": crops,
            "box_sizes_low": box_sizes_low,
            "zooms": zooms,
            "crop_size": crop_size,
        }


def save_slide_multizoom_figure(
    views: dict[str, object],
    slide_id: str,
    patient_id: str,
    label: str,
    split: str,
    out_path: Path,
) -> None:
    """Save a 4-panel figure (Global thumbnail + 5x + 10x + 20x) for a single slide."""
    zooms: tuple[float, ...] = views["zooms"]  # type: ignore[assignment]
    crops: dict[float, np.ndarray] = views["crops"]  # type: ignore[assignment]
    box_sizes_low: dict[float, tuple[float, float]] = views["box_sizes_low"]  # type: ignore[assignment]
    rgb_low: np.ndarray = views["rgb_low"]  # type: ignore[assignment]
    cx_low: float = views["cx_low"]  # type: ignore[assignment]
    cy_low: float = views["cy_low"]  # type: ignore[assignment]
    base_mag: float = views["base_magnification"]  # type: ignore[assignment]
    w0, h0 = views["slide_dimensions"]  # type: ignore[misc]
    crop_size: int = views["crop_size"]  # type: ignore[assignment]

    fig, axes = plt.subplots(1, 1 + len(zooms), figsize=(5 * (1 + len(zooms)), 5.5), dpi=150)

    # Panel 0: Global thumbnail with ROI marker for lowest zoom
    axes[0].imshow(rgb_low)
    first_zoom = zooms[0]
    bw, bh = box_sizes_low[first_zoom]
    rect = patches.Rectangle(
        (cx_low - bw / 2.0, cy_low - bh / 2.0),
        max(6.0, bw),
        max(6.0, bh),
        linewidth=2.0,
        edgecolor="red",
        facecolor="none",
    )
    axes[0].add_patch(rect)
    axes[0].plot(cx_low, cy_low, marker="+", color="yellow", markersize=10, markeredgewidth=1.5)
    axes[0].set_title(
        f"Visão Global (~{config.SLIC_MAGNIFICATION}x)\n"
        f"Nativa: {base_mag:.0f}x ({w0:,}×{h0:,})",
        fontsize=10,
    )
    axes[0].axis("off")

    # Panels 1..K: Multi-zoom crops with nested box showing the next zoom level
    for i, mag in enumerate(zooms):
        ax = axes[i + 1]
        ax.imshow(crops[mag])
        if i + 1 < len(zooms):
            next_mag = zooms[i + 1]
            ratio = mag / next_mag
            inner_w = crop_size * ratio
            inner_h = crop_size * ratio
            inner_rect = patches.Rectangle(
                ((crop_size - inner_w) / 2.0, (crop_size - inner_h) / 2.0),
                inner_w,
                inner_h,
                linewidth=1.5,
                edgecolor="lime",
                linestyle="--",
                facecolor="none",
            )
            ax.add_patch(inner_rect)
        ax.set_title(f"Zoom {mag:g}x ({crop_size}×{crop_size} px)", fontsize=10)
        ax.axis("off")

    class_desc = CLASS_DESCRIPTIONS.get(label, label)
    fig.suptitle(
        f"{class_desc} | Paciente: {patient_id} | Split: {split}\nSlide: {slide_id}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_class_overview_grid(
    class_examples: list[tuple[str, str, str, dict[str, object]]],
    out_path: Path,
) -> None:
    """Save a master grid comparing 1 representative slide per class across all zoom levels."""
    if not class_examples:
        return

    zooms: tuple[float, ...] = class_examples[0][3]["zooms"]  # type: ignore[assignment]
    n_rows = len(class_examples)
    n_cols = 1 + len(zooms)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.8 * n_cols, 4.6 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (label, patient_id, split, views) in enumerate(class_examples):
        rgb_low: np.ndarray = views["rgb_low"]  # type: ignore[assignment]
        cx_low: float = views["cx_low"]  # type: ignore[assignment]
        cy_low: float = views["cy_low"]  # type: ignore[assignment]
        box_sizes_low: dict[float, tuple[float, float]] = views["box_sizes_low"]  # type: ignore[assignment]
        crops: dict[float, np.ndarray] = views["crops"]  # type: ignore[assignment]

        ax0 = axes[r, 0]
        ax0.imshow(rgb_low)
        bw, bh = box_sizes_low[zooms[0]]
        rect = patches.Rectangle(
            (cx_low - bw / 2.0, cy_low - bh / 2.0),
            max(6.0, bw),
            max(6.0, bh),
            linewidth=2.0,
            edgecolor="red",
            facecolor="none",
        )
        ax0.add_patch(rect)
        ax0.set_title(
            f"{CLASS_DESCRIPTIONS.get(label, label)}\n{patient_id} ({split})",
            fontsize=10,
            fontweight="bold",
        )
        ax0.axis("off")

        for c, mag in enumerate(zooms, start=1):
            ax = axes[r, c]
            ax.imshow(crops[mag])
            if r == 0:
                ax.set_title(f"Zoom {mag:g}x", fontsize=11, fontweight="bold")
            ax.axis("off")

    fig.suptitle(
        "Amostragem Comparativa TCGA-RCC por Subtipo e Magnificação",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample downloaded TCGA-RCC WSIs across classes and zoom levels for visual inspection."
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=2,
        help="Number of slides to sample per class (default: 2 -> 6 slides total).",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=512,
        help="Width/height in pixels of each zoomed crop (default: 512).",
    )
    parser.add_argument(
        "--slide-id",
        type=str,
        default=None,
        help="Optional specific slide_id (or prefix) to inspect instead of sampling per class.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUTS_DIR / "sample_inspection",
        help="Directory where inspection PNGs will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not config.SPLITS_CSV.exists():
        raise FileNotFoundError(
            f"splits.csv not found at {config.SPLITS_CSV}. Run 01_download_tcga.py first."
        )

    splits_df = pd.read_csv(config.SPLITS_CSV)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.slide_id:
        selected_df = splits_df[splits_df["slide_id"].str.startswith(args.slide_id)].copy()
        if selected_df.empty:
            raise ValueError(f"No slide_id matching '{args.slide_id}' found in {config.SPLITS_CSV}")
    else:
        chunks = [
            splits_df[splits_df["label"] == cls_name].head(args.per_class)
            for cls_name in config.CLASSES
        ]
        selected_df = pd.concat(chunks, ignore_index=True)

    print(f"[Inspect] Generating multi-zoom inspection images for {len(selected_df)} slide(s)...")
    first_per_class: dict[str, tuple[str, str, str, dict[str, object]]] = {}

    for row in selected_df.itertuples(index=False):
        slide_id = str(row.slide_id)
        patient_id = str(row.patient_id)
        label = str(row.label)
        split = str(row.split)
        slide_path = resolve_slide_path(config.RAW_WSI_DIR, str(row.filename))

        views = extract_multizoom_views(slide_path=slide_path, crop_size=args.crop_size)
        out_file = args.output_dir / f"{label}_{patient_id}_{split}_zooms.png"
        save_slide_multizoom_figure(
            views=views,
            slide_id=slide_id,
            patient_id=patient_id,
            label=label,
            split=split,
            out_path=out_file,
        )
        print(
            f"  [OK] {label:4s} | {patient_id} ({split:5s}) | "
            f"native={views['base_magnification']:.0f}x | saved -> {out_file.name}"
        )

        if label not in first_per_class:
            first_per_class[label] = (label, patient_id, split, views)

    if not args.slide_id and first_per_class:
        ordered = [first_per_class[c] for c in config.CLASSES if c in first_per_class]
        overview_path = args.output_dir / "overview_by_class.png"
        save_class_overview_grid(ordered, overview_path)
        print(f"\n[DONE] Master comparison grid saved to: {overview_path}")

    print(f"[DONE] All inspection PNGs saved in: {args.output_dir}")


if __name__ == "__main__":
    main()
