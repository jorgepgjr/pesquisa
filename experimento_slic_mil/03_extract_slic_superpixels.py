"""Phase 4: Proposed pyramidal SLIC Superpixels feature extraction pipeline.

Segments tissue at low resolution (~1.25x) using the exact same HSV/Otsu tissue mask
as the Baseline, runs SLIC superpixels on tissue regions, projects valid superpixels to
20x, extracts 1024-d ResNet-50 embeddings in either `centroid_crop` or `masked_bbox`
mode, and saves SLIC boundary overlays for the first 2 slides per class.
"""

from __future__ import annotations

import argparse
import gc
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import matplotlib
import numpy as np
import openslide
import pandas as pd
import torch
from skimage.measure import regionprops
from skimage.segmentation import mark_boundaries, slic
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config
from feature_extractor import (
    ResNet50FeatureExtractor,
    get_imagenet_transform,
    load_low_res_and_tissue_mask,
    read_region_at_magnification,
    resolve_slide_path,
)


@dataclass(frozen=True)
class SuperpixelSpec:
    """Geometric metadata for a single valid superpixel."""

    label_id: int
    cx_20x: float
    cy_20x: float
    min_row_low: int
    min_col_low: int
    max_row_low: int
    max_col_low: int
    x0_20x: float
    y0_20x: float
    w_20x: int
    h_20x: int


def compute_slic_superpixels(
    rgb_low: np.ndarray,
    tissue_mask: np.ndarray,
    downsample_low_x: float,
    downsample_low_y: float,
    downsample_20x: float,
    n_segments: int = config.SLIC_N_SEGMENTS,
    compactness: float = config.SLIC_COMPACTNESS,
    min_area_ratio: float = config.SLIC_MIN_AREA_RATIO,
) -> tuple[np.ndarray, list[SuperpixelSpec]]:
    """Run SLIC on tissue regions and filter superpixels smaller than min_area_ratio * median."""
    if not np.any(tissue_mask):
        return np.zeros(tissue_mask.shape, dtype=np.int32), []

    # Convert RGB -> CIE L*a*b* via OpenCV (identical scale L:[0,100], a,b:[-127,127]
    # to skimage.color.rgb2lab, while avoiding macOS arm64 Apple Accelerate BLAS segfaults)
    lab_low = cv2.cvtColor(rgb_low.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB).astype(
        np.float64
    )

    raw_labels = slic(
        lab_low,
        n_segments=n_segments,
        compactness=compactness,
        mask=tissue_mask,
        start_label=1,
        convert2lab=False,
        channel_axis=-1,
    ).astype(np.int32)

    props = regionprops(raw_labels)
    if not props:
        return np.zeros_like(raw_labels), []

    areas = np.array([p.area for p in props], dtype=np.float64)
    median_area = float(np.median(areas))
    min_area = min_area_ratio * median_area

    scale_x = downsample_low_x / downsample_20x
    scale_y = downsample_low_y / downsample_20x

    filtered_labels = np.zeros_like(raw_labels, dtype=np.int32)
    specs: list[SuperpixelSpec] = []

    for prop in props:
        if prop.label <= 0:
            continue
        if prop.area < min_area:
            continue

        cy_low, cx_low = prop.centroid
        min_r, min_c, max_r, max_c = prop.bbox

        cx_20x = float(cx_low * scale_x)
        cy_20x = float(cy_low * scale_y)
        x0_20x = float(min_c * scale_x)
        y0_20x = float(min_r * scale_y)
        w_20x = max(1, int(round((max_c - min_c) * scale_x)))
        h_20x = max(1, int(round((max_r - min_r) * scale_y)))

        filtered_labels[raw_labels == prop.label] = prop.label
        specs.append(
            SuperpixelSpec(
                label_id=int(prop.label),
                cx_20x=cx_20x,
                cy_20x=cy_20x,
                min_row_low=int(min_r),
                min_col_low=int(min_c),
                max_row_low=int(max_r),
                max_col_low=int(max_c),
                x0_20x=x0_20x,
                y0_20x=y0_20x,
                w_20x=w_20x,
                h_20x=h_20x,
            )
        )

    # Safety fallback if area filtering dropped everything on a degenerate slide
    if not specs and props:
        best = max(props, key=lambda p: p.area)
        cy_low, cx_low = best.centroid
        min_r, min_c, max_r, max_c = best.bbox
        filtered_labels[raw_labels == best.label] = best.label
        specs.append(
            SuperpixelSpec(
                label_id=int(best.label),
                cx_20x=float(cx_low * scale_x),
                cy_20x=float(cy_low * scale_y),
                min_row_low=int(min_r),
                min_col_low=int(min_c),
                max_row_low=int(max_r),
                max_col_low=int(max_c),
                x0_20x=float(min_c * scale_x),
                y0_20x=float(min_r * scale_y),
                w_20x=max(1, int(round((max_c - min_c) * scale_x))),
                h_20x=max(1, int(round((max_r - min_r) * scale_y))),
            )
        )

    return filtered_labels, specs


def _extract_superpixel_patch(
    slide: openslide.OpenSlide,
    spec: SuperpixelSpec,
    labels_map: np.ndarray,
    downsample_20x: float,
    mode: Literal["centroid_crop", "masked_bbox"],
    patch_size: int = config.PATCH_SIZE,
    max_bbox_read_dim: int = 2048,
) -> np.ndarray:
    """Extract a 224x224 RGB patch for one superpixel using centroid_crop or masked_bbox."""
    if mode == "centroid_crop":
        half = patch_size / 2.0
        return read_region_at_magnification(
            slide=slide,
            x20=spec.cx_20x - half,
            y20=spec.cy_20x - half,
            width_20x=patch_size,
            height_20x=patch_size,
            downsample_20x=downsample_20x,
            bg_color=config.BACKGROUND_COLOR,
        )

    # masked_bbox mode
    eff_w = spec.w_20x
    eff_h = spec.h_20x
    eff_ds = downsample_20x
    eff_x = spec.x0_20x
    eff_y = spec.y0_20x

    max_side = max(eff_w, eff_h)
    if max_side > max_bbox_read_dim:
        shrink = max_bbox_read_dim / float(max_side)
        eff_ds = downsample_20x / shrink
        eff_x = spec.x0_20x * shrink
        eff_y = spec.y0_20x * shrink
        eff_w = max(1, int(round(spec.w_20x * shrink)))
        eff_h = max(1, int(round(spec.h_20x * shrink)))

    bbox_rgb = read_region_at_magnification(
        slide=slide,
        x20=eff_x,
        y20=eff_y,
        width_20x=eff_w,
        height_20x=eff_h,
        downsample_20x=eff_ds,
        bg_color=config.BACKGROUND_COLOR,
    )

    local_mask = (
        labels_map[
            spec.min_row_low : spec.max_row_low,
            spec.min_col_low : spec.max_col_low,
        ]
        == spec.label_id
    ).astype(np.uint8)

    bh, bw = bbox_rgb.shape[:2]
    if local_mask.shape[0] != bh or local_mask.shape[1] != bw:
        local_mask = cv2.resize(local_mask, (bw, bh), interpolation=cv2.INTER_NEAREST)

    masked_rgb = bbox_rgb.copy()
    masked_rgb[local_mask == 0] = np.array(config.BACKGROUND_COLOR, dtype=np.uint8)

    interp = cv2.INTER_AREA if (bw > patch_size or bh > patch_size) else cv2.INTER_LINEAR
    return cv2.resize(masked_rgb, (patch_size, patch_size), interpolation=interp)


def save_slic_overlay_figure(
    rgb_low: np.ndarray,
    labels_map: np.ndarray,
    slide_id: str,
    label: str,
    n_superpixels: int,
    out_path: Path,
) -> None:
    """Save side-by-side WSI thumbnail and SLIC superpixel boundary overlay."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay = mark_boundaries(
        rgb_low.astype(np.float32) / 255.0,
        labels_map,
        color=(0.0, 0.9, 0.2),
        outline_color=(0.0, 0.25, 0.05),
        mode="thick",
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=150)
    axes[0].imshow(rgb_low)
    axes[0].set_title(f"(a) WSI Original — {slide_id}\nClasse: {label}", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title(
        f"(b) SLIC Superpixels sobre Tecido\nM = {n_superpixels} superpixels válidos",
        fontsize=11,
    )
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def select_visual_slide_ids(splits_df: pd.DataFrame, per_class: int = 2) -> set[str]:
    """Select the first `per_class` slides for each class (6 total for 3 classes)."""
    selected: set[str] = set()
    for cls_name in config.CLASSES:
        cls_slides = splits_df.loc[splits_df["label"] == cls_name, "slide_id"].head(per_class)
        selected.update(str(s) for s in cls_slides.tolist())
    return selected


def extract_slic_for_slide(
    slide_path: Path,
    extractor: ResNet50FeatureExtractor,
    mode: Literal["centroid_crop", "masked_bbox"] = config.EXTRACTION_MODE,
    n_segments: int = config.SLIC_N_SEGMENTS,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> tuple[dict[str, object], np.ndarray]:
    """Extract pyramidal SLIC ResNet-50 embeddings for a single WSI."""
    if mode not in ("centroid_crop", "masked_bbox"):
        raise ValueError(f"Unsupported SLIC extraction mode: {mode}")

    t0 = time.perf_counter()
    transform = get_imagenet_transform()
    feat_chunks: list[torch.Tensor] = []

    with openslide.OpenSlide(str(slide_path)) as slide:
        low_data = load_low_res_and_tissue_mask(slide)

        labels_map, specs = compute_slic_superpixels(
            rgb_low=low_data.rgb_low,
            tissue_mask=low_data.tissue_mask,
            downsample_low_x=low_data.downsample_low_x,
            downsample_low_y=low_data.downsample_low_y,
            downsample_20x=low_data.downsample_20x,
            n_segments=n_segments,
            compactness=config.SLIC_COMPACTNESS,
            min_area_ratio=config.SLIC_MIN_AREA_RATIO,
        )

        if len(specs) == 0:
            raise RuntimeError(f"Zero valid SLIC superpixels extracted for {slide_path.name}")

        def _load_one(spec: SuperpixelSpec) -> torch.Tensor:
            patch_rgb = _extract_superpixel_patch(
                slide=slide,
                spec=spec,
                labels_map=labels_map,
                downsample_20x=low_data.downsample_20x,
                mode=mode,
                patch_size=config.PATCH_SIZE,
            )
            return transform(patch_rgb)

        workers = max(1, int(num_workers))
        if workers > 1 and len(specs) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(specs), batch_size):
                    batch_specs = specs[start : start + batch_size]
                    tensors = list(pool.map(_load_one, batch_specs))
                    batch = torch.stack(tensors, dim=0)
                    feat_chunks.append(extractor.extract_batch(batch))
        else:
            for start in range(0, len(specs), batch_size):
                batch_specs = specs[start : start + batch_size]
                tensors = [_load_one(s) for s in batch_specs]
                batch = torch.stack(tensors, dim=0)
                feat_chunks.append(extractor.extract_batch(batch))

    features = torch.cat(feat_chunks, dim=0)
    elapsed = time.perf_counter() - t0

    if not torch.isfinite(features).all():
        raise RuntimeError(f"Non-finite values detected in SLIC features for {slide_path.name}")

    coords_20x = np.array([[s.cx_20x, s.cy_20x] for s in specs], dtype=np.float32)
    label_ids = np.array([s.label_id for s in specs], dtype=np.int32)
    bboxes_20x = np.array(
        [[s.x0_20x, s.y0_20x, s.x0_20x + s.w_20x, s.y0_20x + s.h_20x] for s in specs],
        dtype=np.float32,
    )

    payload: dict[str, object] = {
        "features": features,  # Tensor[M, 1024]
        "coords": torch.from_numpy(coords_20x),  # Tensor[M, 2] centroid (cx, cy) at 20x
        "labels_map": labels_map,  # ndarray [H_low, W_low] int32
        "label_ids": torch.from_numpy(label_ids),  # Tensor[M] int32 matching labels_map
        "bboxes_20x": torch.from_numpy(bboxes_20x),  # Tensor[M, 4] at 20x
        "mode": mode,
        "n_segments_target": int(n_segments),
        "extraction_time_sec": float(elapsed),
        "downsample_20x": float(low_data.downsample_20x),
        "downsample_low": float(low_data.downsample_low),
        "base_magnification": float(low_data.base_magnification),
        "slide_dimensions": low_data.slide_dimensions,
    }
    return payload, low_data.rgb_low


def run_slic_extraction(
    splits_csv: Path = config.SPLITS_CSV,
    raw_wsi_dir: Path = config.RAW_WSI_DIR,
    output_dir: Path = config.FEATURES_SLIC_DIR,
    visual_dir: Path | None = config.VISUAL_SLIC_DIR,
    mode: Literal["centroid_crop", "masked_bbox"] = config.EXTRACTION_MODE,
    n_segments: int = config.SLIC_N_SEGMENTS,
    overwrite: bool = False,
    pretrained: bool = True,
) -> None:
    """Run SLIC superpixels feature extraction for all slides and optionally save 6 boundary visuals."""
    config.set_seed(config.SEED)
    output_dir.mkdir(parents=True, exist_ok=True)
    if visual_dir is not None:
        visual_dir.mkdir(parents=True, exist_ok=True)

    if not splits_csv.exists():
        raise FileNotFoundError(
            f"splits.csv not found at {splits_csv}. Run 01_download_tcga.py first."
        )

    splits_df = pd.read_csv(splits_csv)
    visual_ids = select_visual_slide_ids(splits_df, per_class=2) if visual_dir is not None else set()

    print(
        f"[SLIC] Mode: {mode} | n_segments: {n_segments} | Out: {output_dir.name} | "
        f"Device: {config.get_device_description()} | "
        f"Batch size: {config.BATCH_SIZE} | Workers: {config.NUM_WORKERS}"
    )
    extractor = ResNet50FeatureExtractor(device=config.DEVICE, pretrained=pretrained)

    sp_counts: list[int] = []
    for idx, row in enumerate(
        tqdm(splits_df.itertuples(index=False), total=len(splits_df), desc=f"SLIC-{n_segments}-{mode}")
    ):
        slide_id = str(row.slide_id)
        label = str(row.label)
        out_path = output_dir / f"{slide_id}.pt"
        vis_path = (visual_dir / f"{slide_id}_slic.png") if visual_dir is not None else None

        need_visual = (
            vis_path is not None and slide_id in visual_ids and (overwrite or not vis_path.exists())
        )
        if out_path.exists() and not overwrite and not need_visual:
            existing = torch.load(out_path, map_location="cpu", weights_only=False)
            sp_counts.append(int(existing["features"].shape[0]))
            continue

        slide_path = resolve_slide_path(raw_wsi_dir, str(row.filename))
        payload, rgb_low = extract_slic_for_slide(
            slide_path=slide_path,
            extractor=extractor,
            mode=mode,
            n_segments=n_segments,
        )
        torch.save(payload, out_path)
        n_sp = int(payload["features"].shape[0])  # type: ignore[union-attr]
        sp_counts.append(n_sp)

        if vis_path is not None and slide_id in visual_ids:
            save_slic_overlay_figure(
                rgb_low=rgb_low,
                labels_map=payload["labels_map"],  # type: ignore[arg-type]
                slide_id=slide_id,
                label=label,
                n_superpixels=n_sp,
                out_path=vis_path,
            )

        if (idx + 1) % 6 == 0:
            gc.collect()
            if config.DEVICE == "mps":
                torch.mps.empty_cache()
            elif config.DEVICE == "cuda":
                torch.cuda.empty_cache()

    counts = np.asarray(sp_counts, dtype=np.float64)
    print(
        f"\n[SLIC DONE] Processed {len(counts)} slides (mode={mode}, n_segments={n_segments}) | "
        f"Superpixels/slide: mean={counts.mean():.1f}, std={counts.std():.1f}, "
        f"min={int(counts.min())}, max={int(counts.max())}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract pyramidal SLIC superpixel ResNet-50 features."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["centroid_crop", "masked_bbox"],
        default=config.EXTRACTION_MODE,
        help="Superpixel-to-patch extraction strategy.",
    )
    parser.add_argument(
        "--n-segments",
        type=int,
        default=config.SLIC_N_SEGMENTS,
        help="Target number of SLIC superpixels per WSI.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.FEATURES_SLIC_DIR,
        help="Output directory for .pt feature tensors.",
    )
    parser.add_argument(
        "--no-visuals",
        action="store_true",
        help="Skip generating SLIC boundary overlay PNGs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract features and visuals even if files already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_slic_extraction(
        output_dir=args.output_dir,
        visual_dir=None if args.no_visuals else config.VISUAL_SLIC_DIR,
        mode=args.mode,
        n_segments=args.n_segments,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
