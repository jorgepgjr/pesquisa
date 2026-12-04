"""Phase 3: Baseline feature extraction via non-overlapping 224x224 uniform grid tiling at 20x.

Generates the shared HSV/Otsu tissue mask in low resolution, tiles the WSI at 20x with
non-overlapping 224x224 patches retaining only patches with >= 50% tissue coverage, and
extracts 1024-d ResNet-50 embeddings into data/features_baseline/{slide_id}.pt.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
import torch
from tqdm import tqdm

import config
from feature_extractor import (
    ResNet50FeatureExtractor,
    get_imagenet_transform,
    load_low_res_and_tissue_mask,
    read_region_at_magnification,
    resolve_slide_path,
)


def compute_grid_patch_coords(
    tissue_mask: np.ndarray,
    slide_dimensions: tuple[int, int],
    downsample_20x: float,
    downsample_low_x: float,
    downsample_low_y: float,
    patch_size: int = config.PATCH_SIZE,
    tissue_threshold: float = config.TISSUE_THRESHOLD,
) -> np.ndarray:
    """Compute non-overlapping 20x patch top-left coordinates (x20, y20) with >= tissue_threshold."""
    w0, h0 = slide_dimensions
    w20 = int(w0 / downsample_20x)
    h20 = int(h0 / downsample_20x)
    mask_h, mask_w = tissue_mask.shape

    scale_20_to_low_x = downsample_20x / downsample_low_x
    scale_20_to_low_y = downsample_20x / downsample_low_y

    coords: list[tuple[int, int]] = []
    fallback_candidates: list[tuple[float, int, int]] = []

    for y20 in range(0, max(1, h20 - patch_size + 1), patch_size):
        my0 = int(np.floor(y20 * scale_20_to_low_y))
        my1 = max(my0 + 1, int(np.ceil((y20 + patch_size) * scale_20_to_low_y)))
        my0 = max(0, min(mask_h - 1, my0))
        my1 = max(my0 + 1, min(mask_h, my1))

        for x20 in range(0, max(1, w20 - patch_size + 1), patch_size):
            mx0 = int(np.floor(x20 * scale_20_to_low_x))
            mx1 = max(mx0 + 1, int(np.ceil((x20 + patch_size) * scale_20_to_low_x)))
            mx0 = max(0, min(mask_w - 1, mx0))
            mx1 = max(mx0 + 1, min(mask_w, mx1))

            ratio = float(tissue_mask[my0:my1, mx0:mx1].mean())
            if ratio >= tissue_threshold:
                coords.append((x20, y20))
            elif ratio > 0.0:
                fallback_candidates.append((ratio, x20, y20))

    if not coords and fallback_candidates:
        # Guard against zero-patch slides if tissue is extremely sparse
        fallback_candidates.sort(key=lambda t: t[0], reverse=True)
        top_k = fallback_candidates[: min(16, len(fallback_candidates))]
        coords = [(x, y) for _, x, y in top_k]
        print(
            f"  [WARN] No grid patches passed {tissue_threshold:.0%} tissue threshold; "
            f"falling back to top {len(coords)} tissue-bearing patches."
        )

    if not coords:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(coords, dtype=np.int64)


def extract_baseline_for_slide(
    slide_path: Path,
    extractor: ResNet50FeatureExtractor,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> dict[str, object]:
    """Extract uniform-grid ResNet-50 embeddings for a single WSI using thread-safe OpenSlide reads."""
    t0 = time.perf_counter()
    transform = get_imagenet_transform()
    feat_chunks: list[torch.Tensor] = []

    with openslide.OpenSlide(str(slide_path)) as slide:
        low_data = load_low_res_and_tissue_mask(slide)

        coords_20x = compute_grid_patch_coords(
            tissue_mask=low_data.tissue_mask,
            slide_dimensions=low_data.slide_dimensions,
            downsample_20x=low_data.downsample_20x,
            downsample_low_x=low_data.downsample_low_x,
            downsample_low_y=low_data.downsample_low_y,
            patch_size=config.PATCH_SIZE,
            tissue_threshold=config.TISSUE_THRESHOLD,
        )

        if len(coords_20x) == 0:
            raise RuntimeError(f"Zero tissue patches extracted for {slide_path.name}")

        def _load_one(coord: tuple[int, int]) -> torch.Tensor:
            x20, y20 = coord
            patch_rgb = read_region_at_magnification(
                slide=slide,
                x20=float(x20),
                y20=float(y20),
                width_20x=config.PATCH_SIZE,
                height_20x=config.PATCH_SIZE,
                downsample_20x=low_data.downsample_20x,
                bg_color=config.BACKGROUND_COLOR,
            )
            return transform(patch_rgb)

        coord_list = [(int(x), int(y)) for x, y in coords_20x]
        workers = max(1, int(num_workers))

        if workers > 1 and len(coord_list) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(coord_list), batch_size):
                    batch_coords = coord_list[start : start + batch_size]
                    tensors = list(pool.map(_load_one, batch_coords))
                    batch = torch.stack(tensors, dim=0)
                    feat_chunks.append(extractor.extract_batch(batch))
        else:
            for start in range(0, len(coord_list), batch_size):
                batch_coords = coord_list[start : start + batch_size]
                tensors = [_load_one(c) for c in batch_coords]
                batch = torch.stack(tensors, dim=0)
                feat_chunks.append(extractor.extract_batch(batch))

    features = torch.cat(feat_chunks, dim=0)
    elapsed = time.perf_counter() - t0

    if not torch.isfinite(features).all():
        raise RuntimeError(f"Non-finite values detected in Baseline features for {slide_path.name}")

    return {
        "features": features,  # Tensor[N, 1024]
        "coords": torch.from_numpy(coords_20x).to(torch.int64),  # Tensor[N, 2] at 20x
        "patch_size": int(config.PATCH_SIZE),
        "extraction_time_sec": float(elapsed),
        "downsample_20x": float(low_data.downsample_20x),
        "base_magnification": float(low_data.base_magnification),
        "slide_dimensions": low_data.slide_dimensions,
    }


def run_baseline_extraction(
    splits_csv: Path = config.SPLITS_CSV,
    raw_wsi_dir: Path = config.RAW_WSI_DIR,
    output_dir: Path = config.FEATURES_BASELINE_DIR,
    overwrite: bool = False,
    pretrained: bool = True,
) -> None:
    """Run Baseline uniform grid feature extraction for all slides in splits.csv."""
    config.set_seed(config.SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not splits_csv.exists():
        raise FileNotFoundError(
            f"splits.csv not found at {splits_csv}. Run 01_download_tcga.py first."
        )

    splits_df = pd.read_csv(splits_csv)
    print(
        f"[Baseline] Device: {config.get_device_description()} | "
        f"Batch size: {config.BATCH_SIZE} | Workers: {config.NUM_WORKERS}"
    )
    extractor = ResNet50FeatureExtractor(device=config.DEVICE, pretrained=pretrained)

    patch_counts: list[int] = []
    for row in tqdm(splits_df.itertuples(index=False), total=len(splits_df), desc="Baseline Grid"):
        slide_id = str(row.slide_id)
        out_path = output_dir / f"{slide_id}.pt"

        if out_path.exists() and not overwrite:
            existing = torch.load(out_path, map_location="cpu", weights_only=False)
            patch_counts.append(int(existing["features"].shape[0]))
            continue

        slide_path = resolve_slide_path(raw_wsi_dir, str(row.filename))
        payload = extract_baseline_for_slide(slide_path=slide_path, extractor=extractor)
        torch.save(payload, out_path)
        patch_counts.append(int(payload["features"].shape[0]))

    counts = np.asarray(patch_counts, dtype=np.float64)
    print(
        f"\n[Baseline DONE] Processed {len(counts)} slides | "
        f"Patches/slide: mean={counts.mean():.1f}, std={counts.std():.1f}, "
        f"min={int(counts.min())}, max={int(counts.max())}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Baseline uniform-grid (224x224 @ 20x) ResNet-50 features."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract features even if .pt files already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_baseline_extraction(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
