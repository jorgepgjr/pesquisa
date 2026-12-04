"""Validation checkpoints (1 to 5 / Final) for the TCGA-RCC SLIC vs. Baseline MIL pipeline.

Usage:
    uv run python validate_checkpoints.py --phase 1
    uv run python validate_checkpoints.py --phase 2
    uv run python validate_checkpoints.py --phase 3
    uv run python validate_checkpoints.py --phase 4
    uv run python validate_checkpoints.py --phase 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import openslide
import pandas as pd
import sklearn
import torch
from skimage.segmentation import slic

import config


def _extract_magnification(slide: openslide.OpenSlide) -> float | None:
    props = slide.properties
    for key in (
        openslide.PROPERTY_NAME_OBJECTIVE_POWER,
        "aperio.AppMag",
        "openslide.objective-power",
    ):
        val = props.get(key)
        if val is not None:
            try:
                mag = float(val)
                if mag > 0:
                    return mag
            except (TypeError, ValueError):
                continue

    mpp_x = props.get(openslide.PROPERTY_NAME_MPP_X) or props.get("aperio.MPP")
    if mpp_x is not None:
        try:
            mpp = float(mpp_x)
            if mpp > 0:
                return 10.0 / mpp
        except (TypeError, ValueError):
            pass
    return None


def validate_phase_1() -> None:
    """Checkpoint 1: Environment, imports, and hardware detection."""
    print("=== Checkpoint de Validação 1 ===")
    assert callable(slic), "skimage.segmentation.slic is not callable"
    print(f"PyTorch:        {torch.__version__}")
    print(f"OpenSlide:      {openslide.__version__} (libopenslide {openslide.__library_version__})")
    print(f"OpenCV:         {cv2.__version__}")
    print(f"scikit-learn:   {sklearn.__version__}")
    print(f"Dispositivo:    {config.get_device_description()}")
    print(f"Batch size:     {config.BATCH_SIZE}")
    print(f"Num workers:    {config.NUM_WORKERS}")
    print(f"SLIC mode:      {config.EXTRACTION_MODE}")
    print("[PASS] Checkpoint 1 OK!\n")


def validate_phase_2(
    splits_csv: Path = config.SPLITS_CSV,
    raw_wsi_dir: Path = config.RAW_WSI_DIR,
    expected_total: int | None = None,
) -> None:
    """Checkpoint 2: WSI readability, magnification metadata, and zero patient leakage."""
    print("=== Checkpoint de Validação 2 ===")
    if not splits_csv.exists():
        raise FileNotFoundError(f"splits.csv not found at {splits_csv}")

    df = pd.read_csv(splits_csv)
    expected = expected_total if expected_total is not None else len(config.CLASSES) * config.SAMPLES_PER_CLASS
    assert len(df) == expected, f"Expected {expected} slides in splits.csv, found {len(df)}"

    # Check zero patient leakage across train/val/test
    sets = {
        sp: set(df.loc[df["split"] == sp, "patient_id"])
        for sp in ("train", "val", "test")
    }
    assert sets["train"].isdisjoint(sets["val"]), "Data leakage between train and val!"
    assert sets["train"].isdisjoint(sets["test"]), "Data leakage between train and test!"
    assert sets["val"].isdisjoint(sets["test"]), "Data leakage between val and test!"

    # Verify all 3 classes exist in all 3 splits
    expected_classes = set(config.CLASSES)
    for sp in ("train", "val", "test"):
        present = set(df.loc[df["split"] == sp, "label"].unique())
        assert present == expected_classes, f"Split '{sp}' missing classes: {expected_classes - present}"

    # Verify every slide opens via OpenSlide and exposes readable magnification/resolution
    for row in df.itertuples(index=False):
        wsi_path = raw_wsi_dir / str(row.filename)
        assert wsi_path.exists(), f"Missing WSI file: {wsi_path}"
        with openslide.OpenSlide(str(wsi_path)) as slide:
            w, h = slide.dimensions
            assert w > 0 and h > 0, f"Invalid dimensions for {wsi_path.name}: {(w, h)}"
            mag = _extract_magnification(slide)
            assert mag is not None, f"Unreadable magnification/resolution metadata in {wsi_path.name}"
            lowest = slide.level_count - 1
            lw, lh = slide.level_dimensions[lowest]
            _ = slide.read_region((0, 0), lowest, (min(32, lw), min(32, lh)))

    print(f"Lâminas válidas verificadas: {len(df)} / {expected}")
    print("Interseções de patient_id (train/val/test): rigorosamente vazias.")
    print(pd.crosstab(df["split"], df["label"]))
    print("[PASS] Checkpoint 2 OK!\n")


def validate_phase_3(
    splits_csv: Path = config.SPLITS_CSV,
    features_baseline_dir: Path = config.FEATURES_BASELINE_DIR,
) -> np.ndarray:
    """Checkpoint 3: Baseline .pt features shape, N > 0, no NaN/Inf, and instance stats."""
    print("=== Checkpoint de Validação 3 (Baseline) ===")
    df = pd.read_csv(splits_csv)
    counts: list[int] = []

    for row in df.itertuples(index=False):
        slide_id = str(row.slide_id)
        pt_path = features_baseline_dir / f"{slide_id}.pt"
        assert pt_path.exists(), f"Missing baseline feature file: {pt_path}"
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        feats: torch.Tensor = data["features"]
        coords: torch.Tensor = data["coords"]
        n = int(feats.shape[0])
        assert n > 0, f"Zero instances in baseline file: {pt_path}"
        assert feats.shape == (n, config.FEATURE_DIM), f"Bad feature shape {feats.shape} in {pt_path}"
        assert coords.shape == (n, 2), f"Bad coords shape {coords.shape} in {pt_path}"
        assert torch.isfinite(feats).all(), f"NaN or Inf found in {pt_path}"
        counts.append(n)

    arr = np.asarray(counts, dtype=np.float64)
    print(
        f"Baseline ({len(arr)} lâminas) -> Média: {arr.mean():.1f} patches/WSI | "
        f"DP: {arr.std():.1f} | Min: {int(arr.min())} | Max: {int(arr.max())}"
    )
    print("[PASS] Checkpoint 3 OK!\n")
    return arr


def validate_phase_4(
    splits_csv: Path = config.SPLITS_CSV,
    features_baseline_dir: Path = config.FEATURES_BASELINE_DIR,
    features_slic_dir: Path = config.FEATURES_SLIC_DIR,
    visual_slic_dir: Path = config.VISUAL_SLIC_DIR,
    min_visual_bytes: int = 50 * 1024,
    expected_visuals: int = 6,
) -> np.ndarray:
    """Checkpoint 4: SLIC .pt features, visual overlays > 50 KB, and compression comparison."""
    print("=== Checkpoint de Validação 4 (SLIC) ===")
    df = pd.read_csv(splits_csv)
    slic_counts: list[int] = []

    for row in df.itertuples(index=False):
        slide_id = str(row.slide_id)
        pt_path = features_slic_dir / f"{slide_id}.pt"
        assert pt_path.exists(), f"Missing SLIC feature file: {pt_path}"
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        feats: torch.Tensor = data["features"]
        coords: torch.Tensor = data["coords"]
        m = int(feats.shape[0])
        assert m > 0, f"Zero instances in SLIC file: {pt_path}"
        assert feats.shape == (m, config.FEATURE_DIM), f"Bad feature shape {feats.shape} in {pt_path}"
        assert coords.shape == (m, 2), f"Bad coords shape {coords.shape} in {pt_path}"
        assert torch.isfinite(feats).all(), f"NaN or Inf found in {pt_path}"
        assert "labels_map" in data and "mode" in data, f"Missing keys in {pt_path}"
        slic_counts.append(m)

    visuals = sorted(visual_slic_dir.glob("*_slic.png"))
    assert len(visuals) >= expected_visuals, (
        f"Expected at least {expected_visuals} SLIC overlay images in {visual_slic_dir}, "
        f"found {len(visuals)}"
    )
    for img_path in visuals:
        size_bytes = img_path.stat().st_size
        assert size_bytes > min_visual_bytes, (
            f"Visual image {img_path.name} is too small ({size_bytes} bytes <= {min_visual_bytes})"
        )

    slic_arr = np.asarray(slic_counts, dtype=np.float64)
    print(
        f"SLIC ({len(slic_arr)} lâminas) -> Média: {slic_arr.mean():.1f} superpixels/WSI | "
        f"DP: {slic_arr.std():.1f} | Min: {int(slic_arr.min())} | Max: {int(slic_arr.max())}"
    )
    print(f"Imagens SLIC validadas (> 50 KB): {len(visuals)}")

    # Compare against Baseline if available
    base_counts = []
    for row in df.itertuples(index=False):
        bp = features_baseline_dir / f"{row.slide_id}.pt"
        if bp.exists():
            d = torch.load(bp, map_location="cpu", weights_only=False)
            base_counts.append(int(d["features"].shape[0]))
    if len(base_counts) == len(slic_counts):
        base_mean = float(np.mean(base_counts))
        slic_mean = float(slic_arr.mean())
        reduction = (base_mean - slic_mean) / base_mean * 100.0 if base_mean > 0 else 0.0
        print(
            f"Compressão de Instâncias -> Baseline: {base_mean:.1f} vs. SLIC: {slic_mean:.1f} "
            f"({reduction:+.1f}% redução por lâmina)"
        )

    print("[PASS] Checkpoint 4 OK!\n")
    return slic_arr


def validate_phase_5(
    splits_csv: Path = config.SPLITS_CSV,
    results_summary_md: Path = config.RESULTS_SUMMARY_MD,
    visual_slic_dir: Path = config.VISUAL_SLIC_DIR,
    heatmaps_dir: Path = config.HEATMAPS_DIR,
) -> None:
    """Checkpoint Final: Verify results_summary.md, visual_slic, and heatmaps."""
    print("=== Checkpoint Final (Conclusão) ===")
    assert results_summary_md.exists(), f"Missing {results_summary_md}"
    df = pd.read_csv(splits_csv)
    n_test = int((df["split"] == "test").sum())

    visuals = sorted(visual_slic_dir.glob("*.png"))
    heatmaps = sorted(heatmaps_dir.glob("*.png"))
    assert len(heatmaps) >= n_test, (
        f"Expected at least {n_test} test heatmaps in {heatmaps_dir}, found {len(heatmaps)}"
    )

    print("\n--- Conteúdo de outputs/results_summary.md ---")
    print(results_summary_md.read_text(encoding="utf-8"))

    print("\n--- Arquivos em outputs/visual_slic/ ---")
    for p in visuals:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")

    print("\n--- Arquivos em outputs/heatmaps/ ---")
    for p in heatmaps:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")

    print("\n[PASS] Checkpoint Final OK! Todas as etapas validadas sem erros.\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run validation checkpoints for phases 1-5.")
    parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2, 3, 4, 5],
        required=True,
        help="Checkpoint phase number to validate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dispatch = {
        1: validate_phase_1,
        2: validate_phase_2,
        3: validate_phase_3,
        4: validate_phase_4,
        5: validate_phase_5,
    }
    try:
        dispatch[args.phase]()
    except Exception as exc:
        print(f"[FAIL] Checkpoint {args.phase} failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
