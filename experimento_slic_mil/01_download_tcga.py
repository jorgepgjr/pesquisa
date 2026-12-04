"""Phase 2: Automated TCGA-RCC WSI subset download via GDC REST API and stratified patient-level splits.

Queries the official Genomic Data Commons (GDC) API for diagnostic FFPE H&E SVS slides
across TCGA-KIRC, TCGA-KIRP, and TCGA-KICH, selecting 1 slide per patient sorted by
ascending file size, verifying MD5 integrity and OpenSlide magnification metadata
(20x or 40x), and creating patient-leakage-free train/val/test splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import openslide
import pandas as pd
import requests
from tqdm import tqdm

import config


def compute_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute MD5 hex digest of a file in streaming chunks."""
    md5 = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            md5.update(chunk)
    return md5.hexdigest()


def extract_slide_magnification(slide: openslide.OpenSlide) -> float | None:
    """Read objective magnification from OpenSlide properties, with Aperio/MPP fallbacks."""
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

    # Fallback: estimate magnification from microns-per-pixel (MPP)
    mpp_x = props.get(openslide.PROPERTY_NAME_MPP_X) or props.get("aperio.MPP")
    if mpp_x is not None:
        try:
            mpp = float(mpp_x)
            if 0.15 <= mpp <= 0.35:
                return 40.0
            if 0.35 < mpp <= 0.65:
                return 20.0
        except (TypeError, ValueError):
            pass
    return None


def validate_svs_slide(
    svs_path: Path,
    allowed_powers: tuple[float, ...] = config.ALLOWED_OBJECTIVE_POWERS,
) -> tuple[bool, float | None, str]:
    """Verify an SVS file opens via OpenSlide and has compatible 20x/40x magnification."""
    try:
        with openslide.OpenSlide(str(svs_path)) as slide:
            w, h = slide.dimensions
            if w <= 0 or h <= 0 or slide.level_count < 1:
                return False, None, f"Invalid dimensions ({w}x{h}) or level_count={slide.level_count}"

            mag = extract_slide_magnification(slide)
            if mag is None:
                return False, None, "Missing readable magnification/MPP metadata"

            # Allow small floating-point tolerance around 20x / 40x
            compatible = any(abs(mag - target) <= 1.0 for target in allowed_powers)
            if not compatible:
                return False, mag, f"Incompatible magnification {mag}x (allowed: {allowed_powers})"

            # Smoke read a tiny region at lowest resolution to detect truncated/corrupted files
            lowest = slide.level_count - 1
            lw, lh = slide.level_dimensions[lowest]
            _ = slide.read_region((0, 0), lowest, (min(64, lw), min(64, lh)))
            return True, mag, "OK"
    except Exception as exc:
        return False, None, f"OpenSlide error: {exc}"


def build_gdc_query_params(
    project_id: str,
    min_size: int = config.MIN_FILE_SIZE_BYTES,
    max_size: int = config.MAX_FILE_SIZE_BYTES,
    size: int = 250,
) -> dict[str, Any]:
    """Construct GDC /files REST query parameters for diagnostic SVS slides."""
    filters = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "cases.project.project_id",
                    "value": [project_id],
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "data_type",
                    "value": "Slide Image",
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "experimental_strategy",
                    "value": "Diagnostic Slide",
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "data_format",
                    "value": "SVS",
                },
            },
            {
                "op": "=",
                "content": {
                    "field": "access",
                    "value": "open",
                },
            },
            {
                "op": ">=",
                "content": {
                    "field": "file_size",
                    "value": min_size,
                },
            },
            {
                "op": "<=",
                "content": {
                    "field": "file_size",
                    "value": max_size,
                },
            },
        ],
    }

    fields = [
        "file_id",
        "file_name",
        "file_size",
        "md5sum",
        "cases.submitter_id",
        "cases.project.project_id",
        "cases.samples.portions.slides.submitter_id",
    ]
    return {
        "filters": json.dumps(filters),
        "fields": ",".join(fields),
        "format": "JSON",
        "sort": "file_size:asc",
        "size": str(size),
    }


def query_gdc_candidates(
    project_id: str,
    min_size: int = config.MIN_FILE_SIZE_BYTES,
    max_size: int = config.MAX_FILE_SIZE_BYTES,
    pool_size: int = 250,
    timeout: int = 60,
) -> list[dict[str, Any]]:
    """Query GDC API for candidate slides, deduplicated to 1 slide per patient_id."""
    params = build_gdc_query_params(
        project_id=project_id,
        min_size=min_size,
        max_size=max_size,
        size=pool_size,
    )
    response = requests.get(config.GDC_FILES_ENDPOINT, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    hits = payload.get("data", {}).get("hits", [])

    candidates: list[dict[str, Any]] = []
    seen_patients: set[str] = set()
    label = project_id.replace("TCGA-", "")

    for hit in hits:
        cases = hit.get("cases") or []
        if not cases:
            continue
        patient_id = cases[0].get("submitter_id")
        if not patient_id or patient_id in seen_patients:
            continue

        file_id = hit.get("file_id")
        file_name = hit.get("file_name")
        file_size = int(hit.get("file_size", 0))
        md5sum = hit.get("md5sum", "")
        if not file_id or not file_name or not file_name.lower().endswith(".svs"):
            continue

        seen_patients.add(patient_id)
        slide_id = Path(file_name).stem
        candidates.append(
            {
                "slide_id": slide_id,
                "patient_id": patient_id,
                "file_id": file_id,
                "filename": file_name,
                "file_size": file_size,
                "md5sum": md5sum,
                "label": label,
                "label_idx": config.CLASS_TO_IDX[label],
            }
        )

    candidates.sort(key=lambda item: item["file_size"])
    return candidates


def download_gdc_file(
    file_id: str,
    dest_path: Path,
    expected_md5: str | None = None,
    expected_size: int | None = None,
    timeout: int = 120,
) -> bool:
    """Download a single GDC file with streaming progress bar and MD5 verification."""
    if dest_path.exists():
        if expected_md5:
            actual_md5 = compute_md5(dest_path)
            if actual_md5 == expected_md5:
                return True
            print(f"[WARN] Existing file MD5 mismatch for {dest_path.name}; re-downloading.")
            dest_path.unlink(missing_ok=True)
        elif dest_path.stat().st_size > 0:
            return True

    url = f"{config.GDC_DATA_ENDPOINT}/{file_id}"
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    tmp_path.unlink(missing_ok=True)

    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", expected_size or 0))
            with (
                tmp_path.open("wb") as out_f,
                tqdm(
                    total=total if total > 0 else None,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=dest_path.name[:40],
                    leave=False,
                ) as pbar,
            ):
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        out_f.write(chunk)
                        pbar.update(len(chunk))

        if expected_md5:
            actual_md5 = compute_md5(tmp_path)
            if actual_md5 != expected_md5:
                print(
                    f"[ERROR] MD5 mismatch for {dest_path.name}: "
                    f"expected={expected_md5}, got={actual_md5}"
                )
                tmp_path.unlink(missing_ok=True)
                return False

        tmp_path.replace(dest_path)
        return True
    except Exception as exc:
        print(f"[ERROR] Failed downloading {dest_path.name}: {exc}")
        tmp_path.unlink(missing_ok=True)
        return False


def create_stratified_grouped_splits(
    df: pd.DataFrame,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Assign train/val/test splits stratified by class and strictly grouped by patient_id."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    required_cols = {"slide_id", "patient_id", "filename", "label", "label_idx"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for split creation: {missing}")

    rng = np.random.default_rng(seed)
    patient_to_split: dict[str, str] = {}

    # Map each unique patient to its label (assert single label per patient)
    patient_labels = df.groupby("patient_id")["label"].nunique()
    if (patient_labels > 1).any():
        raise ValueError("Found a patient_id associated with multiple labels.")

    for label in sorted(df["label"].unique()):
        patients = sorted(df.loc[df["label"] == label, "patient_id"].unique().tolist())
        n_patients = len(patients)
        if n_patients < 3:
            raise ValueError(
                f"Class '{label}' has only {n_patients} patients; need >= 3 for train/val/test."
            )

        shuffled = list(patients)
        rng.shuffle(shuffled)

        n_val = max(1, int(round(n_patients * val_ratio)))
        n_test = max(1, int(round(n_patients * test_ratio)))
        while n_val + n_test >= n_patients:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        n_train = n_patients - n_val - n_test

        for pid in shuffled[:n_train]:
            patient_to_split[pid] = "train"
        for pid in shuffled[n_train : n_train + n_val]:
            patient_to_split[pid] = "val"
        for pid in shuffled[n_train + n_val :]:
            patient_to_split[pid] = "test"

    out_df = df.copy()
    out_df["split"] = out_df["patient_id"].map(patient_to_split)

    # Strict scientific integrity checks (zero patient leakage, all classes in all splits)
    split_patients = {
        sp: set(out_df.loc[out_df["split"] == sp, "patient_id"])
        for sp in ("train", "val", "test")
    }
    assert split_patients["train"].isdisjoint(split_patients["val"]), "Patient leakage: train & val"
    assert split_patients["train"].isdisjoint(split_patients["test"]), "Patient leakage: train & test"
    assert split_patients["val"].isdisjoint(split_patients["test"]), "Patient leakage: val & test"

    expected_classes = set(df["label"].unique())
    for sp in ("train", "val", "test"):
        present = set(out_df.loc[out_df["split"] == sp, "label"].unique())
        assert present == expected_classes, f"Split '{sp}' missing classes: {expected_classes - present}"

    return out_df[
        ["slide_id", "patient_id", "filename", "label", "label_idx", "split"]
    ].reset_index(drop=True)


def run_download(
    samples_per_class: int = config.SAMPLES_PER_CLASS,
    raw_wsi_dir: Path = config.RAW_WSI_DIR,
    splits_csv: Path = config.SPLITS_CSV,
    dry_run: bool = False,
) -> pd.DataFrame:
    """Download stratified TCGA-RCC slides and persist splits.csv."""
    config.ensure_directories()
    raw_wsi_dir.mkdir(parents=True, exist_ok=True)
    splits_csv.parent.mkdir(parents=True, exist_ok=True)

    selected_records: list[dict[str, Any]] = []
    global_seen_patients: set[str] = set()

    for project_id in config.TCGA_PROJECTS:
        label = project_id.replace("TCGA-", "")
        print(f"\n[GDC] Querying {project_id} (target: {samples_per_class} slides, 1 per patient)...")
        candidates = query_gdc_candidates(project_id=project_id)
        print(f"[GDC] Found {len(candidates)} unique-patient candidates in size range for {project_id}.")

        if dry_run:
            chosen = [c for c in candidates if c["patient_id"] not in global_seen_patients][
                :samples_per_class
            ]
            for item in chosen:
                global_seen_patients.add(item["patient_id"])
                selected_records.append(item)
                size_mb = item["file_size"] / (1024**2)
                print(
                    f"  [DRY-RUN] {label} | {item['patient_id']} | "
                    f"{item['filename']} ({size_mb:.1f} MB)"
                )
            continue

        class_count = 0
        for item in candidates:
            if class_count >= samples_per_class:
                break
            if item["patient_id"] in global_seen_patients:
                continue

            dest_path = raw_wsi_dir / item["filename"]
            size_mb = item["file_size"] / (1024**2)
            print(
                f"  [{label} {class_count + 1}/{samples_per_class}] "
                f"{item['patient_id']} -> {item['filename']} ({size_mb:.1f} MB)"
            )

            ok = download_gdc_file(
                file_id=item["file_id"],
                dest_path=dest_path,
                expected_md5=item["md5sum"],
                expected_size=item["file_size"],
            )
            if not ok:
                continue

            valid_svs, mag, msg = validate_svs_slide(dest_path)
            if not valid_svs:
                print(f"    [SKIP] Rejecting {dest_path.name}: {msg}")
                dest_path.unlink(missing_ok=True)
                continue

            print(f"    [OK] Verified MD5 & OpenSlide (magnification={mag:.1f}x)")
            global_seen_patients.add(item["patient_id"])
            selected_records.append(item)
            class_count += 1

        if class_count < samples_per_class:
            raise RuntimeError(
                f"Only obtained {class_count}/{samples_per_class} valid slides for {project_id}."
            )

    raw_df = pd.DataFrame(selected_records)
    splits_df = create_stratified_grouped_splits(raw_df, seed=config.SEED)

    if not dry_run:
        splits_df.to_csv(splits_csv, index=False)
        print(f"\n[DONE] Saved {len(splits_df)} slide records to {splits_csv}")
    else:
        print(f"\n[DRY-RUN] Simulated {len(splits_df)} slide records (splits.csv not written).")

    print("\nSplit distribution:")
    print(pd.crosstab(splits_df["split"], splits_df["label"]))
    return splits_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download TCGA-RCC diagnostic SVS subset from GDC and create splits.csv."
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=config.SAMPLES_PER_CLASS,
        help="Number of slides (1 per patient) to download per RCC subtype.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Query GDC metadata and preview selection without downloading .svs files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_download(samples_per_class=args.samples_per_class, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
