"""Resilient Multi-FM (UNI, UNI2-h, Virchow2, H-Optimus-1) + Multi-Representation WSI Extractor.

Designed for long-running unattended execution on a GPU server (e.g., Freya RTX 4090 inside tmux)
where raw WSIs live on network SMB/NFS storage and local NVMe has limited space:
  - Copies each WSI once from SMB -> local NVMe staging (/tmp) using a 1-slide background
    prefetcher (with a strict free-space guard and guaranteed cleanup after each slide).
  - Computes and caches exact 20x (224x224) patch coordinates for `grid`, `slic`, and `isec`
    from the exact same low-res image & HSV/Otsu tissue mask -> guarantees 100% identical
    coordinates across all Foundation Models (even if a new FM is added later!).
  - Reads each 224x224 RGB patch once (in 512-patch chunks via ThreadPoolExecutor) and runs
    all requested FMs in a single GPU pass -> zero redundant disk reads or patch decoding.
  - Saves every `.pt` atomically (`.pt.tmp` -> `.pt`), skips already-completed files on
    resume, and writes live progress to `<out_dir>/status.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import openslide
import pandas as pd
import torch
from skimage.measure import regionprops
from skimage.segmentation import slic

import config
from feature_extractor import (
    LowResSlideData,
    load_low_res_and_tissue_mask,
    read_region_at_magnification,
)
from fm_extractors import ALL_FM_NAMES, FM_REGISTRY, FoundationModelEncoder, load_fm_encoders
from isec_lib import isec

ALL_METHODS: tuple[str, ...] = ("grid", "slic", "isec")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def smb_retry(fn, desc: str = "SMB I/O", max_retries: int = 8, base_sleep: float = 5.0):
    """Retry transient CIFS/SMB errors (e.g., Errno 112 Host is down / Errno 116 Stale handle)."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except OSError as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            wait = min(60.0, base_sleep * (2 ** min(attempt - 1, 4)))
            print(
                f"  [WARN] Transient {desc} error (attempt {attempt}/{max_retries}): {exc} — retrying in {wait:.0f}s...",
                flush=True,
            )
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def atomic_torch_save(payload: dict[str, Any], dest: Path) -> None:
    """Write a PyTorch .pt file atomically via a temporary sibling file (SMB-resilient)."""
    def _do() -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".pt.tmp")
        tmp.unlink(missing_ok=True)
        torch.save(payload, tmp)
        tmp.replace(dest)

    smb_retry(_do, desc=f"torch.save({dest.name})")


def atomic_json_save(payload: dict[str, Any], dest: Path, ignore_errors: bool = False) -> None:
    def _do() -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(dest)

    try:
        smb_retry(_do, desc=f"json.save({dest.name})")
    except Exception as exc:
        if not ignore_errors:
            raise
        print(f"  [WARN] Could not update {dest.name} after retries: {exc}", flush=True)


def is_valid_pt_file(path: Path) -> bool:
    """Fast non-empty existence check (atomic rename guarantees non-truncated files)."""
    return path.is_file() and path.stat().st_size > 256


# ---------------------------------------------------------------------------
# Spatial representation generators (all returning top-left 20x coords [N, 2])
# ---------------------------------------------------------------------------


def compute_grid_coords(
    low_data: LowResSlideData,
    patch_size: int = 224,
    tissue_threshold: float = config.TISSUE_THRESHOLD,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate non-overlapping 224x224 grid top-left coords at 20x inside tissue_mask."""
    w0, h0 = low_data.slide_dimensions
    w20 = int(w0 / low_data.downsample_20x)
    h20 = int(h0 / low_data.downsample_20x)

    low_h, low_w = low_data.tissue_mask.shape
    scale_x = low_data.downsample_20x / low_data.downsample_low_x
    scale_y = low_data.downsample_20x / low_data.downsample_low_y

    coords: list[tuple[int, int]] = []
    best_fallback: tuple[float, int, int] = (-1.0, 0, 0)

    for y20 in range(0, max(1, h20 - patch_size + 1), patch_size):
        ly0 = max(0, min(low_h - 1, int(np.floor(y20 * scale_y))))
        ly1 = max(ly0 + 1, min(low_h, int(np.ceil((y20 + patch_size) * scale_y))))
        for x20 in range(0, max(1, w20 - patch_size + 1), patch_size):
            lx0 = max(0, min(low_w - 1, int(np.floor(x20 * scale_x))))
            lx1 = max(lx0 + 1, min(low_w, int(np.ceil((x20 + patch_size) * scale_x))))
            frac = float(low_data.tissue_mask[ly0:ly1, lx0:lx1].mean())
            if frac > best_fallback[0]:
                best_fallback = (frac, x20, y20)
            if frac >= tissue_threshold:
                coords.append((x20, y20))

    if not coords:
        coords.append((best_fallback[1], best_fallback[2]))

    arr = np.asarray(coords, dtype=np.int32)
    meta = {
        "method": "grid",
        "patch_size": patch_size,
        "tissue_threshold": tissue_threshold,
        "num_instances": int(len(arr)),
    }
    return arr, meta


def _labels_to_centroid_coords(
    labels_map: np.ndarray,
    low_data: LowResSlideData,
    patch_size: int,
    min_area_ratio: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Filter superpixel labels by min_area_ratio * median_area and project centroids to 20x."""
    props = regionprops(labels_map)
    if not props:
        ys, xs = np.nonzero(low_data.tissue_mask)
        if len(xs) > 0:
            cx_low, cy_low = float(xs.mean()), float(ys.mean())
        else:
            cy_low, cx_low = low_data.tissue_mask.shape[0] / 2.0, low_data.tissue_mask.shape[1] / 2.0
        scale_x = low_data.downsample_low_x / low_data.downsample_20x
        scale_y = low_data.downsample_low_y / low_data.downsample_20x
        x20 = int(round(cx_low * scale_x - patch_size / 2.0))
        y20 = int(round(cy_low * scale_y - patch_size / 2.0))
        return np.asarray([[x20, y20]], dtype=np.int32), {
            "raw_count": 0,
            "num_instances": 1,
            "median_area_low_px": 0.0,
            "max_area_low_px": 0.0,
        }

    areas = np.array([p.area for p in props], dtype=np.float64)
    min_area = min_area_ratio * float(np.median(areas))
    kept = [p for p in props if p.label > 0 and p.area >= min_area]
    if not kept:
        kept = [max(props, key=lambda p: p.area)]

    scale_x = low_data.downsample_low_x / low_data.downsample_20x
    scale_y = low_data.downsample_low_y / low_data.downsample_20x
    half = patch_size / 2.0

    coords = []
    kept_areas = []
    for p in kept:
        cy_low, cx_low = p.centroid
        x20 = int(round(cx_low * scale_x - half))
        y20 = int(round(cy_low * scale_y - half))
        coords.append((x20, y20))
        kept_areas.append(float(p.area))

    arr = np.asarray(coords, dtype=np.int32)
    meta = {
        "raw_count": len(props),
        "num_instances": int(len(arr)),
        "median_area_low_px": round(float(np.median(kept_areas)), 1),
        "max_area_low_px": round(float(np.max(kept_areas)), 1),
    }
    return arr, meta


def compute_slic_coords(
    low_data: LowResSlideData,
    patch_size: int = 224,
    n_segments: int = 500,
    compactness: float = 10.0,
    min_area_ratio: float = 0.15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run SLIC superpixels in CIE L*a*b* space on tissue_mask and return 20x centroid crops."""
    if not np.any(low_data.tissue_mask):
        return _labels_to_centroid_coords(
            np.zeros(low_data.tissue_mask.shape, dtype=np.int32),
            low_data,
            patch_size,
            min_area_ratio,
        )

    lab_low = cv2.cvtColor(low_data.rgb_low.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB).astype(
        np.float64
    )
    raw_labels = slic(
        lab_low,
        n_segments=n_segments,
        compactness=compactness,
        mask=low_data.tissue_mask,
        start_label=1,
        convert2lab=False,
        channel_axis=-1,
    ).astype(np.int32)

    coords, stats = _labels_to_centroid_coords(raw_labels, low_data, patch_size, min_area_ratio)
    stats.update(
        {
            "method": "slic",
            "patch_size": patch_size,
            "n_segments": n_segments,
            "compactness": compactness,
            "min_area_ratio": min_area_ratio,
        }
    )
    return coords, stats


def _apply_clahe_rgb(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def compute_isec_coords(
    low_data: LowResSlideData,
    patch_size: int = 224,
    k_init: float = 0.05,
    f_order: int = 9,
    step: float = 0.03,
    nit: int = 6,
    area_threshold: int = 60,
    use_clahe: bool = True,
    min_area_ratio: float = 0.15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run ISEC superpixels on tissue_mask and return 20x centroid crop coordinates."""
    if not np.any(low_data.tissue_mask):
        return _labels_to_centroid_coords(
            np.zeros(low_data.tissue_mask.shape, dtype=np.int32),
            low_data,
            patch_size,
            min_area_ratio,
        )

    img_in = _apply_clahe_rgb(low_data.rgb_low) if use_clahe else low_data.rgb_low
    segmenter = isec(
        f_order=f_order,
        step=step,
        nit=nit,
        area_threshold=area_threshold,
        k_init=k_init,
    )
    raw_labels, _ = segmenter.segment_labels(img_in, tissue_mask=low_data.tissue_mask)
    coords, stats = _labels_to_centroid_coords(raw_labels, low_data, patch_size, min_area_ratio)
    stats.update(
        {
            "method": "isec",
            "patch_size": patch_size,
            "k_init": k_init,
            "f_order": f_order,
            "step": step,
            "nit": nit,
            "area_threshold": area_threshold,
            "use_clahe": use_clahe,
            "min_area_ratio": min_area_ratio,
        }
    )
    return coords, stats


# ---------------------------------------------------------------------------
# Fast local NVMe staging with 1-slide background prefetcher
# ---------------------------------------------------------------------------


class SlidePrefetcher:
    """Stages WSIs from SMB -> local NVMe one slide ahead, with strict disk-free guard."""

    def __init__(self, stage_dir: Path | None, min_free_gb: float = 8.0) -> None:
        self.stage_dir = stage_dir
        self.min_free_bytes = int(min_free_gb * (1024**3))
        self.pool = ThreadPoolExecutor(max_workers=1) if stage_dir is not None else None
        self._lock = threading.Lock()
        if self.stage_dir is not None:
            self.stage_dir.mkdir(parents=True, exist_ok=True)
            # Clean any stale leftover staged slides from previous interrupted runs
            for old in self.stage_dir.glob("*.svs*"):
                old.unlink(missing_ok=True)

    def _stage_one(self, src_path: Path) -> tuple[Path, bool, float]:
        t0 = time.perf_counter()
        if self.stage_dir is None:
            return src_path, False, 0.0

        file_size = int(smb_retry(lambda: src_path.stat().st_size, desc=f"stat({src_path.name})"))
        free_bytes = shutil.disk_usage(self.stage_dir).free
        if free_bytes < max(self.min_free_bytes, file_size + 4 * 1024**3):
            print(
                f"  [WARN] Low free space on {self.stage_dir} ({free_bytes / 1024**3:.1f} GB); "
                f"reading {src_path.name} directly from SMB.",
                flush=True,
            )
            return src_path, False, 0.0

        dest = self.stage_dir / src_path.name
        part = self.stage_dir / f"{src_path.name}.part"

        def _copy() -> None:
            part.unlink(missing_ok=True)
            with src_path.open("rb") as f_in, part.open("wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=4 * 1024 * 1024)
            part.replace(dest)

        smb_retry(_copy, desc=f"stage({src_path.name})")
        return dest, True, time.perf_counter() - t0

    def submit(self, src_path: Path) -> Future[tuple[Path, bool, float]] | None:
        if self.pool is None:
            return None
        return self.pool.submit(self._stage_one, src_path)

    def cleanup(self, local_path: Path, is_staged: bool) -> None:
        if is_staged:
            local_path.unlink(missing_ok=True)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Patch reading + single-pass Multi-FM GPU extraction
# ---------------------------------------------------------------------------


def extract_fms_for_coords(
    slide: openslide.OpenSlide,
    coords_20x: np.ndarray,
    downsample_20x: float,
    patch_size: int,
    encoders: dict[str, FoundationModelEncoder],
    fm_names: list[str],
    io_threads: int = 8,
    chunk_size: int = 512,
) -> dict[str, torch.Tensor]:
    """Read each 224x224 patch ONCE and run all requested FMs in a single pass."""
    n = int(len(coords_20x))
    outputs: dict[str, list[torch.Tensor]] = {fm: [] for fm in fm_names}

    def _read_patch(xy: tuple[int, int]) -> np.ndarray:
        return read_region_at_magnification(
            slide=slide,
            x20=float(xy[0]),
            y20=float(xy[1]),
            width_20x=patch_size,
            height_20x=patch_size,
            downsample_20x=downsample_20x,
        )

    with ThreadPoolExecutor(max_workers=io_threads) as pool:
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            batch_coords = [(int(coords_20x[i, 0]), int(coords_20x[i, 1])) for i in range(start, end)]
            patches_np = np.stack(list(pool.map(_read_patch, batch_coords)), axis=0)
            patches_u8 = torch.from_numpy(patches_np)  # [C, 224, 224, 3] uint8 CPU

            for fm in fm_names:
                emb = encoders[fm].encode_uint8_nhwc(patches_u8, out_dtype=torch.float16)
                outputs[fm].append(emb)

            del patches_np, patches_u8

    return {fm: torch.cat(chunks, dim=0) for fm, chunks in outputs.items()}


# ---------------------------------------------------------------------------
# Main resilient cohort extraction orchestrator
# ---------------------------------------------------------------------------


def get_missing_work(
    slide_id: str,
    out_dir: Path,
    methods: list[str],
    fms: list[str],
) -> dict[str, list[str]]:
    """Return {method: [missing_fms]} for a slide; empty dict means 100% done."""
    missing: dict[str, list[str]] = {}
    for m in methods:
        m_missing = [fm for fm in fms if not is_valid_pt_file(out_dir / m / fm / f"{slide_id}.pt")]
        if m_missing:
            missing[m] = m_missing
    return missing


def load_or_compute_coords(
    method: str,
    slide_id: str,
    out_dir: Path,
    low_data: LowResSlideData,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any], float]:
    """Load cached coords if present, else compute & save them atomically."""
    coord_path = out_dir / "coords" / method / f"{slide_id}.pt"
    if is_valid_pt_file(coord_path):
        cached = torch.load(coord_path, map_location="cpu", weights_only=False)
        coords = np.asarray(cached["coords"], dtype=np.int32)
        meta = dict(cached.get("meta", {}))
        return coords, meta, 0.0

    t0 = time.perf_counter()
    if method == "grid":
        coords, meta = compute_grid_coords(
            low_data,
            patch_size=args.patch_size,
            tissue_threshold=args.tissue_threshold,
        )
    elif method == "slic":
        coords, meta = compute_slic_coords(
            low_data,
            patch_size=args.patch_size,
            n_segments=args.slic_segments,
            compactness=args.slic_compactness,
            min_area_ratio=args.min_area_ratio,
        )
    elif method == "isec":
        coords, meta = compute_isec_coords(
            low_data,
            patch_size=args.patch_size,
            k_init=args.isec_k_init,
            f_order=args.isec_f_order,
            step=args.isec_step,
            nit=args.isec_nit,
            area_threshold=args.isec_area_threshold,
            use_clahe=args.isec_clahe,
            min_area_ratio=args.min_area_ratio,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    seg_sec = time.perf_counter() - t0
    meta["seg_time_sec"] = round(seg_sec, 3)
    meta["downsample_20x"] = float(low_data.downsample_20x)
    meta["base_magnification"] = float(low_data.base_magnification)
    meta["slide_dimensions"] = tuple(low_data.slide_dimensions)
    meta["low_shape"] = tuple(low_data.rgb_low.shape[:2])

    atomic_torch_save(
        {
            "slide_id": slide_id,
            "method": method,
            "coords": torch.from_numpy(coords),
            "meta": meta,
        },
        coord_path,
    )
    return coords, meta, seg_sec


def run_extraction(args: argparse.Namespace) -> None:
    manifest_df = pd.read_csv(args.manifest)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"

    methods = list(args.methods)
    fms = list(args.fms)

    # Save reproducible run config
    atomic_json_save(
        {
            "cohort": args.cohort,
            "manifest": str(args.manifest),
            "raw_dir": str(args.raw_dir),
            "methods": methods,
            "fms": fms,
            "patch_size": args.patch_size,
            "tissue_threshold": args.tissue_threshold,
            "slic_segments": args.slic_segments,
            "slic_compactness": args.slic_compactness,
            "min_area_ratio": args.min_area_ratio,
            "isec": {
                "k_init": args.isec_k_init,
                "f_order": args.isec_f_order,
                "step": args.isec_step,
                "nit": args.isec_nit,
                "area_threshold": args.isec_area_threshold,
                "clahe": args.isec_clahe,
            },
            "started_at_utc": utc_now_iso(),
        },
        out_dir / "extraction_config.json",
    )

    records = manifest_df.to_dict(orient="records")
    if args.only_available:
        records = [r for r in records if (args.raw_dir / str(r["filename"])).is_file()]
    if args.limit is not None and args.limit > 0:
        records = records[: args.limit]

    total_slides = len(records)
    if total_slides == 0:
        raise RuntimeError(f"No slides found to process (raw_dir={args.raw_dir}, only_available={args.only_available}).")

    # Determine which slides still have missing (method, fm) pairs
    pending_records: list[tuple[dict[str, Any], dict[str, list[str]]]] = []
    already_done = 0
    for rec in records:
        sid = str(rec["slide_id"])
        missing = get_missing_work(sid, out_dir, methods, fms)
        if not missing:
            already_done += 1
        else:
            pending_records.append((rec, missing))

    print(
        f"[{args.cohort}] Extraction plan: {already_done}/{total_slides} already complete | "
        f"Pending: {len(pending_records)} slides | Methods: {methods} | FMs: {fms}",
        flush=True,
    )

    if not pending_records:
        atomic_json_save(
            {
                "cohort": args.cohort,
                "state": "completed",
                "updated_at_utc": utc_now_iso(),
                "slides_done": already_done,
                "slides_total": total_slides,
                "percent_slides": 100.0,
                "methods": methods,
                "fms": fms,
                "failed_count": 0,
                "failed_slides": [],
            },
            status_path,
            ignore_errors=True,
        )
        print(f"[{args.cohort}] Nothing pending — all slides already extracted!", flush=True)
        return

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    encoders = load_fm_encoders(fms, device=device, batch_size_override=args.batch_size)

    prefetcher = SlidePrefetcher(stage_dir=args.stage_dir, min_free_gb=args.min_free_gb)
    session_start = time.time()
    session_done = 0
    slides_done = already_done
    failed_slides: list[dict[str, str]] = []
    method_instances: dict[str, list[int]] = {m: [] for m in methods}

    def _write_status(state: str, current_slide: str | None) -> None:
        elapsed = max(1.0, time.time() - session_start)
        avg_sec = (elapsed / session_done) if session_done > 0 else None
        rem = max(0, total_slides - slides_done - len(failed_slides))
        eta_hours = (rem * avg_sec / 3600.0) if avg_sec is not None else None
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 2)
            if torch.cuda.is_available() and device.startswith("cuda")
            else None
        )
        atomic_json_save(
            {
                "cohort": args.cohort,
                "state": state,
                "updated_at_utc": utc_now_iso(),
                "slides_done": slides_done,
                "slides_total": total_slides,
                "percent_slides": round(slides_done / max(1, total_slides) * 100.0, 2),
                "methods": methods,
                "fms": fms,
                "current_slide": current_slide,
                "avg_sec_per_slide": round(avg_sec, 2) if avg_sec is not None else None,
                "eta_hours": round(eta_hours, 2) if eta_hours is not None else None,
                "peak_vram_gb": peak_vram,
                "per_method_mean_instances": {
                    m: round(float(np.mean(vals)), 1) for m, vals in method_instances.items() if vals
                },
                "failed_count": len(failed_slides),
                "failed_slides": failed_slides[:20],
            },
            status_path,
            ignore_errors=True,
        )

    _write_status("running", pending_records[0][0]["slide_id"])

    try:
        # Kick off prefetch of slide 0
        next_fut = prefetcher.submit(args.raw_dir / str(pending_records[0][0]["filename"]))

        for idx, (rec, missing_map) in enumerate(pending_records):
            slide_id = str(rec["slide_id"])
            filename = str(rec["filename"])
            src_path = args.raw_dir / filename
            t_slide = time.perf_counter()
            local_path = src_path
            is_staged = False
            stage_sec = 0.0

            # Start prefetching next slide right away
            cur_fut = next_fut
            if idx + 1 < len(pending_records):
                next_src = args.raw_dir / str(pending_records[idx + 1][0]["filename"])
                next_fut = prefetcher.submit(next_src)
            else:
                next_fut = None

            _write_status("running", slide_id)

            try:
                if cur_fut is not None:
                    local_path, is_staged, stage_sec = cur_fut.result()

                if not local_path.is_file():
                    raise FileNotFoundError(f"WSI not found: {local_path}")

                with openslide.OpenSlide(str(local_path)) as slide:
                    low_data = load_low_res_and_tissue_mask(slide)
                    slide_summary_parts: list[str] = []

                    for method, missing_fms in missing_map.items():
                        coords, meta, seg_sec = load_or_compute_coords(
                            method=method,
                            slide_id=slide_id,
                            out_dir=out_dir,
                            low_data=low_data,
                            args=args,
                        )
                        t_ext = time.perf_counter()
                        fm_tensors = extract_fms_for_coords(
                            slide=slide,
                            coords_20x=coords,
                            downsample_20x=low_data.downsample_20x,
                            patch_size=args.patch_size,
                            encoders=encoders,
                            fm_names=missing_fms,
                            io_threads=args.io_threads,
                            chunk_size=args.patch_chunk_size,
                        )
                        ext_sec = time.perf_counter() - t_ext
                        n_inst = int(len(coords))
                        method_instances[method].append(n_inst)

                        for fm in missing_fms:
                            feat = fm_tensors[fm]
                            dest = out_dir / method / fm / f"{slide_id}.pt"
                            atomic_torch_save(
                                {
                                    "features": feat,  # float16 [N, D]
                                    "coords": torch.from_numpy(coords),  # int32 [N, 2] at 20x
                                    "slide_id": slide_id,
                                    "patient_id": str(rec["patient_id"]),
                                    "label": str(rec["label"]),
                                    "label_idx": int(rec["label_idx"]),
                                    "method": method,
                                    "fm": fm,
                                    "embed_dim": int(FM_REGISTRY[fm].embed_dim),
                                    "patch_size": int(args.patch_size),
                                    "num_instances": n_inst,
                                    "seg_time_sec": round(seg_sec, 3),
                                    "extraction_time_sec": round(ext_sec, 3),
                                    "meta": meta,
                                },
                                dest,
                            )

                        slide_summary_parts.append(f"{method}:N={n_inst}(seg={seg_sec:.1f}s,fm={ext_sec:.1f}s)")

                slides_done += 1
                session_done += 1
                total_sec = time.perf_counter() - t_slide
                print(
                    f"  [{slides_done}/{total_slides}] {slide_id} ({rec['label']}) | "
                    f"stage={stage_sec:.1f}s | total={total_sec:.1f}s | "
                    + " | ".join(slide_summary_parts),
                    flush=True,
                )
            except Exception as exc:
                failed_slides.append({"slide_id": slide_id, "error": str(exc)})
                print(f"  [ERROR] Failed slide {slide_id}: {exc}", flush=True)
            finally:
                prefetcher.cleanup(local_path, is_staged)
                gc.collect()
                if torch.cuda.is_available() and device.startswith("cuda"):
                    torch.cuda.empty_cache()

            _write_status("running", None)

        final_state = "completed" if not failed_slides else f"completed_with_{len(failed_slides)}_failures"
        _write_status(final_state, None)
        print(f"[{args.cohort}] Finished extraction with state={final_state}!", flush=True)
    finally:
        prefetcher.close()
        for enc in encoders.values():
            enc.unload()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resilient Multi-FM (UNI/UNI2-h/Virchow2/H-Optimus-1) + Grid/SLIC/ISEC extractor."
    )
    parser.add_argument("--cohort", type=str, required=True, help="Cohort name (e.g. tcga_rcc).")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to cohort manifest.csv.")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory with raw WSI files.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for features & status.json.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(ALL_METHODS),
        default=["grid", "slic", "isec"],
        help="Spatial representations to extract.",
    )
    parser.add_argument(
        "--fms",
        nargs="+",
        choices=list(ALL_FM_NAMES),
        default=["uni", "uni2_h", "virchow2"],
        help="Foundation Models to extract.",
    )
    parser.add_argument("--patch-size", type=int, default=224, help="20x patch size (default: 224).")
    parser.add_argument("--tissue-threshold", type=float, default=config.TISSUE_THRESHOLD)
    parser.add_argument("--slic-segments", type=int, default=500)
    parser.add_argument("--slic-compactness", type=float, default=10.0)
    parser.add_argument("--min-area-ratio", type=float, default=0.15)
    parser.add_argument("--isec-k-init", type=float, default=0.05)
    parser.add_argument("--isec-f-order", type=int, default=9)
    parser.add_argument("--isec-step", type=float, default=0.03)
    parser.add_argument("--isec-nit", type=int, default=6)
    parser.add_argument("--isec-area-threshold", type=int, default=60)
    parser.add_argument("--isec-clahe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stage-dir", type=Path, default=Path("/tmp/wsi_extract_stage"))
    parser.add_argument("--min-free-gb", type=float, default=8.0)
    parser.add_argument("--io-threads", type=int, default=8)
    parser.add_argument("--patch-chunk-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=None, help="Optional GPU batch size override.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--only-available", action="store_true", help="Process only slides already present in --raw-dir.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max slides to process (for smoke tests).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_extraction(args)


if __name__ == "__main__":
    main()
