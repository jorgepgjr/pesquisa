"""Resilient, resumable multi-threaded GDC cohort downloader for TCGA WSI benchmarks.

Designed for long-running unattended execution (e.g., inside tmux on a Linux server writing
to network SMB/NFS storage):
  - Queries official GDC REST API for open-access Diagnostic Slide (FFPE H&E .svs).
  - Enforces strict Primary Solid Tumor (-01Z-) inclusion criterion and selects exactly
    1 slide per patient deterministically (DX1 preferred, then alphabetical filename —
    zero file-size selection bias).
  - Records exact inclusion/exclusion counts in cohort_audit.json (CONSORT-ready).
  - Downloads in parallel with atomic .part files, on-the-fly MD5 verification (no second
    read pass over SMB!), exponential backoff retries, and live status.json progress.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
GDC_DATA_ENDPOINT = "https://api.gdc.cancer.gov/data"
PCT_RE = re.compile(r"(\d{1,3})%")

COHORT_PROJECTS: dict[str, list[str]] = {
    "tcga_rcc": ["TCGA-KIRC", "TCGA-KIRP", "TCGA-KICH"],
    "tcga_nsclc": ["TCGA-LUAD", "TCGA-LUSC"],
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def query_gdc_project(project_id: str, timeout: int = 60) -> list[dict[str, Any]]:
    """Fetch all open-access Diagnostic Slide SVS records for a TCGA project."""
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": [project_id]}},
            {"op": "=", "content": {"field": "data_type", "value": "Slide Image"}},
            {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}},
            {"op": "=", "content": {"field": "data_format", "value": "SVS"}},
            {"op": "=", "content": {"field": "access", "value": "open"}},
        ],
    }
    all_hits: list[dict[str, Any]] = []
    from_idx = 0
    page_size = 1000

    while True:
        params = {
            "filters": json.dumps(filters),
            "fields": "file_id,file_name,file_size,md5sum,cases.submitter_id,cases.project.project_id",
            "format": "JSON",
            "from": str(from_idx),
            "size": str(page_size),
        }
        resp = requests.get(GDC_FILES_ENDPOINT, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json().get("data", {})
        hits = data.get("hits", [])
        all_hits.extend(hits)
        pagination = data.get("pagination", {})
        total = int(pagination.get("total", len(all_hits)))
        if len(all_hits) >= total or not hits:
            break
        from_idx += len(hits)

    return all_hits


def build_cohort_manifest(
    cohort_name: str,
    projects: list[str],
    primary_tumor_only: bool = True,
    one_slide_per_patient: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build deterministic, unbiased cohort manifest + CONSORT-style inclusion audit."""
    audit: dict[str, Any] = {
        "cohort": cohort_name,
        "projects": projects,
        "primary_tumor_only_01Z": primary_tumor_only,
        "one_slide_per_patient": one_slide_per_patient,
        "selection_rule": "deterministic DX1-first then alphabetical filename (no file_size bias)",
        "generated_at_utc": utc_now_iso(),
        "per_project": {},
    }

    records: list[dict[str, Any]] = []
    class_names = [p.replace("TCGA-", "") for p in projects]
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    for project_id in projects:
        label = project_id.replace("TCGA-", "")
        hits = query_gdc_project(project_id)

        excluded_non_svs = 0
        excluded_missing_patient = 0
        excluded_non_01z = 0
        eligible: list[dict[str, Any]] = []

        for h in hits:
            fname = str(h.get("file_name", ""))
            if not fname.lower().endswith(".svs"):
                excluded_non_svs += 1
                continue
            cases = h.get("cases") or []
            if not cases or not cases[0].get("submitter_id"):
                excluded_missing_patient += 1
                continue
            if primary_tumor_only and "-01Z-" not in fname.upper():
                excluded_non_01z += 1
                continue

            eligible.append(
                {
                    "slide_id": Path(fname).stem,
                    "patient_id": str(cases[0]["submitter_id"]),
                    "file_id": str(h["file_id"]),
                    "filename": fname,
                    "file_size": int(h.get("file_size", 0)),
                    "md5sum": str(h.get("md5sum", "")).lower(),
                    "label": label,
                    "label_idx": class_to_idx[label],
                }
            )

        # Deterministic selection: prefer -DX1., then alphabetical filename (ZERO file_size bias)
        eligible.sort(key=lambda r: (0 if "-DX1." in r["filename"].upper() else 1, r["filename"]))

        if one_slide_per_patient:
            chosen: list[dict[str, Any]] = []
            seen: set[str] = set()
            for r in eligible:
                if r["patient_id"] in seen:
                    continue
                seen.add(r["patient_id"])
                chosen.append(r)
            excluded_extra_slides = len(eligible) - len(chosen)
        else:
            chosen = eligible
            excluded_extra_slides = 0

        records.extend(chosen)
        audit["per_project"][project_id] = {
            "total_gdc_diagnostic_hits": len(hits),
            "excluded_non_svs": excluded_non_svs,
            "excluded_missing_patient": excluded_missing_patient,
            "excluded_non_01Z": excluded_non_01z,
            "eligible_01Z_slides": len(eligible),
            "excluded_extra_patient_slides": excluded_extra_slides,
            "selected_slides": len(chosen),
            "selected_bytes": int(sum(r["file_size"] for r in chosen)),
            "selected_gb": round(sum(r["file_size"] for r in chosen) / (1024**3), 2),
        }

    df = pd.DataFrame(records)
    audit["total_selected_slides"] = int(len(df))
    audit["total_selected_patients"] = int(df["patient_id"].nunique()) if not df.empty else 0
    audit["total_selected_bytes"] = int(df["file_size"].sum()) if not df.empty else 0
    audit["total_selected_gb"] = round(audit["total_selected_bytes"] / (1024**3), 2)
    return df, audit


class ProgressTracker:
    """Thread-safe live progress tracker writing status.json periodically."""

    def __init__(
        self,
        cohort: str,
        out_dir: Path,
        total_files: int,
        total_bytes: int,
        initial_done_files: int,
        initial_done_bytes: int,
        verified_set: set[str],
        backend: str = "requests",
        workers: int = 6,
        gdc_processes: int = 20,
    ) -> None:
        self.cohort = cohort
        self.status_path = out_dir / "status.json"
        self.verified_path = out_dir / "verified_files.json"
        self.total_files = total_files
        self.total_bytes = max(1, total_bytes)
        self.done_files = initial_done_files
        self.done_bytes = initial_done_bytes
        self.session_downloaded_bytes = 0
        self.inflight_bytes: dict[str, int] = {}
        self.retries = 0
        self.failed_files: list[str] = []
        self.state = "running"
        self.backend = backend
        self.workers = workers
        self.gdc_processes = gdc_processes
        self.verified_set = set(verified_set)
        self.start_time = time.time()
        self.last_flush = 0.0
        self.lock = threading.Lock()
        self.flush(force=True)

    def add_chunk(self, filename: str, n_bytes: int) -> None:
        now = time.time()
        with self.lock:
            self.inflight_bytes[filename] = self.inflight_bytes.get(filename, 0) + n_bytes
            self.session_downloaded_bytes += n_bytes
            if now - self.last_flush >= 5.0:
                self._write_locked(now)

    def set_inflight(self, filename: str, current_bytes: int) -> None:
        now = time.time()
        with self.lock:
            prev = self.inflight_bytes.get(filename, 0)
            if current_bytes > prev:
                self.session_downloaded_bytes += current_bytes - prev
            self.inflight_bytes[filename] = max(prev, current_bytes)
            if now - self.last_flush >= 5.0:
                self._write_locked(now)

    def reset_inflight(self, filename: str, is_retry: bool = False) -> None:
        with self.lock:
            self.inflight_bytes.pop(filename, None)
            if is_retry:
                self.retries += 1
            self._write_locked(time.time())

    def mark_complete(self, filename: str, file_size: int) -> None:
        with self.lock:
            prev = self.inflight_bytes.pop(filename, 0)
            if file_size > prev:
                self.session_downloaded_bytes += file_size - prev
            if filename not in self.verified_set:
                self.verified_set.add(filename)
                self.done_files += 1
                self.done_bytes += file_size
                self.verified_path.write_text(
                    json.dumps(sorted(self.verified_set), indent=2), encoding="utf-8"
                )
            self._write_locked(time.time())

    def mark_failed(self, filename: str) -> None:
        with self.lock:
            self.inflight_bytes.pop(filename, None)
            if filename not in self.failed_files:
                self.failed_files.append(filename)
            self._write_locked(time.time())

    def finish(self, state: str) -> None:
        with self.lock:
            self.state = state
            self._write_locked(time.time())

    def flush(self, force: bool = False) -> None:
        with self.lock:
            if force or time.time() - self.last_flush >= 5.0:
                self._write_locked(time.time())

    def _write_locked(self, now: float) -> None:
        self.last_flush = now
        elapsed = max(1.0, now - self.start_time)
        effective_bytes = min(self.total_bytes, self.done_bytes + sum(self.inflight_bytes.values()))
        speed_bps = self.session_downloaded_bytes / elapsed
        rem_bytes = max(0, self.total_bytes - effective_bytes)
        eta_hours = (rem_bytes / speed_bps / 3600.0) if speed_bps > 1024 else None

        payload = {
            "cohort": self.cohort,
            "state": self.state,
            "backend": self.backend,
            "workers": self.workers,
            "gdc_processes": self.gdc_processes if self.backend == "gdc-client" else None,
            "updated_at_utc": utc_now_iso(),
            "files_done": self.done_files,
            "files_total": self.total_files,
            "percent_files": round(self.done_files / max(1, self.total_files) * 100.0, 2),
            "gb_done": round(effective_bytes / (1024**3), 2),
            "gb_total": round(self.total_bytes / (1024**3), 2),
            "percent_bytes": round(effective_bytes / self.total_bytes * 100.0, 2),
            "active_downloads": len(self.inflight_bytes),
            "avg_speed_mb_s": round(speed_bps / (1024**2), 2),
            "eta_hours": round(eta_hours, 2) if eta_hours is not None else None,
            "retries_total": self.retries,
            "failed_count": len(self.failed_files),
            "failed_files": self.failed_files[:20],
        }
        tmp = self.status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.status_path)


def download_one_file(
    record: dict[str, Any],
    raw_dir: Path,
    tracker: ProgressTracker,
    max_retries: int = 8,
) -> bool:
    """Download one GDC SVS file atomically via .part with on-the-fly MD5 verification."""
    fname = record["filename"]
    file_id = record["file_id"]
    expected_size = int(record["file_size"])
    expected_md5 = str(record["md5sum"]).lower()
    dest = raw_dir / fname
    part = raw_dir / f"{fname}.part"
    url = f"{GDC_DATA_ENDPOINT}/{file_id}"

    for attempt in range(1, max_retries + 1):
        part.unlink(missing_ok=True)
        tracker.reset_inflight(fname, is_retry=(attempt > 1))
        md5 = hashlib.md5()
        written = 0

        try:
            with requests.get(url, stream=True, timeout=(30, 120)) as resp:
                resp.raise_for_status()
                with part.open("wb") as f_out:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f_out.write(chunk)
                        md5.update(chunk)
                        n = len(chunk)
                        written += n
                        tracker.add_chunk(fname, n)

            actual_md5 = md5.hexdigest().lower()
            size_ok = (expected_size <= 0) or (written == expected_size)
            md5_ok = (not expected_md5) or (actual_md5 == expected_md5)

            if size_ok and md5_ok:
                part.replace(dest)
                tracker.mark_complete(fname, expected_size)
                return True

            print(
                f"  [WARN] Integrity mismatch for {fname} (attempt {attempt}/{max_retries}): "
                f"size={written}/{expected_size}, md5_ok={md5_ok}",
                flush=True,
            )
            part.unlink(missing_ok=True)
        except Exception as exc:
            print(
                f"  [WARN] Download error for {fname} (attempt {attempt}/{max_retries}): {exc}",
                flush=True,
            )
            part.unlink(missing_ok=True)

        backoff = min(120, 5 * (2 ** min(attempt - 1, 5)))
        time.sleep(backoff)

    tracker.mark_failed(fname)
    return False


def find_gdc_client() -> str | None:
    """Locate the official NCI gdc-client binary."""
    found = shutil.which("gdc-client")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "gdc-client"
    if local_bin.is_file():
        return str(local_bin)
    return None


def copy_file_atomic(src: Path, dest: Path, expected_size: int) -> None:
    """Copy a verified local file sequentially to destination via .part + atomic rename."""
    part = dest.with_name(f"{dest.name}.part")
    part.unlink(missing_ok=True)
    with src.open("rb") as f_in, part.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=4 * 1024 * 1024)
    actual_size = part.stat().st_size
    if expected_size > 0 and actual_size != expected_size:
        part.unlink(missing_ok=True)
        raise IOError(f"Copied size mismatch for {dest.name}: {actual_size} != {expected_size}")
    part.replace(dest)


def select_stage_root(
    preferred_stage_dir: Path | None,
    fallback_stage_dir: Path,
    expected_size: int,
) -> Path:
    """Pick fast local NVMe staging dir when sufficient free space exists, else fallback."""
    if preferred_stage_dir is not None:
        preferred_stage_dir.mkdir(parents=True, exist_ok=True)
        min_free = max(8 * 1024**3, expected_size * 2 + 4 * 1024**3)
        if shutil.disk_usage(preferred_stage_dir).free >= min_free:
            return preferred_stage_dir
    fallback_stage_dir.mkdir(parents=True, exist_ok=True)
    return fallback_stage_dir


def download_one_file_gdc_client(
    record: dict[str, Any],
    raw_dir: Path,
    tracker: ProgressTracker,
    gdc_bin: str,
    gdc_processes: int = 20,
    preferred_stage_dir: Path | None = None,
    max_retries: int = 5,
) -> bool:
    """Download one GDC SVS file using official gdc-client with multi-connection chunk resume."""
    fname = record["filename"]
    file_id = record["file_id"]
    expected_size = int(record["file_size"])
    dest = raw_dir / fname
    fallback_stage = raw_dir.parent / "_gdc_staging"

    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            tracker.reset_inflight(fname, is_retry=True)
        else:
            tracker.set_inflight(fname, 0)

        stage_root = select_stage_root(preferred_stage_dir, fallback_stage, expected_size)
        file_stage_dir = stage_root / file_id
        staged_file = file_stage_dir / fname

        try:
            # Fast path: file already completed in staging before an interruption
            if staged_file.is_file() and (expected_size <= 0 or staged_file.stat().st_size == expected_size):
                copy_file_atomic(staged_file, dest, expected_size)
                shutil.rmtree(file_stage_dir, ignore_errors=True)
                tracker.mark_complete(fname, expected_size)
                return True

            cmd = [
                gdc_bin,
                "download",
                "-d",
                str(stage_root),
                "-n",
                str(gdc_processes),
                "--color_off",
                "--no-related-files",
                "--no-annotations",
                "--retry-amount",
                "4",
                "--wait-time",
                "10",
                file_id,
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
            )

            last_lines: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                stripped = line.strip()
                if not stripped:
                    continue
                m = PCT_RE.search(stripped)
                if m and expected_size > 0:
                    pct = min(99, max(0, int(m.group(1))))
                    tracker.set_inflight(fname, int(expected_size * pct / 100))
                else:
                    last_lines.append(stripped)
                    if len(last_lines) > 8:
                        last_lines.pop(0)

            rc = proc.wait()
            if rc == 0 and staged_file.is_file():
                actual_size = staged_file.stat().st_size
                if expected_size <= 0 or actual_size == expected_size:
                    # gdc-client already verified MD5; copy sequentially to SMB and clean stage
                    copy_file_atomic(staged_file, dest, expected_size)
                    shutil.rmtree(file_stage_dir, ignore_errors=True)
                    tracker.mark_complete(fname, expected_size)
                    return True

            tail = " | ".join(last_lines[-3:])
            print(
                f"  [WARN] gdc-client failed for {fname} (attempt {attempt}/{max_retries}, rc={rc}): {tail}",
                flush=True,
            )
            # Keep .partial files in stage_root/<file_id> so the next attempt resumes from last chunk!
        except Exception as exc:
            print(
                f"  [WARN] gdc-client exception for {fname} (attempt {attempt}/{max_retries}): {exc}",
                flush=True,
            )

        backoff = min(120, 10 * (2 ** min(attempt - 1, 4)))
        time.sleep(backoff)

    # Do not leave abandoned .partial directories piling up on limited local NVMe (/tmp)
    if preferred_stage_dir is not None and stage_root == preferred_stage_dir:
        shutil.rmtree(file_stage_dir, ignore_errors=True)
    tracker.mark_failed(fname)
    return False


def run_cohort_download(
    cohort: str,
    out_dir: Path,
    workers: int = 4,
    backend: str = "auto",
    gdc_processes: int = 20,
    stage_dir: Path | None = None,
    max_passes: int = 5,
    dry_run: bool = False,
) -> None:
    """Download a full GDC cohort (1 primary-tumor 01Z slide per patient) into out_dir."""
    projects = COHORT_PROJECTS[cohort]
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw_wsi"
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.csv"
    audit_path = out_dir / "cohort_audit.json"
    verified_path = out_dir / "verified_files.json"

    if manifest_path.exists() and audit_path.exists():
        print(f"[{cohort}] Reusing existing manifest: {manifest_path}", flush=True)
        df = pd.read_csv(manifest_path)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        print(f"[{cohort}] Querying GDC API for {projects} (Diagnostic Slide + 01Z, 1/patient)...", flush=True)
        df, audit = build_cohort_manifest(cohort, projects, primary_tumor_only=True, one_slide_per_patient=True)
        if not dry_run:
            df.to_csv(manifest_path, index=False)
            audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(
        f"[{cohort}] Cohort ready: {audit['total_selected_slides']} slides "
        f"({audit['total_selected_patients']} unique patients) | "
        f"{audit['total_selected_gb']:.2f} GB total",
        flush=True,
    )
    for proj, p_info in audit["per_project"].items():
        print(
            f"  - {proj}: {p_info['selected_slides']} slides ({p_info['selected_gb']:.2f} GB) "
            f"[excluded non-01Z={p_info['excluded_non_01Z']}, extra_per_patient={p_info['excluded_extra_patient_slides']}]",
            flush=True,
        )

    if dry_run:
        return

    # Load already-verified files and check disk state
    verified_set: set[str] = set()
    if verified_path.exists():
        try:
            verified_set = set(json.loads(verified_path.read_text(encoding="utf-8")))
        except Exception:
            verified_set = set()

    # Schedule download ascending by file_size ONLY for scheduling (cohort itself is 100% unbiased)
    all_records = df.sort_values("file_size", ascending=True).to_dict(orient="records")
    pending: list[dict[str, Any]] = []
    done_files = 0
    done_bytes = 0

    for rec in all_records:
        fname = rec["filename"]
        dest = raw_dir / fname
        expected_size = int(rec["file_size"])
        if dest.exists() and dest.stat().st_size == expected_size:
            verified_set.add(fname)
            done_files += 1
            done_bytes += expected_size
        else:
            verified_set.discard(fname)
            pending.append(rec)

    verified_path.write_text(json.dumps(sorted(verified_set), indent=2), encoding="utf-8")
    total_files = len(all_records)
    total_bytes = int(df["file_size"].sum())

    gdc_bin = find_gdc_client()
    if backend == "auto":
        resolved_backend = "gdc-client" if gdc_bin else "requests"
    elif backend == "gdc-client":
        if not gdc_bin:
            raise RuntimeError("Requested --backend gdc-client, but gdc-client binary was not found.")
        resolved_backend = "gdc-client"
    else:
        resolved_backend = "requests"

    cohort_stage_dir = (stage_dir / cohort) if stage_dir is not None else None

    tracker = ProgressTracker(
        cohort=cohort,
        out_dir=out_dir,
        total_files=total_files,
        total_bytes=total_bytes,
        initial_done_files=done_files,
        initial_done_bytes=done_bytes,
        verified_set=verified_set,
        backend=resolved_backend,
        workers=workers,
        gdc_processes=gdc_processes,
    )

    print(
        f"[{cohort}] Resuming: {done_files}/{total_files} already present "
        f"({done_bytes / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GB) | "
        f"Pending: {len(pending)} slides | Backend: {resolved_backend} | "
        f"Workers: {workers}"
        + (f" x -n {gdc_processes} (stage={cohort_stage_dir or 'SMB'})" if resolved_backend == "gdc-client" else ""),
        flush=True,
    )

    for pass_idx in range(1, max_passes + 1):
        if not pending:
            break
        print(f"[{cohort}] Pass {pass_idx}/{max_passes}: downloading {len(pending)} files...", flush=True)
        next_pending: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            if resolved_backend == "gdc-client":
                assert gdc_bin is not None
                fut_to_rec = {
                    pool.submit(
                        download_one_file_gdc_client,
                        rec,
                        raw_dir,
                        tracker,
                        gdc_bin,
                        gdc_processes,
                        cohort_stage_dir,
                    ): rec
                    for rec in pending
                }
            else:
                fut_to_rec = {
                    pool.submit(download_one_file, rec, raw_dir, tracker): rec for rec in pending
                }
            for fut in as_completed(fut_to_rec):
                rec = fut_to_rec[fut]
                ok = False
                try:
                    ok = fut.result()
                except Exception as exc:
                    print(f"  [ERROR] Unhandled worker error on {rec['filename']}: {exc}", flush=True)
                if not ok:
                    next_pending.append(rec)
        pending = next_pending
        if pending and pass_idx < max_passes:
            print(f"[{cohort}] {len(pending)} files failed in pass {pass_idx}; sleeping 60s before retry pass...", flush=True)
            time.sleep(60)

    final_state = "completed" if not pending else f"completed_with_{len(pending)}_failures"
    tracker.finish(final_state)
    print(f"[{cohort}] Finished with state={final_state}!", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resilient multi-threaded GDC TCGA WSI downloader.")
    parser.add_argument("--cohort", choices=list(COHORT_PROJECTS.keys()), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--backend", choices=["auto", "gdc-client", "requests"], default="auto")
    parser.add_argument("--gdc-processes", type=int, default=20, help="Connections per gdc-client worker (-n).")
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=None,
        help="Optional fast local NVMe staging dir (e.g. /tmp/gdc_stage) before atomic copy to SMB.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_cohort_download(
        cohort=args.cohort,
        out_dir=args.out_dir,
        workers=args.workers,
        backend=args.backend,
        gdc_processes=args.gdc_processes,
        stage_dir=args.stage_dir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
