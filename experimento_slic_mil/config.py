"""Centralized, hardware-agnostic configuration for the TCGA-RCC SLIC vs. Grid MIL experiment."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field, field_validator


def _detect_device() -> str:
    """Detect CUDA GPU, Apple Silicon MPS GPU, or safe CPU fallback."""
    env_override = os.getenv("SLIC_MIL_DEVICE")
    if env_override is not None:
        return env_override.strip().lower()
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _detect_batch_size(device: str) -> int:
    """Dynamically select a safe feature-extraction batch size from available VRAM."""
    env_override = os.getenv("SLIC_MIL_BATCH_SIZE")
    if env_override is not None:
        return max(1, int(env_override))

    if device == "cuda":
        try:
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            if vram_gb >= 16.0:
                return 128
            if vram_gb >= 8.0:
                return 64
            return 32
        except Exception:
            return 64
    return 64


def _detect_num_workers() -> int:
    """Detect safe DataLoader worker count based on available CPU cores."""
    env_override = os.getenv("SLIC_MIL_NUM_WORKERS")
    if env_override is not None:
        return max(0, int(env_override))
    return min(8, os.cpu_count() or 2)


class ExperimentConfig(BaseModel):
    """Validated experiment configuration."""

    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent)
    seed: int = 42
    classes: list[str] = Field(default_factory=lambda: ["KIRC", "KIRP", "KICH"])
    samples_per_class: int = 12

    # WSI & patching parameters
    target_magnification: float = 20.0
    slic_magnification: float = 1.25
    patch_size: int = 224
    tissue_threshold: float = 0.50
    background_color: tuple[int, int, int] = (235, 235, 235)

    # SLIC parameters
    slic_n_segments: int = 500
    slic_compactness: float = 10.0
    slic_min_area_ratio: float = 0.15
    extraction_mode: Literal["centroid_crop", "masked_bbox"] = Field(
        default_factory=lambda: os.getenv("SLIC_EXTRACTION_MODE", "centroid_crop")  # type: ignore[return-value]
    )

    # GDC download constraints
    gdc_files_endpoint: str = "https://api.gdc.cancer.gov/files"
    gdc_data_endpoint: str = "https://api.gdc.cancer.gov/data"
    min_file_size_bytes: int = 80 * 1024 * 1024
    max_file_size_bytes: int = 900 * 1024 * 1024
    allowed_objective_powers: tuple[float, ...] = (20.0, 40.0)

    # Splits
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Feature extractor & ABMIL hyperparameters
    feature_dim: int = 1024
    mil_hidden_dim: int = 512
    mil_attn_dim: int = 256
    mil_dropout: float = 0.25
    mil_epochs: int = 40
    mil_lr: float = 2e-4
    mil_weight_decay: float = 1e-4

    # Runtime hardware settings
    device: str = Field(default_factory=_detect_device)
    batch_size: int = 64
    num_workers: int = Field(default_factory=_detect_num_workers)

    @field_validator("extraction_mode")
    @classmethod
    def _validate_extraction_mode(cls, v: str) -> str:
        if v not in ("centroid_crop", "masked_bbox"):
            raise ValueError("EXTRACTION_MODE must be 'centroid_crop' or 'masked_bbox'")
        return v


_DEVICE = _detect_device()
CONFIG = ExperimentConfig(
    device=_DEVICE,
    batch_size=_detect_batch_size(_DEVICE),
    num_workers=_detect_num_workers(),
)

# Relative directory layout
BASE_DIR: Path = CONFIG.base_dir
DATA_DIR: Path = BASE_DIR / "data"
RAW_WSI_DIR: Path = DATA_DIR / "raw_wsi"
SPLITS_CSV: Path = DATA_DIR / "splits.csv"
FEATURES_BASELINE_DIR: Path = DATA_DIR / "features_baseline"
FEATURES_SLIC_DIR: Path = DATA_DIR / "features_slic"

OUTPUTS_DIR: Path = BASE_DIR / "outputs"
VISUAL_SLIC_DIR: Path = OUTPUTS_DIR / "visual_slic"
HEATMAPS_DIR: Path = OUTPUTS_DIR / "heatmaps"
CHECKPOINTS_DIR: Path = OUTPUTS_DIR / "checkpoints"
RESULTS_SUMMARY_MD: Path = OUTPUTS_DIR / "results_summary.md"

# Module-level constants required by the pipeline specification
SEED: int = CONFIG.seed
CLASSES: list[str] = CONFIG.classes
CLASS_TO_IDX: dict[str, int] = {cls_name: i for i, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: cls_name for i, cls_name in enumerate(CLASSES)}
TCGA_PROJECTS: list[str] = [f"TCGA-{cls_name}" for cls_name in CLASSES]
SAMPLES_PER_CLASS: int = CONFIG.samples_per_class

TARGET_MAGNIFICATION: float = CONFIG.target_magnification
SLIC_MAGNIFICATION: float = CONFIG.slic_magnification
PATCH_SIZE: int = CONFIG.patch_size
TISSUE_THRESHOLD: float = CONFIG.tissue_threshold
BACKGROUND_COLOR: tuple[int, int, int] = CONFIG.background_color

SLIC_N_SEGMENTS: int = CONFIG.slic_n_segments
SLIC_COMPACTNESS: float = CONFIG.slic_compactness
SLIC_MIN_AREA_RATIO: float = CONFIG.slic_min_area_ratio
EXTRACTION_MODE: Literal["centroid_crop", "masked_bbox"] = CONFIG.extraction_mode

GDC_FILES_ENDPOINT: str = CONFIG.gdc_files_endpoint
GDC_DATA_ENDPOINT: str = CONFIG.gdc_data_endpoint
MIN_FILE_SIZE_BYTES: int = CONFIG.min_file_size_bytes
MAX_FILE_SIZE_BYTES: int = CONFIG.max_file_size_bytes
ALLOWED_OBJECTIVE_POWERS: tuple[float, ...] = CONFIG.allowed_objective_powers

TRAIN_RATIO: float = CONFIG.train_ratio
VAL_RATIO: float = CONFIG.val_ratio
TEST_RATIO: float = CONFIG.test_ratio

FEATURE_DIM: int = CONFIG.feature_dim
MIL_HIDDEN_DIM: int = CONFIG.mil_hidden_dim
MIL_ATTN_DIM: int = CONFIG.mil_attn_dim
MIL_DROPOUT: float = CONFIG.mil_dropout
MIL_EPOCHS: int = CONFIG.mil_epochs
MIL_LR: float = CONFIG.mil_lr
MIL_WEIGHT_DECAY: float = CONFIG.mil_weight_decay

DEVICE: str = CONFIG.device
BATCH_SIZE: int = CONFIG.batch_size
NUM_WORKERS: int = CONFIG.num_workers


def ensure_directories() -> None:
    """Create all project data and output directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_WSI_DIR,
        FEATURES_BASELINE_DIR,
        FEATURES_SLIC_DIR,
        OUTPUTS_DIR,
        VISUAL_SLIC_DIR,
        HEATMAPS_DIR,
        CHECKPOINTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device_description() -> str:
    """Return a human-readable string describing the active compute device."""
    if DEVICE == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return f"cuda ({gpu_name}, {vram_gb:.1f} GB VRAM)"
    if DEVICE == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps (Apple Silicon GPU)"
    return "cpu"
