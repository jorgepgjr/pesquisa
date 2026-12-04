"""Shared feature extractor (truncated ResNet-50 1024-d) and WSI preprocessing utilities.

Used identically by both the Baseline (uniform grid) and Proposed (SLIC superpixels)
pipelines to ensure a strictly controlled A/B comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import openslide
import torch
import torch.nn as nn
from torchvision import models, transforms

import config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_imagenet_transform() -> transforms.Compose:
    """Standard ImageNet normalization transform for RGB uint8/PIL patches."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class ResNet50FeatureExtractor(nn.Module):
    """Pretrained ResNet-50 truncated after layer3 + AdaptiveAvgPool2d((1, 1)) -> 1024-d."""

    def __init__(self, device: str = config.DEVICE, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        self.encoder = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
        )
        self.device = torch.device(device)
        self.to(self.device)
        self.eval()
        for param in self.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    @torch.no_grad()
    def extract_batch(self, batch: torch.Tensor) -> torch.Tensor:
        """Run inference on a normalized batch [B, 3, H, W] and return CPU float32 [B, 1024]."""
        batch = batch.to(self.device, non_blocking=(self.device.type == "cuda"))
        feats = self.encoder(batch)
        return feats.float().cpu()


@dataclass(frozen=True)
class LowResSlideData:
    """Low-resolution RGB image, binary tissue mask, and scale metadata for a WSI."""

    rgb_low: np.ndarray  # [H_low, W_low, 3] uint8 RGB
    tissue_mask: np.ndarray  # [H_low, W_low] bool
    base_magnification: float
    downsample_20x: float
    downsample_low_x: float
    downsample_low_y: float
    downsample_low: float
    slide_dimensions: tuple[int, int]  # (W0, H0) at level 0
    low_level: int


def get_slide_objective_power(slide: openslide.OpenSlide, default_mag: float = 20.0) -> float:
    """Determine level-0 objective magnification from OpenSlide properties."""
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
            if 0.15 <= mpp <= 0.35:
                return 40.0
            if 0.35 < mpp <= 0.65:
                return 20.0
        except (TypeError, ValueError):
            pass

    return default_mag


def compute_tissue_mask(rgb_low: np.ndarray) -> np.ndarray:
    """Compute binary tissue mask in HSV space (Saturation + Otsu + morphological closing)."""
    hsv = cv2.cvtColor(rgb_low, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]

    # Smooth lightly to suppress scanner noise before Otsu thresholding
    sat_blur = cv2.GaussianBlur(saturation, (5, 5), 0)
    otsu_val, binary = cv2.threshold(sat_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Exclude pure-black border artifacts if present
    non_black = (rgb_low.max(axis=2) > 10).astype(np.uint8) * 255
    binary = cv2.bitwise_and(binary, non_black)

    # Fallback if Otsu threshold fails to capture faint tissue
    if int(binary.sum()) == 0:
        fallback_thresh = max(10, int(otsu_val * 0.5))
        binary = ((sat_blur > fallback_thresh) & (non_black > 0)).astype(np.uint8) * 255

    # Morphological closing fills clear-cell vacuoles / internal lumens; opening removes dust
    h, w = binary.shape
    k_close = max(5, min(15, int(round(min(h, w) * 0.008)) | 1))
    k_open = max(3, min(7, int(round(min(h, w) * 0.003)) | 1))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))

    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)

    # If opening wiped out very small tissue regions, keep closed mask
    if int(cleaned.sum()) == 0:
        cleaned = closed

    return cleaned > 0


def load_low_res_and_tissue_mask(
    slide: openslide.OpenSlide,
    slic_magnification: float = config.SLIC_MAGNIFICATION,
    target_magnification: float = config.TARGET_MAGNIFICATION,
    max_low_dim: int = 3072,
) -> LowResSlideData:
    """Read WSI at the level closest to slic_magnification and compute the shared tissue mask."""
    w0, h0 = slide.dimensions
    base_mag = get_slide_objective_power(slide)
    downsample_20x = max(1.0, base_mag / target_magnification)
    desired_low_ds = max(1.0, base_mag / slic_magnification)

    # Pick pyramid level whose downsample is closest to desired_low_ds
    downsamples = [float(d) for d in slide.level_downsamples]
    low_level = int(np.argmin([abs(d - desired_low_ds) for d in downsamples]))
    lw, lh = slide.level_dimensions[low_level]

    rgba = np.asarray(slide.read_region((0, 0), low_level, (lw, lh)), dtype=np.uint8)
    rgb = _rgba_to_rgb_with_bg(rgba, config.BACKGROUND_COLOR)

    # Rescale to exact target low-res magnification if chosen pyramid level is much larger
    target_w = max(64, int(round(w0 / desired_low_ds)))
    target_h = max(64, int(round(h0 / desired_low_ds)))
    if max(lw, lh) > max(max_low_dim, int(max(target_w, target_h) * 1.5)):
        scale = min(max_low_dim / max(lw, lh), max(target_w, target_h) / max(lw, lh))
        new_w = max(64, int(round(lw * scale)))
        new_h = max(64, int(round(lh * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    low_h, low_w = rgb.shape[:2]
    downsample_low_x = w0 / float(low_w)
    downsample_low_y = h0 / float(low_h)
    downsample_low = 0.5 * (downsample_low_x + downsample_low_y)

    tissue_mask = compute_tissue_mask(rgb)

    return LowResSlideData(
        rgb_low=rgb,
        tissue_mask=tissue_mask,
        base_magnification=base_mag,
        downsample_20x=downsample_20x,
        downsample_low_x=downsample_low_x,
        downsample_low_y=downsample_low_y,
        downsample_low=downsample_low,
        slide_dimensions=(w0, h0),
        low_level=low_level,
    )


def _rgba_to_rgb_with_bg(
    rgba: np.ndarray,
    bg_color: tuple[int, int, int] = config.BACKGROUND_COLOR,
) -> np.ndarray:
    """Composite an RGBA uint8 image over a solid RGB background color."""
    if rgba.ndim != 3 or rgba.shape[2] == 3:
        return rgba
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    bg = np.array(bg_color, dtype=np.float32).reshape(1, 1, 3)
    out = rgb * alpha + bg * (1.0 - alpha)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def read_region_at_magnification(
    slide: openslide.OpenSlide,
    x20: float,
    y20: float,
    width_20x: int,
    height_20x: int,
    downsample_20x: float,
    bg_color: tuple[int, int, int] = config.BACKGROUND_COLOR,
) -> np.ndarray:
    """Read an arbitrary [x20, y20, width_20x, height_20x] region at 20x with safe border padding.

    Coordinates (x20, y20) are top-left pixel coordinates in the 20x reference frame.
    Out-of-bounds areas are filled cleanly with `bg_color`.
    """
    width_20x = max(1, int(round(width_20x)))
    height_20x = max(1, int(round(height_20x)))
    w0, h0 = slide.dimensions

    # Convert 20x coordinates to level-0 coordinates
    x0_start = int(round(x20 * downsample_20x))
    y0_start = int(round(y20 * downsample_20x))
    w0_req = max(1, int(round(width_20x * downsample_20x)))
    h0_req = max(1, int(round(height_20x * downsample_20x)))

    # Select best native pyramid level with downsample <= downsample_20x
    read_level = slide.get_best_level_for_downsample(downsample_20x)
    level_ds = float(slide.level_downsamples[read_level])
    rel_scale = downsample_20x / level_ds  # pixels in read_level per 20x pixel

    # Compute valid intersection in level-0 coordinates
    ix0 = max(0, x0_start)
    iy0 = max(0, y0_start)
    ix1 = min(w0, x0_start + w0_req)
    iy1 = min(h0, y0_start + h0_req)

    canvas = np.full((height_20x, width_20x, 3), bg_color, dtype=np.uint8)
    if ix1 <= ix0 or iy1 <= iy0:
        return canvas

    read_w = max(1, int(round((ix1 - ix0) / level_ds)))
    read_h = max(1, int(round((iy1 - iy0) / level_ds)))
    rgba = np.asarray(slide.read_region((ix0, iy0), read_level, (read_w, read_h)), dtype=np.uint8)
    valid_rgb = _rgba_to_rgb_with_bg(rgba, bg_color)

    # Destination rectangle inside the 20x canvas
    dx0 = int(round((ix0 - x0_start) / downsample_20x))
    dy0 = int(round((iy0 - y0_start) / downsample_20x))
    dst_w = max(1, int(round((ix1 - ix0) / downsample_20x)))
    dst_h = max(1, int(round((iy1 - iy0) / downsample_20x)))

    dx0 = max(0, min(width_20x - 1, dx0))
    dy0 = max(0, min(height_20x - 1, dy0))
    dst_w = min(dst_w, width_20x - dx0)
    dst_h = min(dst_h, height_20x - dy0)

    if dst_w > 0 and dst_h > 0:
        if valid_rgb.shape[1] != dst_w or valid_rgb.shape[0] != dst_h:
            interp = cv2.INTER_AREA if rel_scale > 1.0 else cv2.INTER_LINEAR
            valid_rgb = cv2.resize(valid_rgb, (dst_w, dst_h), interpolation=interp)
        canvas[dy0 : dy0 + dst_h, dx0 : dx0 + dst_w] = valid_rgb

    return canvas


def resolve_slide_path(raw_wsi_dir: Path, filename: str) -> Path:
    """Resolve full path to a raw WSI file and raise a clear error if missing."""
    path = raw_wsi_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"WSI file not found: {path}")
    return path
