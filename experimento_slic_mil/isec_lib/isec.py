"""ISEC: Iterative over-Segmentation via Edge Clustering.

Original implementation: https://github.com/marcelo-mendonca/ISEC/blob/main/isec.py
Citation:
    Marcelo Mendonça and Luciano Oliveira,
    "ISEC: Iterative over-segmentation via edge clustering",
    Image and Vision Computing, Vol. 80, pp. 45-57, 2018.

Compatibility updates applied:
  - Uses `scipy.ndimage.convolve` (replacing removed `scipy.ndimage.filters.convolve`).
  - Passes `nit=self.nit` and optional `mask` to `my_canny`.
  - Adds `segment_labels()` returning integer superpixel labels directly (with optional
    tissue mask filtering and contiguous relabeling starting at 1, background = 0).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import uniform_filter
from skimage.color import label2rgb
from skimage.exposure import rescale_intensity
from skimage.measure import label
from skimage.morphology import area_closing, area_opening, thin

from .my_canny import my_canny


class isec:
    """Iterative over-Segmentation via Edge Clustering (ISEC)."""

    def __init__(
        self,
        f_order: int = 11,
        step: float = 0.05,
        nit: int = 6,
        sigma: float = 1.0,
        area_threshold: int = 80,
        k_init: float = 0.1,
    ) -> None:
        self.f_order = f_order
        self.step = step
        self.nit = nit
        self.sigma = sigma
        self.area_threshold = area_threshold
        self.k_init = k_init

    def _compute_raw_segments_and_labels(
        self,
        img: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        if img.ndim == 3 and img.shape[2] >= 3:
            # OpenCV RGB->Gray avoids macOS arm64 Apple Accelerate matmul quirks while
            # matching standard BT.601/luminance float32 in [0, 1]
            if img.dtype == np.uint8:
                gray_img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            else:
                gray_img = cv2.cvtColor(
                    np.clip(img[:, :, :3], 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2GRAY
                )
        else:
            gray_img = np.asarray(img, dtype=np.float32)
            if gray_img.max() > 1.0:
                gray_img = gray_img / 255.0

        m, n = gray_img.shape
        segments = np.zeros((m, n), dtype=bool)

        edge_detector = my_canny(gray_img, sigma=self.sigma, mask=mask, nit=self.nit)

        for it in range(self.nit):
            k = self.k_init + it * self.step
            ed = edge_detector.get_edges(high_threshold=k, it=it)

            s = max(3, self.f_order - it * 2)
            # Separable box sum: mathematically identical to convolve(ed, ones((s, s)))
            ed_den = uniform_filter(ed.astype(np.float32), size=s, mode="reflect") * float(s * s)
            if float(ed_den.max()) > float(ed_den.min()):
                ed_den = rescale_intensity(ed_den, out_range=(0.0, 1.0))

            ed_den = replace_edges(ed_den, s)
            ed_den_bin = ed_den > (0.05 * it)
            ed_den_bin = area_closing(
                ed_den_bin.astype(np.uint8),
                area_threshold=10 + (it * 5),
                connectivity=1,
            ).astype(bool)

            im_shell, _ = shell_kernel(ed_den_bin)
            segments = segments | (im_shell > 0)

        # Post-processing (faithful to original ISEC)
        segments_u8 = area_closing(
            segments.astype(np.uint8), area_threshold=self.area_threshold, connectivity=1
        )
        segments_f = replace_edges(segments_u8.astype(np.float32), self.f_order)
        _, n_kernel = shell_kernel(segments_f > 0)
        segments_f = segments_f * (1.0 - n_kernel)
        segments_clean = area_opening(
            (segments_f > 0).astype(np.uint8),
            area_threshold=self.area_threshold,
            connectivity=2,
        ).astype(np.float32)

        labels, num = label((1 - segments_clean).astype(np.int32), connectivity=1, return_num=True)
        labels = remove_borders(labels).astype(np.int32)
        return gray_img, segments_clean, labels, int(num)

    def segment_labels(
        self,
        img: np.ndarray,
        tissue_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        """Run ISEC and return integer label map [H, W] (0 = background if tissue_mask given)."""
        _, _, labels, _ = self._compute_raw_segments_and_labels(img, mask=tissue_mask)
        if tissue_mask is not None:
            labels = labels.copy()
            labels[~tissue_mask] = 0
            unique_ids = np.unique(labels)
            unique_ids = unique_ids[unique_ids > 0]
            if len(unique_ids) == 0:
                return np.zeros_like(labels, dtype=np.int32), 0
            # Vectorized O(H*W) relabeling LUT -> contiguous IDs 1..M
            lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
            lut[unique_ids] = np.arange(1, len(unique_ids) + 1, dtype=np.int32)
            relabeled = lut[labels]
            return relabeled, len(unique_ids)

        unique_ids = np.unique(labels)
        unique_ids = unique_ids[unique_ids > 0]
        return labels, len(unique_ids)

    def segment(
        self,
        img: np.ndarray,
        tissue_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Original ISEC API returning (display_segs, display_labels, num)."""
        gray_img, segments_clean, labels, num = self._compute_raw_segments_and_labels(
            img, mask=tissue_mask
        )
        if tissue_mask is not None:
            labels = labels.copy()
            labels[~tissue_mask] = 0
            num = int(len(np.unique(labels[labels > 0])))
        display_segs = np.asarray(
            np.dstack((segments_clean, np.zeros_like(segments_clean), gray_img)),
            dtype=np.float32,
        )
        display_labels = label2rgb(labels, gray_img, bg_label=0)
        return display_segs, display_labels, num


ISEC = isec


def shell_kernel(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    img_f = img.astype(np.float32)
    box_sum = uniform_filter(img_f, size=3, mode="reflect") * 9.0
    im_kernel = (box_sum >= 8.999).astype(np.float32)
    im_shell = np.abs(img_f - im_kernel)
    return im_shell, im_kernel


def replace_edges(ed_den: np.ndarray, s: int) -> np.ndarray:
    p = int((s - 1) / 2)
    ed = ed_den > 0
    ed = np.pad(ed, pad_width=s, mode="reflect")
    ed = thin(ed, max_num_iter=p).astype(np.float32)
    return ed_den * ed[s:-s, s:-s]


def remove_borders(labels: np.ndarray) -> np.ndarray:
    """Assign 1-px border gaps (0-valued pixels) to adjacent segment labels."""
    labels3 = np.pad(labels, pad_width=1, mode="reflect")
    m, n = labels3.shape
    neighs = np.zeros((m - 2, n - 2, 8), dtype=np.int32)

    neighs[:, :, 0] = labels3[0 : m - 2, 0 : n - 2]
    neighs[:, :, 1] = labels3[0 : m - 2, 1 : n - 1]
    neighs[:, :, 2] = labels3[0 : m - 2, 2:n]
    neighs[:, :, 3] = labels3[1 : m - 1, 2:n]
    neighs[:, :, 4] = labels3[2:m, 2:n]
    neighs[:, :, 5] = labels3[2:m, 1 : n - 1]
    neighs[:, :, 6] = labels3[2:m, 0 : n - 2]
    neighs[:, :, 7] = labels3[1 : m - 1, 0 : n - 2]

    newlabels = np.amax(neighs, axis=2)
    out = labels.copy()
    zero_mask = out == 0
    out[zero_mask] = newlabels[zero_mask]
    return out
