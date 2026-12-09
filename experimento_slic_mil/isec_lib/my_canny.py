"""Multi-scale Canny edge detector used by ISEC.

Original source: https://github.com/marcelo-mendonca/ISEC/blob/main/my_canny.py
Author: Marcelo Mendonça (2021).
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from skimage.filters import gaussian


class my_canny:
    """Precomputes gradient magnitudes and non-maximum suppression across `nit` Gaussian scales."""

    def __init__(
        self,
        image: np.ndarray,
        sigma: float = 1.0,
        mask: np.ndarray | None = None,
        mode: str = "constant",
        cval: float = 0.0,
        nit: int = 6,
    ) -> None:
        self.magnitudes: list[np.ndarray] = []
        self.local_maximas: list[np.ndarray] = []

        for i in range(nit):
            smoothed, eroded_mask = _preprocess(image, mask, sigma + i, mode, cval)
            jsobel = ndi.sobel(smoothed, axis=1)
            isobel = ndi.sobel(smoothed, axis=0)
            magnitude = np.hypot(isobel, jsobel)
            local_maxima = _get_local_maxima(isobel, jsobel, magnitude, eroded_mask)
            self.magnitudes.append(magnitude)
            self.local_maximas.append(local_maxima)

    def get_edges(
        self,
        high_threshold: float,
        low_threshold: float | None = None,
        it: int = 1,
    ) -> np.ndarray:
        if low_threshold is None:
            low_threshold = high_threshold * 0.4

        magnitude = self.magnitudes[it]
        local_maxima = self.local_maximas[it]

        low_mask = local_maxima & (magnitude >= low_threshold)
        strel = np.ones((3, 3), bool)
        labels, count = ndi.label(low_mask, strel)
        if count == 0:
            return low_mask

        high_mask = local_maxima & (magnitude >= high_threshold)
        nonzero_sums = np.unique(labels[high_mask])
        good_label = np.zeros((count + 1,), bool)
        good_label[nonzero_sums] = True
        return good_label[labels]


def _preprocess(
    image: np.ndarray,
    mask: np.ndarray | None,
    sigma: float,
    mode: str,
    cval: float,
) -> tuple[np.ndarray, np.ndarray]:
    gaussian_kwargs = dict(sigma=sigma, mode=mode, cval=cval, preserve_range=False)
    if mask is None:
        smoothed_image = gaussian(image, **gaussian_kwargs)
        eroded_mask = np.ones(image.shape, dtype=bool)
        eroded_mask[:1, :] = 0
        eroded_mask[-1:, :] = 0
        eroded_mask[:, :1] = 0
        eroded_mask[:, -1:] = 0
        return smoothed_image, eroded_mask

    masked_image = np.zeros_like(image)
    masked_image[mask] = image[mask]

    bleed_over = gaussian(mask.astype(float), **gaussian_kwargs) + np.finfo(float).eps
    smoothed_image = gaussian(masked_image, **gaussian_kwargs)
    smoothed_image /= bleed_over

    s = ndi.generate_binary_structure(2, 2)
    eroded_mask = ndi.binary_erosion(mask, s, border_value=0)
    return smoothed_image, eroded_mask


def _set_local_maxima(
    magnitude: np.ndarray,
    pts: np.ndarray,
    w_num: np.ndarray,
    w_denum: np.ndarray,
    row_slices: list[slice],
    col_slices: list[slice],
    out: np.ndarray,
) -> np.ndarray:
    r_0, r_1, r_2, r_3 = row_slices
    c_0, c_1, c_2, c_3 = col_slices
    c1 = magnitude[r_0, c_0][pts[r_1, c_1]]
    c2 = magnitude[r_2, c_2][pts[r_3, c_3]]
    m = magnitude[pts]
    w = w_num[pts] / w_denum[pts]
    c_plus = c2 * w + c1 * (1 - w) <= m
    c1 = magnitude[r_1, c_1][pts[r_0, c_0]]
    c2 = magnitude[r_3, c_3][pts[r_2, c_2]]
    c_minus = c2 * w + c1 * (1 - w) <= m
    out[pts] = c_plus & c_minus
    return out


def _get_local_maxima(
    isobel: np.ndarray,
    jsobel: np.ndarray,
    magnitude: np.ndarray,
    eroded_mask: np.ndarray,
) -> np.ndarray:
    abs_isobel = np.abs(isobel)
    abs_jsobel = np.abs(jsobel)

    eroded_mask = eroded_mask & (magnitude > 0)

    is_horizontal = eroded_mask & (abs_isobel >= abs_jsobel)
    is_vertical = eroded_mask & (abs_isobel <= abs_jsobel)
    is_up = isobel >= 0
    is_down = isobel <= 0
    is_right = jsobel >= 0
    is_left = jsobel <= 0

    local_maxima = np.zeros(magnitude.shape, bool)

    # 0 to 45 degrees
    pts_plus = is_up & is_right
    pts_minus = is_down & is_left
    pts = (pts_plus | pts_minus) & is_horizontal
    local_maxima = _set_local_maxima(
        magnitude,
        pts,
        abs_jsobel,
        abs_isobel,
        [slice(1, None), slice(-1), slice(1, None), slice(-1)],
        [slice(None), slice(None), slice(1, None), slice(-1)],
        local_maxima,
    )

    # 45 to 90 degrees
    pts = (pts_plus | pts_minus) & is_vertical
    local_maxima = _set_local_maxima(
        magnitude,
        pts,
        abs_isobel,
        abs_jsobel,
        [slice(None), slice(None), slice(1, None), slice(-1)],
        [slice(1, None), slice(-1), slice(1, None), slice(-1)],
        local_maxima,
    )

    # 90 to 135 degrees
    pts_plus = is_down & is_right
    pts_minus = is_up & is_left
    pts = (pts_plus | pts_minus) & is_vertical
    local_maxima = _set_local_maxima(
        magnitude,
        pts,
        abs_isobel,
        abs_jsobel,
        [slice(None), slice(None), slice(-1), slice(1, None)],
        [slice(1, None), slice(-1), slice(1, None), slice(-1)],
        local_maxima,
    )

    # 135 to 180 degrees
    pts = (pts_plus | pts_minus) & is_horizontal
    local_maxima = _set_local_maxima(
        magnitude,
        pts,
        abs_jsobel,
        abs_isobel,
        [slice(-1), slice(1, None), slice(-1), slice(1, None)],
        [slice(None), slice(None), slice(1, None), slice(-1)],
        local_maxima,
    )

    return local_maxima
