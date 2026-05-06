"""HiRISE patch overlay onto BEV grid + side-by-side composite (numpy arrays)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom


def upsample_hirise_to_bev(
    hirise: np.ndarray,
    hirise_gsd_m_per_px: float,
    bev_cm_per_px: float,
    target_size: int,
) -> np.ndarray:
    """Resample HiRISE patch to match BEV grid resolution + size."""
    if hirise.ndim not in (2, 3):
        raise ValueError(f"hirise must be (H, W) or (H, W, C), got {hirise.shape}")
    if hirise_gsd_m_per_px <= 0 or bev_cm_per_px <= 0 or target_size <= 0:
        raise ValueError("positive values required")
    bev_m_per_px = bev_cm_per_px / 100.0
    ratio = hirise_gsd_m_per_px / bev_m_per_px
    if hirise.ndim == 2:
        upsampled = zoom(hirise, ratio, order=1)
    else:
        upsampled = np.stack([zoom(hirise[..., c], ratio, order=1) for c in range(hirise.shape[-1])], axis=-1)
    out = np.zeros((target_size, target_size) + ((hirise.shape[-1],) if hirise.ndim == 3 else ()), dtype=np.float32)
    h = min(upsampled.shape[0], target_size)
    w = min(upsampled.shape[1], target_size)
    if hirise.ndim == 2:
        out[:h, :w] = upsampled[:h, :w]
    else:
        out[:h, :w, :] = upsampled[:h, :w, :]
    return out.astype(np.float32)


def side_by_side(bev: np.ndarray, hirise_resampled: np.ndarray) -> np.ndarray:
    """Stack BEV (left) and HiRISE (right) horizontally for visual comparison."""
    if bev.shape[:2] != hirise_resampled.shape[:2]:
        raise ValueError(
            f"BEV {bev.shape} and HiRISE {hirise_resampled.shape} spatial size mismatch"
        )
    if bev.ndim == 2:
        b = bev.astype(np.float32)
    else:
        b = bev.astype(np.float32)
    if hirise_resampled.ndim == 2:
        h = hirise_resampled.astype(np.float32)
    else:
        h = hirise_resampled.astype(np.float32)
    return np.concatenate([b, h], axis=1)
