"""World point cloud → bird's-eye-view (BEV) ortho grid."""
from __future__ import annotations

import numpy as np


def world_to_bev(
    world_xyz: np.ndarray,
    valid_mask: np.ndarray,
    intensity: np.ndarray | None = None,
    cm_per_px: float = 5.0,
    bev_extent_m: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (H, W, 3) world xyz → (Hb, Wb) BEV grid + (Hb, Wb) coverage mask.

    Convention: BEV plane uses (X, Z) of world frame (Y is up). Grid origin
    at (0, 0). bev_extent_m × bev_extent_m square centered at origin.
    """
    if world_xyz.shape[-1] != 3:
        raise ValueError("world_xyz must be (..., 3)")
    if cm_per_px <= 0 or bev_extent_m <= 0:
        raise ValueError("cm_per_px and bev_extent_m must be positive")
    flat_xyz = world_xyz.reshape(-1, 3)
    flat_valid = valid_mask.reshape(-1).astype(bool)
    if intensity is not None:
        flat_intensity = np.asarray(intensity, dtype=np.float32).reshape(-1)
    else:
        flat_intensity = np.ones(flat_xyz.shape[0], dtype=np.float32)

    pts = flat_xyz[flat_valid]
    intens = flat_intensity[flat_valid]
    if pts.shape[0] == 0:
        size = max(2, int(round(bev_extent_m * 100.0 / cm_per_px)))
        return np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.bool_)

    px_per_m = 100.0 / cm_per_px
    half_extent_px = int(round(bev_extent_m * px_per_m / 2.0))
    size = 2 * half_extent_px

    col = np.round(pts[:, 0] * px_per_m + half_extent_px).astype(np.int64)
    row = np.round(pts[:, 2] * px_per_m + half_extent_px).astype(np.int64)
    in_bounds = (col >= 0) & (col < size) & (row >= 0) & (row < size)
    col = col[in_bounds]
    row = row[in_bounds]
    intens = intens[in_bounds]

    bev = np.zeros((size, size), dtype=np.float32)
    counts = np.zeros((size, size), dtype=np.int32)
    np.add.at(bev, (row, col), intens)
    np.add.at(counts, (row, col), 1)
    coverage = counts > 0
    avg = np.where(coverage, bev / np.where(counts > 0, counts, 1), 0.0).astype(np.float32)
    return avg, coverage


def bev_zone_masks(
    bev_size: int,
    cm_per_px: float,
    bev_extent_m: float,
    zone_cutoffs_m: tuple[float, float],
) -> dict:
    """Distance-from-origin masks for near/mid/far zones in the BEV grid."""
    near, mid = zone_cutoffs_m
    px_per_m = 100.0 / cm_per_px
    half = bev_extent_m / 2.0
    yy, xx = np.mgrid[0:bev_size, 0:bev_size].astype(np.float32)
    x_m = (xx / px_per_m) - half
    z_m = (yy / px_per_m) - half
    dist = np.sqrt(x_m * x_m + z_m * z_m)
    return {
        "near": dist <= near,
        "mid":  (dist > near) & (dist <= mid),
        "far":  dist > mid,
        "distance_m": dist,
    }
