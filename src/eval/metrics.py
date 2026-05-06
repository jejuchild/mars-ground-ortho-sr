"""Per-zone (near / mid / far) BEV reconstruction metrics."""
from __future__ import annotations

import numpy as np


def per_zone_rmse_3d(
    world_xyz: np.ndarray,
    depth_truth: np.ndarray,
    valid_mask: np.ndarray,
    zone_cutoffs_m: tuple[float, float] = (5.0, 20.0),
) -> dict:
    """RMSE between estimated world Z and ground-truth depth, split by zone.

    Note: in pinhole + identity extrinsics, world Z is camera-frame depth.
    """
    if world_xyz.shape[:-1] != depth_truth.shape:
        raise ValueError("world_xyz and depth_truth spatial shapes must match")
    if valid_mask.shape != depth_truth.shape:
        raise ValueError("valid_mask and depth_truth shapes must match")

    z_pred = world_xyz[..., 2].astype(np.float64)
    z_truth = depth_truth.astype(np.float64)
    near, mid = zone_cutoffs_m
    out = {"zone_cutoffs_m": list(zone_cutoffs_m)}

    for zone_name, zone_sel in (
        ("near", (z_truth <= near)),
        ("mid", (z_truth > near) & (z_truth <= mid)),
        ("far", (z_truth > mid)),
        ("all", np.ones_like(z_truth, dtype=bool)),
    ):
        sel = zone_sel & valid_mask
        n = int(sel.sum())
        if n == 0:
            out[zone_name] = {"n_pixels": 0, "rmse_m": float("nan"), "coverage": 0.0}
            continue
        rmse = float(np.sqrt(((z_pred[sel] - z_truth[sel]) ** 2).mean()))
        zone_total = int(zone_sel.sum())
        coverage = float(n / max(zone_total, 1))
        out[zone_name] = {"n_pixels": n, "rmse_m": rmse, "coverage": coverage}
    return out


def bev_coverage_in_zone(
    bev_coverage: np.ndarray,
    zone_mask_in_bev: np.ndarray,
) -> float:
    if bev_coverage.shape != zone_mask_in_bev.shape:
        raise ValueError("bev_coverage and zone_mask_in_bev shapes must match")
    total = int(zone_mask_in_bev.sum())
    if total == 0:
        return 0.0
    covered = int((bev_coverage & zone_mask_in_bev).sum())
    return float(covered / total)


def effective_gsd_cm_per_px(zone_distance_m: float, focal_px: float) -> float:
    """Approximate effective ground-projected pixel size at given camera distance."""
    if focal_px <= 0:
        raise ValueError("focal_px must be positive")
    return float(100.0 * zone_distance_m / focal_px)
