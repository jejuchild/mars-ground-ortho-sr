"""Pixel + disparity → camera xyz → world xyz."""
from __future__ import annotations

import numpy as np

from .camera import Intrinsics


def disparity_to_depth(disparity: np.ndarray, focal_px: float, baseline_m: float, valid_mask: np.ndarray | None = None) -> np.ndarray:
    if disparity.ndim != 2:
        raise ValueError("disparity must be (H, W)")
    if focal_px <= 0 or baseline_m <= 0:
        raise ValueError("focal_px and baseline_m must be positive")
    safe = np.where(disparity > 1e-6, disparity, np.nan).astype(np.float64)
    depth = (focal_px * baseline_m) / safe
    depth = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
    if valid_mask is not None:
        depth = np.where(valid_mask, depth, 0.0).astype(np.float32)
    return depth


def pixels_to_camera_xyz(depth: np.ndarray, intrinsics: Intrinsics) -> np.ndarray:
    """Returns (H, W, 3) camera-frame xyz where +z is forward."""
    if depth.ndim != 2:
        raise ValueError("depth must be (H, W)")
    H, W = depth.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    z = depth.astype(np.float64)
    x = (xx - intrinsics.cx) * z / intrinsics.fx
    y = (yy - intrinsics.cy) * z / intrinsics.fy
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def camera_to_world(xyz_cam: np.ndarray, extrinsics_4x4: np.ndarray) -> np.ndarray:
    """Apply 4x4 rigid transform (camera→world) to per-pixel xyz."""
    if xyz_cam.ndim != 3 or xyz_cam.shape[-1] != 3:
        raise ValueError(f"xyz_cam must be (H, W, 3), got {xyz_cam.shape}")
    ex = np.asarray(extrinsics_4x4, dtype=np.float64)
    if ex.shape != (4, 4):
        raise ValueError("extrinsics must be (4, 4)")
    H, W, _ = xyz_cam.shape
    flat = xyz_cam.reshape(-1, 3).astype(np.float64)
    homog = np.concatenate([flat, np.ones((flat.shape[0], 1))], axis=1)
    transformed = (ex @ homog.T).T[:, :3]
    return transformed.reshape(H, W, 3).astype(np.float32)


def disparity_to_world(
    disparity: np.ndarray,
    intrinsics: Intrinsics,
    extrinsics_4x4: np.ndarray,
    baseline_m: float,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    depth = disparity_to_depth(disparity, intrinsics.fx, baseline_m, valid_mask)
    cam_xyz = pixels_to_camera_xyz(depth, intrinsics)
    world_xyz = camera_to_world(cam_xyz, extrinsics_4x4)
    if valid_mask is None:
        valid_mask = depth > 0
    return world_xyz, np.asarray(valid_mask, dtype=np.bool_)
