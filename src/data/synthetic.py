"""Deterministic synthetic Mastcam-Z stereo scene with known depth.

Generates a rectified stereo pair where each pixel's depth is determined by
distance from a synthetic ground plane + Gaussian-bump terrain. The right image
is the left shifted by per-pixel disparity = baseline * focal / depth, then
sampled to integer pixels with sub-pixel interpolation.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class StereoScene:
    left: np.ndarray            # (H, W) float32 grayscale [0, 1]
    right: np.ndarray           # (H, W) float32 grayscale [0, 1]
    depth_truth: np.ndarray     # (H, W) float32 m
    disparity_truth: np.ndarray # (H, W) float32 px
    intrinsics: np.ndarray      # (4,) fx, fy, cx, cy
    extrinsics: np.ndarray      # (4, 4) rover→world (identity by default)
    baseline_m: float
    hirise_patch: np.ndarray    # (Hh, Wh) mock orbital reference at 25 cm/px


def _terrain_depth(H: int, W: int, near: float, far: float, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = near + (far - near) * (yy / max(H - 1, 1))  # foreground (top of image) = near, far away = bottom (typical pinhole flip)
    bumps = np.zeros((H, W), dtype=np.float32)
    n_bumps = 5
    for _ in range(n_bumps):
        cx = rng.integers(0, W)
        cy = rng.integers(0, H)
        amp = rng.uniform(-0.5, 0.5)
        sigma = rng.uniform(W / 12, W / 5)
        bumps += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))
    return np.clip(base + bumps, max(0.5, near * 0.5), far * 1.2).astype(np.float32)


def _texture(H: int, W: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = 0.4 + 0.3 * np.sin(2 * np.pi * xx / 18.0) * np.cos(2 * np.pi * yy / 22.0)
    base += 0.1 * np.sin(2 * np.pi * (xx + yy) / 9.0)
    base += rng.normal(0.0, 0.02, size=(H, W)).astype(np.float32)
    return np.clip(base, 0.0, 1.0).astype(np.float32)


def make_stereo_scene(
    height: int = 256,
    width: int = 256,
    baseline_m: float = 0.242,
    focal_px: float = 600.0,
    near_distance_m: float = 1.5,
    far_distance_m: float = 30.0,
    seed: int = 42,
) -> StereoScene:
    if height < 16 or width < 16:
        raise ValueError("height/width must be >= 16")
    if baseline_m <= 0 or focal_px <= 0:
        raise ValueError("baseline_m and focal_px must be positive")
    if near_distance_m <= 0 or far_distance_m <= near_distance_m:
        raise ValueError("0 < near_distance_m < far_distance_m required")
    rng = np.random.default_rng(seed)

    depth = _terrain_depth(height, width, near_distance_m, far_distance_m, rng)
    disparity = (baseline_m * focal_px / depth).astype(np.float32)

    left = _texture(height, width, rng)
    right = np.zeros_like(left)
    yy, xx = np.mgrid[0:height, 0:width]
    # OpenCV convention: disparity = x_left - x_right, so right[y, x] = left[y, x + disparity]
    src_x = xx + disparity
    x0 = np.floor(src_x).astype(np.int64)
    x1 = x0 + 1
    w1 = src_x - x0
    w0 = 1.0 - w1
    valid = (x0 >= 0) & (x1 < width)
    sampled = np.zeros_like(left)
    flat_yy = yy[valid]
    sampled[valid] = w0[valid] * left[flat_yy, x0[valid]] + w1[valid] * left[flat_yy, x1[valid]]
    sampled[~valid] = 0.0
    right = sampled.astype(np.float32)

    intrinsics = np.array([focal_px, focal_px, width / 2.0, height / 2.0], dtype=np.float32)
    extrinsics = np.eye(4, dtype=np.float32)

    Hh = max(8, int(round(far_distance_m / 0.25 / 2)))
    Wh = max(8, Hh)
    hirise_patch = (rng.uniform(0.2, 0.6, size=(Hh, Wh)).astype(np.float32))

    return StereoScene(
        left=left.astype(np.float32),
        right=right.astype(np.float32),
        depth_truth=depth,
        disparity_truth=disparity,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        baseline_m=float(baseline_m),
        hirise_patch=hirise_patch,
    )
