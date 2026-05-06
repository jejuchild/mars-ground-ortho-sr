"""OpenCV StereoSGBM wrapper (CPU only)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SGBMConfig:
    minDisparity: int = 0
    numDisparities: int = 64
    blockSize: int = 5
    P1: int = 80
    P2: int = 320
    disp12MaxDiff: int = 1
    uniquenessRatio: int = 10
    speckleWindowSize: int = 50
    speckleRange: int = 2

    def __post_init__(self):
        if self.numDisparities <= 0 or self.numDisparities % 16 != 0:
            raise ValueError("numDisparities must be a positive multiple of 16")
        if self.blockSize < 1 or self.blockSize % 2 == 0:
            raise ValueError("blockSize must be a positive odd integer")


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.max() <= 1.0 + 1e-6:
        a = a * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def compute_disparity(
    left: np.ndarray,
    right: np.ndarray,
    config: SGBMConfig | dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (disparity_px, valid_mask)."""
    if left.shape != right.shape:
        raise ValueError(f"left/right shape mismatch: {left.shape} vs {right.shape}")
    if left.ndim != 2:
        raise ValueError(f"expected (H, W), got {left.shape}")
    if isinstance(config, dict):
        config = SGBMConfig(**{k: config[k] for k in config if k in SGBMConfig.__annotations__})
    if config is None:
        config = SGBMConfig()

    L = _to_uint8(left)
    R = _to_uint8(right)
    matcher = cv2.StereoSGBM_create(
        minDisparity=config.minDisparity,
        numDisparities=config.numDisparities,
        blockSize=config.blockSize,
        P1=config.P1,
        P2=config.P2,
        disp12MaxDiff=config.disp12MaxDiff,
        uniquenessRatio=config.uniquenessRatio,
        speckleWindowSize=config.speckleWindowSize,
        speckleRange=config.speckleRange,
    )
    raw = matcher.compute(L, R)
    disparity = raw.astype(np.float32) / 16.0
    valid = (disparity > config.minDisparity) & (disparity < (config.minDisparity + config.numDisparities))
    disparity[~valid] = 0.0
    return disparity, valid.astype(np.bool_)
