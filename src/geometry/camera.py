"""Pinhole camera intrinsics + extrinsics + KnownPoseProvider stub."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_array(cls, arr) -> "Intrinsics":
        a = np.asarray(arr, dtype=np.float64)
        if a.shape != (4,):
            raise ValueError(f"intrinsics array must be (4,), got {a.shape}")
        return cls(fx=float(a[0]), fy=float(a[1]), cx=float(a[2]), cy=float(a[3]))

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]], dtype=np.float64)


class KnownPoseProvider:
    """Phase 0 pose provider: caller supplies (4, 4) extrinsic directly.

    Phase 1 follow-up: SpicePoseProvider that loads m2020_coregister.tm via
    spiceypy and converts (sclk, rover frame) → world. Same interface.
    """
    def __init__(self, extrinsics_4x4):
        ex = np.asarray(extrinsics_4x4, dtype=np.float64)
        if ex.shape != (4, 4):
            raise ValueError(f"extrinsics must be (4, 4), got {ex.shape}")
        self.extrinsics = ex

    def rover_to_world(self) -> np.ndarray:
        return self.extrinsics


def try_load_spice_pose(*args, **kwargs):
    """Phase 1 stub.

    Real implementation: spiceypy.furnsh + spkpos + sxform → 4x4 extrinsics.
    Phase 0 raises if called — Carson follow-up wires this.
    """
    raise NotImplementedError("SpicePoseProvider is Phase 1 follow-up; Phase 0 uses KnownPoseProvider.")
