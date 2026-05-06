import numpy as np
import pytest

from src.data.synthetic import make_stereo_scene
from src.geometry.camera import Intrinsics
from src.geometry.backproject import disparity_to_world
from src.eval.metrics import per_zone_rmse_3d, bev_coverage_in_zone, effective_gsd_cm_per_px


def test_per_zone_rmse_perfect():
    s = make_stereo_scene(height=64, width=64, seed=1)
    K = Intrinsics.from_array(s.intrinsics)
    valid = s.disparity_truth > 1e-3
    world, _ = disparity_to_world(s.disparity_truth, K, s.extrinsics, s.baseline_m, valid_mask=valid)
    res = per_zone_rmse_3d(world, s.depth_truth, valid, zone_cutoffs_m=(5.0, 20.0))
    for zone in ("near", "mid", "far", "all"):
        assert zone in res
    assert res["all"]["rmse_m"] < 0.01


def test_per_zone_rmse_empty_zone():
    H = W = 32
    world = np.zeros((H, W, 3), dtype=np.float32)
    depth = np.zeros((H, W), dtype=np.float32)
    valid = np.zeros((H, W), dtype=bool)
    res = per_zone_rmse_3d(world, depth, valid)
    assert res["near"]["n_pixels"] == 0
    assert np.isnan(res["near"]["rmse_m"])


def test_bev_coverage_in_zone():
    cov = np.zeros((10, 10), dtype=bool)
    cov[2:5, 2:5] = True
    zone = np.zeros_like(cov)
    zone[0:6, 0:6] = True
    score = bev_coverage_in_zone(cov, zone)
    assert score == 9.0 / 36.0


def test_bev_coverage_empty_zone():
    cov = np.zeros((4, 4), dtype=bool)
    zone = np.zeros_like(cov)
    assert bev_coverage_in_zone(cov, zone) == 0.0


def test_effective_gsd_increases_with_distance():
    g1 = effective_gsd_cm_per_px(zone_distance_m=2.0, focal_px=600)
    g2 = effective_gsd_cm_per_px(zone_distance_m=10.0, focal_px=600)
    assert g1 < g2
    assert g1 > 0


def test_per_zone_rmse_shape_mismatch():
    world = np.zeros((4, 4, 3), dtype=np.float32)
    bad = np.zeros((4, 5), dtype=np.float32)
    with pytest.raises(ValueError):
        per_zone_rmse_3d(world, bad, np.ones((4, 5), dtype=bool))
