import numpy as np
import pytest

from src.data.synthetic import make_stereo_scene
from src.geometry.camera import Intrinsics, KnownPoseProvider, try_load_spice_pose
from src.geometry.backproject import (
    disparity_to_depth,
    pixels_to_camera_xyz,
    camera_to_world,
    disparity_to_world,
)
from src.geometry.ortho import world_to_bev, bev_zone_masks


def test_intrinsics_from_array():
    K = Intrinsics.from_array([600, 600, 128, 128])
    assert K.fx == 600 and K.cx == 128


def test_intrinsics_invalid_shape():
    with pytest.raises(ValueError):
        Intrinsics.from_array([600, 600, 128])


def test_known_pose_provider_returns_extrinsics():
    ex = np.eye(4)
    p = KnownPoseProvider(ex)
    np.testing.assert_array_equal(p.rover_to_world(), ex)


def test_spice_pose_stub_raises():
    with pytest.raises(NotImplementedError):
        try_load_spice_pose()


def test_disparity_to_depth_inverse():
    disp = np.full((4, 4), 60.0, dtype=np.float32)
    depth = disparity_to_depth(disp, focal_px=600.0, baseline_m=0.242)
    np.testing.assert_allclose(depth, 600.0 * 0.242 / 60.0, atol=1e-3)


def test_disparity_zero_handled():
    disp = np.zeros((4, 4), dtype=np.float32)
    depth = disparity_to_depth(disp, focal_px=600.0, baseline_m=0.242)
    assert depth.shape == (4, 4)
    assert np.isfinite(depth).all()
    assert (depth == 0).all()


def test_pixels_to_camera_xyz_shape():
    depth = np.full((8, 8), 5.0, dtype=np.float32)
    K = Intrinsics(fx=600, fy=600, cx=4, cy=4)
    xyz = pixels_to_camera_xyz(depth, K)
    assert xyz.shape == (8, 8, 3)
    np.testing.assert_allclose(xyz[..., 2], 5.0, atol=1e-5)


def test_camera_to_world_identity():
    xyz = np.random.default_rng(0).uniform(0, 10, size=(4, 4, 3)).astype(np.float32)
    out = camera_to_world(xyz, np.eye(4))
    np.testing.assert_allclose(out, xyz, atol=1e-5)


def test_disparity_to_world_planar():
    s = make_stereo_scene(height=64, width=64, seed=11)
    K = Intrinsics.from_array(s.intrinsics)
    valid = s.disparity_truth > 1e-3
    world, _ = disparity_to_world(s.disparity_truth, K, s.extrinsics, s.baseline_m, valid_mask=valid)
    assert world.shape == (64, 64, 3)
    z = world[..., 2][valid]
    np.testing.assert_allclose(z, s.depth_truth[valid], rtol=1e-3, atol=1e-3)


def test_world_to_bev_shape_and_coverage():
    H = W = 32
    world = np.zeros((H, W, 3), dtype=np.float32)
    world[..., 0] = np.linspace(-2, 2, W)[None, :]
    world[..., 2] = np.linspace(-2, 2, H)[:, None]
    valid = np.ones((H, W), dtype=bool)
    bev, cov = world_to_bev(world, valid, cm_per_px=10, bev_extent_m=8)
    assert bev.shape == cov.shape
    assert cov.sum() > 0


def test_world_to_bev_empty_input():
    H = W = 8
    world = np.zeros((H, W, 3), dtype=np.float32)
    valid = np.zeros((H, W), dtype=bool)
    bev, cov = world_to_bev(world, valid, cm_per_px=5, bev_extent_m=10)
    assert bev.shape == cov.shape
    assert cov.sum() == 0


def test_bev_zone_masks():
    masks = bev_zone_masks(bev_size=200, cm_per_px=5, bev_extent_m=10, zone_cutoffs_m=(2.0, 4.0))
    assert masks["near"].sum() > 0
    assert masks["mid"].sum() > 0
    overlap = (masks["near"] & masks["mid"]).sum()
    assert overlap == 0
