import numpy as np
import pytest

from src.data.synthetic import make_stereo_scene
from src.data.real_reader import discover_stereo_inputs


def test_scene_shapes():
    s = make_stereo_scene(height=64, width=64, seed=42)
    assert s.left.shape == (64, 64)
    assert s.right.shape == (64, 64)
    assert s.depth_truth.shape == (64, 64)
    assert s.disparity_truth.shape == (64, 64)
    assert s.intrinsics.shape == (4,)
    assert s.extrinsics.shape == (4, 4)


def test_scene_deterministic():
    a = make_stereo_scene(height=64, width=64, seed=7)
    b = make_stereo_scene(height=64, width=64, seed=7)
    np.testing.assert_array_equal(a.left, b.left)
    np.testing.assert_array_equal(a.right, b.right)
    np.testing.assert_array_equal(a.depth_truth, b.depth_truth)


def test_scene_disparity_matches_depth():
    s = make_stereo_scene(height=64, width=64, seed=1)
    expected = s.baseline_m * s.intrinsics[0] / s.depth_truth
    np.testing.assert_allclose(s.disparity_truth, expected, atol=1e-3)


def test_scene_value_range():
    s = make_stereo_scene(height=64, width=64, seed=2)
    assert s.left.min() >= 0.0 and s.left.max() <= 1.0
    assert s.right.min() >= 0.0 and s.right.max() <= 1.0
    assert s.depth_truth.min() > 0.0


def test_scene_invalid_args():
    with pytest.raises(ValueError):
        make_stereo_scene(height=4, width=4)
    with pytest.raises(ValueError):
        make_stereo_scene(baseline_m=0)
    with pytest.raises(ValueError):
        make_stereo_scene(near_distance_m=10, far_distance_m=5)


def test_real_reader_dry_run_missing(tmp_path):
    m = discover_stereo_inputs(
        mastcamz_dir=tmp_path / "no_m",
        hirise_dir=tmp_path / "no_h",
    )
    assert len(m.missing_dirs) == 2
    assert m.stereo_pair_candidates == 0


def test_real_reader_handles_existing_empty(tmp_path):
    m = tmp_path / "m"
    h = tmp_path / "h"
    m.mkdir()
    h.mkdir()
    (m / "frame_left.png").write_text("dummy")
    (m / "frame_right.png").write_text("dummy")
    manifest = discover_stereo_inputs(mastcamz_dir=m, hirise_dir=h)
    assert manifest.missing_dirs == []
    assert manifest.stereo_pair_candidates == 1
