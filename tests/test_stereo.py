import numpy as np
import pytest

from src.data.synthetic import make_stereo_scene
from src.stereo.sgbm import SGBMConfig, compute_disparity


def test_disparity_shape_and_dtype():
    s = make_stereo_scene(height=128, width=128, seed=0)
    disp, valid = compute_disparity(s.left, s.right)
    assert disp.shape == (128, 128)
    assert valid.shape == (128, 128)
    assert disp.dtype == np.float32
    assert valid.dtype == np.bool_


def test_disparity_deterministic():
    s = make_stereo_scene(height=128, width=128, seed=3)
    d1, v1 = compute_disparity(s.left, s.right)
    d2, v2 = compute_disparity(s.left, s.right)
    np.testing.assert_array_equal(d1, d2)
    np.testing.assert_array_equal(v1, v2)


def test_disparity_coverage_nonzero():
    s = make_stereo_scene(height=128, width=128, seed=4)
    _, valid = compute_disparity(s.left, s.right)
    coverage = float(valid.mean())
    assert coverage > 0.2, f"SGBM valid coverage too low: {coverage:.3f}"


def test_disparity_correlates_with_truth():
    s = make_stereo_scene(height=128, width=128, seed=5)
    disp, valid = compute_disparity(s.left, s.right)
    if valid.sum() < 50:
        pytest.skip("insufficient valid pixels")
    pred = disp[valid]
    truth = s.disparity_truth[valid]
    corr = float(np.corrcoef(pred, truth)[0, 1])
    assert corr > 0.5, f"SGBM disparity correlation with truth too low: {corr:.3f}"


def test_sgbm_config_invalid():
    with pytest.raises(ValueError):
        SGBMConfig(numDisparities=15)
    with pytest.raises(ValueError):
        SGBMConfig(blockSize=4)


def test_compute_disparity_shape_mismatch_raises():
    a = np.zeros((10, 10), dtype=np.float32)
    b = np.zeros((10, 12), dtype=np.float32)
    with pytest.raises(ValueError):
        compute_disparity(a, b)
