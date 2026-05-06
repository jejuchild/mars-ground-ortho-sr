import numpy as np
import pytest

from src.overlay.hirise import upsample_hirise_to_bev, side_by_side


def test_upsample_hirise_shape():
    hi = np.random.default_rng(0).uniform(0.2, 0.6, size=(40, 40)).astype(np.float32)
    out = upsample_hirise_to_bev(hi, hirise_gsd_m_per_px=0.25, bev_cm_per_px=5, target_size=200)
    assert out.shape == (200, 200)


def test_upsample_invalid_args():
    hi = np.zeros((10, 10), dtype=np.float32)
    with pytest.raises(ValueError):
        upsample_hirise_to_bev(hi, hirise_gsd_m_per_px=0, bev_cm_per_px=5, target_size=10)
    with pytest.raises(ValueError):
        upsample_hirise_to_bev(np.zeros((1,)), hirise_gsd_m_per_px=0.25, bev_cm_per_px=5, target_size=10)


def test_side_by_side_shape():
    bev = np.zeros((100, 100), dtype=np.float32)
    hi = np.ones((100, 100), dtype=np.float32)
    out = side_by_side(bev, hi)
    assert out.shape == (100, 200)


def test_side_by_side_size_mismatch_raises():
    a = np.zeros((10, 10), dtype=np.float32)
    b = np.zeros((10, 12), dtype=np.float32)
    with pytest.raises(ValueError):
        side_by_side(a, b)
