"""Fast offline unit tests for Mask-Guided Straightening."""

import cv2
import numpy as np
import pytest

from proptech_hdr.pipeline.straightening import MaskGuidedStraightener, rotate_and_crop


def _make_architectural_grid(h: int = 256, w: int = 256) -> np.ndarray:
    """Sharp upright architectural grid with strong vertical and horizontal lines."""
    img = np.full((h, w, 3), 220, dtype=np.uint8)
    # Dark vertical wall/window mullions and horizontal beams
    for x in range(32, w, 40):
        cv2.line(img, (x, 16), (x, h - 16), (40, 45, 55), 3)
    for y in range(40, h, 56):
        cv2.line(img, (16, y), (w - 16, y), (60, 65, 75), 3)
    return img


@pytest.mark.parametrize("tilt_deg", [-6.0, 5.0])
def test_straightener_recovers_synthetic_tilt_within_one_degree(tilt_deg: float) -> None:
    upright = _make_architectural_grid()
    # Apply known tilt (rotate_and_crop with -tilt_deg produces a tilt of +tilt_deg to correct)
    tilted = rotate_and_crop(upright, -tilt_deg, interpolation=cv2.INTER_LINEAR)
    structural_mask = np.ones((256, 256), dtype=bool)

    straightener = MaskGuidedStraightener(max_angle_deg=12.0, min_angle_deg=0.25)
    res = straightener.straighten(tilted, structural_mask=structural_mask)

    assert res.applied is True
    assert res.image_rgb.shape == tilted.shape
    assert res.image_rgb.dtype == np.uint8
    # Angular recovery error must be < 1.0 degree
    assert abs(res.angle_deg - tilt_deg) < 1.0
    # Zero pure-black border artifacts after auto-crop
    assert int(np.min(res.image_rgb)) > 10


def test_straightener_skips_upright_image() -> None:
    upright = _make_architectural_grid()
    straightener = MaskGuidedStraightener()
    res = straightener.straighten(upright)

    assert res.applied is False
    assert res.angle_deg == 0.0
    np.testing.assert_array_equal(res.image_rgb, upright)
