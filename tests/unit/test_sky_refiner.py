"""Fast offline unit tests for Guided-Filter matting and Authentic Sky Refinishing."""

import numpy as np

from proptech_hdr.pipeline.sky_refiner import (
    AuthenticSkyRefiner,
    guided_filter_rgb,
    refine_sky_matte,
)


def _make_exterior_scene(h: int = 128, w: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic exterior scene: bright cloudy sky (top half) + dark brick house (bottom)."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Top half: bright slightly washed-out sky with gentle cloud gradient
    y_grid = np.linspace(0, 1, h // 2)[:, None]
    x_grid = np.linspace(0, 2 * np.pi, w)[None, :]
    cloud = (12.0 * np.sin(x_grid) * np.cos(y_grid * np.pi)).astype(np.float32)
    img[: h // 2, :, 0] = np.clip(185 + cloud, 0, 255).astype(np.uint8)
    img[: h // 2, :, 1] = np.clip(210 + cloud, 0, 255).astype(np.uint8)
    img[: h // 2, :, 2] = np.clip(242 + cloud, 0, 255).astype(np.uint8)

    # Bottom half: warm dark building facade
    img[h // 2 :, :, 0] = 95
    img[h // 2 :, :, 1] = 72
    img[h // 2 :, :, 2] = 60

    # Coarse blurry sky probability (simulating upsampled 128x128 SegFormer logits)
    raw_sky = np.zeros((h, w), dtype=np.float32)
    raw_sky[: h // 2, :] = 1.0
    return img, raw_sky


def test_guided_filter_rgb_bounds_and_edge_alignment() -> None:
    img, raw_sky = _make_exterior_scene()
    # Blur raw sky across the roofline boundary to simulate coarse logits
    coarse = np.clip(raw_sky.copy(), 0.0, 1.0)
    coarse[60:68, :] = 0.5

    matte = guided_filter_rgb(img, coarse, radius=8, eps=1e-3)

    assert matte.shape == (128, 128)
    assert matte.dtype == np.float32
    assert np.isfinite(matte).all()
    assert float(matte.min()) >= 0.0
    assert float(matte.max()) <= 1.0
    # Guided filter should snap sharply to the roofline edge
    assert float(matte[20, 64]) > 0.9
    assert float(matte[100, 64]) < 0.05


def test_sky_refiner_zero_building_spill_and_enhances_sky() -> None:
    img, raw_sky = _make_exterior_scene()
    refiner = AuthenticSkyRefiner(radius=8, eps=1e-3)
    res = refiner.refine(img, raw_sky)

    assert res.applied is True
    assert res.image_rgb.shape == img.shape
    assert res.image_rgb.dtype == np.uint8
    assert res.sky_coverage_pct > 40.0

    # Strict invariant: definite building interior far below roofline must have ZERO pixel spill
    building_slice = slice(85, 128)
    np.testing.assert_array_equal(res.image_rgb[building_slice], img[building_slice])

    # Sky region should actually be modified (enhanced cloud contrast/highlight recovery)
    sky_slice = slice(0, 50)
    assert not np.array_equal(res.image_rgb[sky_slice], img[sky_slice])


def test_sky_refiner_skips_pure_interior_scene() -> None:
    img = np.full((64, 64, 3), 110, dtype=np.uint8)
    empty_sky = np.zeros((64, 64), dtype=np.float32)

    refiner = AuthenticSkyRefiner()
    res = refiner.refine(img, empty_sky)

    assert res.applied is False
    assert res.sky_coverage_pct == 0.0
    np.testing.assert_array_equal(res.image_rgb, img)


def test_refine_sky_matte_zeros_noise() -> None:
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    tiny_noise = np.full((64, 64), 0.01, dtype=np.float32)
    matte = refine_sky_matte(img, tiny_noise)
    assert float(matte.max()) == 0.0
