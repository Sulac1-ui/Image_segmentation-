"""Fast offline unit tests for Hybrid HDR Enhancement and telemetry."""

import numpy as np

from proptech_hdr.pipeline.hdr import (
    MaskGuidedExposureFusion,
    MultiBracketAutoHDR,
    compute_image_telemetry,
)


def _make_backlit_room(h: int = 128, w: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic backlit interior: dark shadowed room + bright window rectangle."""
    img = np.full((h, w, 3), 28, dtype=np.uint8)
    # Subtle interior texture in shadows
    rng = np.random.default_rng(42)
    img = np.clip(img.astype(np.int16) + rng.integers(-6, 7, size=img.shape), 0, 255).astype(
        np.uint8
    )
    # Bright blown-out window in center-top
    img[20:70, 40:88, :] = 246
    bright_mask = np.zeros((h, w), dtype=bool)
    bright_mask[20:70, 40:88] = True
    return img, bright_mask


def test_exposure_fusion_lifts_shadows_without_nan_or_blowout() -> None:
    img, bright_mask = _make_backlit_room()
    hdr = MaskGuidedExposureFusion()
    res = hdr.enhance(img, bright_exterior_mask=bright_mask)

    assert res.mode == "exposure_fusion"
    assert res.image_rgb.shape == img.shape
    assert res.image_rgb.dtype == np.uint8
    assert np.isfinite(res.image_rgb).all()

    # Dark room shadows should be lifted noticeably
    before_shadow_mean = float(img[~bright_mask].mean())
    after_shadow_mean = float(res.image_rgb[~bright_mask].mean())
    assert after_shadow_mean > before_shadow_mean + 10.0

    # Window highlights should NOT blow out to pure 255
    after_window_mean = float(res.image_rgb[bright_mask].mean())
    assert after_window_mean < 252.0


def test_compute_image_telemetry_keys_and_bounds() -> None:
    img, _ = _make_backlit_room()
    tel = compute_image_telemetry(img)
    for key in (
        "dynamic_range",
        "mean_luminance",
        "shadow_clip_pct",
        "highlight_clip_pct",
        "sharpness",
    ):
        assert key in tel
        assert np.isfinite(tel[key])
    assert 0.0 <= tel["shadow_clip_pct"] <= 100.0
    assert 0.0 <= tel["highlight_clip_pct"] <= 100.0


def test_multi_bracket_autohdr_sorts_and_pulls_window() -> None:
    h, w = 128, 128
    # Dark bracket: dark interior (20), crisp blue outdoor sky/view inside window (90, 140, 200)
    dark = np.full((h, w, 3), 20, dtype=np.uint8)
    dark[20:70, 40:88] = [90, 140, 200]
    # Mid bracket: decent interior (95), bright window (225)
    mid = np.full((h, w, 3), 95, dtype=np.uint8)
    mid[20:70, 40:88] = [225, 230, 235]
    # Overexposed bracket: bright interior (165), blown-out white window (255)
    bright = np.full((h, w, 3), 165, dtype=np.uint8)
    bright[20:70, 40:88] = 255

    win_prob = np.zeros((h, w), dtype=np.float32)
    win_prob[20:70, 40:88] = 1.0

    # Pass intentionally unsorted [bright, dark, mid] to verify auto-sorting
    merger = MultiBracketAutoHDR(align=False)
    res, window_pulled = merger.merge([bright, dark, mid], window_prob=win_prob)

    assert window_pulled is True
    assert res.mode == "multi_bracket_autohdr"
    assert res.image_rgb.shape == (h, w, 3)
    assert res.image_rgb.dtype == np.uint8
    # Window pull should recover outdoor blue detail (lower luminance than blown-out 255)
    assert float(res.image_rgb[30:60, 50:80].mean()) < 190.0
    # Interior should stay well-exposed (brighter than dark bracket)
    assert float(res.image_rgb[90:120, 10:40].mean()) > 60.0
