"""Fast offline unit tests for SegFormer pre/post-processing contracts."""

import numpy as np
import pytest

from proptech_hdr.pipeline.segmentation import (
    ADE20K_BUILDING,
    ADE20K_SKY,
    ADE20K_WALL,
    ADE20K_WINDOWPANE,
    postprocess_segformer_logits,
    preprocess_for_segformer,
)


def test_preprocess_for_segformer_shape_and_dtype() -> None:
    img = np.full((120, 160, 3), 128, dtype=np.uint8)
    tensor = preprocess_for_segformer(img, input_size=512)

    assert tensor.shape == (1, 3, 512, 512)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()


def test_preprocess_rejects_non_rgb() -> None:
    gray = np.zeros((64, 64), dtype=np.uint8)
    with pytest.raises(ValueError, match="Expected RGB"):
        preprocess_for_segformer(gray)


def test_postprocess_segformer_class_grouping_and_sky_prob() -> None:
    h, w = 80, 100
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    # Synthetic logits (1, 150, 20, 25): top half sky, bottom-left wall, bottom-right window
    logits = np.full((1, 150, 20, 25), -5.0, dtype=np.float32)
    logits[0, ADE20K_SKY, :10, :] = 6.0
    logits[0, ADE20K_WALL, 10:, :12] = 6.0
    logits[0, ADE20K_WINDOWPANE, 10:, 12:] = 6.0
    logits[0, ADE20K_BUILDING, 15:, :6] = 8.0

    result = postprocess_segformer_logits(logits, img, latency_ms=12.5)

    assert result.class_map.shape == (h, w)
    assert result.class_map.dtype == np.uint8
    assert result.sky_prob.shape == (h, w)
    assert result.sky_prob.dtype == np.float32
    assert float(result.sky_prob.min()) >= 0.0
    assert float(result.sky_prob.max()) <= 1.0
    assert result.overlay_rgb.shape == (h, w, 3)
    assert result.overlay_rgb.dtype == np.uint8

    # Top half should be sky, bottom half structural
    assert result.masks["sky"][:35, :].all()
    assert not result.masks["sky"][45:, :].any()
    assert result.masks["structural"][45:, :].all()
    assert result.masks["bright_exterior"][:35, :].all()
    assert result.masks["bright_exterior"][45:, 55:].all()
