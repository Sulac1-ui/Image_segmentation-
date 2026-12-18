"""Fast offline unit tests for distance-transform point tracking and overlay drawing."""

import numpy as np

from proptech_hdr.pipeline.point_sam import draw_anchor_points, sample_anchor_points


def test_sample_anchor_points_lands_inside_fg_and_outside_bg() -> None:
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[20:70, 30:100] = 0.95

    prompt = sample_anchor_points(prob, max_pos=2, max_neg=2)
    assert prompt is not None
    pos = prompt.coords[prompt.labels == 1]
    neg = prompt.coords[prompt.labels == 0]
    assert len(pos) >= 1
    assert len(neg) >= 1

    # Every positive anchor must land strictly inside the foreground mask
    for x, y in pos:
        assert prob[int(y), int(x)] >= 0.5
    # Every negative anchor must land strictly in definite background
    for x, y in neg:
        assert prob[int(y), int(x)] < 0.05


def test_sample_anchor_points_skips_tiny_region() -> None:
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[0:2, 0:2] = 1.0
    assert sample_anchor_points(prob) is None


def test_draw_anchor_points_preserves_shape() -> None:
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[20:70, 30:100] = 0.95
    prompt = sample_anchor_points(prob)
    assert prompt is not None
    out = draw_anchor_points(img, [prompt])
    assert out.shape == img.shape
    assert int(out.sum()) > 0
