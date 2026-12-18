"""Integration tests for exported ONNX models and FastAPI endpoints."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from proptech_hdr.api.main import app
from proptech_hdr.config import settings


def _make_sample_jpeg() -> bytes:
    img = np.zeros((160, 240, 3), dtype=np.uint8)
    img[:70, :, :] = (235, 200, 170)  # BGR bright sky
    img[70:, :, :] = (50, 65, 85)  # BGR dark interior/building
    cv2.line(img, (60, 70), (60, 155), (20, 20, 20), 3)
    cv2.line(img, (180, 70), (180, 155), (20, 20, 20), 3)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.mark.integration
def test_api_health_enhance_and_batch() -> None:
    if not settings.segformer_onnx_path.exists():
        pytest.skip("ONNX models not exported yet.")

    with TestClient(app) as client:
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        health_data = r_health.json()
        assert health_data["status"] == "ok"
        assert health_data["segformer_ready"] is True

        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "PropTech Auto-HDR Photo Studio" in r_ui.text

        jpg = _make_sample_jpeg()
        r_enh = client.post(
            "/api/v1/enhance",
            files={"file": ("sample.jpg", jpg, "image/jpeg")},
            data={
                "enable_straightening": "true",
                "enable_hdr": "true",
                "enable_sky_refinish": "true",
                "hdr_mode": "exposure_fusion",
                "return_mask": "true",
            },
        )
        assert r_enh.status_code == 200
        body = r_enh.json()
        assert body["enhanced_image_b64"].startswith("data:image/jpeg;base64,")
        assert body["mask_overlay_b64"].startswith("data:image/jpeg;base64,")
        assert body["latencies_ms"]["total_ms"] > 0

        # Multi-bracket AutoHDR endpoint (3 unsorted exposure brackets)
        r_br = client.post(
            "/api/v1/autohdr/brackets",
            files=[
                ("files", ("b1.jpg", jpg, "image/jpeg")),
                ("files", ("b2.jpg", jpg, "image/jpeg")),
                ("files", ("b3.jpg", jpg, "image/jpeg")),
            ],
            data={"fast_mode": "true"},
        )
        assert r_br.status_code == 200
        br_body = r_br.json()
        assert br_body["brackets_used"] == 3
        assert br_body["hdr_mode"] == "multi_bracket_autohdr"
        assert br_body["est_cost_usd_per_1k"] >= 0.0

        # Invalid upload must fail cleanly with 400
        r_bad = client.post(
            "/api/v1/enhance",
            files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        )
        assert r_bad.status_code == 400
