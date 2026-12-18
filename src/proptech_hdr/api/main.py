"""FastAPI inference server and built-in interactive Auto-HDR Studio UI."""

from __future__ import annotations

import base64
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from proptech_hdr.config import settings
from proptech_hdr.pipeline.orchestrator import PhotoStudioPipeline

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_pipeline: PhotoStudioPipeline | None = None


def get_pipeline() -> PhotoStudioPipeline:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    return _pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _pipeline
    if settings.segformer_onnx_path.exists():
        _pipeline = PhotoStudioPipeline(settings)
    yield
    _pipeline = None


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)


class EnhanceResponse(BaseModel):
    enhanced_image_b64: str
    mask_overlay_b64: str | None = None
    angle_corrected_deg: float
    sky_coverage_pct: float
    sky_refined: bool
    hdr_mode: str
    window_pulled: bool = False
    brackets_used: int = 1
    est_cost_usd_per_1k: float = 0.0
    latencies_ms: dict[str, float]
    before_telemetry: dict[str, float]
    after_telemetry: dict[str, float]


def _decode_upload(raw_bytes: bytes) -> np.ndarray:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB limit.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image format.")
    h, w = bgr.shape[:2]
    if (h * w) / 1e6 > settings.max_image_megapixels:
        raise HTTPException(status_code=413, detail="Image exceeds max megapixel limit.")
    # Cap working long edge at 2048px (crisp 4K detail for 4x zoom, ~4x faster on 12MP phone shots)
    if max(h, w) > 2048:
        scale = 2048.0 / max(h, w)
        bgr = cv2.resize(
            bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA
        )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _encode_jpeg_b64(image_rgb: np.ndarray, quality: int = 92) -> str:
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output image.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@app.get("/", response_class=HTMLResponse)
def studio_ui() -> HTMLResponse:
    return HTMLResponse(content=STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/api/v1/health")
def health() -> dict[str, object]:
    ready = _pipeline is not None
    return {
        "status": "ok" if ready else "models_missing",
        "version": settings.app_version,
        "segformer_ready": ready,
        "segformer_backend": _pipeline.segmenter.backend if _pipeline else "none",
        "zerodce_ready": bool(_pipeline and _pipeline.neural_hdr is not None),
        "providers": settings.onnx_providers,
    }


@app.get("/api/v1/benchmarks")
def benchmarks() -> dict[str, object]:
    path = settings.benchmarks_report_path
    if not path.exists():
        return {"status": "not_run", "message": "Run scripts/run_benchmarks.py to generate."}
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/v1/enhance", response_model=EnhanceResponse)
async def enhance_image(
    file: Annotated[UploadFile, File(...)],
    enable_straightening: Annotated[bool, Form()] = True,
    enable_hdr: Annotated[bool, Form()] = True,
    enable_sky_refinish: Annotated[bool, Form()] = True,
    hdr_mode: Annotated[Literal["exposure_fusion", "neural_zerodce"], Form()] = "exposure_fusion",
    fast_mode: Annotated[bool, Form()] = True,
    enable_point_sam: Annotated[bool, Form()] = False,
    return_mask: Annotated[bool, Form()] = True,
) -> EnhanceResponse:
    pipeline = get_pipeline()
    img_rgb = _decode_upload(await file.read())
    res = pipeline.run(
        img_rgb,
        enable_straightening=enable_straightening,
        enable_hdr=enable_hdr,
        enable_sky_refinish=enable_sky_refinish,
        hdr_mode=hdr_mode,
        fast_mode=fast_mode,
        enable_point_sam=enable_point_sam,
    )
    return EnhanceResponse(
        enhanced_image_b64=_encode_jpeg_b64(res.enhanced_rgb),
        mask_overlay_b64=_encode_jpeg_b64(res.mask_overlay_rgb, 85) if return_mask else None,
        angle_corrected_deg=res.angle_corrected_deg,
        sky_coverage_pct=res.sky_coverage_pct,
        sky_refined=res.sky_refined,
        hdr_mode=res.hdr_mode,
        window_pulled=res.window_pulled,
        brackets_used=res.brackets_used,
        est_cost_usd_per_1k=res.est_cost_usd_per_1k,
        latencies_ms=res.latencies_ms,
        before_telemetry=res.before_telemetry,
        after_telemetry=res.after_telemetry,
    )


@app.post("/api/v1/autohdr/brackets", response_model=EnhanceResponse)
async def autohdr_brackets(
    files: Annotated[list[UploadFile], File(...)],
    enable_straightening: Annotated[bool, Form()] = True,
    enable_sky_refinish: Annotated[bool, Form()] = True,
    fast_mode: Annotated[bool, Form()] = True,
    enable_point_sam: Annotated[bool, Form()] = False,
    return_mask: Annotated[bool, Form()] = True,
) -> EnhanceResponse:
    """Merge 2-5 exposure brackets with AlignMTB + Mertens + Guided-Filter Window Pull."""
    pipeline = get_pipeline()
    if len(files) < 2 or len(files) > 5:
        raise HTTPException(status_code=400, detail="Upload between 2 and 5 exposure brackets.")
    brackets = [_decode_upload(await f.read()) for f in files]
    res = pipeline.run_brackets(
        brackets,
        enable_straightening=enable_straightening,
        enable_sky_refinish=enable_sky_refinish,
        fast_mode=fast_mode,
        enable_point_sam=enable_point_sam,
    )
    return EnhanceResponse(
        enhanced_image_b64=_encode_jpeg_b64(res.enhanced_rgb),
        mask_overlay_b64=_encode_jpeg_b64(res.mask_overlay_rgb, 85) if return_mask else None,
        angle_corrected_deg=res.angle_corrected_deg,
        sky_coverage_pct=res.sky_coverage_pct,
        sky_refined=res.sky_refined,
        hdr_mode=res.hdr_mode,
        window_pulled=res.window_pulled,
        brackets_used=res.brackets_used,
        est_cost_usd_per_1k=res.est_cost_usd_per_1k,
        latencies_ms=res.latencies_ms,
        before_telemetry=res.before_telemetry,
        after_telemetry=res.after_telemetry,
    )


@app.post("/api/v1/enhance/batch")
async def enhance_batch(
    files: Annotated[list[UploadFile], File(...)],
    enable_straightening: Annotated[bool, Form()] = True,
    enable_hdr: Annotated[bool, Form()] = True,
    enable_sky_refinish: Annotated[bool, Form()] = True,
    hdr_mode: Annotated[Literal["exposure_fusion", "neural_zerodce"], Form()] = "exposure_fusion",
) -> dict[str, object]:
    pipeline = get_pipeline()
    if not files or len(files) > 16:
        raise HTTPException(status_code=400, detail="Provide between 1 and 16 images.")
    t0 = time.perf_counter()
    results = []
    for f in files:
        img_rgb = _decode_upload(await f.read())
        res = pipeline.run(
            img_rgb,
            enable_straightening=enable_straightening,
            enable_hdr=enable_hdr,
            enable_sky_refinish=enable_sky_refinish,
            hdr_mode=hdr_mode,
        )
        results.append(
            {
                "filename": f.filename,
                "angle_corrected_deg": res.angle_corrected_deg,
                "sky_coverage_pct": res.sky_coverage_pct,
                "sky_refined": res.sky_refined,
                "latencies_ms": res.latencies_ms,
                "enhanced_image_b64": _encode_jpeg_b64(res.enhanced_rgb),
            }
        )
    total_s = max(time.perf_counter() - t0, 1e-6)
    return {
        "count": len(results),
        "total_ms": round(total_s * 1000.0, 2),
        "throughput_img_per_sec": round(len(results) / total_s, 2),
        "results": results,
    }
