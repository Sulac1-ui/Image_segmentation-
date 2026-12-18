"""Hybrid HDR Enhancement: Mask-Guided Exposure Fusion & Zero-DCE++ ONNX."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from proptech_hdr.pipeline.sky_refiner import guided_filter_rgb


@dataclass(slots=True)
class HDRResult:
    """Output of HDR enhancement stage."""

    image_rgb: np.ndarray
    mode: str
    latency_ms: float


def _gamma_bracket(img_f32: np.ndarray, gamma: float) -> np.ndarray:
    """Create a synthetic exposure bracket in uint8 from [0, 1] float32 RGB."""
    adjusted = np.power(np.clip(img_f32, 1e-6, 1.0), gamma)
    return np.clip(adjusted * 255.0, 0, 255).astype(np.uint8)


def _soft_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    m = cv2.resize(mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(np.clip(m, 0.0, 1.0), (21, 21), 0)


def _build_adaptive_lut(mean_l: float) -> np.ndarray:
    """Photographic tone LUT pinned strictly to 0->0 (jet black) and 255->255 (pure white).

    Lifts shadows strongly on dark/backlit rooms (mean_l < 115) and applies a bright,
    clean studio polish on well-lit daylight photos (zero gray veil on white cars/shirts).
    """
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    darkness = float(np.clip((145.0 - mean_l) / 75.0, 0.0, 1.0))
    shadow_amt = 0.06 + 0.20 * darkness
    shadow_lift = shadow_amt * np.power(x, 0.75) * np.power(1.0 - x, 2.2) * 3.2
    contrast_s = -0.025 * np.sin(2.0 * np.pi * x)
    y = np.clip(x + shadow_lift + contrast_s, 0.0, 1.0)
    y[0] = 0.0
    y[-1] = 1.0
    return np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)


def _studio_grade(
    image_rgb: np.ndarray,
    vibrance: float = 1.26,
    protect_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Clean commercial studio polish: true whites, jet blacks, skin-safe color pop, clarity."""
    h, w = image_rgb.shape[:2]

    # 1. LAB: adaptive white/black-pinned tone LUT + studio clarity (no Gray-World tint!)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(cv2.resize(l_ch, (min(w, 256), min(h, 256)), cv2.INTER_AREA).mean())
    l_toned = cv2.LUT(l_ch, _build_adaptive_lut(mean_l)).astype(np.float32)

    cw, ch_h = max(16, w // 4), max(16, h // 4)
    l_coarse = cv2.resize(
        cv2.GaussianBlur(cv2.resize(l_toned, (cw, ch_h), interpolation=cv2.INTER_AREA), (9, 9), 0),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    l_fine = cv2.GaussianBlur(l_toned, (3, 3), 0)
    mid_weight = np.clip((l_toned - 12.0) / 36.0, 0.0, 1.0) * np.clip(
        (248.0 - l_toned) / 28.0, 0.0, 1.0
    )
    l_studio = np.clip(
        l_toned + 0.16 * mid_weight * (l_toned - l_coarse) + 0.30 * (l_toned - l_fine),
        0.0,
        255.0,
    ).astype(np.uint8)

    if protect_mask is not None and bool(np.any(protect_mask)):
        keep_nat = cv2.resize(
            protect_mask.astype(np.float32),
            (min(w, 320), min(h, 320)),
            interpolation=cv2.INTER_AREA,
        )
        keep_nat = cv2.resize(
            cv2.GaussianBlur(keep_nat, (11, 11), 0), (w, h), interpolation=cv2.INTER_LINEAR
        )
    else:
        keep_nat = np.zeros((h, w), dtype=np.float32)

    chroma_gain = 1.0 + 0.08 * (1.0 - 0.85 * keep_nat)
    a_pop = np.clip(128.0 + (a_ch.astype(np.float32) - 128.0) * chroma_gain, 0, 255).astype(
        np.uint8
    )
    b_pop = np.clip(128.0 + (b_ch.astype(np.float32) - 128.0) * chroma_gain, 0, 255).astype(
        np.uint8
    )
    rgb = cv2.cvtColor(cv2.merge([l_studio, a_pop, b_pop]), cv2.COLOR_LAB2RGB)

    # 2. Skin-safe, white-safe vibrance: pops greens, blues & paint without frying skin tones
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    s_f = s_ch.astype(np.float32) / 255.0
    v_f = v_ch.astype(np.float32) / 255.0
    is_skin = ((h_ch >= 4) & (h_ch <= 24) & (s_ch >= 35) & (s_ch <= 175)).astype(np.float32)
    skin_guard = 1.0 - 0.75 * is_skin
    color_mask = np.clip((s_f - 0.06) * 6.0, 0.0, 1.0) * np.clip((v_f - 0.10) * 5.0, 0.0, 1.0)
    sat_gain = 1.0 + (vibrance - 1.0) * skin_guard * color_mask * (1.0 - 0.80 * keep_nat) * (
        1.0 - 0.55 * s_f
    )
    s_pop = np.clip(s_f * sat_gain * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([h_ch, s_pop, v_ch]), cv2.COLOR_HSV2RGB)


class MaskGuidedExposureFusion:
    """Fast studio HDR & local-clarity enhancer with white/black-pinned natural tone curve."""

    def __init__(
        self,
        under_gamma: float = 1.22,
        over_gamma: float = 0.46,
        clahe_clip: float = 1.2,
    ) -> None:
        self.under_gamma = under_gamma
        self.over_gamma = over_gamma
        self.clahe_clip = clahe_clip

    def enhance(
        self,
        image_rgb: np.ndarray,
        bright_exterior_mask: np.ndarray | None = None,
    ) -> HDRResult:
        t0 = time.perf_counter()
        out = _studio_grade(image_rgb, vibrance=1.26, protect_mask=bright_exterior_mask)
        return HDRResult(
            image_rgb=out,
            mode="exposure_fusion",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class ZeroDCEPlusONNX:
    """Lightweight neural low-light/HDR curve-estimation enhancer via ONNX Runtime."""

    def __init__(
        self,
        model_path: str | Path,
        providers: list[str] | None = None,
        max_side: int = 1024,
    ) -> None:
        self.model_path = Path(model_path)
        self.max_side = max_side
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Zero-DCE++ ONNX model not found at {self.model_path}. "
                "Run `python scripts/export_onnx.py` first."
            )
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def enhance(
        self,
        image_rgb: np.ndarray,
        bright_exterior_mask: np.ndarray | None = None,
    ) -> HDRResult:
        t0 = time.perf_counter()
        h, w = image_rgb.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        # Ensure dimensions divisible by 4 for neural conv blocks
        nh = max(16, int(round(h * scale / 4.0) * 4))
        nw = max(16, int(round(w * scale / 4.0) * 4))

        resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        tensor = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        pred = self.session.run(
            [self.output_name], {self.input_name: np.ascontiguousarray(tensor)}
        )[0]

        pred_hwc = np.transpose(np.clip(pred[0], 0.0, 1.0), (1, 2, 0))
        out = np.clip(
            cv2.resize(pred_hwc, (w, h), interpolation=cv2.INTER_LINEAR) * 255.0, 0, 255
        ).astype(np.uint8)

        # Blend original back on bright windows/sky so neural shadow lift never clips highlights
        ext_mask = _soft_mask(bright_exterior_mask, (h, w))
        if ext_mask is not None and float(ext_mask.max()) > 0.05:
            w_ext = (ext_mask * 0.65)[:, :, None]
            out = np.clip(
                (1.0 - w_ext) * out.astype(np.float32) + w_ext * image_rgb.astype(np.float32),
                0,
                255,
            ).astype(np.uint8)

        out = _studio_grade(out, vibrance=1.22, protect_mask=bright_exterior_mask)
        return HDRResult(
            image_rgb=out,
            mode="neural_zerodce",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class MultiBracketAutoHDR:
    """True AutoHDR merge: AlignMTB + Mertens fusion + Guided-Filter Window Pull.

    Auto-sorts 2..5 exposure brackets dark->bright, aligns handheld jitter, merges
    interior detail via Mertens fusion, and pulls crisp outdoor scenery from the
    darkest bracket cleanly into the Guided-Filter refined `windowpane` matte.
    """

    def __init__(self, window_pull_strength: float = 0.72, align: bool = True) -> None:
        self.window_pull_strength = window_pull_strength
        self.align = align

    def merge(
        self,
        brackets_rgb: list[np.ndarray],
        window_prob: np.ndarray | None = None,
    ) -> tuple[HDRResult, bool]:
        if len(brackets_rgb) < 2:
            raise ValueError("MultiBracketAutoHDR requires at least 2 exposure brackets.")
        t0 = time.perf_counter()

        # Resize mismatched frames to first frame and sort darkest -> brightest
        h, w = brackets_rgb[0].shape[:2]
        normed = [
            img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h), cv2.INTER_AREA)
            for img in brackets_rgb
        ]
        ordered = sorted(normed, key=lambda im: float(np.mean(im)))

        # Cap AlignMTB shift to +-4px micro-jitter (max_bits=2, cut=False) to prevent wild shifts
        bgr_list = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in ordered]
        if self.align:
            cv2.createAlignMTB(max_bits=2, exclude_range=4, cut=False).process(bgr_list, bgr_list)
        aligned_rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in bgr_list]

        fused = cv2.createMergeMertens(1.0, 1.0, 1.0).process(aligned_rgb)
        out = np.clip(fused * 255.0, 0, 255).astype(np.uint8)

        # Gentle LAB local contrast lift so interiors stay crisp
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(l_ch)
        l_mix = np.clip(0.5 * l_eq.astype(np.float32) + 0.5 * l_ch.astype(np.float32), 0, 255)
        out = cv2.cvtColor(cv2.merge([l_mix.astype(np.uint8), a_ch, b_ch]), cv2.COLOR_LAB2RGB)

        # AutoHDR Window Pull: blend darkest bracket into RGB-Guided-Filter window matte
        window_pulled = False
        if window_prob is not None and float(window_prob.max()) > 0.15:
            win_matte = guided_filter_rgb(out, window_prob, radius=12, eps=1e-3)
            win_matte[win_matte < 0.08] = 0.0
            if float(np.mean(win_matte > 0.25)) >= 0.003:
                darkest = aligned_rgb[0].astype(np.float32)
                w_pull = (win_matte * self.window_pull_strength)[:, :, None]
                out = np.clip(
                    (1.0 - w_pull) * out.astype(np.float32) + w_pull * darkest, 0, 255
                ).astype(np.uint8)
                window_pulled = True

        out = _studio_grade(out, vibrance=1.26)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return HDRResult(image_rgb=out, mode="multi_bracket_autohdr", latency_ms=elapsed_ms), (
            window_pulled
        )


def compute_image_telemetry(image_rgb: np.ndarray) -> dict[str, float]:
    """Fast per-image quality telemetry (downscales to <=640px for ~3ms latency on 12MP)."""
    h, w = image_rgb.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    sample = (
        image_rgb
        if scale >= 1.0
        else cv2.resize(
            image_rgb, (max(32, int(w * scale)), max(32, int(h * scale))), cv2.INTER_AREA
        )
    )
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY).astype(np.float32)
    p2, p98 = np.percentile(gray, [2, 98])
    shadow_clip = float(np.mean(gray <= 5.0) * 100.0)
    highlight_clip = float(np.mean(gray >= 250.0) * 100.0)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return {
        "dynamic_range": round(float(p98 - p2), 2),
        "mean_luminance": round(float(np.mean(gray)), 2),
        "shadow_clip_pct": round(shadow_clip, 2),
        "highlight_clip_pct": round(highlight_clip, 2),
        "sharpness": round(sharpness, 2),
    }
