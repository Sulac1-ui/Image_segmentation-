"""End-to-end PropTech Auto-HDR Photo Studio pipeline orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from proptech_hdr.config import Settings, settings
from proptech_hdr.pipeline.hdr import (
    MaskGuidedExposureFusion,
    MultiBracketAutoHDR,
    ZeroDCEPlusONNX,
    compute_image_telemetry,
)
from proptech_hdr.pipeline.point_sam import SlimSAMONNX, draw_anchor_points
from proptech_hdr.pipeline.segmentation import (
    SegFormerGPU,
    SegFormerONNX,
    build_semantic_overlay,
)
from proptech_hdr.pipeline.sky_refiner import AuthenticSkyRefiner
from proptech_hdr.pipeline.straightening import MaskGuidedStraightener, rotate_and_crop

HDRMode = Literal["exposure_fusion", "neural_zerodce"]


# Reference ARM CPU compute cost: AWS c7g.large (2 vCPU) ~$0.0725/hr -> ~$2.01e-8 per ms
CPU_COST_USD_PER_MS = 0.0725 / 3_600_000.0


@dataclass(slots=True)
class PipelineResult:
    """Complete output of a single or multi-bracket photo enhancement run."""

    enhanced_rgb: np.ndarray
    mask_overlay_rgb: np.ndarray
    angle_corrected_deg: float
    sky_coverage_pct: float
    sky_refined: bool
    hdr_mode: str
    window_pulled: bool = False
    brackets_used: int = 1
    est_cost_usd_per_1k: float = 0.0
    latencies_ms: dict[str, float] = field(default_factory=dict)
    before_telemetry: dict[str, float] = field(default_factory=dict)
    after_telemetry: dict[str, float] = field(default_factory=dict)


class PhotoStudioPipeline:
    """Orchestrates SegFormer -> Straightening -> Hybrid HDR -> Authentic Sky Refinishing."""

    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.segmenter: SegFormerGPU | SegFormerONNX = self._load_segmenter(cfg)
        self.straightener = MaskGuidedStraightener(
            max_angle_deg=cfg.max_straighten_angle_deg,
            min_angle_deg=cfg.min_straighten_angle_deg,
        )
        self.exposure_fusion = MaskGuidedExposureFusion()
        self.multi_bracket = MultiBracketAutoHDR()
        self.neural_hdr = (
            ZeroDCEPlusONNX(cfg.zerodce_onnx_path, providers=cfg.onnx_providers)
            if cfg.zerodce_onnx_path.exists()
            else None
        )
        self.sky_refiner = AuthenticSkyRefiner(
            radius=cfg.guided_filter_radius,
            eps=cfg.guided_filter_eps,
        )
        self.point_sam = (
            SlimSAMONNX(
                cfg.slimsam_encoder_path,
                cfg.slimsam_decoder_path,
                providers=cfg.onnx_providers,
            )
            if cfg.slimsam_encoder_path.exists() and cfg.slimsam_decoder_path.exists()
            else None
        )

    @staticmethod
    def _load_segmenter(cfg: Settings) -> SegFormerGPU | SegFormerONNX:
        """Prefer native Apple MPS / CUDA FP16 GPU locally; fallback to ONNX in slim Docker."""
        ft_ckpt = Path("artifacts/checkpoints/segformer_ft")
        if ft_ckpt.exists():
            try:
                return SegFormerGPU(ft_ckpt, input_size=cfg.segformer_input_size)
            except Exception:
                pass
        return SegFormerONNX(
            cfg.segformer_onnx_path,
            providers=cfg.onnx_providers,
            input_size=cfg.segformer_input_size,
        )

    def _apply_point_sam(
        self, image_rgb: np.ndarray, seg, enable_point_sam: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Stage 1b: Optional SlimSAM point-to-mask refinement (heavy on CPU; off in fast mode)."""
        sky_prob, win_prob = seg.sky_prob, seg.window_prob
        bright_ext, overlay_rgb = seg.masks["bright_exterior"], seg.overlay_rgb
        if not enable_point_sam or self.point_sam is None:
            return sky_prob, win_prob, bright_ext, overlay_rgb, 0.0

        refined, prompts, sam_ms = self.point_sam.refine_masks(
            image_rgb, {"sky": sky_prob, "window": win_prob}
        )
        class_map = seg.class_map.copy()
        if "sky" in refined:
            sky_prob = refined["sky"]
            class_map[sky_prob >= 0.5] = 2
        if "window" in refined:
            win_prob = refined["window"]
            class_map[win_prob >= 0.5] = 8
        bright_ext = (sky_prob >= 0.5) | (win_prob >= 0.5)
        overlay_rgb = draw_anchor_points(build_semantic_overlay(image_rgb, class_map), prompts)
        return sky_prob, win_prob, bright_ext, overlay_rgb, sam_ms

    def run(
        self,
        image_rgb: np.ndarray,
        *,
        enable_straightening: bool = True,
        enable_hdr: bool = True,
        enable_sky_refinish: bool = True,
        hdr_mode: HDRMode = "exposure_fusion",
        fast_mode: bool = False,
        enable_point_sam: bool = False,
    ) -> PipelineResult:
        t_total = time.perf_counter()
        before_tel = compute_image_telemetry(image_rgb)

        # Stage 1: Vision Transformer Segmentation + optional Point-to-Mask SlimSAM
        seg = self.segmenter.predict(image_rgb, input_size=384 if fast_mode else None)
        working_rgb = image_rgb
        sky_prob, _, bright_ext, overlay_rgb, sam_ms = self._apply_point_sam(
            image_rgb, seg, enable_point_sam
        )

        # Stage 2: Mask-Guided Straightening
        angle_deg = 0.0
        straight_ms = 0.0
        if enable_straightening:
            st = self.straightener.straighten(working_rgb, structural_mask=seg.masks["structural"])
            straight_ms = st.latency_ms
            if st.applied:
                working_rgb = st.image_rgb
                angle_deg = st.angle_deg
                sky_prob = rotate_and_crop(sky_prob, angle_deg, interpolation=cv2.INTER_LINEAR)
                bright_ext = (
                    rotate_and_crop(
                        bright_ext.astype(np.uint8), angle_deg, interpolation=cv2.INTER_NEAREST
                    )
                    > 0
                )
                overlay_rgb = rotate_and_crop(
                    overlay_rgb, angle_deg, interpolation=cv2.INTER_LINEAR
                )

        # Stage 3a: Hybrid HDR Enhancement
        hdr_ms = 0.0
        used_hdr_mode = "disabled"
        if enable_hdr:
            if hdr_mode == "neural_zerodce" and self.neural_hdr is not None:
                hdr_res = self.neural_hdr.enhance(working_rgb, bright_exterior_mask=bright_ext)
            else:
                hdr_res = self.exposure_fusion.enhance(working_rgb, bright_exterior_mask=bright_ext)
            working_rgb = hdr_res.image_rgb
            hdr_ms = hdr_res.latency_ms
            used_hdr_mode = hdr_res.mode

        # Stage 3b: Authentic Sky Refinishing (Guided-Filter Alpha Matting)
        sky_ms = 0.0
        sky_cov = 0.0
        sky_applied = False
        if enable_sky_refinish:
            sky_res = self.sky_refiner.refine(working_rgb, sky_prob)
            working_rgb = sky_res.image_rgb
            sky_ms = sky_res.latency_ms
            sky_cov = sky_res.sky_coverage_pct
            sky_applied = sky_res.applied

        total_ms = (time.perf_counter() - t_total) * 1000.0
        after_tel = compute_image_telemetry(working_rgb)

        return PipelineResult(
            enhanced_rgb=working_rgb,
            mask_overlay_rgb=overlay_rgb,
            angle_corrected_deg=round(angle_deg, 2),
            sky_coverage_pct=round(sky_cov, 2),
            sky_refined=sky_applied,
            hdr_mode=used_hdr_mode,
            est_cost_usd_per_1k=round(total_ms * CPU_COST_USD_PER_MS * 1000.0, 4),
            latencies_ms={
                "segmentation_ms": round(seg.latency_ms, 2),
                "point_sam_ms": round(sam_ms, 2),
                "straightening_ms": round(straight_ms, 2),
                "hdr_ms": round(hdr_ms, 2),
                "sky_refinish_ms": round(sky_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            before_telemetry=before_tel,
            after_telemetry=after_tel,
        )

    def run_brackets(
        self,
        brackets_rgb: list[np.ndarray],
        *,
        enable_straightening: bool = True,
        enable_sky_refinish: bool = True,
        fast_mode: bool = True,
        enable_point_sam: bool = False,
    ) -> PipelineResult:
        """AutoHDR multi-bracket workflow: single-pass SegFormer on mid bracket + Window Pull."""
        if len(brackets_rgb) < 2:
            return self.run(
                brackets_rgb[0],
                enable_straightening=enable_straightening,
                enable_sky_refinish=enable_sky_refinish,
                fast_mode=fast_mode,
                enable_point_sam=enable_point_sam,
            )
        t_total = time.perf_counter()
        ordered = sorted(brackets_rgb, key=lambda im: float(np.mean(im)))
        mid_img = ordered[len(ordered) // 2]
        before_tel = compute_image_telemetry(mid_img)

        # Single-pass segmentation + optional Point-to-Mask SlimSAM on middle bracket only
        seg = self.segmenter.predict(mid_img, input_size=384 if fast_mode else None)
        sky_prob, win_prob, _, overlay_rgb, sam_ms = self._apply_point_sam(
            mid_img, seg, enable_point_sam
        )

        # Stage 2: AlignMTB + Mertens merge + Guided-Filter Window Pull from darkest bracket
        hdr_res, window_pulled = self.multi_bracket.merge(ordered, window_prob=win_prob)
        working_rgb = hdr_res.image_rgb

        # Stage 3: Mask-Guided Straightening
        angle_deg = 0.0
        straight_ms = 0.0
        if enable_straightening:
            st = self.straightener.straighten(working_rgb, structural_mask=seg.masks["structural"])
            straight_ms = st.latency_ms
            if st.applied:
                working_rgb = st.image_rgb
                angle_deg = st.angle_deg
                sky_prob = rotate_and_crop(sky_prob, angle_deg, interpolation=cv2.INTER_LINEAR)
                overlay_rgb = rotate_and_crop(
                    overlay_rgb, angle_deg, interpolation=cv2.INTER_LINEAR
                )

        # Stage 4: Authentic Sky Refinishing
        sky_ms = 0.0
        sky_cov = 0.0
        sky_applied = False
        if enable_sky_refinish:
            sky_res = self.sky_refiner.refine(working_rgb, sky_prob)
            working_rgb = sky_res.image_rgb
            sky_ms = sky_res.latency_ms
            sky_cov = sky_res.sky_coverage_pct
            sky_applied = sky_res.applied

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return PipelineResult(
            enhanced_rgb=working_rgb,
            mask_overlay_rgb=overlay_rgb,
            angle_corrected_deg=round(angle_deg, 2),
            sky_coverage_pct=round(sky_cov, 2),
            sky_refined=sky_applied,
            hdr_mode=hdr_res.mode,
            window_pulled=window_pulled,
            brackets_used=len(ordered),
            est_cost_usd_per_1k=round(total_ms * CPU_COST_USD_PER_MS * 1000.0, 4),
            latencies_ms={
                "segmentation_ms": round(seg.latency_ms, 2),
                "point_sam_ms": round(sam_ms, 2),
                "straightening_ms": round(straight_ms, 2),
                "hdr_ms": round(hdr_res.latency_ms, 2),
                "sky_refinish_ms": round(sky_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            before_telemetry=before_tel,
            after_telemetry=compute_image_telemetry(working_rgb),
        )
