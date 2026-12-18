"""SegFormer Vision Transformer semantic segmentation via ONNX Runtime."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from proptech_hdr.pipeline.sky_refiner import guided_filter_rgb

# Exact 0-indexed ADE20K class IDs used by nvidia/segformer-b*-finetuned-ade-512-512
ADE20K_WALL = 0
ADE20K_BUILDING = 1
ADE20K_SKY = 2
ADE20K_FLOOR = 3
ADE20K_CEILING = 5
ADE20K_WINDOWPANE = 8
ADE20K_DOOR = 14

STRUCTURAL_CLASSES = (ADE20K_WALL, ADE20K_BUILDING, ADE20K_WINDOWPANE, ADE20K_DOOR)
BRIGHT_EXTERIOR_CLASSES = (ADE20K_SKY, ADE20K_WINDOWPANE)
INTERIOR_CLASSES = (ADE20K_WALL, ADE20K_FLOOR, ADE20K_CEILING)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# RGB colors for UI mask overlay
OVERLAY_COLORS: dict[str, tuple[int, int, int]] = {
    "sky": (56, 189, 248),  # Sky blue
    "window": (250, 204, 21),  # Amber/yellow
    "wall": (129, 140, 248),  # Indigo
    "building": (244, 114, 182),  # Pink
    "floor": (52, 211, 153),  # Emerald
}


@dataclass(slots=True)
class SegmentationResult:
    """Structured output from SegFormer segmentation."""

    class_map: np.ndarray  # (H, W) uint8 ADE20K class IDs
    sky_prob: np.ndarray  # (H, W) float32 soft probability in [0, 1]
    window_prob: np.ndarray  # (H, W) float32 soft window probability in [0, 1]
    masks: dict[str, np.ndarray]  # Named boolean masks (H, W)
    overlay_rgb: np.ndarray  # (H, W, 3) uint8 visual overlay
    latency_ms: float


def preprocess_for_segformer(image_rgb: np.ndarray, input_size: int = 512) -> np.ndarray:
    """Resize and ImageNet-normalize an RGB uint8 image into NCHW float32 tensor."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {image_rgb.shape}")
    resized = cv2.resize(image_rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    tensor = resized.astype(np.float32) / 255.0
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    return np.ascontiguousarray(tensor, dtype=np.float32)


def _softmax_channel(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along channel axis 0 for (C, H, W) logits."""
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=0, keepdims=True)


def build_semantic_overlay(
    image_rgb: np.ndarray, class_map: np.ndarray, alpha: float = 0.42
) -> np.ndarray:
    """Blend translucent color-coded semantic regions onto the original RGB image."""
    overlay = image_rgb.astype(np.float32).copy()
    region_ids = {
        "sky": (ADE20K_SKY,),
        "window": (ADE20K_WINDOWPANE,),
        "wall": (ADE20K_WALL,),
        "building": (ADE20K_BUILDING,),
        "floor": (ADE20K_FLOOR,),
    }
    for name, class_ids in region_ids.items():
        mask = np.isin(class_map, class_ids)
        if np.any(mask):
            color = np.array(OVERLAY_COLORS[name], dtype=np.float32)
            overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * color
    return np.clip(overlay, 0, 255).astype(np.uint8)


def postprocess_segformer_logits(
    logits: np.ndarray,
    image_rgb: np.ndarray,
    latency_ms: float = 0.0,
) -> SegmentationResult:
    """Convert raw SegFormer logits into full-resolution masks and sky probabilities."""
    if logits.ndim == 4:
        logits_chw = logits[0]
    elif logits.ndim == 3:
        logits_chw = logits
    else:
        raise ValueError(f"Expected 3D or 4D logits, got shape {logits.shape}")

    h, w = image_rgb.shape[:2]
    probs = _softmax_channel(logits_chw.astype(np.float32))

    # Run Guided-Filter edge snapping at <=640px working res (10x faster on high-MP photos)
    scale = min(1.0, 640.0 / max(h, w))
    gh, gw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    guide_small = (
        image_rgb if scale >= 1.0 else cv2.resize(image_rgb, (gw, gh), interpolation=cv2.INTER_AREA)
    )

    key_classes = (ADE20K_WALL, ADE20K_BUILDING, ADE20K_SKY, ADE20K_FLOOR, ADE20K_WINDOWPANE)
    refined_probs: dict[int, np.ndarray] = {}
    for cid in key_classes:
        if probs.shape[0] > cid and float(probs[cid].max()) > 0.1:
            up_small = cv2.resize(probs[cid], (gw, gh), interpolation=cv2.INTER_LINEAR)
            snapped = guided_filter_rgb(guide_small, up_small, radius=6, eps=1e-3)
            refined_probs[cid] = (
                snapped
                if scale >= 1.0
                else cv2.resize(snapped, (w, h), interpolation=cv2.INTER_LINEAR)
            )
        else:
            refined_probs[cid] = np.zeros((h, w), dtype=np.float32)

    sky_prob = refined_probs[ADE20K_SKY]
    window_prob = refined_probs[ADE20K_WINDOWPANE]

    # Start from bilinear-upsampled argmax, then override with Guided-Filter edge-snapped classes
    small_class_map = np.argmax(logits_chw, axis=0).astype(np.uint8)
    class_map = cv2.resize(small_class_map, (w, h), interpolation=cv2.INTER_NEAREST)
    stack = np.stack([refined_probs[c] for c in key_classes], axis=0)
    best_idx = np.argmax(stack, axis=0)
    best_val = np.max(stack, axis=0)
    key_lut = np.array(key_classes, dtype=np.uint8)
    confident = best_val >= 0.45
    class_map[confident] = key_lut[best_idx[confident]]

    masks: dict[str, np.ndarray] = {
        "sky": class_map == ADE20K_SKY,
        "window": class_map == ADE20K_WINDOWPANE,
        "structural": np.isin(class_map, STRUCTURAL_CLASSES),
        "bright_exterior": np.isin(class_map, BRIGHT_EXTERIOR_CLASSES),
        "interior": np.isin(class_map, INTERIOR_CLASSES),
    }

    overlay_rgb = build_semantic_overlay(image_rgb, class_map)
    return SegmentationResult(
        class_map=class_map,
        sky_prob=sky_prob,
        window_prob=window_prob,
        masks=masks,
        overlay_rgb=overlay_rgb,
        latency_ms=latency_ms,
    )


class SegFormerONNX:
    """ONNX Runtime wrapper for SegFormer-ADE20K real-estate semantic segmentation."""

    def __init__(
        self,
        model_path: str | Path,
        providers: list[str] | None = None,
        input_size: int = 512,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_size = input_size
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"SegFormer ONNX model not found at {self.model_path}. "
                "Run `python scripts/export_onnx.py` first."
            )

        avail = ort.get_available_providers()
        wanted = providers or (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in avail
            else ["CPUExecutionProvider"]
        )
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=wanted,
        )
        self.backend = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, image_rgb: np.ndarray, input_size: int | None = None) -> SegmentationResult:
        """Run SegFormer ONNX inference on an RGB uint8 image."""
        t0 = time.perf_counter()
        tensor = preprocess_for_segformer(image_rgb, input_size=input_size or self.input_size)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return postprocess_segformer_logits(logits, image_rgb, latency_ms=elapsed_ms)


class SegFormerGPU:
    """Native Apple M4 Metal (MPS FP16) or CUDA FP16 SegFormer backend (~14ms on M4)."""

    def __init__(self, checkpoint_path: str | Path, input_size: int = 512) -> None:
        import torch
        from transformers import SegformerForSemanticSegmentation

        self._torch = torch
        self.input_size = input_size
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.backend = "CUDA FP16 GPU"
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            self.backend = "Apple MPS FP16 GPU"
        else:
            raise RuntimeError("No MPS/CUDA GPU available.")
        self.model = (
            SegformerForSemanticSegmentation.from_pretrained(str(checkpoint_path))
            .to(self.device)
            .half()
            .eval()
        )

    def predict(self, image_rgb: np.ndarray, input_size: int | None = None) -> SegmentationResult:
        torch = self._torch
        t0 = time.perf_counter()
        arr = preprocess_for_segformer(image_rgb, input_size=input_size or self.input_size)
        x = torch.from_numpy(arr).to(device=self.device, dtype=torch.float16)
        with torch.no_grad():
            logits = self.model(pixel_values=x).logits.float().cpu().numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return postprocess_segformer_logits(logits, image_rgb, latency_ms=elapsed_ms)
