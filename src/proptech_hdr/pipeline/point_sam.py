"""Two-stage Point-to-Mask refinement: distance-transform point sampler + SlimSAM ONNX."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

SAM_SIZE = 1024
SAM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
SAM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


@dataclass(slots=True)
class PointPrompt:
    coords: np.ndarray  # (N, 2) float32 (x, y) in original image coords
    labels: np.ndarray  # (N,) int64 (1=positive, 0=negative)


def sample_anchor_points(
    prob_mask: np.ndarray,
    max_pos: int = 3,
    max_neg: int = 2,
    thresh: float = 0.5,
) -> PointPrompt | None:
    """Sample interior positive points (distance-transform peaks) and outer negative points."""
    h, w = prob_mask.shape[:2]
    fg = (prob_mask >= thresh).astype(np.uint8)
    if int(fg.sum()) < max(32, int(0.003 * h * w)):
        return None

    # Positive points: iterative peaks of distance transform (deep inside each connected blob)
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    pos_pts: list[tuple[float, float]] = []
    min_sep = max(12, min(h, w) // 8)
    work = dist.copy()
    for _ in range(max_pos):
        idx = int(np.argmax(work))
        py, px = divmod(idx, w)
        if work[py, px] < 3.0:
            break
        pos_pts.append((float(px), float(py)))
        cv2.circle(work, (px, py), min_sep, 0.0, -1)

    if not pos_pts:
        return None

    # Negative points: high-confidence background just outside a dilated ring around foreground
    k = max(9, (min(h, w) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ring = (cv2.dilate(fg, kernel) - fg > 0) & (prob_mask < 0.05)
    ys, xs = np.nonzero(ring)
    neg_pts: list[tuple[float, float]] = []
    if len(xs) > 0:
        picks = np.linspace(0, len(xs) - 1, min(max_neg, len(xs)), dtype=int)
        neg_pts = [(float(xs[i]), float(ys[i])) for i in picks]

    coords = np.array(pos_pts + neg_pts, dtype=np.float32)
    labels = np.array([1] * len(pos_pts) + [0] * len(neg_pts), dtype=np.int64)
    return PointPrompt(coords=coords, labels=labels)


def draw_anchor_points(overlay_rgb: np.ndarray, prompts: list[PointPrompt]) -> np.ndarray:
    """Draw tracked positive (green) and negative (red) anchor points onto mask overlay."""
    out = overlay_rgb.copy()
    r = max(4, min(out.shape[:2]) // 90)
    for pr in prompts:
        for (x, y), lbl in zip(pr.coords, pr.labels, strict=True):
            color = (34, 197, 94) if int(lbl) == 1 else (239, 68, 68)
            cv2.circle(out, (int(round(x)), int(round(y))), r + 2, (255, 255, 255), -1)
            cv2.circle(out, (int(round(x)), int(round(y))), r, color, -1)
    return out


class SlimSAMONNX:
    """SlimSAM-77 ONNX: encodes image once, refines any semantic region from (x, y) points."""

    def __init__(
        self,
        encoder_path: str | Path,
        decoder_path: str | Path,
        providers: list[str] | None = None,
    ) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = providers or ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(encoder_path), sess_options=opts, providers=prov)
        self.decoder = ort.InferenceSession(str(decoder_path), sess_options=opts, providers=prov)

    def _preprocess(self, image_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = image_rgb.shape[:2]
        scale = SAM_SIZE / float(max(h, w))
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        norm = (resized - SAM_MEAN) / SAM_STD
        padded = np.zeros((SAM_SIZE, SAM_SIZE, 3), dtype=np.float32)
        padded[:nh, :nw, :] = norm
        tensor = np.ascontiguousarray(np.transpose(padded, (2, 0, 1))[None, ...])
        return tensor, scale

    def refine_masks(
        self,
        image_rgb: np.ndarray,
        region_probs: dict[str, np.ndarray],
    ) -> tuple[dict[str, np.ndarray], list[PointPrompt], float]:
        """Track points for each region and decode pixel-accurate SAM masks in one encoder pass."""
        t0 = time.perf_counter()
        prompts = {
            name: pr
            for name, prob in region_probs.items()
            if (pr := sample_anchor_points(prob)) is not None
        }
        if not prompts:
            return {}, [], (time.perf_counter() - t0) * 1000.0

        h, w = image_rgb.shape[:2]
        tensor, scale = self._preprocess(image_rgb)
        emb = self.encoder.run(None, {"pixel_values": tensor})[0]

        refined: dict[str, np.ndarray] = {}
        nh, nw = int(round(h * scale)), int(round(w * scale))
        for name, pr in prompts.items():
            scaled_pts = (pr.coords * scale)[None, None, :, :].astype(np.float32)  # (1, 1, N, 2)
            labels = pr.labels[None, None, :].astype(np.int64)  # (1, 1, N)
            low_res_masks, iou_scores = self.decoder.run(
                None,
                {
                    "image_embeddings": emb,
                    "input_points": scaled_pts,
                    "input_labels": labels,
                },
            )
            best = int(np.argmax(iou_scores[0, 0]))
            logits_256 = low_res_masks[0, 0, best]
            # Unpad from SAM 1024x1024 space back to exact original (H, W)
            up_1024 = cv2.resize(logits_256, (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_LINEAR)
            cropped = up_1024[:nh, :nw]
            full_logits = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
            prob = 1.0 / (1.0 + np.exp(-np.clip(full_logits, -20.0, 20.0)))
            refined[name] = prob.astype(np.float32)

        return refined, list(prompts.values()), (time.perf_counter() - t0) * 1000.0
