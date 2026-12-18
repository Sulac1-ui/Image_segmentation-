"""Evaluation metrics: mIoU, PSNR, SSIM, no-reference quality, angular error, and latency."""

from __future__ import annotations

import time
from collections.abc import Callable

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_miou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    class_ids: tuple[int, ...],
) -> dict[str, float]:
    """Compute per-class IoU and mean IoU over present target classes."""
    ious: dict[str, float] = {}
    valid_vals: list[float] = []
    for cid in class_ids:
        pred_c = pred_mask == cid
        gt_c = gt_mask == cid
        union = int(np.sum(pred_c | gt_c))
        if union == 0:
            continue
        inter = int(np.sum(pred_c & gt_c))
        iou = inter / union
        ious[str(cid)] = round(iou, 4)
        valid_vals.append(iou)
    ious["miou"] = round(float(np.mean(valid_vals)) if valid_vals else 0.0, 4)
    return ious


def compute_psnr_ssim(pred_rgb: np.ndarray, ref_rgb: np.ndarray) -> tuple[float, float]:
    """Compute PSNR (dB) and SSIM between two uint8 RGB images of identical shape."""
    if pred_rgb.shape != ref_rgb.shape:
        pred_rgb = cv2.resize(
            pred_rgb, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_LINEAR
        )
    psnr = float(peak_signal_noise_ratio(ref_rgb, pred_rgb, data_range=255))
    ssim = float(structural_similarity(ref_rgb, pred_rgb, channel_axis=2, data_range=255))
    return round(psnr, 3), round(ssim, 4)


def compute_nr_quality(image_rgb: np.ndarray) -> dict[str, float]:
    """No-reference perceptual quality proxy (MSCN naturalness + RMS contrast + entropy).

    shortcut: uses fast MSCN (mean-subtracted contrast-normalized) naturalness + contrast
    rather than full fitted MATLAB NIQE model so zero external .mat weights are required.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mu = cv2.GaussianBlur(gray, (7, 7), 1.166)
    sigma = np.sqrt(np.maximum(cv2.GaussianBlur(gray * gray, (7, 7), 1.166) - mu * mu, 0.0))
    mscn = (gray - mu) / (sigma + 1.0 / 255.0)

    # Ideal natural images have near-Gaussian MSCN (excess kurtosis ~ 0)
    kurtosis = float(np.mean(mscn**4) / max(float(np.mean(mscn**2) ** 2), 1e-8) - 3.0)
    naturalness_gap = abs(kurtosis)
    rms_contrast = float(np.std(gray) * 100.0)
    hist = cv2.calcHist([np.clip(gray * 255, 0, 255).astype(np.uint8)], [0], None, [256], [0, 256])
    probs = hist.ravel() / max(float(hist.sum()), 1.0)
    entropy = float(-np.sum(probs[probs > 0] * np.log2(probs[probs > 0])))
    return {
        "nr_naturalness_gap": round(naturalness_gap, 3),
        "rms_contrast": round(rms_contrast, 2),
        "shannon_entropy": round(entropy, 3),
    }


def benchmark_latency(
    fn: Callable[[], object], warmup: int = 2, runs: int = 10
) -> dict[str, float]:
    """Measure p50, p95 latency (ms) and throughput (img/sec) for a callable."""
    for _ in range(warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mean_s = max(float(np.mean(arr)) / 1000.0, 1e-6)
    return {
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "throughput_img_per_sec": round(1.0 / mean_s, 2),
    }
