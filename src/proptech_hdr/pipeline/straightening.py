"""Mask-guided horizon and vertical-line straightening with zero-border auto-crop."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class StraightenResult:
    """Output of mask-guided perspective/roll straightening."""

    image_rgb: np.ndarray
    angle_deg: float
    applied: bool
    num_lines_used: int
    latency_ms: float


def largest_rotated_rect(w: int, h: int, angle_rad: float) -> tuple[int, int]:
    """Exact largest axis-aligned inscribed rectangle inside a rotated (w, h) image."""
    sin_a = abs(math.sin(angle_rad))
    cos_a = abs(math.cos(angle_rad))
    if sin_a < 1e-7:
        return w, h
    side_long, side_short = max(w, h), min(w, h)
    if side_short <= 2.0 * sin_a * cos_a * side_long:
        x = 0.5 * side_short
        wr, hr = (x / sin_a, x / cos_a) if w >= h else (x / cos_a, x / sin_a)
    else:
        cos_2a = max(cos_a * cos_a - sin_a * sin_a, 1e-6)
        wr = (w * cos_a - h * sin_a) / cos_2a
        hr = (h * cos_a - w * sin_a) / cos_2a
    return max(1, min(int(math.floor(wr)), w)), max(1, min(int(math.floor(hr)), h))


def rotate_and_crop(
    array: np.ndarray,
    angle_deg: float,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Rotate by angle_deg (CCW positive) and crop to inscribed rectangle, preserving shape."""
    h, w = array.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        array, rot_mat, (w, h), flags=interpolation, borderMode=cv2.BORDER_REFLECT_101
    )
    crop_w, crop_h = largest_rotated_rect(w, h, math.radians(abs(angle_deg)))
    # Shave 2px safety margin so interpolation never touches edge wrap
    crop_w = max(2, crop_w - 2)
    crop_h = max(2, crop_h - 2)
    x0 = (w - crop_w) // 2
    y0 = (h - crop_h) // 2
    cropped = rotated[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(cropped, (w, h), interpolation=interpolation)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
    return float(v_sorted[min(idx, len(v_sorted) - 1)])


def estimate_tilt_angle(
    image_rgb: np.ndarray,
    structural_mask: np.ndarray | None = None,
    max_angle_deg: float = 12.0,
) -> tuple[float, int]:
    """Estimate image tilt (degrees CCW to correct) using LSD lines inside structural regions."""
    h, w = image_rgb.shape[:2]
    # Downscale to <=800px for LSD (angle is scale-invariant; ~80x faster on 6-12MP photos)
    scale = min(1.0, 800.0 / max(h, w))
    if scale < 1.0:
        sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        small_rgb = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        small_mask = (
            cv2.resize(structural_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
            > 0
            if structural_mask is not None
            else None
        )
    else:
        sw, sh = w, h
        small_rgb = image_rgb
        small_mask = structural_mask

    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)

    lsd = cv2.createLineSegmentDetector(0)
    lines, _, _, _ = lsd.detect(gray)
    if lines is None or len(lines) == 0:
        return 0.0, 0

    pts = lines.reshape(-1, 4)
    dx = pts[:, 2] - pts[:, 0]
    dy = pts[:, 3] - pts[:, 1]
    lengths = np.hypot(dx, dy)

    min_len = max(16.0, 0.04 * min(sh, sw))
    keep = lengths >= min_len

    # Filter to structural regions (walls, buildings, windows) if mask has enough coverage
    if small_mask is not None and float(np.mean(small_mask)) >= 0.02:
        mx = np.clip(((pts[:, 0] + pts[:, 2]) * 0.5).astype(np.int32), 0, sw - 1)
        my = np.clip(((pts[:, 1] + pts[:, 3]) * 0.5).astype(np.int32), 0, sh - 1)
        in_struct = small_mask[my, mx].astype(bool)
        if int(np.sum(keep & in_struct)) >= 3:
            keep = keep & in_struct

    if not np.any(keep):
        return 0.0, 0

    dx_k, dy_k, len_k = dx[keep], dy[keep], lengths[keep]
    # Raw line angles in (-90, 90] degrees (image y points downward)
    raw_deg = np.degrees(np.arctan2(dy_k, dx_k))
    raw_deg = ((raw_deg + 90.0) % 180.0) - 90.0

    # Deviation from nearest horizontal (0 deg) or vertical (+/-90 deg) axis
    dev_h = raw_deg
    dev_v = np.where(raw_deg >= 0, raw_deg - 90.0, raw_deg + 90.0)
    is_vert = np.abs(dev_v) < np.abs(dev_h)
    deviations = np.where(is_vert, dev_v, dev_h)

    valid = np.abs(deviations) <= max_angle_deg
    if int(np.sum(valid)) < 2:
        return 0.0, 0

    # Weight vertical architectural lines 1.5x higher than horizontals (less perspective skew)
    valid_devs = deviations[valid]
    weights = len_k[valid] * np.where(is_vert[valid], 1.5, 1.0)
    angle = _weighted_median(valid_devs, weights)

    # Consensus guard: reject rotation if lines strongly disagree (e.g. wide-angle convergence)
    mad = float(np.median(np.abs(valid_devs - angle)))
    if mad > 2.5:
        return 0.0, int(np.sum(valid))

    return float(np.clip(angle, -max_angle_deg, max_angle_deg)), int(np.sum(valid))


class MaskGuidedStraightener:
    """Straightens tilted property photos using SegFormer structural masks."""

    def __init__(self, max_angle_deg: float = 12.0, min_angle_deg: float = 0.25) -> None:
        self.max_angle_deg = max_angle_deg
        self.min_angle_deg = min_angle_deg

    def straighten(
        self,
        image_rgb: np.ndarray,
        structural_mask: np.ndarray | None = None,
    ) -> StraightenResult:
        """Estimate tilt and apply zero-border rectification."""
        t0 = time.perf_counter()
        angle_deg, num_lines = estimate_tilt_angle(
            image_rgb, structural_mask=structural_mask, max_angle_deg=self.max_angle_deg
        )
        if abs(angle_deg) < self.min_angle_deg:
            return StraightenResult(
                image_rgb=image_rgb.copy(),
                angle_deg=0.0,
                applied=False,
                num_lines_used=num_lines,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Lanczos4 preserves crisp architectural edges during rotation and inscribed crop
        rectified = rotate_and_crop(image_rgb, angle_deg, interpolation=cv2.INTER_LANCZOS4)
        return StraightenResult(
            image_rgb=rectified,
            angle_deg=angle_deg,
            applied=True,
            num_lines_used=num_lines,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
