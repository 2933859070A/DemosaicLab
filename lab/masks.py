"""Mask synthesis + mosaic degradation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from lada.utils.mosaic_utils import addmosaic_base

from .profiles import MosaicProfile


@dataclass
class AppliedParams:
    block_size: int
    mode: str
    rect_ratio: float
    feather: int
    shape: str


def _bbox_from_area(h: int, w: int, area: float, rng: np.random.Generator):
    aspect = rng.uniform(0.65, 1.55)  # width / height
    bh = math.sqrt(area * h * w / aspect)
    bw = bh * aspect
    max_bh, max_bw = h * 0.92, w * 0.92
    scale = min(1.0, max_bh / bh, max_bw / bw)
    bh, bw = bh * scale, bw * scale
    # Keep the mosaic near the centre: Lada crops around the detected region,
    # so the training crop should look similar.
    cx = w / 2 + rng.uniform(-0.12, 0.12) * w
    cy = h / 2 + rng.uniform(-0.12, 0.12) * h
    x0 = int(np.clip(cx - bw / 2, 2, w - bw - 2))
    y0 = int(np.clip(cy - bh / 2, 2, h - bh - 2))
    return x0, y0, max(8, int(bw)), max(8, int(bh))


def _draw_shape(canvas: np.ndarray, shape: str, box, rng: np.random.Generator):
    x, y, bw, bh = box
    if shape == "rect":
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), 255, -1)
    elif shape == "round_rect":
        r = int(min(bw, bh) * rng.uniform(0.08, 0.25))
        cv2.rectangle(canvas, (x + r, y), (x + bw - r, y + bh), 255, -1)
        cv2.rectangle(canvas, (x, y + r), (x + bw, y + bh - r), 255, -1)
        for cx, cy in ((x + r, y + r), (x + bw - r, y + r),
                       (x + r, y + bh - r), (x + bw - r, y + bh - r)):
            cv2.circle(canvas, (cx, cy), r, 255, -1)
    elif shape == "ellipse":
        cv2.ellipse(canvas, (x + bw // 2, y + bh // 2),
                    (bw // 2, bh // 2), 0, 0, 360, 255, -1)
    elif shape == "polygon":
        # Irregular polygon inscribed in the bbox, like a hand-drawn mask.
        n = int(rng.integers(7, 13))
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        angles += rng.uniform(-0.08, 0.08, size=n)
        radii = rng.uniform(0.72, 1.0, size=n)
        pts = np.stack([
            x + bw / 2 + np.cos(angles) * radii * bw / 2,
            y + bh / 2 + np.sin(angles) * radii * bh / 2,
        ], axis=1).astype(np.int32)
        cv2.fillPoly(canvas, [pts], 255)
    elif shape == "double":
        # Two overlapping regions; common when the mosaic covers several parts.
        split = 0.55 if rng.random() < 0.5 else 0.45
        if rng.random() < 0.5:
            cv2.rectangle(canvas, (x, y), (x + int(bw * split), y + bh), 255, -1)
            cv2.rectangle(canvas, (x + int(bw * (1 - split)), y), (x + bw, y + bh), 255, -1)
        else:
            cv2.rectangle(canvas, (x, y), (x + bw, y + int(bh * split)), 255, -1)
            cv2.rectangle(canvas, (x, y + int(bh * (1 - split))), (x + bw, y + bh), 255, -1)
    else:
        raise ValueError(shape)


def make_mask_sequence(
    h: int,
    w: int,
    profile: MosaicProfile,
    num_frames: int,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], str]:
    """Create a temporally coherent mask sequence (H, W, 1) uint8."""
    shape = str(rng.choice(list(profile.shapes)))
    area = rng.uniform(*profile.area_range)
    box = _bbox_from_area(h, w, area, rng)
    masks: list[np.ndarray] = []
    for i in range(num_frames):
        canvas = np.zeros((h, w), dtype=np.uint8)
        jx = int(rng.integers(-2, 3))
        jy = int(rng.integers(-2, 3))
        scale = rng.uniform(0.98, 1.02)
        x, y, bw, bh = box
        bw2, bh2 = int(bw * scale), int(bh * scale)
        x2 = int(np.clip(x + jx + (bw - bw2) // 2, 0, w - 1))
        y2 = int(np.clip(y + jy + (bh - bh2) // 2, 0, h - 1))
        _draw_shape(canvas, shape, (x2, y2, bw2, bh2), rng)
        if rng.random() < 0.10:
            # small extra patch, as masks are rarely perfectly clean
            pw = int(rng.integers(8, max(9, bw // 2)))
            ph = int(rng.integers(8, max(9, bh // 2)))
            px = int(rng.integers(0, max(1, w - pw)))
            py = int(rng.integers(0, max(1, h - ph)))
            cv2.rectangle(canvas, (px, py), (px + pw, py + ph), 255, -1)
        masks.append(canvas[:, :, None])
    return masks, shape


def _jpeg(frame: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return frame
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def apply_degradation(frame: np.ndarray, profile: MosaicProfile, rng: np.random.Generator) -> np.ndarray:
    out = frame
    if rng.random() < profile.jpeg_prob:
        out = _jpeg(out, int(rng.integers(profile.jpeg_quality[0], profile.jpeg_quality[1] + 1)))
    if rng.random() < profile.soft_blur_prob:
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.3, 0.8)))
    if rng.random() < profile.noise_prob:
        sigma = float(rng.uniform(*profile.noise_sigma))
        if sigma > 0:
            noise = rng.normal(0, sigma, out.shape)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def apply_mosaic_to_clip(
    frames: list[np.ndarray],
    masks: list[np.ndarray],
    profile: MosaicProfile,
    rng: np.random.Generator,
    block_size: int | None = None,
) -> tuple[list[np.ndarray], AppliedParams]:
    """Return mosaic-degraded BGR frames and the parameters used."""
    if profile.blur_sigma_range[1] > 0:
        sigma = float(rng.uniform(*profile.blur_sigma_range))
        feather = max(3, int(sigma * 3) | 1)
        lqs = []
        for frame, mask in zip(frames, masks):
            blurred = cv2.GaussianBlur(frame, (0, 0), sigma)
            alpha = cv2.GaussianBlur(mask[:, :, 0].astype(np.float32) / 255.0, (feather, feather), 0)
            alpha = np.clip(alpha, 0, 1)[:, :, None]
            fused = frame.astype(np.float32) * (1 - alpha) + blurred.astype(np.float32) * alpha
            lqs.append(np.clip(fused, 0, 255).astype(np.uint8))
        params = AppliedParams(0, "blur", 1.0, feather, "blur")
        return [apply_degradation(f, profile, rng) for f in lqs], params

    lo, hi = profile.block_range
    if block_size is None:
        block_size = int(rng.integers(lo, hi + 1))
    block_size = int(np.clip(block_size, max(2, lo), max(2, hi)))
    mode = str(rng.choice(list(profile.modes), p=np.array(profile.mode_weights) / np.sum(profile.mode_weights)))
    rect_ratio = float(rng.uniform(1.1, 1.8))
    if rng.random() < profile.feather_prob:
        feather = int(max(1, block_size * rng.uniform(0.3, 1.8)))
    else:
        feather = -1

    lqs = []
    for frame, mask in zip(frames, masks):
        mosaic, _ = addmosaic_base(
            frame, mask, block_size, model=mode, rect_ratio=rect_ratio, feather=feather
        )
        if profile.block_color_jitter > 0:
            # subtle per-block colour variation
            jitter = rng.normal(0, profile.block_color_jitter, (frame.shape[0] // 8 + 1, frame.shape[1] // 8 + 1, 3))
            jitter = cv2.resize(jitter, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = mask[:, :, 0] > 0
            mosaic = mosaic.astype(np.float32)
            mosaic[m] = np.clip(mosaic[m] + jitter[m], 0, 255)
            mosaic = mosaic.astype(np.uint8)
        lqs.append(apply_degradation(mosaic, profile, rng))
    return lqs, AppliedParams(block_size, mode, rect_ratio, feather, "pixel")
