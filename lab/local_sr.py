"""Classical iterative back-projection (IBP) on one already-restored crop.

No learned weights, reference image, external process or network. Preserve the
original renderer exactly outside the mask and when there is no enlargement.
"""
from __future__ import annotations

import cv2
import numpy as np


def backproject_crop(low: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Upsample uint8 HWC pixels; all iterative float buffers are <=2x the input."""
    h, w = low.shape[:2]
    nh, nw = map(int, size_hw)
    if low.dtype != np.uint8 or low.ndim != 3 or low.shape[-1] != 3 or min(h, w, nh, nw) < 1:
        raise ValueError('expected a non-empty uint8 three-channel crop and positive output size')
    if h == nh and w == nw:
        return low.copy()
    if nh < h or nw < w:
        return cv2.resize(low, (nw, nh), interpolation=cv2.INTER_AREA)
    # A low-resolution observation is the area average of its enlarged patch.
    # Upsample its reprojection residual, taking small steps to limit ringing.
    sh, sw = min(nh, 2*h), min(nw, 2*w)
    obs = low.astype(np.float32)
    high = cv2.resize(obs, (sw, sh), interpolation=cv2.INTER_CUBIC)
    for _ in range(4):
        residual = obs - cv2.resize(high, (w, h), interpolation=cv2.INTER_AREA)
        high += 0.65 * cv2.resize(residual, (sw, sh), interpolation=cv2.INTER_CUBIC)
        np.clip(high, 0.0, 255.0, out=high)
    result = np.rint(high).astype(np.uint8)
    if (sh, sw) != (nh, nw):
        result = cv2.resize(result, (nw, nh), interpolation=cv2.INTER_CUBIC)
    return result


def enhance_masked_crop(low, baseline, mask):
    """Keep the renderer's native resize outside the (full-size) mask.

    Accept either OpenCV arrays or HWC torch tensors; GPU video transfers only
    the small unpadded input patch to the CPU OpenCV backend. No global resize.
    """
    nh, nw = baseline.shape[:2]
    h, w = low.shape[:2]
    if nh < h or nw < w or (h, w) == (nh, nw):
        return baseline
    if isinstance(low, np.ndarray):
        inside = np.asarray(mask).reshape(nh, nw) > 0
        return np.where(inside[:, :, None], backproject_crop(low, (nh, nw)), baseline)
    import torch
    patch = backproject_crop(low.detach().to(device='cpu').numpy(), (nh, nw))
    result = torch.from_numpy(patch).to(device=baseline.device, dtype=baseline.dtype)
    inside = mask.reshape(nh, nw, 1).to(device=baseline.device) > 0
    return torch.where(inside, result, baseline)
