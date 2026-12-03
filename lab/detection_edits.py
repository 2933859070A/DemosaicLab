"""Portable, user-owned per-frame mosaic mask edits.

The file contains only explicitly edited frames. Missing frame keys continue to
use automatic detection. Masks are losslessly stored as PNG/base64 and tied to a
source path plus frame geometry so they cannot silently be applied elsewhere.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

VERSION = 1


def encode_mask(mask) -> str:
    array = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if array.ndim != 2:
        raise ValueError('检测掩膜必须是二维图像。')
    ok, encoded = cv2.imencode('.png', array)
    if not ok:
        raise ValueError('检测掩膜无法编码。')
    return base64.b64encode(encoded.tobytes()).decode('ascii')


def decode_mask(value, shape=None) -> np.ndarray:
    if not isinstance(value, str) or not value:
        raise ValueError('检测掩膜编码无效。')
    try:
        raw = base64.b64decode(value.encode('ascii'), validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError('检测掩膜不是有效的 base64。') from exc
    mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or (shape is not None and tuple(mask.shape) != tuple(shape)):
        raise ValueError('检测掩膜无法解码或尺寸不符。')
    return (mask > 127).astype(np.uint8) * 255


def save_edits(path, source, width, height, frames):
    payload = {
        'version': VERSION,
        'source': str(Path(source).resolve()),
        'width': int(width),
        'height': int(height),
        'frames': {str(int(index)): encode_mask(mask) for index, mask in sorted(frames.items())},
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    return destination


def load_edits(path, source, width=None, height=None):
    """Read and validate overrides. Returned keys are zero-based frame indices."""
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or payload.get('version') != VERSION:
        raise ValueError('检测标注版本不支持。')
    if Path(payload.get('source', '')).resolve() != Path(source).resolve():
        raise ValueError('检测标注属于另一个输入视频。')
    saved_w, saved_h = payload.get('width'), payload.get('height')
    if (type(saved_w) is not int or type(saved_h) is not int or saved_w < 1 or saved_h < 1
            or width is not None and saved_w != int(width)
            or height is not None and saved_h != int(height)):
        raise ValueError('检测标注的画面尺寸与输入视频不符。')
    raw_frames = payload.get('frames')
    if not isinstance(raw_frames, dict):
        raise ValueError('检测标注缺少帧掩膜。')
    result = {}
    for key, value in raw_frames.items():
        try:
            index = int(key)
        except (ValueError, TypeError) as exc:
            raise ValueError('检测标注帧号无效。') from exc
        if index < 0 or str(index) != str(key):
            raise ValueError('检测标注帧号必须是从 0 开始的整数。')
        result[index] = decode_mask(value, (saved_h, saved_w))
    return result
