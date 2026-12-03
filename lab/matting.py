"""AI 抠图选目标：复用本机「鲜艺AI抠图」自带的 rmbg.onnx。

用矩形框选参考目标时，框里难免带进背景；背景的特征点和纹理都会被当成目标，
既干扰定位，也干扰后面的细节融合。这里直接调用同一套背景移除网络
（RMBG-1.4 / IS-Net，`E:\\APP\\抠图\\rmbg.onnx`），只保留框内的前景。

纯本地推理：不联网、不训练、不写文件（除非调用方自己保存）。
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

import cv2
import numpy as np

MODEL_NAME = 'rmbg.onnx'
# 鲜艺AI抠图 的安装位置；用户自己的软件，不复制、不改动，只读模型文件。
DEFAULT_PATHS = (
    r'E:\APP\抠图\rmbg.onnx',
    r'E:\APP\抠图\mg.onnx',
)
_SIZE = 1024
_MEAN = 0.5
_STD = 0.5


def _candidates(path=None):
    for item in (path, os.environ.get('DEMOSAIC_MATTING_MODEL')):
        if item:
            yield Path(item)
    from lab import LAB_ROOT, PORTABLE
    yield LAB_ROOT / 'models' / 'pretrained' / MODEL_NAME
    for item in (() if PORTABLE else DEFAULT_PATHS):
        yield Path(item)


def resolve_model(path=None) -> Path:
    """Find a background-removal model, preferring an explicit path."""
    tried = []
    for candidate in _candidates(path):
        tried.append(str(candidate))
        if candidate.is_file() and candidate.suffix.lower() == '.onnx':
            return candidate
    raise FileNotFoundError(
        '找不到抠图模型 rmbg.onnx。已查找：' + '、'.join(tried) +
        '。把 rmbg.onnx 复制到 models/pretrained/，或用环境变量 DEMOSAIC_MATTING_MODEL 指定路径。')


def available(path=None) -> bool:
    try:
        resolve_model(path)
    except FileNotFoundError:
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _rgb(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('抠图需要 uint8 RGB 图像。')
    return np.ascontiguousarray(image)


class BackgroundRemover:
    """RMBG-1.4 on onnxruntime. CPU is enough: one 1024² pass takes about a second."""

    def __init__(self, model_path=None, size=_SIZE, providers=None):
        self.path = resolve_model(model_path)
        self.size = int(size)
        self.providers = list(providers or ['CPUExecutionProvider'])
        self._session = None
        self._input = None

    @property
    def session(self):
        if self._session is None:
            try:
                import onnxruntime
            except ImportError as exc:  # pragma: no cover - environment specific
                raise RuntimeError('需要 onnxruntime 才能抠图：pip install onnxruntime') from exc
            self._session = onnxruntime.InferenceSession(str(self.path), providers=self.providers)
            self._input = self._session.get_inputs()[0].name
        return self._session

    def matte(self, image) -> np.ndarray:
        """Return a float32 alpha map in 0..1 at the input resolution."""
        rgb = _rgb(image)
        height, width = rgb.shape[:2]
        side = self.size
        small = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
        batch = ((small - _MEAN) / _STD).transpose(2, 0, 1)[None]
        alpha = self.session.run(None, {self._input: batch})[0]
        alpha = np.asarray(alpha).reshape(alpha.shape[-2], alpha.shape[-1])
        if (alpha.shape[1], alpha.shape[0]) != (width, height):
            alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha, 0., 1.).astype(np.float32)


_MODELS: dict[str, BackgroundRemover] = {}


def load_model(path=None) -> BackgroundRemover:
    """Cache one session per model file: the GUI asks for it repeatedly."""
    key = str(resolve_model(path))
    model = _MODELS.get(key)
    if model is None:
        model = _MODELS[key] = BackgroundRemover(key)
    return model


def _box(image, box):
    height, width = image.shape[:2]
    try:
        x0, y0, x1, y1 = (int(v) for v in box)
    except (TypeError, ValueError) as exc:
        raise ValueError('参考目标框需要四个整数坐标。') from exc
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('参考目标框超出图像范围。')
    if min(x1 - x0, y1 - y0) < 12:
        raise ValueError('参考目标框太小（至少 12×12）。')
    return x0, y0, x1, y1


def _crop_alpha(model, image, box, padding=.2):
    """Matte a padded crop: small targets keep far more edge detail than a full-frame pass."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    pad = int(round(max(x1 - x0, y1 - y0) * float(padding)))
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(width, x1 + pad), min(height, y1 + pad)
    alpha = np.zeros((height, width), np.float32)
    alpha[cy0:cy1, cx0:cx1] = model.matte(image[cy0:cy1, cx0:cx1])
    return alpha


def target_mask(image, box, *, alpha=None, model=None, threshold=.5, padding=.2) -> np.ndarray:
    """Foreground-only mask (uint8 0/255) for ``box`` on the reference image.

    ``alpha`` lets callers pass an already computed matte (tests, or a cached
    full-frame pass) instead of running the network again.
    """
    rgb = _rgb(image)
    x0, y0, x1, y1 = _box(rgb, box)
    if alpha is None:
        model = load_model() if model is None else model
        area = (x1 - x0) * (y1 - y0)
        alpha = (_crop_alpha(model, rgb, (x0, y0, x1, y1), padding)
                 if area <= .5 * rgb.shape[0] * rgb.shape[1] else model.matte(rgb))
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.shape != rgb.shape[:2]:
        raise ValueError('抠图结果与参考图尺寸不符。')
    keep = (alpha > float(threshold)).astype(np.uint8) * 255
    keep[:y0] = 0
    keep[y1:] = 0
    keep[:, :x0] = 0
    keep[:, x1:] = 0
    if keep.any():
        kernel = np.ones((3, 3), np.uint8)
        opened = cv2.morphologyEx(keep, cv2.MORPH_OPEN, kernel)
        if opened.any():
            keep = opened
    if not keep.any():
        # 抠图认为框内全是背景：宁可退回矩形，也不要给出空目标。
        keep[y0:y1, x0:x1] = 255
    return keep


def mask_box(mask):
    """Bounding box of a non-zero mask, or None."""
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[..., 0]
    rows = np.flatnonzero(array.any(axis=1))
    cols = np.flatnonzero(array.any(axis=0))
    if not len(rows) or not len(cols):
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def encode_mask(mask) -> str:
    """Base64 PNG, so one marking file stays self-contained and small."""
    array = np.asarray(mask, dtype=np.uint8)
    if array.ndim == 3:
        array = array[..., 0]
    ok, buffer = cv2.imencode('.png', array)
    if not ok:
        raise ValueError('掩膜无法编码。')
    return base64.b64encode(buffer.tobytes()).decode('ascii')


def decode_mask(text) -> np.ndarray:
    if not isinstance(text, str) or not text:
        raise ValueError('掩膜必须是 base64 字符串。')
    try:
        data = base64.b64decode(text.encode('ascii'), validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError('掩膜不是有效的 base64。') from exc
    array = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if array is None or not array.any():
        raise ValueError('掩膜无法解码或为空。')
    return (array > 127).astype(np.uint8) * 255


def draw_mask(rgb, mask, colour=(255, 210, 60), dim=.55):
    """Preview: keep the matted foreground, dim the background, outline the target."""
    image = np.asarray(rgb, dtype=np.uint8).copy()
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[..., 0]
    inside = array > 127
    shown = (image.astype(np.float32) * (1. - float(dim))).astype(np.uint8)
    shown[inside] = image[inside]
    contours, _ = cv2.findContours(inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(shown, contours, -1, tuple(int(v) for v in colour), 2)
    return shown


def mask_polygon(mask, epsilon=.004, limit=240):
    """Simplified outline of the largest component, as Nx2 float32 (or None)."""
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[..., 0]
    inside = (array > 127).astype(np.uint8)
    if not inside.any():
        return None
    contours, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 36:
        return None
    # Keep the real outline: a body part is usually concave, and the hull would
    # put background back inside the drawn target.
    approx = cv2.approxPolyDP(largest, float(epsilon) * cv2.arcLength(largest, True), True)
    points = approx.reshape(-1, 2).astype(np.float32)
    if len(points) < 3:
        return None
    if len(points) > limit:
        step = int(np.ceil(len(points) / limit))
        points = points[::step]
    return points
