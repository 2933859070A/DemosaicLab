"""Thin wrapper around Lada's YOLO mosaic segmentation model."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from lab import LAB_ROOT, LADA_INTERNAL, PORTABLE

DEFAULT_DETECTOR = LAB_ROOT / "models" / "pretrained" / "lada_mosaic_detection_model_v4_fast.pt"


def resolve_detector(path: str | None = None) -> str:
    candidates = [
        path,
        os.environ.get("LADA_DETECTOR"),
        str(DEFAULT_DETECTOR),
        None if PORTABLE else str(LADA_INTERNAL / 'model_weights' / DEFAULT_DETECTOR.name),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError(
        "Mosaic detector not found. Copy lada_mosaic_detection_model_v4_fast.pt "
        "into models/pretrained/ or pass --detector."
    )


class MosaicSegmenter:
    def __init__(self, model_path: str | None = None, device: str = "cuda", fp16: bool = False, conf: float = 0.25):
        from lada.models.yolo.yolo11_segmentation_model import Yolo11SegmentationModel

        self.device = device
        self.model = Yolo11SegmentationModel(
            resolve_detector(model_path), device=device, fp16=fp16, conf=conf
        )

    def detect(self, bgr: np.ndarray):
        """Return list of (mask uint8 HxW, box xyxy int, score float).

        The mask is resized to ``bgr``'s size: the YOLO head returns masks at its
        letterboxed input resolution, and every caller indexes them with
        full-frame coordinates.
        """
        import torch
        import cv2

        img = torch.from_numpy(np.ascontiguousarray(bgr))  # CPU; wrapper moves to device
        pre = self.model.preprocess([img])
        results = self.model.inference_and_postprocess(pre, [img])
        out = []
        r = results[0]
        if r.masks is None or r.boxes is None or len(r.boxes) == 0:
            return out
        masks = r.masks.data
        if masks.ndim == 4:
            masks = masks[:, 0]
        boxes = r.boxes.xyxy.detach().cpu().numpy()
        scores = r.boxes.conf.detach().cpu().numpy()
        height, width = bgr.shape[:2]
        for i in range(len(boxes)):
            m = (masks[i].detach().cpu().numpy() > 0.5).astype(np.uint8) * 255
            if m.shape[:2] != (height, width):
                m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
            x0, y0, x1, y1 = [int(v) for v in boxes[i]]
            out.append((m, (x0, y0, x1, y1), float(scores[i])))
        return out


def merge_masks(items, shape) -> np.ndarray:
    import cv2

    merged = np.zeros(shape[:2], np.uint8)
    for m, _box, _score in items:
        if m.shape[:2] != shape[:2]:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        merged = np.maximum(merged, m)
    return merged
