"""Optional RF-DETR v6 segmentation adapter for Lada's detector protocol.

The adapter intentionally implements only ``preprocess`` and
``inference_and_postprocess``; the existing mosaic scene/clip pipeline then
consumes ordinary full-frame boxes and masks, unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch


@dataclass
class DetectionBox:
    xyxy: torch.Tensor


@dataclass
class DetectionMask:
    data: torch.Tensor


@dataclass
class DetectionResult:
    orig_img: torch.Tensor
    orig_shape: tuple[int, int]
    boxes: list[DetectionBox]
    masks: list[DetectionMask]


class RfdetrSegmenter:
    INPUT_SIZE = 576
    MOSAIC_CLASS = 1
    DEFAULT_CONF = 0.15

    def __init__(self, model_path, device='cuda:0', fp16=False, conf=DEFAULT_CONF,
                 session=None, providers=None):
        from pathlib import Path
        path = Path(model_path)
        if not path.is_file() or path.suffix.lower() != '.onnx':
            raise FileNotFoundError(f'RF-DETR ONNX model not found: {path}')
        if not 0 <= float(conf) <= 1:
            raise ValueError('RF-DETR confidence must be between 0 and 1')
        self.path = path
        self.conf = float(conf)
        if session is None:
            import onnxruntime as ort
            available = ort.get_available_providers()
            choices = list(providers or (['CUDAExecutionProvider', 'CPUExecutionProvider']
                                         if 'CUDAExecutionProvider' in available
                                         else ['CPUExecutionProvider']))
            self.session = ort.InferenceSession(str(path), providers=choices)
        else:
            self.session = session
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError('RF-DETR ONNX model must have a single image input')
        self.input_name = inputs[0].name
        self.device = torch.device(device)
        self.fp16 = bool(fp16)

    def preprocess(self, images):
        # The public ONNX export accepts a fixed 576x576 RGB tensor.
        return images

    def inference_and_postprocess(self, imgs, orig_imgs):
        outputs = []
        for original in orig_imgs:
            frame = original.detach().cpu().numpy() if isinstance(original, torch.Tensor) else np.asarray(original)
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError('RF-DETR expects uint8 HWC BGR video frames')
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(cv2.resize(frame, (self.INPUT_SIZE, self.INPUT_SIZE),
                                         interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            image = rgb.astype(np.float32) / 255.
            mean = np.array([.485, .456, .406], np.float32)
            std = np.array([.229, .224, .225], np.float32)
            tensor = ((image - mean) / std).transpose(2, 0, 1)[None]
            dets, labels, masks = self.session.run(None, {self.input_name: tensor})
            if dets.ndim != 3 or labels.ndim != 3 or masks.ndim != 4:
                raise ValueError('Unexpected RF-DETR output tensor shapes')
            class_scores = 1. / (1. + np.exp(-np.clip(labels[0], -40, 40)))
            if class_scores.shape[1] <= self.MOSAIC_CLASS:
                raise ValueError('RF-DETR output has no mosaic class')
            scores = class_scores[:, self.MOSAIC_CLASS]
            boxes, binary_masks = [], []
            for i in np.flatnonzero(scores >= self.conf):
                cx, cy, bw, bh = map(float, dets[0, i])
                x0 = int(np.clip((cx - bw / 2) * width, 0, width))
                y0 = int(np.clip((cy - bh / 2) * height, 0, height))
                x1 = int(np.clip((cx + bw / 2) * width, 0, width))
                y1 = int(np.clip((cy + bh / 2) * height, 0, height))
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                mask = cv2.resize(masks[0, i], (width, height), interpolation=cv2.INTER_LINEAR)
                mask = (1. / (1. + np.exp(-np.clip(mask, -40, 40))) >= .5).astype(np.uint8)
                boxes.append(DetectionBox(torch.tensor([[x0, y0, x1, y1]], dtype=torch.float32)))
                binary_masks.append(DetectionMask(torch.from_numpy(mask[None])))
            outputs.append(DetectionResult(torch.as_tensor(frame), (height, width), boxes, binary_masks))
        return outputs
