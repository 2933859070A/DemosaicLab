"""Read-only single-frame preview of the source video pipeline's mosaic detector."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _default_weights() -> Path:
    from lab.detect import resolve_detector
    return Path(resolve_detector())


class Detector:
    """Load only Lada's detector; input/output are full-size HWC BGR uint8."""

    def __init__(self, model_path=None):
        path = (_default_weights() if model_path is None else Path(model_path)).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'找不到检测权重：{path}')
        import torch
        self._rfdetr = path.suffix.lower() == '.onnx'
        if self._rfdetr:
            from lab.rfdetr_detector import RfdetrSegmenter
            self.model = RfdetrSegmenter(path, device='cuda:0' if torch.cuda.is_available() else 'cpu')
            return
        from lada.models.yolo.yolo11_segmentation_model import Yolo11SegmentationModel
        if not torch.cuda.is_available():
            raise RuntimeError('当前视频检测设置需要 CUDA，但没有可用的 CUDA 设备。')
        # Matches restorationpipeline.load_models(..., detect_face_mosaics=False).
        self.model = Yolo11SegmentationModel(str(path), torch.device('cuda:0'),
                                             classes=None, conf=0.15, fp16=True)

    def detect(self, bgr):
        """Return the merged, full-resolution detector mask and detection count."""
        import torch
        if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3
                or bgr.shape[2] != 3 or min(bgr.shape[:2]) == 0):
            raise ValueError('检测预览需要非空 uint8 BGR 视频帧。')
        frame = bgr.copy(order='C')
        if getattr(self, '_rfdetr', False):
            result, = self.model.inference_and_postprocess([torch.from_numpy(frame)], [torch.from_numpy(frame)])
            masks = [item.data[0].numpy() for item in result.masks]
        else:
            from lada.utils.ultralytics_utils import convert_yolo_mask_tensor
            frames = [torch.from_numpy(frame)]
            with torch.inference_mode():
                result, = self.model.inference_and_postprocess(self.model.preprocess(frames), frames)
                masks = [convert_yolo_mask_tensor(result.masks[i], result.orig_shape)[..., 0].cpu().numpy()
                         for i in range(len(result.boxes))]
        merged = np.zeros(frame.shape[:2], np.uint8)
        for mask in masks:
            if mask.shape != merged.shape:
                mask = cv2.resize(mask.astype(np.uint8), (merged.shape[1], merged.shape[0]), interpolation=cv2.INTER_NEAREST)
            merged = np.maximum(merged, (mask > 0).astype(np.uint8) * 255)
        return merged, len(masks)

    def __call__(self, bgr):
        mask, count = self.detect(bgr)
        overlay = bgr.copy(order='C')
        selected = mask > 0
        if selected.any():
            pixels = overlay[selected].astype(np.uint16)
            overlay[selected] = (pixels + (40, 255, 80)) // 2
        return overlay, count
