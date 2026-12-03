"""Paired real-data dataset (lq/gt frame or clip pairs)."""

from __future__ import annotations

import glob
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.utils.data as data

from lada.models.basicvsrpp.mmagic.data_sample import DataSample
from lada.models.basicvsrpp.mmagic.registry import DATASETS
from lada.utils import image_utils

VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".webm")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def _files(root: Path) -> dict[str, Path]:
    out = {}
    for e in VIDEO_EXTS + IMAGE_EXTS:
        for p in root.glob(f"*{e}"):
            out[p.stem] = p
    return out


def _read(path: Path, n: int) -> list[np.ndarray]:
    if path.suffix.lower() in IMAGE_EXTS:
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(path)
        return [img.copy() for _ in range(n)]
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < n:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(path)
    while len(frames) < n:
        frames.append(frames[-1].copy())
    return frames


@DATASETS.register_module()
class PairedClipDataset(data.Dataset):
    """Read ``<root>/lq`` and ``<root>/gt`` with matching file stems.

    Each item yields ``num_frame`` frames.  Handy for fine-tuning on real
    "mosaic / clean" pairs instead of synthetic mosaics.
    """

    def __init__(self, clip_root: str, num_frame: int = 8, lq_size: int = 256,
                 deterministic: bool = False, **_unused):
        super().__init__()
        root = Path(clip_root)
        self.lq = _files(root / "lq")
        self.gt = _files(root / "gt")
        self.keys = sorted(set(self.lq) & set(self.gt))
        if not self.keys:
            raise FileNotFoundError(
                f"No matching pairs under {root}/lq and {root}/gt"
            )
        self.num_frame = int(num_frame)
        self.lq_size = int(lq_size)

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int):
        key = self.keys[index]
        lq_frames = _read(self.lq[key], self.num_frame)
        gt_frames = _read(self.gt[key], self.num_frame)
        lq_frames = [cv2.resize(f, (self.lq_size, self.lq_size), interpolation=cv2.INTER_AREA) for f in lq_frames]
        gt_frames = [cv2.resize(f, (self.lq_size, self.lq_size), interpolation=cv2.INTER_AREA) for f in gt_frames]
        lq_t = image_utils.img2tensor(lq_frames, float32=False, bgr2rgb=True)
        gt_t = image_utils.img2tensor(gt_frames, float32=False, bgr2rgb=True)
        ds = DataSample(gt_img=torch.stack(gt_t, dim=0))
        ds.set_predefined_data({
            "img": lq_t,
            "img_channel_order": "rgb",
            "img_color_type": "color",
            "gt_img": gt_t,
            "gt_path": str(self.gt[key]),
            "gt_channel_order": "rgb",
            "gt_color_type": "color",
            "key": key,
            "fps": 24,
        })
        return {"inputs": torch.stack(lq_t, dim=0), "data_samples": ds}
