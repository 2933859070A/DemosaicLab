"""On-the-fly dataset: clean clips -> synthetic mosaic clips.

The model itself is mask-free (same as Lada's BasicVSR++ restorer): it receives
the degraded frames and learns to reproduce the clean frames.  Masks only drive
where the mosaic is drawn.
"""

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

from .masks import apply_mosaic_to_clip, make_mask_sequence
from .profiles import get_profile


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _list_clips(root: str) -> list[str]:
    exts = ("*.mp4", "*.mkv", "*.avi", "*.mov", "*.webm")
    files: list[str] = []
    for e in exts:
        files.extend(glob.glob(str(Path(root) / "**" / e), recursive=True))
    for e in IMAGE_EXTS:
        files.extend(glob.glob(str(Path(root) / "**" / f"*{e}"), recursive=True))
    return sorted(files)


@DATASETS.register_module()
class MosaicClipDataset(data.Dataset):
    """Random clip / crop / mask / mosaic sampler.

    Args:
        clip_root: directory with short clean clips (mp4) produced by
            ``python -m lab.cli prepare``.
        profile: one of :data:`lab.profiles.PROFILES`.
        num_frame: frames per training sample (keep 8 on 11 GB cards).
        lq_size: network input size (256 matches Lada inference).
        crop_size: size of the random square crop before resizing.
        deterministic: use a fixed RNG seed per item (for validation).
    """

    def __init__(
        self,
        clip_root: str,
        profile: str = "mixed",
        num_frame: int = 8,
        lq_size: int = 256,
        crop_size: int = 384,
        deterministic: bool = False,
        seed: int = 1234,
        **_unused,
    ):
        super().__init__()
        self.clips = _list_clips(clip_root)
        if not self.clips:
            raise FileNotFoundError(
                f"No clips found under {clip_root}. Run `python -m lab.cli prepare` first."
            )
        self.profile = get_profile(profile)
        self.num_frame = int(num_frame)
        self.lq_size = int(lq_size)
        self.crop_size = int(crop_size)
        self.deterministic = deterministic
        self.seed = seed
        self._frame_counts: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.clips)

    def _count_frames(self, path: str) -> int:
        if path not in self._frame_counts:
            if Path(path).suffix.lower() in IMAGE_EXTS:
                self._frame_counts[path] = 1
            else:
                cap = cv2.VideoCapture(path)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                self._frame_counts[path] = max(1, n)
        return self._frame_counts[path]

    def _read_frames(self, path: str, start: int) -> list[np.ndarray]:
        if Path(path).suffix.lower() in IMAGE_EXTS:
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Unable to decode {path}")
            return [frame.copy() for _ in range(self.num_frame)]
        cap = cv2.VideoCapture(path)
        total = self._count_frames(path)
        start = max(0, min(start, max(0, total - self.num_frame)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames: list[np.ndarray] = []
        while len(frames) < self.num_frame:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        if not frames:
            raise RuntimeError(f"Unable to decode {path}")
        while len(frames) < self.num_frame:
            frames.append(frames[-1].copy())
        return frames

    def _crop_and_resize(self, frames: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
        h, w = frames[0].shape[:2]
        cs = min(self.crop_size, h, w)
        # centre-biased crop: most source material keeps the subject centred
        cx = int(w / 2 + rng.uniform(-0.18, 0.18) * w)
        cy = int(h / 2 + rng.uniform(-0.18, 0.18) * h)
        x0 = int(np.clip(cx - cs / 2, 0, w - cs))
        y0 = int(np.clip(cy - cs / 2, 0, h - cs))
        out = []
        for f in frames:
            c = f[y0:y0 + cs, x0:x0 + cs]
            if cs != self.lq_size:
                c = cv2.resize(c, (self.lq_size, self.lq_size), interpolation=cv2.INTER_AREA)
            out.append(np.ascontiguousarray(c))
        return out

    def _tight_crop(self, frames: list[np.ndarray], masks: list[np.ndarray]):
        """Crop around the mask like Lada's inference clip builder.

        Lada crops the detected box + 6% border, pads to square and resizes to
        256.  Training on loose 256 crops teaches the network a different
        context distribution, so mirror the inference crop here.
        """
        union = np.maximum.reduce([m[:, :, 0] for m in masks])
        ys, xs = np.where(union > 0)
        if len(xs) == 0:
            return frames, masks
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        border = max(12, int(max(bw, bh) * 0.06))
        side = max(bw, bh) + 2 * border
        h, w = self.lq_size, self.lq_size
        if side >= min(h, w):
            side = min(h, w)
            x0, y0 = 0, 0
        else:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            x0 = int(np.clip(cx - side // 2, 0, w - side))
            y0 = int(np.clip(cy - side // 2, 0, h - side))
        cropped_frames = []
        for f in frames:
            c = f[y0:y0 + side, x0:x0 + side]
            if side != self.lq_size:
                c = cv2.resize(c, (self.lq_size, self.lq_size), interpolation=cv2.INTER_LINEAR)
            cropped_frames.append(np.ascontiguousarray(c))
        cropped_masks = []
        for m in masks:
            c = m[y0:y0 + side, x0:x0 + side]
            if side != self.lq_size:
                c = cv2.resize(c, (self.lq_size, self.lq_size), interpolation=cv2.INTER_NEAREST)
            if c.ndim == 2:
                c = c[:, :, None]
            cropped_masks.append(np.ascontiguousarray(c))
        return cropped_frames, cropped_masks

    def __getitem__(self, index: int):
        last_err = None
        for attempt in range(4):
            path = self.clips[(index + attempt) % len(self.clips)]
            rng = np.random.default_rng(self.seed + index if self.deterministic else None)
            try:
                total = self._count_frames(path)
                if total > self.num_frame:
                    start = int(rng.integers(0, total - self.num_frame + 1))
                else:
                    start = 0
                frames = self._read_frames(path, start)
                break
            except Exception as e:  # corrupt / partially written clip
                last_err = e
        else:
            raise RuntimeError(f"Could not read a valid clip near index {index}: {last_err}")
        frames = self._crop_and_resize(frames, rng)

        masks, shape = make_mask_sequence(
            self.lq_size, self.lq_size, self.profile, self.num_frame, rng
        )
        frames, masks = self._tight_crop(frames, masks)
        lqs, params = apply_mosaic_to_clip(frames, masks, self.profile, rng)

        gt_tensors = image_utils.img2tensor(frames, float32=False, bgr2rgb=True)
        lq_tensors = image_utils.img2tensor(lqs, float32=False, bgr2rgb=True)

        data_sample = DataSample(gt_img=torch.stack(gt_tensors, dim=0))
        data_sample.set_predefined_data({
            "img": lq_tensors,
            "img_channel_order": "rgb",
            "img_color_type": "color",
            "gt_img": gt_tensors,
            "gt_path": path,
            "gt_channel_order": "rgb",
            "gt_color_type": "color",
            "key": Path(path).stem,
            "fps": 24,
            "mosaic_profile": self.profile.name,
            "mosaic_params": {
                "block_size": params.block_size,
                "mode": params.mode,
                "feather": params.feather,
                "shape": shape,
            },
        })
        return {"inputs": torch.stack(lq_tensors, dim=0), "data_samples": data_sample}
