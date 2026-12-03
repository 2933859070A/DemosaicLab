"""Restore a still image (one or more mosaic regions)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from lab import LAB_ROOT  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def imread(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Unable to read image: {path}")
    return img


def imwrite(path: str, img: np.ndarray) -> None:
    ext = Path(path).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        path = str(Path(path).with_suffix(".png"))
        ext = ".png"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 95] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"Unable to encode {path}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(path)


def square_box(box, shape, margin: float = 0.08):
    h, w = shape[:2]
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    side = int(side * (1 + margin * 2))
    side = max(32, side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(max(0, cx - side / 2))
    y0 = int(max(0, cy - side / 2))
    x1 = int(min(w, x0 + side))
    y1 = int(min(h, y0 + side))
    return x0, y0, x1, y1


def restore_region(model, img: np.ndarray, mask: np.ndarray, box, size: int = 256, seq: int = 8, fp16: bool = False, local_sr: bool = False):
    h, w = img.shape[:2]
    box = square_box(box, img.shape)
    x0, y0, x1, y1 = box
    crop = img[y0:y1, x0:x1].copy()
    crop_mask = mask[y0:y1, x0:x1].copy()
    ch, cw = crop.shape[:2]
    # resize longest side to `size`, then pad to square (reflect, like Lada clips)
    scale = size / max(ch, cw)
    nw, nh = max(2, int(round(cw * scale))), max(2, int(round(ch * scale)))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    small_mask = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    pad_h, pad_w = size - nh, size - nw
    top, left = pad_h // 2, pad_w // 2
    canvas = cv2.copyMakeBorder(small, top, pad_h - top, left, pad_w - left, cv2.BORDER_REFLECT_101)
    mcanvas = cv2.copyMakeBorder(small_mask, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=0)

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(rgb).permute(2, 0, 1)
    batch = t.unsqueeze(0).unsqueeze(0).repeat(1, seq, 1, 1, 1)
    device = next(model.parameters()).device
    dtype = torch.float16 if fp16 else torch.float32
    batch = batch.to(device=device, dtype=dtype)
    with torch.inference_mode():
        out = model(inputs=batch)
    out = out[0, seq // 2].float().clamp(0, 1).mul(255).round().to(torch.uint8)
    out = out.permute(1, 2, 0).cpu().numpy()  # RGB
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    # undo padding and resizing
    low = out[top:top + nh, left:left + nw]
    out = cv2.resize(low, (cw, ch), interpolation=cv2.INTER_LANCZOS4)
    if local_sr:
        from lab.local_sr import enhance_masked_crop
        out = enhance_masked_crop(low, out, crop_mask)
    alpha_small = mcanvas[top:top + nh, left:left + nw]
    alpha_small = cv2.resize(alpha_small, (cw, ch), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(alpha_small, (0, 0), max(1.0, min(ch, cw) * 0.02)).astype(np.float32) / 255.0
    alpha = np.clip(alpha[..., None], 0, 1)
    result = img.copy()
    region = result[y0:y1, x0:x1].astype(np.float32)
    region = region * (1 - alpha) + out.astype(np.float32) * alpha
    result[y0:y1, x0:x1] = np.clip(region, 0, 255).astype(np.uint8)
    return result, (x0, y0, x1, y1)


def load_model(path: str | None, fp16: bool, device: str | None = None):
    from lada.models.basicvsrpp.inference import load_model as lada_load_model

    if path is None:
        path = str(LAB_ROOT / "models" / "pretrained" / "lada_mosaic_restoration_model_generic_v1.2.pth")
    if not Path(path).exists():
        raise FileNotFoundError(f"Restoration model not found: {path}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return lada_load_model(None, path, device=device, fp16=fp16)


def infer_one(
    img: np.ndarray,
    model,
    segmenter,
    box: str | None = None,
    full: bool = False,
    fp16: bool = False,
    seq: int = 8,
    conf: float = 0.25,
    local_sr: bool = False,
    speculative=None,
    speculative_strength: int = 100,
) -> tuple[np.ndarray, int]:
    if full:
        items = [(np.full(img.shape[:2], 255, np.uint8), (0, 0, img.shape[1] - 1, img.shape[0] - 1), 1.0)]
    elif box:
        vals = [int(v) for v in box.replace(" ", "").split(",")]
        if len(vals) != 4:
            raise SystemExit("--box expects x0,y0,x1,y1")
        b = (vals[0], vals[1], vals[2], vals[3])
        m = np.zeros(img.shape[:2], np.uint8)
        m[max(0, b[1]):b[3], max(0, b[0]):b[2]] = 255
        items = [(m, b, 1.0)]
    else:
        if segmenter is None:
            raise SystemExit("No detector available; pass --box x0,y0,x1,y1 or --full")
        items = segmenter.detect(img)
        items = [it for it in items if it[2] >= conf]
    if not items:
        return img.copy(), 0

    out = img.copy()
    for mask, det_box, _score in items:
        out, _ = restore_region(model, out, mask, det_box, seq=seq, fp16=fp16, local_sr=local_sr)
        if speculative is not None:
            from lab.speculative_fill import apply
            out = apply(speculative, out, mask, speculative_strength)
    return out, len(items)


def _image_jobs(inp, out_root):
    if not inp.exists():
        raise ValueError(f'找不到输入：{inp}')
    is_file = inp.is_file()
    files = [inp] if is_file else sorted(p for p in inp.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not is_file:
        base, root = inp.resolve(), out_root.resolve()
        excluded = {base / '_restored'}
        if root != base and root.is_relative_to(base):
            excluded.add(root)
        files = [p for p in files if not any(d in p.resolve().parents for d in excluded)]
    if not files:
        raise ValueError('没有可处理的图片。')
    if is_file and out_root.suffix.lower() in IMAGE_EXTS and not out_root.is_dir():
        outputs = [out_root]
    else:
        outputs = [out_root / (p.relative_to(inp).parent if not is_file else Path()) /
                   (p.stem + '_restored.png') for p in files]
    return list(zip(files, outputs))


def main() -> None:
    ap = argparse.ArgumentParser(description="Restore mosaic regions in images")
    ap.add_argument("--input", required=True, help="image file or directory")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=None, help="Lada-format restoration checkpoint")
    ap.add_argument("--detector", default=None)
    ap.add_argument("--box", default=None, help="x0,y0,x1,y1 (manual region)")
    ap.add_argument("--full", action="store_true", help="restore the whole image")
    ap.add_argument("--no-detect", action="store_true")
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument('--local-sr', action='store_true', help='Use local non-generative iterative back-projection on enlarged restored regions')
    ap.add_argument('--speculative-model', type=Path, default=None, help='Optional speculative completion checkpoint')
    ap.add_argument('--speculative-strength', type=int, default=100, metavar='0..100')
    ap.add_argument("--debug-mask", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.speculative_strength <= 100:
        ap.error('--speculative-strength must be between 0 and 100')
    speculative = None
    if args.speculative_model is not None:
        if not args.speculative_model.resolve().is_file():
            ap.error(f'speculative model not found: {args.speculative_model}')
        from lab.speculative_fill import load as load_speculative
        speculative = load_speculative(args.speculative_model, device='cuda' if torch.cuda.is_available() else 'cpu')

    try:
        jobs = _image_jobs(Path(args.input), Path(args.output))
    except (OSError, ValueError) as exc:
        ap.error(str(exc))

    fp16 = not args.no_fp16 and torch.cuda.is_available()
    model = load_model(args.model, fp16)
    segmenter = None
    if not args.no_detect and not args.box and not args.full:
        from lab.detect import MosaicSegmenter
        segmenter = MosaicSegmenter(args.detector, device="cuda" if torch.cuda.is_available() else "cpu", fp16=fp16, conf=args.conf)

    total_regions = 0
    for src, dst in jobs:
        img = imread(str(src))
        out, n = infer_one(img, model, segmenter, box=args.box, full=args.full, fp16=fp16,
                           seq=args.seq, conf=args.conf, local_sr=args.local_sr,
                           speculative=speculative, speculative_strength=args.speculative_strength)
        total_regions += n
        imwrite(str(dst), out)
        print(f"{src.name} -> {dst.name} ({n} region(s))")
    print(f"Done. {len(jobs)} image(s), {total_regions} region(s) restored.")


if __name__ == "__main__":
    main()
