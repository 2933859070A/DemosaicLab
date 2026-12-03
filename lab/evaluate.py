"""Quick PSNR/SSIM evaluation on synthetic mosaics from the held-out val clips."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from lab import LAB_ROOT  # noqa: E402


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float32) - b.astype(np.float32)
    mse = float((d * d).mean())
    return 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-9))


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a restoration model on synthetic mosaics")
    ap.add_argument("--model", default=str(LAB_ROOT / "models" / "pretrained" / "lada_mosaic_restoration_model_generic_v1.2.pth"))
    ap.add_argument("--profile", default="mixed")
    ap.add_argument("--data-root", default="datasets/clips/val")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--lq-size", type=int, default=256)
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    from lab.dataset import MosaicClipDataset
    from lada.models.basicvsrpp.inference import load_model

    ds = MosaicClipDataset(
        args.data_root, profile=args.profile, num_frame=args.frames,
        lq_size=args.lq_size, deterministic=True, seed=2024,
    )
    model = load_model(None, args.model, device="cuda" if torch.cuda.is_available() else "cpu", fp16=args.fp16)

    base_scores, model_scores = [], []
    n = min(args.samples, len(ds))
    for i in range(n):
        s = ds[i]
        lq = s["inputs"].float().div(255.0).unsqueeze(0)
        gt = s["data_samples"].gt_img.float().div(255.0)
        gt_np = (gt * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        lq_np = (lq[0] * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        base_scores.append(np.mean([psnr(lq_np[t], gt_np[t]) for t in range(len(gt_np))]))
        x = lq.to("cuda" if torch.cuda.is_available() else "cpu")
        if args.fp16:
            x = x.half()
        with torch.inference_mode():
            out = model(inputs=x)[0].float().clamp(0, 1)
        out_np = (out * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        model_scores.append(np.mean([psnr(out_np[t], gt_np[t]) for t in range(len(gt_np))]))
        print(f"  [{i+1}/{n}] input {base_scores[-1]:.2f} dB -> model {model_scores[-1]:.2f} dB", flush=True)

    print("=" * 50)
    print(f"profile      : {args.profile}")
    print(f"samples      : {n} x {args.frames} frames")
    print(f"input PSNR   : {np.mean(base_scores):.2f} dB")
    print(f"model PSNR   : {np.mean(model_scores):.2f} dB")
    print(f"improvement  : {np.mean(model_scores) - np.mean(base_scores):+.2f} dB")


if __name__ == "__main__":
    main()
