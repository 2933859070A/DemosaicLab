"""Convert training checkpoints into Lada-compatible inference weights."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def _load_state(path: str) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise SystemExit(f"{path} is not a state dict")
    # strip DDP prefixes
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in obj.items()}


def export_checkpoint(src: str, dst: str, prefer_ema: bool = True, verify: bool = False) -> str:
    sd = _load_state(src)
    gen = {k[len("generator."):]: v for k, v in sd.items()
           if k.startswith("generator.") and not k.startswith("generator_ema.")}
    ema = {k[len("generator_ema."):]: v for k, v in sd.items()
           if k.startswith("generator_ema.")}
    if not gen and not ema:
        raise SystemExit(f"No generator.* weights found in {src}")
    use = ema if (prefer_ema and ema) else gen
    if not use:
        use = gen
    # Lada's inference model uses generator_ema, so write both prefixes.
    out = {}
    out.update({f"generator.{k}": v for k, v in use.items()})
    out.update({f"generator_ema.{k}": v for k, v in use.items()})
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_suffix(dst_p.suffix + ".tmp")
    torch.save(out, tmp)
    os.replace(tmp, dst_p)
    print(f"[export] {src} -> {dst_p}  ({dst_p.stat().st_size / 1024**2:.1f} MB, {len(use)} tensors)")

    if verify:
        verify_inference(dst)
    return str(dst_p)


def export_stage1_init(src: str, dst: str) -> str:
    """Strip the EMA copy so stage-1 training loads without a huge warning."""
    sd = _load_state(src)
    gen = {f"generator.{k[len('generator.'):]}": v for k, v in sd.items()
           if k.startswith("generator.") and not k.startswith("generator_ema.")}
    if not gen:
        gen = {f"generator.{k}": v for k, v in sd.items()}
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(gen, dst_p)
    print(f"[export] stage-1 init -> {dst_p} ({len(gen)} tensors)")
    return str(dst_p)


def verify_inference(path: str, device: str = "cuda") -> None:
    from lada.models.basicvsrpp.inference import load_model
    model = load_model(None, path, device=device, fp16=False)
    import torch
    x = torch.rand(1, 3, 3, 256, 256, device=device)
    with torch.no_grad():
        y = model(inputs=x)
    assert tuple(y.shape) == (1, 3, 3, 256, 256), y.shape
    print(f"[verify] model loaded and produced {tuple(y.shape)} on {device}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a checkpoint for Lada")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    export_checkpoint(args.input, args.output, prefer_ema=not args.no_ema, verify=args.verify)


if __name__ == "__main__":
    main()
