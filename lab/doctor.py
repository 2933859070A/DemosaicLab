"""Environment / installation check."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab import LAB_ROOT  # noqa: E402


def _check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'OK ' if ok else '!! '}] {label}{(' - ' + detail) if detail else ''}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", action="store_true", help="load the model and run one forward pass")
    args = ap.parse_args()

    ok = True
    ok &= _check("project", LAB_ROOT.exists(), str(LAB_ROOT))
    try:
        import torch
        print(f"      torch {torch.__version__}, cuda={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"      GPU: {torch.cuda.get_device_name(0)} "
                  f"({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB)")
        else:
            ok = False
    except Exception as e:  # noqa: BLE001
        print(f"[!! ] torch import failed: {e}")
        ok = False
    try:
        import mmengine
        print(f"      mmengine {mmengine.__version__}")
    except Exception as e:  # noqa: BLE001
        print(f"[!! ] mmengine import failed: {e}")
        ok = False

    ok &= _check("ffmpeg", shutil.which("ffmpeg") is not None)
    from lab import PORTABLE, VENDOR_ROOT
    ok &= _check('ffprobe', shutil.which('ffprobe') is not None)
    if PORTABLE:
        ok &= _check('bundled Lada source', (VENDOR_ROOT / 'lada/cli/main.py').is_file())
    else:
        try:
            from lab.infer_video import find_lada_cli
            lada_cli = find_lada_cli()
            ok &= _check('lada-cli', True, str(lada_cli))
        except Exception as e:
            ok &= _check('lada-cli', False, str(e))

    for rel in (
        "models/pretrained/lada_mosaic_restoration_model_generic_v1.2.pth",
        "models/pretrained/lada_mosaic_detection_model_v4_fast.pt",
        "models/pretrained/spynet_20210409-c6c1bd09.pth",
    ):
        p = LAB_ROOT / rel
        ok &= _check(rel, p.exists(), f"{p.stat().st_size/1024**2:.1f} MB" if p.exists() else "missing")

    train = LAB_ROOT / "datasets" / "clips" / "train"
    n = len(list(train.glob("*"))) if train.exists() else 0
    if not PORTABLE or n:
        ok &= _check('training clips', n > 0, f'{n} files in {train}')
    else:
        print('[optional] No training clips yet; create a dataset to train.')

    if args.deep:
        try:
            from lab.infer_image import load_model
            import torch
            m = load_model(None, fp16=False)
            x = torch.rand(1, 2, 3, 256, 256)
            if torch.cuda.is_available():
                x = x.cuda()
            with torch.no_grad():
                y = m(inputs=x)
            _check("model forward", tuple(y.shape) == (1, 2, 3, 256, 256), str(tuple(y.shape)))
        except Exception as e:  # noqa: BLE001
            print(f"[!! ] model forward failed: {e}")
            ok = False

    print("\nAll checks passed." if ok else "\nSome checks failed; see above.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
