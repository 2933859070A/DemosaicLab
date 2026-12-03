"""Copy a DemosaicLab checkpoint into Lada's model_weights folder.

Lada discovers custom restoration models by filename:
    lada_mosaic_restoration_model_<name>.pth
and shows it in the GUI as ``basicvsrpp-<name>``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_WEIGHTS_DIR = Path(
    r"G:\AI\lada-v0.11.0_windows_nvidia\lada\_internal\model_weights"
)


def weights_dir() -> Path:
    from lab import PORTABLE
    if PORTABLE:
        dest = os.environ.get('DEMOSAIC_EXTERNAL_LADA_WEIGHTS')
        if not dest or not Path(dest).is_dir():
            raise ValueError('这是外部 Lada 的可选功能。请设置 DEMOSAIC_EXTERNAL_LADA_WEIGHTS 指向已安装 Lada 的 model_weights 目录。')
        return Path(dest)
    p = Path(os.environ.get("LADA_MODEL_WEIGHTS_DIR", str(DEFAULT_WEIGHTS_DIR)))
    if not p.exists():
        raise SystemExit(
            f"Lada model_weights not found: {p}\n"
            "Set LADA_MODEL_WEIGHTS_DIR or install Lada first."
        )
    return p


def install(model: str, name: str | None = None, force: bool = False) -> Path:
    src = Path(model)
    if not src.exists():
        raise SystemExit(f"Model not found: {src}")
    if name is None:
        name = src.stem
        if name.startswith("lada_mosaic_restoration_model_"):
            name = name[len("lada_mosaic_restoration_model_"):]
    dest = weights_dir() / f"lada_mosaic_restoration_model_{name}.pth"
    if dest.exists() and not force:
        raise SystemExit(f"Already exists: {dest}\nUse --force to overwrite.")
    if src.resolve() == dest.resolve():
        print(f"Already installed: {dest}")
        return dest
    shutil.copy2(src, dest)
    shown = f"basicvsrpp-{name}"
    print(f"[installed] {dest}")
    print(f"Lada 里显示为: {shown}")
    print("打开/重启 Lada -> 设置 -> 马赛克修复模型 -> 选择它。")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description="Install weights into Lada")
    ap.add_argument("--model", default=str(ROOT / "models" / "trained" / "mixed_v2_final.pth"))
    ap.add_argument("--name", default=None, help="short name shown in Lada")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    install(args.model, args.name, args.force)


if __name__ == "__main__":
    main()
