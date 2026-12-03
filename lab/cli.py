"""Unified command line entry point: python -m lab.cli <command> ..."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COMMANDS = {
    "controlled-pairs": "lab.controlled_pairs",
    "prepare": "lab.prepare",
    "train": "lab.train",
    "speculative-train": "lab.speculative_fill",
    "export": "lab.export",
    "eval": "lab.evaluate",
    "infer-image": "lab.infer_image",
    "infer-video": "lab.infer_video",
    "detection-preview": "lab.detection_view",
    "install-lada": "lab.install_lada",
    "doctor": "lab.doctor",
}

HELP = """DemosaicLab - 本地可训练的去马赛克工具

用法:
  python -m lab.cli prepare  --videos <目录/文件> [--images <目录/文件>] --out datasets/clips --clips 300
  python -m lab.cli train --profile mixed --stage 1 --iters 3000 --data-root datasets/clips
  python -m lab.cli speculative-train --data-root datasets/clips --output models/trained/speculative.pth
  python -m lab.cli export   --input <ckpt> --output models/trained/my.pth --verify
  python -m lab.cli infer-image --input a.jpg --output out/ [--model ...] [--box x0,y0,x1,y1]
  python -m lab.cli eval        --model models/trained/my.pth --profile mixed
  python -m lab.cli install-lada --model models/trained/my.pth
  python -m lab.cli doctor
  python -m lab.cli profiles

单独训练: 每个 --profile 使用独立的数据增强、实验目录和权重，互不影响。
"""


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(HELP)
        return
    cmd = sys.argv[1]
    if cmd == "profiles":
        from lab.profiles import list_profiles
        print("可用马赛克类型（每个都可以单独训练）:\n")
        print(list_profiles())
        return
    if cmd not in COMMANDS:
        print(f"Unknown command: {cmd}\n")
        print(HELP)
        raise SystemExit(2)
    module = COMMANDS[cmd]
    sys.argv = [module] + sys.argv[2:]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
