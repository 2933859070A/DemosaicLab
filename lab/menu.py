"""Interactive menu for double-click / non-CLI users."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from lab import PYTHON as PY, PORTABLE

ROOT = Path(__file__).resolve().parents[1]
MIXED = ROOT / "models" / "trained" / "mixed_v2_final.pth"
COARSE = ROOT / "models" / "trained" / "pixel_coarse_final.pth"
PRETRAINED = ROOT / "models" / "pretrained" / "lada_mosaic_restoration_model_generic_v1.2.pth"


def clear() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def pause() -> None:
    input("\n按回车返回主菜单...")


def ask(prompt: str, default: str = "") -> str:
    value = input(f"{prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    value = value.strip('"').strip("'")
    return value or default


def run(args: list[str]) -> int:
    print("\n" + "=" * 70, flush=True)
    code = subprocess.run([str(PY), "-m", "lab.cli", *args], cwd=str(ROOT)).returncode
    print("=" * 70)
    if code != 0:
        print(f"命令失败，退出码 {code}")
    return code


def choose_model(default: str = "1") -> Path:
    if PORTABLE:
        value = ask('修复权重路径（回车使用随包 Lada v1.2）')
        return Path(value).resolve() if value else PRETRAINED
    print("""
选择模型:
  1. mixed_v2_final     自训通用模型，图片推荐
  2. pixel_coarse_final 自训粗块专家
  3. Lada v1.2 预训练   视频推荐
  4. 手动输入权重路径
""")
    c = ask("选择", default)
    if c == "1":
        return MIXED
    if c == "2":
        return COARSE
    if c == "3":
        return PRETRAINED
    if c == "4":
        p = Path(ask("权重路径"))
        if not p.is_absolute():
            p = ROOT / p
        return p
    return MIXED


def image_flow() -> None:
    src = ask("图片文件或图片目录")
    if not src:
        return
    src_p = Path(src)
    if src_p.is_file():
        default_out = str(src_p.with_name(src_p.stem + "_restored.png"))
    else:
        default_out = str(src_p / "_restored")
    out = ask("输出文件/目录", default_out)
    model = choose_model("1")
    box = ask("手动框选? 回车=自动检测；或输入 x0,y0,x1,y1；或 full", "")
    args = ["infer-image", "--input", src, "--output", out, "--model", str(model)]
    if box:
        if box.lower() == "full":
            args.append("--full")
        else:
            args += ["--box", box]
    run(args)
    pause()


def video_flow() -> None:
    src = ask("视频文件或视频目录")
    if not src:
        return
    src_p = Path(src)
    if src_p.is_file():
        default_out = str(src_p.with_name(src_p.stem + "_restored.mp4"))
    else:
        default_out = str(src_p / "_restored")
    out = ask("输出文件/目录", default_out)
    model = choose_model("3")
    max_clip = ask("每次处理帧数（越大越稳、越吃显存）", "180")
    args = ["infer-video", "--input", src, "--output", out, "--model", str(model),
            "--max-clip-length", max_clip]
    run(args)
    pause()


def train_flow() -> None:
    print("""
选择马赛克类型:
  1. mixed         通用/混合（推荐只训一个时选这个）
  2. pixel_coarse  粗块
  3. pixel_medium  中块
  4. pixel_fine    细块
  5. blur_soft     模糊
""")
    c = ask("选择", "1")
    profile = {"1": "mixed", "2": "pixel_coarse", "3": "pixel_medium",
               "4": "pixel_fine", "5": "blur_soft"}.get(c, "mixed")
    stage = ask("阶段 1=像素损失, 2=GAN(需要VGG19)", "1")
    iters = ask("迭代次数", "3000")
    frames = ask("每次取几帧", "8")
    print(f"\n即将训练: profile={profile} stage={stage} iters={iters} frames={frames}")
    if ask("确认? y/n", "y").lower() != "y":
        return
    run(["train", "--profile", profile, "--stage", stage, "--iters", iters,
         "--frames", frames, "--workers", "2"])
    pause()


def eval_flow() -> None:
    model = choose_model("1")
    profile = ask("马赛克类型(mixed/pixel_coarse/pixel_fine...)", "mixed")
    samples = ask("样本数", "20")
    run(["eval", "--model", str(model), "--profile", profile, "--samples", samples, "--fp16"])
    pause()


def main() -> None:
    if not PY.exists():
        print(f"找不到虚拟环境: {PY}")
        print("请先确认项目完整，或参考 README 的环境重建章节。")
        input("按回车退出...")
        return
    while True:
        clear()
        print(r"""
  ____                                 _          _     
 |  _ \  ___ _ __ ___   ___  ___  __ _(_) ___    | |    
 | | | |/ _ \ '_ ` _ \ / _ \/ __|/ _` | |/ __|   | |    
 | |_| |  __/ | | | | | (_) \__ \ (_| | | (__    | |___ 
 |____/ \___|_| |_| |_|\___/|___/\__,_|_|\___|   |_____|

              DemosaicLab  本地去马赛克工作台
""")
        print("  1. 检查环境（第一次先跑这个）")
        print("  2. 图片去马赛克")
        print("  3. 视频去马赛克")
        print("  4. 训练模型（按类型单独训练）")
        print("  5. 评估模型")
        print("  6. 打开项目文件夹")
        print("  7. 启动图形界面")
        print("  0. 退出")
        c = ask("\n请选择", "1")
        if c == "0":
            return
        if c == "1":
            run(["doctor", "--deep"])
            pause()
        elif c == "2":
            image_flow()
        elif c == "3":
            video_flow()
        elif c == "4":
            train_flow()
        elif c == "5":
            eval_flow()
        elif c == "6":
            os.startfile(str(ROOT))  # noqa: S606
        elif c == "7":
            subprocess.run([str(PY), "-m", "lab.gui"], cwd=str(ROOT))
            return
        else:
            print("无效选择")


if __name__ == "__main__":
    main()
