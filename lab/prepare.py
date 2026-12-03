"""Build a clean clip dataset for training from videos and images."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _ffprobe(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration,codec_name",
        "-show_entries", "format=duration", "-of", "json", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {out.stderr[-500:]}")
    data = json.loads(out.stdout)
    stream = (data.get("streams") or [{}])[0]
    duration = float(data.get("format", {}).get("duration") or stream.get("duration") or 0)
    fps = stream.get("r_frame_rate", "24/1")
    try:
        num, den = fps.split("/")
        fps = float(num) / float(den or 1)
    except Exception:
        fps = 24.0
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": fps,
        "duration": duration,
    }


def _collect(paths: list[str], exts: set[str]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            found.extend(q for q in p.rglob("*") if q.suffix.lower() in exts and q.is_file())
        elif p.is_file() and p.suffix.lower() in exts:
            found.append(p)
    return sorted(set(found))


def _extract_clip(src: Path, dst: Path, t: float, frames: int, size: int, meta: dict) -> bool:
    w, h = meta["width"], meta["height"]
    if w < 64 or h < 64:
        return False
    side = min(size, w, h)
    # stay away from the outer 8% to avoid logos/watermarks burned into corners
    x_lo, x_hi = int(w * 0.08), int(w * 0.92) - side
    y_lo, y_hi = int(h * 0.08), int(h * 0.92) - side
    x = random.randint(min(x_lo, max(0, x_hi)), max(0, x_hi))
    y = random.randint(min(y_lo, max(0, y_hi)), max(0, y_hi))
    vf = f"crop={side}:{side}:{x}:{y},scale={size}:{size}:flags=lanczos"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{t:.3f}", "-i", str(src),
        "-frames:v", str(frames), "-an",
        "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
        "-pix_fmt", "yuv420p", str(dst),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return False
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 4096


def _save_still(src: Path, dst: Path, size: int) -> bool:
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            side = min(w, h)
            x = random.randint(0, max(0, w - side))
            y = random.randint(0, max(0, h - side))
            im = im.crop((x, y, x + side, y + side)).resize((size, size), Image.LANCZOS)
            im.save(dst, quality=95)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  ! image failed: {src} ({e})", file=sys.stderr)
        return False


def _safe_stem(path: Path, idx: int) -> str:
    digest = hashlib.md5(str(path).encode("utf-8", "ignore")).hexdigest()[:8]
    return f"c{idx:05d}_{digest}"


def build(
    videos: list[str],
    images: list[str],
    out: Path,
    clips: int,
    clip_frames: int,
    size: int,
    val_ratio: float,
    seed: int,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    video_files = _collect(videos, VIDEO_EXTS)
    image_files = _collect(images, IMAGE_EXTS)
    if not video_files and not image_files:
        raise SystemExit("No input videos or images found.")

    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "val").mkdir(parents=True, exist_ok=True)
    manifest = {"videos": [], "stills": [], "config": {
        "clips": clips, "clip_frames": clip_frames, "size": size,
        "val_ratio": val_ratio, "seed": seed,
    }}

    # Still images are cheap: keep them all (capped) and mark them as stills.
    random.shuffle(image_files)
    image_files = image_files[: max(0, clips // 2)]
    for i, src in enumerate(image_files):
        split = "val" if random.random() < val_ratio else "train"
        dst = out / split / f"{_safe_stem(src, i)}.jpg"
        if _save_still(src, dst, size):
            manifest["stills"].append({"file": str(dst.relative_to(out)), "source": str(src)})
    if image_files:
        print(f"Images: {len(manifest['stills'])} stills written")

    if not video_files:
        _write_manifest(out, manifest)
        return

    metas = {}
    for v in video_files:
        try:
            m = _ffprobe(v)
            if m["duration"] > 3 and m["width"] > 0:
                metas[v] = m
        except Exception as e:  # noqa: BLE001
            print(f"  ! skip {v.name}: {e}", file=sys.stderr)
    if not metas:
        raise SystemExit("None of the videos could be probed.")
    total_dur = sum(m["duration"] for m in metas.values())
    print(f"Videos: {len(metas)}, total {total_dur/3600:.2f} h")

    # Allocate clips proportional to duration.
    per_video = {}
    for v, m in metas.items():
        per_video[v] = max(1, round(clips * m["duration"] / total_dur))

    made = 0
    for v, m in metas.items():
        n = per_video[v]
        # sample distinct timestamps spread over the file
        lo = min(10.0, max(1.0, m["duration"] * 0.02))
        hi = max(lo + 1, m["duration"] - 8.0)
        times = sorted(random.uniform(lo, hi) for _ in range(n))
        print(f"  {v.name}: {n} clips from {m['duration']/60:.1f} min")
        for j, t in enumerate(times):
            split = "val" if random.random() < val_ratio else "train"
            dst = out / split / f"{_safe_stem(v, made)}.mp4"
            if not _extract_clip(v, dst, t, clip_frames, size, m):
                continue
            manifest["videos"].append({
                "file": str(dst.relative_to(out)),
                "source": str(v),
                "time": round(t, 2),
                "width": m["width"],
                "height": m["height"],
                "fps": m["fps"],
            })
            made += 1
            if made % 25 == 0:
                print(f"    {made} clips ...")
    _write_manifest(out, manifest)
    print(f"Done: {made} video clips, {len(manifest['stills'])} stills -> {out}")


def _write_manifest(out: Path, manifest: dict) -> None:
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    n_train = len(list((out / "train").glob("*")))
    n_val = len(list((out / "val").glob("*")))
    print(f"Dataset: {n_train} train files, {n_val} val files")


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract clean training clips/stills")
    ap.add_argument("--videos", nargs="*", default=[], help="video files or directories")
    ap.add_argument("--images", nargs="*", default=[], help="image files or directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", type=int, default=300)
    ap.add_argument("--clip-frames", type=int, default=32)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    build(args.videos, args.images, Path(args.out), args.clips, args.clip_frames,
          args.size, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
