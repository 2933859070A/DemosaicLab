"""Video inference through the installed Lada CLI + our trained weights."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from lab import LAB_ROOT, LADA_HOME, PORTABLE, PRETRAINED_DIR  # noqa: E402
from lab.export import export_checkpoint  # noqa: E402

DEFAULT_LADA_HOME = LADA_HOME


def find_lada_cli() -> Path:
    cands = [
        os.environ.get("LADA_CLI"),
        str(DEFAULT_LADA_HOME / "lada-cli.exe"),
        str(LAB_ROOT / "tools" / "lada-cli.exe"),
        shutil.which("lada-cli"),
    ]
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError(
        "lada-cli.exe not found. Install Lada or set the LADA_CLI environment variable."
    )


def ensure_lada_weights(path: str) -> str:
    """Training checkpoints lack generator_ema; export them for Lada."""
    import torch

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    obj = torch.load(p, map_location="cpu", weights_only=False)
    sd = obj.get("state_dict", obj)
    if any(k.startswith("generator_ema.") for k in sd) and any(k.startswith("generator.") for k in sd):
        return str(p)
    out = LAB_ROOT / "models" / "trained" / (p.stem + "_lada.pth")
    print(f"[info] exporting training checkpoint for Lada -> {out}")
    return export_checkpoint(str(p), str(out), prefer_ema=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Restore mosaic video via Lada")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=None, help="Lada-format .pth (or a lab training checkpoint)")
    ap.add_argument("--detector", default=None, help="mosaic detection model .pt or .onnx")
    ap.add_argument("--detection-edits", type=Path, default=None, help="per-frame detection mask JSON")
    ap.add_argument("--resume", action="store_true", help="Resume completed lossless checkpoint chunks")
    ap.add_argument("--checkpoint-frames", type=int, default=300, help="Frames per checkpoint chunk")
    ap.add_argument("--detection-confidence", type=float, default=0.15)
    ap.add_argument("--min-detection-area", type=int, default=0)
    ap.add_argument("--max-detection-area", type=int, default=0)
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--no-fp16", action="store_false", dest="fp16")
    ap.add_argument("--max-clip-length", type=int, default=180)
    ap.add_argument("--max-detection-gap", type=int, default=0, help="Bridge detector dropouts for this many frames")
    ap.add_argument("--min-detection-duration", type=int, default=1, help="Ignore detections shorter than this many frames")
    ap.add_argument("--scene-detection", action=argparse.BooleanOptionalAction, default=False, help="End tracks at hard scene cuts")
    ap.add_argument("--encoding-preset", default=None)
    ap.add_argument("--mp4-fast-start", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--post-export-action", choices=('none', 'shutdown', 'command'), default='none')
    ap.add_argument("--post-export-command", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--temporary-directory", default=str(LAB_ROOT / "tmp" / "lada_work"))
    ap.add_argument("--engine", choices=("exe", "source"), default="source" if PORTABLE else "exe",
                    help="exe = installed Lada CLI; source = vendored Lada (patched color order)")
    ap.add_argument('--local-sr', action='store_true', help='Use local non-generative iterative back-projection on enlarged restored regions (source engine only)')
    ap.add_argument('--jav-sr', choices=('bvpp4','bvpp4af','bvpp8','bvpp8af','tg8','tg8af','tg12','tg12af'))
    ap.add_argument('--speculative-model', type=Path, default=None, help='Optional speculative completion checkpoint; requires --engine source')
    ap.add_argument('--speculative-strength', type=int, default=100, metavar='0..100')
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.post_export_action == 'command' and not args.post_export_command:
        ap.error('--post-export-action command requires --post-export-command')
    if args.resume and args.engine != 'source':
        ap.error('--resume requires --engine source')
    if args.checkpoint_frames < 30:
        ap.error('--checkpoint-frames must be at least 30')
    if args.detection_edits is not None:
        if args.engine != 'source':
            ap.error('--detection-edits requires --engine source')
        if not args.detection_edits.resolve().is_file():
            ap.error(f'detection edits file not found: {args.detection_edits}')
    if not 0 <= args.speculative_strength <= 100:
        ap.error('--speculative-strength must be between 0 and 100')
    if args.speculative_model is not None:
        if args.engine != 'source':
            ap.error('--speculative-model requires --engine source')
        if not args.speculative_model.resolve().is_file():
            ap.error(f'speculative model not found: {args.speculative_model}')
    if args.detector and str(args.detector).lower().endswith('.onnx') and args.engine != 'source':
        ap.error('RF-DETR ONNX detection requires --engine source')
    if args.jav_sr and (args.engine != 'source' or args.local_sr):
        ap.error('--jav-sr requires --engine source and cannot be combined with --local-sr')
    if args.local_sr and args.engine != 'source':
        ap.error('--local-sr requires --engine source')

    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"Input not found: {inp}")
    if inp.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        raise SystemExit("This is an image. Use: python -m lab.infer_image --input ... --output ...")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if not inp.is_file():
            ap.error('--resume currently requires one input video file, not a directory')
        if args.detection_edits is not None or args.jav_sr or args.local_sr:
            ap.error('--resume is currently incompatible with manual frame annotations and local/JavPlayer SR')
        from lab.resume_runner import run_resumable
        raise SystemExit(run_resumable(args))

    cli = find_lada_cli() if args.engine == 'exe' else None
    if args.model is None:
        model = str(LAB_ROOT / "models" / "pretrained" / "lada_mosaic_restoration_model_generic_v1.2.pth")
    else:
        model = ensure_lada_weights(args.model)

    final_output = Path(args.output).resolve()
    cmd = [
        str(cli) if args.engine == "exe" else sys.executable,
        "--input", str(inp.resolve()),
        "--output", str(final_output),
        "--mosaic-restoration-model", model,
        "--max-clip-length", str(args.max_clip_length),
        "--device", args.device,
        "--temporary-directory", str(Path(args.temporary_directory).resolve()),
    ]
    if args.engine == "source":
        cmd[1:1] = ["-m", "lada.cli.main"]
        if args.jav_sr:
            cmd += ['--jav-sr', args.jav_sr]
        if args.local_sr:
            cmd.append('--local-sr')
        if args.speculative_model is not None:
            cmd += ['--speculative-model', str(args.speculative_model.resolve()),
                    '--speculative-strength', str(args.speculative_strength)]
        cmd += ['--max-detection-gap', str(args.max_detection_gap),
                '--min-detection-duration', str(args.min_detection_duration),
                '--scene-detection' if args.scene_detection else '--no-scene-detection']
    if args.fp16:
        cmd.append("--fp16")
    else:
        cmd.append("--no-fp16")
    if args.detector:
        cmd += ["--mosaic-detection-model", str(Path(args.detector).resolve())]
    if args.engine == 'source':
        cmd += ['--detection-confidence', str(args.detection_confidence),
                '--min-detection-area', str(args.min_detection_area),
                '--max-detection-area', str(args.max_detection_area)]
        if args.detection_edits is not None:
            cmd += ['--detection-edits', str(args.detection_edits.resolve())]
    if args.encoding_preset:
        cmd += ["--encoding-preset", args.encoding_preset]
    if args.engine == 'source':
        if args.mp4_fast_start:
            cmd.append('--mp4-fast-start')
        if args.post_export_action != 'none':
            cmd += ['--post-export-action', args.post_export_action]
            if args.post_export_command:
                cmd += ['--post-export-command', args.post_export_command]

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    Path(args.temporary_directory).mkdir(parents=True, exist_ok=True)
    weights_dir = PRETRAINED_DIR if PORTABLE and cli is None else (cli.parent if cli else LADA_HOME) / '_internal/model_weights'
    if weights_dir.exists():
        env["LADA_MODEL_WEIGHTS_DIR"] = str(weights_dir)
        env["LADA_MODEL_WEIGETS_DIR"] = str(weights_dir)  # Lada's historical typo

    print(" ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    if args.dry_run:
        return
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    raise SystemExit(proc.wait())


if __name__ == "__main__":
    main()
