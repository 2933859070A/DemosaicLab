"""Fine-tune / train a BasicVSR++ mosaic restorer for one profile."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

# Make `python -m lab.train` / direct script execution behave the same.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from lab import LAB_ROOT  # noqa: E402
from lab.profiles import PROFILES  # noqa: E402


def _latest_checkpoint(folder: Path) -> Path | None:
    ckpts = sorted(folder.glob("iter_*.pth"), key=lambda p: p.stat().st_mtime)
    return ckpts[-1] if ckpts else None


def _export_for_inference(src: Path, dst: Path) -> Path:
    from lab.export import export_checkpoint
    export_checkpoint(str(src), str(dst), prefer_ema=True)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a mosaic restoration model")
    ap.add_argument("--profile", default="mixed", choices=list(PROFILES))
    ap.add_argument("--stage", type=int, default=1, choices=(1, 2))
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--lq-size", type=int, default=256)
    ap.add_argument("--crop-size", type=int, default=384)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--data-root", default="datasets/clips")
    ap.add_argument("--paired", action="store_true",
                    help="data-root contains train/lq,train/gt real pairs instead of synthetic clips")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--archive-dir", type=Path, help="new directory for this run's inference weights")
    ap.add_argument("--load-from", default=None)
    ap.add_argument("--scratch", action="store_true", help="do not load pretrained weights")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--val-interval", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None, help="override config file")
    args = ap.parse_args()

    from mmengine.config import Config
    from mmengine.runner import Runner

    from lada.models.basicvsrpp import register_all_modules
    import lab.dataset  # noqa: F401  (registers MosaicClipDataset)
    import lab.paired_dataset  # noqa: F401  (registers PairedClipDataset)

    register_all_modules()

    cfg_path = args.config or str(LAB_ROOT / "configs" / f"stage{args.stage}.py")
    cfg = Config.fromfile(cfg_path)

    iters = args.iters or (5000 if args.stage == 1 else 3000)
    experiment = f"{args.profile}_stage{args.stage}"
    work_dir = Path(args.work_dir) if args.work_dir else LAB_ROOT / "experiments" / "basicvsrpp" / experiment
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    cfg.experiment_name = experiment
    cfg.work_dir = str(work_dir)
    cfg.save_dir = str(work_dir.parent)
    cfg.default_scope = "lada.models.basicvsrpp.mmagic"
    # Visualization pulls in matplotlib/tensorboard; keep training lean but
    # preserve functional hooks (stage 2 needs the EMA hook).
    cfg.visualizer = None
    cfg.custom_hooks = [
        h for h in cfg.custom_hooks
        if (h.get("type") if hasattr(h, "get") else None) != "BasicVisualizationHook"
    ]
    cfg.train_cfg.max_iters = iters
    cfg.train_cfg.val_interval = args.val_interval or max(200, min(1000, iters // 5))
    cfg.default_hooks.checkpoint.out_dir = str(work_dir)
    cfg.default_hooks.checkpoint.interval = max(100, min(1000, iters // 5))
    cfg.default_hooks.logger.interval = 10
    cfg.randomness = dict(seed=args.seed, deterministic=False)

    # dataset settings
    val_dir = LAB_ROOT / args.data_root / "val"
    train_dir = LAB_ROOT / args.data_root / "train"
    if not train_dir.exists() or not any(train_dir.iterdir()):
        raise SystemExit(f"No training clips in {train_dir}. Run `python -m lab.cli prepare` first.")
    if not val_dir.exists() or not any(val_dir.iterdir()):
        print(f"[warn] no val clips in {val_dir}, validating on a subset of train", flush=True)
        val_dir = train_dir
    for i, loader in enumerate((cfg.train_dataloader, cfg.val_dataloader)):
        loader.batch_size = args.batch_size
        loader.dataset.clip_root = str(train_dir if i == 0 else val_dir)
        if args.paired:
            loader.dataset.type = "PairedClipDataset"
        loader.dataset.profile = args.profile
        loader.dataset.num_frame = args.frames
        loader.dataset.lq_size = args.lq_size
        loader.dataset.crop_size = args.crop_size
    cfg.train_dataloader.num_workers = args.workers
    cfg.val_dataloader.num_workers = 0

    if args.stage == 1:
        lr = args.lr or 2e-5
        cfg.optim_wrapper.optimizer.lr = lr
        if args.scratch:
            cfg.load_from = None
        elif args.load_from:
            cfg.load_from = args.load_from
        else:
            pretrained = LAB_ROOT / "models" / "pretrained" / "lada_mosaic_restoration_model_generic_v1.2.pth"
            stage1_init = LAB_ROOT / "models" / "pretrained" / "lada_generic_v1.2_stage1.pth"
            if not stage1_init.exists():
                from lab.export import export_stage1_init
                export_stage1_init(str(pretrained), str(stage1_init))
            cfg.load_from = str(stage1_init)
        cfg.model.train_cfg = dict(fix_iter=10**9)
    else:
        lr = args.lr or 1e-5
        cfg.optim_wrapper.generator.optimizer.lr = lr
        vgg = LAB_ROOT / "models" / "pretrained" / "vgg19-dcbb9e9d.pth"
        from lab import PORTABLE
        if PORTABLE:
            from lab.portable_prereqs import ensure_vgg19
            ensure_vgg19(vgg)
        if not vgg.exists():
            raise SystemExit(
                "Stage 2 needs VGG19 weights for the perceptual loss.\n"
                f"Download vgg19-dcbb9e9d.pth to: {vgg}\n"
                "URL: https://download.pytorch.org/models/vgg19-dcbb9e9d.pth\n"
                "Or skip stage 2 and use stage 1 only (recommended for a first model)."
            )
        cfg.load_from = args.load_from
        if cfg.load_from is None and not args.scratch:
            stage1 = _latest_checkpoint(LAB_ROOT / "experiments" / "basicvsrpp" / f"{args.profile}_stage1")
            if stage1:
                converted = stage1.with_name(stage1.stem + "_for_stage2.pth")
                if not converted.exists():
                    print(f"[info] converting {stage1.name} for stage 2", flush=True)
                    _export_for_inference(stage1, converted)
                cfg.load_from = str(converted)
                print(f"[info] stage 2 init: {converted.name}", flush=True)
            else:
                cfg.load_from = str(LAB_ROOT / "models" / "pretrained" / "lada_mosaic_restoration_model_generic_v1.2.pth")
        if args.scratch:
            cfg.load_from = None

    if cfg.load_from and not Path(cfg.load_from).exists():
        raise SystemExit(f"Checkpoint not found: {cfg.load_from}")

    print("=" * 70)
    print(f" profile      : {args.profile}")
    print(f" stage        : {args.stage}")
    print(f" iterations   : {iters}   batch={args.batch_size}  frames={args.frames}")
    print(f" input        : {args.lq_size}x{args.lq_size} (crop {args.crop_size})")
    print(f" lr           : {lr}")
    print(f" init weights : {cfg.load_from}")
    print(f" work dir     : {work_dir}")
    print("=" * 70, flush=True)

    cfg.resume = bool(args.resume)
    if cfg.resume:
        # mmengine otherwise loads `load_from` first, whose checkpoint has no
        # optimizer/meta state, and resume fails on `checkpoint['meta']`.
        cfg.load_from = None
        if (args.paired and cfg.train_cfg.type == 'IterBasedTrainLoop'
                and cfg.train_dataloader.sampler.type == 'InfiniteSampler'
                and not cfg.train_dataloader.get('batch_sampler')):
            from lab.paired_resume import PairedResumeLoop
            cfg.train_cfg.type = 'mmengine.' + PairedResumeLoop.__name__
    runner = Runner.from_cfg(cfg)
    runner.train()

    # Make the final checkpoint directly usable by Lada.
    last = _latest_checkpoint(work_dir)
    out = None
    if last:
        out = work_dir / "exported_for_lada.pth"
        _export_for_inference(last, out)
        if args.archive_dir:
            args.archive_dir.mkdir(parents=True, exist_ok=True)
            archived = args.archive_dir / out.name
            shutil.copy2(out, archived)
            print(f"[archive] {archived}", flush=True)
        print(f"[done] Lada-ready weights: {out}", flush=True)

    from lab.model_registry import inspect_run
    metadata = {
        'schema_version': 1,
        'run_id': work_dir.name,
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'status': 'completed' if last else 'no-checkpoint',
        'profile': args.profile,
        'stage': args.stage,
        'iterations_requested': iters,
        'iteration_completed': int(last.stem.split('_')[-1]) if last else 0,
        'batch_size': args.batch_size,
        'frames': args.frames,
        'lq_size': args.lq_size,
        'crop_size': args.crop_size,
        'workers': args.workers,
        'learning_rate': lr,
        'seed': args.seed,
        'dataset_root': str((LAB_ROOT / args.data_root).resolve()),
        'paired': bool(args.paired),
        'initial_weights': str(cfg.load_from) if cfg.load_from else None,
        'config_path': str(Path(cfg_path).resolve()),
        'work_dir': str(work_dir),
        'archive_dir': str(args.archive_dir.resolve()) if args.archive_dir else None,
        'inference_model': inspect_run(work_dir).get('exported'),
    }
    (work_dir / 'run_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"[registry] {work_dir / 'run_metadata.json'}", flush=True)


if __name__ == "__main__":
    main()
