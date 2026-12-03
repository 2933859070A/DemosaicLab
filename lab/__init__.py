"""Local development overlay or self-contained Windows release runtime."""
from __future__ import annotations

import os
import sys
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = LAB_ROOT / 'vendor' / 'lada'
BUNDLE = LAB_ROOT / '_portable'
PORTABLE = BUNDLE.is_dir()
PRETRAINED_DIR = LAB_ROOT / 'models' / 'pretrained'
DEV_HOME = Path(r'G:\AI\lada-v0.11.0_windows_nvidia\lada')
LADA_HOME = Path(os.environ.get('LADA_HOME') or (LAB_ROOT / 'integrations' / 'lada' if PORTABLE else DEV_HOME))
LADA_INTERNAL = BUNDLE / 'lada' if PORTABLE else LADA_HOME / '_internal'
RUNTIME_ROOT = BUNDLE / 'packages' if PORTABLE else LAB_ROOT / 'runtime'
PYTHON = (BUNDLE / 'python' if PORTABLE else LAB_ROOT / '.venv313' / 'Scripts') / 'python.exe'
FFMPEG_BIN = BUNDLE / 'ffmpeg' / 'bin'

for name, location in {'TORCH_HOME': LAB_ROOT / 'models/torch_cache',
                       'HF_HOME': LAB_ROOT / 'models/hf_cache',
                       'YOLO_CONFIG_DIR': LAB_ROOT / 'tmp/ultralytics',
                       'TMP': LAB_ROOT / 'tmp', 'TEMP': LAB_ROOT / 'tmp'}.items():
    if PORTABLE:
        os.environ[name] = str(location)
    else:
        os.environ.setdefault(name, str(location))
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
for directory in (LAB_ROOT / 'tmp', LAB_ROOT / 'models/torch_cache', LAB_ROOT / 'tmp/ultralytics'):
    directory.mkdir(parents=True, exist_ok=True)

# Keep handles alive: CPython removes a DLL directory when its cookie is closed.
_DLL_HANDLES = []
for directory in (RUNTIME_ROOT, LADA_INTERNAL, LADA_INTERNAL / 'torch/lib'):
    if directory.is_dir() and hasattr(os, 'add_dll_directory'):
        _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
if PORTABLE:
    os.environ['LADA_MODEL_WEIGHTS_DIR'] = str(PRETRAINED_DIR)
    os.environ['LADA_MODEL_WEIGETS_DIR'] = str(PRETRAINED_DIR)
    dirs = (FFMPEG_BIN, LADA_INTERNAL, LADA_INTERNAL / 'torch/lib', RUNTIME_ROOT)
    current = os.environ.get('PATH', '').split(os.pathsep)
    os.environ['PATH'] = os.pathsep.join([str(d) for d in dirs if str(d) not in current] + current)

# Private CPython also lists these in python313._pth for spawned workers and
# -m lada.cli.main (which does not import lab on startup).
paths = [VENDOR_ROOT, RUNTIME_ROOT, LADA_INTERNAL]
if not PORTABLE:
    paths.insert(1, Path(sys.prefix) / 'Lib/site-packages')
for directory in reversed(paths):
    if directory.is_dir():
        while str(directory) in sys.path:
            sys.path.remove(str(directory))
        sys.path.insert(0, str(directory))
