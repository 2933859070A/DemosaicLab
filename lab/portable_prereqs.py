"""Acquire optional release data from a pinned official source; no installers."""
from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

VGG19_URL = 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth'
VGG19_SHA256 = 'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44'
VGG19_BYTES = 574673361


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _ensure_file(path, url, size, digest):
    if path.exists():
        if path.stat().st_size == size and _digest(path) == digest:
            return path
        raise ValueError(f'已有文件校验失败，未覆盖：{path}。请将其移出后重新运行。')
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f'正在从官方源下载 {path.name}（{size / 1024**2:.1f} MiB）: {url}', flush=True)
    part = None
    try:
        hasher = hashlib.sha256()
        total = 0
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+'.', suffix='.part', delete=False) as f:
            part = Path(f.name)
            with urllib.request.urlopen(url, timeout=60) as response:
                while chunk := response.read(1024*1024):
                    total += len(chunk)
                    if total > size:
                        raise ValueError('下载文件超过已知长度')
                    f.write(chunk)
                    hasher.update(chunk)
                    if total % (64*1024**2) == 0:
                        print(f'{path.name}: {total/size:.0%}', flush=True)
        if total != size or hasher.hexdigest() != digest:
            raise ValueError('下载的权重未通过长度或 SHA-256 校验')
        os.replace(part, path)
        return path
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'无法准备 {path.name}：{exc}。联网后重试；离线时把官方文件放到 {path}。') from exc
    finally:
        if part is not None:
            part.unlink(missing_ok=True)


def ensure_vgg19(path):
    return _ensure_file(Path(path), VGG19_URL, VGG19_BYTES, VGG19_SHA256)
