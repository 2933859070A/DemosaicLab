"""Training run and model version inventory for the local workspace."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

CHECKPOINT_RE = re.compile(r'^iter_(\d+)\.pth$', re.I)


def _file_info(path: Path, digest=False):
    stat = path.stat()
    value = {'path': str(path.resolve()), 'name': path.name, 'bytes': stat.st_size,
             'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(timespec='seconds')}
    if digest:
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        value['sha256'] = h.hexdigest()
    return value


def inspect_run(run_dir: Path, include_hash=False):
    run_dir = Path(run_dir).resolve()
    checkpoints = []
    for path in run_dir.glob('iter_*.pth'):
        match = CHECKPOINT_RE.match(path.name)
        if match:
            item = _file_info(path, include_hash)
            item['iteration'] = int(match.group(1))
            checkpoints.append(item)
    checkpoints.sort(key=lambda item: item['iteration'])
    exported = run_dir / 'exported_for_lada.pth'
    config = run_dir / 'stage1.py'
    logs = sorted(run_dir.glob('**/*.log'), key=lambda path: path.stat().st_mtime, reverse=True)
    result = {'name': run_dir.name, 'path': str(run_dir), 'kind': 'experiment',
              'metadata': json.loads((run_dir / 'run_metadata.json').read_text(encoding='utf-8')) if (run_dir / 'run_metadata.json').is_file() else None,
              'checkpoints': checkpoints, 'latest_iteration': checkpoints[-1]['iteration'] if checkpoints else 0,
              'exported': _file_info(exported, include_hash) if exported.is_file() else None,
              'config': _file_info(config, False) if config.is_file() else None,
              'latest_log': str(logs[0]) if logs else None}
    return result


def scan(root, include_hash=False):
    root = Path(root).resolve()
    runs = []
    for path in sorted(root.glob('*')):
        if path.is_dir() and (list(path.glob('iter_*.pth')) or (path / 'exported_for_lada.pth').is_file()):
            runs.append(inspect_run(path, include_hash))
    return runs


def write_index(root, destination=None, include_hash=False):
    root = Path(root).resolve()
    destination = Path(destination or root / 'model_registry.json').resolve()
    payload = {'version': 1, 'root': str(root), 'generated': datetime.now().isoformat(timespec='seconds'),
               'runs': scan(root, include_hash)}
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return destination, payload
