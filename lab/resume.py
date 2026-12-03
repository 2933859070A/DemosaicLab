"""Atomic per-video lossless checkpoint manifest for resumable rendering."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

VERSION = 1


def task_key(source, output, fingerprint=''):
    source, output = Path(source).resolve(), Path(output).resolve()
    stat = source.stat()
    digest = hashlib.sha256()
    digest.update(str(source).encode('utf-8'))
    digest.update(str(output).encode('utf-8'))
    digest.update(str(stat.st_size).encode('ascii'))
    digest.update(str(stat.st_mtime_ns).encode('ascii'))
    digest.update(str(fingerprint).encode('utf-8'))
    return digest.hexdigest()


class ResumeManifest:
    def __init__(self, root, key, source, output, width, height, fps, time_base):
        self.root = Path(root).resolve()
        self.key = str(key)
        self.path = self.root / 'resume.json'
        self.source = str(Path(source).resolve())
        self.output = str(Path(output).resolve())
        self.width, self.height = int(width), int(height)
        self.fps = float(fps)
        self.time_base = str(time_base)
        self.data = {'version': VERSION, 'key': self.key, 'source': self.source,
                     'output': self.output, 'width': self.width, 'height': self.height,
                     'fps': self.fps, 'time_base': self.time_base, 'chunks': []}
        if self.path.is_file():
            try:
                existing = json.loads(self.path.read_text(encoding='utf-8'))
                self._validate(existing)
                self.data = existing
            except (OSError, ValueError, TypeError, KeyError):
                # A mismatched or incomplete manifest cannot be safely resumed.
                self.data['status'] = 'invalidated'
        self.root.mkdir(parents=True, exist_ok=True)

    def _validate(self, data):
        if (not isinstance(data, dict) or data.get('version') != VERSION
                or data.get('key') != self.key or data.get('source') != self.source
                or data.get('output') != self.output or data.get('width') != self.width
                or data.get('height') != self.height or not isinstance(data.get('chunks'), list)):
            raise ValueError('checkpoint manifest mismatch')
        for chunk in data['chunks']:
            if (not isinstance(chunk, dict) or not isinstance(chunk.get('file'), str)
                    or not isinstance(chunk.get('frames'), int) or chunk['frames'] < 1
                    or not isinstance(chunk.get('pts'), list) or len(chunk['pts']) != chunk['frames']):
                raise ValueError('checkpoint chunk record invalid')
            chunk_path = self.root / chunk['file']
            if not chunk_path.is_file() or chunk_path.stat().st_size == 0:
                raise ValueError('checkpoint chunk missing')

    @property
    def chunks(self):
        return list(self.data['chunks'])

    @property
    def completed_frames(self):
        return sum(int(chunk['frames']) for chunk in self.data['chunks'])

    @property
    def last_pts(self):
        if not self.data['chunks']:
            return None
        return int(self.data['chunks'][-1]['pts'][-1])

    def part_path(self, index):
        return self.root / f'chunk_{int(index):06d}.mkv'

    def commit_chunk(self, index, pts, file_name=None):
        pts = [int(value) for value in pts]
        if not pts:
            return
        file_name = str(file_name or self.part_path(index).name)
        self.data['chunks'] = [chunk for chunk in self.data['chunks'] if chunk['file'] != file_name]
        self.data['chunks'].append({'file': file_name, 'frames': len(pts), 'pts': pts})
        self.data['chunks'].sort(key=lambda chunk: chunk['file'])
        self.data['status'] = 'running'
        self._write_atomic()

    def mark(self, status, **values):
        self.data['status'] = str(status)
        self.data.update(values)
        self._write_atomic()

    def _write_atomic(self):
        temp = self.path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temp, self.path)

    def clear(self):
        shutil.rmtree(self.root, ignore_errors=True)
