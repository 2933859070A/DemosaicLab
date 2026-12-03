"""Chunked video resume runner.

Chunks are decoded into lossless FFV1 video before restoration. Completed output
chunks are concatenated only after all requested chunks finish; source audio is
muxed once at the end. This keeps the normal infer_video path untouched.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av

from lab.resume import ResumeManifest, task_key


def _ffmpeg():
    from lab import FFMPEG_BIN, PORTABLE
    candidates = ([FFMPEG_BIN / 'ffmpeg.exe'] if PORTABLE else
                  [shutil.which('ffmpeg'), r'G:\AI\jasna\tools\ffmpeg.exe'])
    for item in candidates:
        if item and Path(item).is_file():
            return str(item)
    raise FileNotFoundError('ffmpeg is required for resumable video output')


def _probe(source):
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        fps = stream.average_rate or stream.base_rate or Fraction(25, 1)
        return stream.width, stream.height, fps, stream.frames or 0, stream.time_base


def _split(source, root, chunk_frames, width, height, fps, source_time_base):
    root.mkdir(parents=True, exist_ok=True)
    chunks = []
    with av.open(str(source)) as inp:
        stream = inp.streams.video[0]
        writer = None
        index = -1
        count = 0
        start = 0
        start_pts = None
        last_pts = None
        for frame_number, frame in enumerate(inp.decode(stream)):
            if count % chunk_frames == 0:
                if writer is not None:
                    writer.close()
                index += 1
                start = frame_number
                path = root / f'source_{index:06d}.mkv'
                out = av.open(str(path), 'w')
                out_stream = out.add_stream('ffv1', rate=Fraction(fps).limit_denominator(100000))
                out_stream.width, out_stream.height, out_stream.pix_fmt = width, height, 'bgr0'
                out_stream.time_base = source_time_base
                writer = (out, out_stream)
                count = 0
                start_pts = frame.pts if frame.pts is not None else 0
                last_pts = None
                chunks.append({'index': index, 'start': start, 'frames': 0, 'source': path.name})
            out, out_stream = writer
            video = av.VideoFrame.from_ndarray(frame.to_ndarray(format='bgr24'), format='bgr24')
            source_pts = frame.pts
            if source_pts is None:
                step = max(1, round(float(source_time_base.denominator / source_time_base.numerator / Fraction(fps))))
                source_pts = 0 if last_pts is None else last_pts + step
            video.pts = int(source_pts - start_pts)
            video.time_base = source_time_base
            last_pts = source_pts
            for packet in out_stream.encode(video):
                out.mux(packet)
            count += 1
            chunks[-1]['frames'] = count
        if writer is not None:
            out, out_stream = writer
            for packet in out_stream.encode(None):
                out.mux(packet)
            out.close()
    return chunks


def _run_chunk(source, output, base_args):
    command = [sys.executable, '-m', 'lab.infer_video', '--input', str(source), '--output', str(output),
               '--engine', 'source', *base_args]
    return subprocess.run(command, cwd=str(Path(__file__).resolve().parents[1]), check=False).returncode


def run_resumable(args):
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    width, height, fps, _total, source_time_base = _probe(source)
    root = output.parent / f'.{output.stem}.resume'
    fingerprint = json.dumps(vars(args), sort_keys=True, default=str)
    if args.model and Path(args.model).is_file():
        model_stat = Path(args.model).stat()
        fingerprint += f'|model:{Path(args.model).resolve()}:{model_stat.st_size}:{model_stat.st_mtime_ns}'
    key = task_key(source, output, fingerprint)
    manifest = ResumeManifest(root, key, source, output, width, height, float(fps), str(source_time_base))
    source_chunks = _split(source, root / 'source', args.checkpoint_frames, width, height, fps, source_time_base)
    chunk_outputs = root / 'outputs'
    chunk_outputs.mkdir(parents=True, exist_ok=True)
    base_args = []
    skip = {'input', 'output', 'engine', 'resume', 'checkpoint_frames', 'dry_run', 'post_export_action', 'post_export_command', 'temporary_directory'}
    for key_name, value in vars(args).items():
        if key_name in skip or value is None or value is False:
            continue
        option = '--' + key_name.replace('_', '-')
        if value is True:
            base_args.append(option)
        elif isinstance(value, Path):
            base_args += [option, str(value)]
        else:
            base_args += [option, str(value)]
    completed = {chunk['file'] for chunk in manifest.chunks}
    for chunk in source_chunks:
        output_chunk = chunk_outputs / f'chunk_{chunk["index"]:06d}.mp4'
        relative_output = str(output_chunk.relative_to(root))
        if relative_output in completed and output_chunk.is_file() and output_chunk.stat().st_size:
            continue
        manifest.mark('running', current_chunk=chunk['index'])
        if _run_chunk(root / 'source' / chunk['source'], output_chunk, base_args) != 0:
            manifest.mark('failed', failed_chunk=chunk['index'])
            return 1
        manifest.commit_chunk(chunk['index'], list(range(chunk['frames'])),
                               file_name=str((output_chunk.relative_to(root))))

    concat_list = root / 'concat.txt'
    concat_lines = []
    for chunk in source_chunks:
        chunk_file = (chunk_outputs / f"chunk_{chunk['index']:06d}.mp4").resolve()
        concat_lines.append("file '" + chunk_file.as_posix().replace("'", "'\\''") + "'")
    concat_list.write_text('\n'.join(concat_lines), encoding='utf-8')
    ffmpeg = _ffmpeg()
    joined = root / 'joined.mp4'
    subprocess.run([ffmpeg, '-y', '-f', 'concat', '-safe', '0', '-i', str(concat_list), '-c', 'copy', str(joined)], check=True)
    temp = output.with_suffix(output.suffix + '.resume.tmp.mp4')
    subprocess.run([ffmpeg, '-y', '-i', str(joined), '-i', str(source), '-map', '0:v:0', '-map', '1:a?', '-c:v', 'copy', '-c:a', 'aac', str(temp)], check=True)
    os.replace(temp, output)
    manifest.mark('completed', completed_at=os.path.getmtime(output))
    return 0
