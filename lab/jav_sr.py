"""Isolated, bounded JavPlayer 3.01 inference on already-restored BGR crops."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from lab import LAB_ROOT, PORTABLE

MODELS = {
    'bvpp4': ('bvpp', 4, 'BVPP4X_st_80k.pth'),
    'bvpp4af': ('bvpp', 4, 'BVPP4X_af_85k.pth'),
    'bvpp8': ('bvpp', 8, 'BVPP8X_st_3k@6f.pth'),
    'bvpp8af': ('bvpp', 8, 'BVPP8X_af_ft4k@6f.pth'),
    'tg8': ('tg', 8, 'TG8X_GK9_95K@7t.pth'),
    'tg8af': ('tg', 8, 'TG8X_af1_225K@7t.pth'),
    'tg12': ('tg', 12, 'TG12X_std_cth7_107k@7t.pth'),
    'tg12af': ('tg', 12, 'tg12X_afl_cth4_101k@7t.pth'),
}
# JavPlayer 的 [BVPP1Xdf] 是 4 倍超分后缩小回原尺寸。本适配器总是输出原尺寸，
# 因此它等价于 bvpp4af，不再单列一个名称不同、结果相同的模式。
DEFAULT_HOME = (LAB_ROOT / 'integrations' / 'JavPlayer' / 'Tools' / 'TG&BVPP' if PORTABLE
                else Path(r'G:\AI\JavPlayer_301\Tools\TG&BVPP'))
MAX_BYTES = 192 * 1024**2
CHUNK = 8


class JavSR:
    def __init__(self, mode):
        if mode not in MODELS:
            raise ValueError(f'未知的 JavPlayer 超分模式：{mode}')
        self.mode = mode
        self.family, self.scale, filename = MODELS[mode]
        self.home = Path(os.environ.get('JAV_SR_HOME') or DEFAULT_HOME).resolve()
        self.python = self.home / 'python.exe'
        self.script = self.home / (self.family + '.py')
        self.weight = Path('models') / filename
        for path in (self.python, self.script, self.home / self.weight):
            if not path.is_file():
                raise FileNotFoundError(f'JavPlayer 超分所需文件不存在：{path}')
        self.temp = LAB_ROOT / 'tmp' / 'jav_sr'

    def enhance(self, frames):
        if not isinstance(frames, (list, tuple)) or not frames:
            raise ValueError('JavPlayer 超分需要非空的连续帧列表。')
        shape = getattr(frames[0], 'shape', ())
        if (len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 1 or
                shape[0]*shape[1] > 4_000_000 or len(frames)*shape[0]*shape[1]*3 > MAX_BYTES):
            raise ValueError('JavPlayer 局部帧尺寸或序列内存超出限制。')
        for frame in frames:
            if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != shape:
                raise ValueError('JavPlayer 输入帧必须是相同尺寸的 uint8 BGR 图像。')
        result = []
        self.temp.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(frames), CHUNK):
            result.extend(self._chunk(frames[start:start+CHUNK]))
        return result

    def _chunk(self, frames):
        h,w = frames[0].shape[:2]
        limit = (1024 // self.scale) // 8 * 8
        ratio = min(1., limit / max(w,h))
        iw, ih = max(1, round(w*ratio)), max(1, round(h*ratio))
        pw, ph = (max(64,iw)+7)//8*8, (max(64,ih)+7)//8*8
        count = max(len(frames), 6 if self.family == 'tg' else 2)
        with tempfile.TemporaryDirectory(dir=self.temp, prefix=self.mode+'-') as name:
            root = Path(name)
            required = count*pw*ph*(self.scale**2+1)*4 + 64*1024**2
            if shutil.disk_usage(root).free < required:
                raise RuntimeError(f'JavPlayer 超分临时目录可用空间不足（需 {required//1024**2} MiB）。')
            src, dst = root/'in', root/'out'; src.mkdir(); dst.mkdir()
            for i in range(count):
                frame = frames[min(i,len(frames)-1)]
                if (iw,ih) != (w,h): frame = cv2.resize(frame,(iw,ih),interpolation=cv2.INTER_AREA)
                padded = cv2.copyMakeBorder(frame,0,ph-ih,0,pw-iw,cv2.BORDER_REPLICATE)
                ok, buf = cv2.imencode('.png', padded)
                if not ok: raise RuntimeError('无法写入超分临时帧。')
                buf.tofile(src/f'{i:04}.png')
            if self.family == 'bvpp':
                args = [str(self.weight),'in','out',str(count),'0','100','png']
            else:
                args = ['in','out','0',str(self.weight),'0','100','normal','png']
            self._execute(root,args)
            outputs = sorted(dst.glob('*.png'))
            if [p.name for p in outputs] != [f'{i:04}.png' for i in range(count)]:
                raise RuntimeError(f'{self.mode} 输出序列不完整（预期 {count} 帧，实际 {len(outputs)}）。'+self._tail(root))
            result = []
            for file in outputs[:len(frames)]:
                im = cv2.imdecode(np.fromfile(file,dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if im is None or im.dtype != np.uint8 or im.shape != (ph*self.scale,pw*self.scale,3):
                    raise RuntimeError(f'{self.mode} 超分输出无效：{file.name}')
                active = im[:ih*self.scale,:iw*self.scale]
                result.append(cv2.resize(active,(w,h),interpolation=cv2.INTER_AREA if iw*self.scale>=w and ih*self.scale>=h else cv2.INTER_CUBIC))
            return result

    @staticmethod
    def _tail(root):
        path = root/'runner.log'
        if not path.is_file(): return ''
        with path.open('rb') as f:
            f.seek(max(0,path.stat().st_size-2400)); return '\n'+f.read().decode('utf-8',errors='replace')

    def _execute(self, root, args):
        env = dict(os.environ)
        for k in ('PYTHONHOME','PYTHONPATH','VIRTUAL_ENV'): env.pop(k,None)
        env.update(TEMP=str(root),TMP=str(root),TMPDIR=str(root),CUDA_CACHE_PATH=str(root/'cuda_cache'),
                   MPLCONFIGDIR=str(root/'mpl'),TORCH_HOME=str(root/'torch'),PYTHONDONTWRITEBYTECODE='1',
                   PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        cmd = [str(self.python),'-B','-u',str(self.script),*args]
        with (root/'runner.log').open('wb') as output:
            try:
                status = subprocess.run(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=output,
                                        stderr=subprocess.STDOUT,timeout=300,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).returncode
            except subprocess.TimeoutExpired as e:
                raise RuntimeError(f'{self.mode} 超分运行超时。') from e
        if status:
            raise RuntimeError(f'{self.mode} 超分失败（退出码 {status}）。'+self._tail(root))
