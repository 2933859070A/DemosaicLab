"""Stream an annotated source interval into matched lossless training clips."""
from contextlib import ExitStack
import json
import math
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from lab.roi_shapes import apply_shape, mask_for, shape_at


def _validate_keys(keys, count, w, h):
    if not keys:
        raise ValueError('请先标注目标。')
    for i, shape in keys.items():
        if not isinstance(i, Integral) or not 0 <= i < count:
            raise ValueError('标注帧超出视频范围。')
        kind, pts = shape['kind'], shape['points']
        if ((kind in ('rect', 'ellipse') and len(pts) != 2) or
                (kind == 'poly' and len(pts) < 3) or kind not in ('rect', 'ellipse', 'poly')):
            raise ValueError('标注形状或点数无效。')
        for x, y in pts:
            if not isinstance(x, Integral) or not isinstance(y, Integral) or not (0 <= x < w and 0 <= y < h):
                raise ValueError('标注坐标超出原片。')


def _split_check(root, split, source):
    other = 'val' if split == 'train' else 'train'
    for p in (root / other / 'meta').glob('*.json'):
        if Path(json.loads(p.read_text(encoding='utf-8'))['source']).resolve() == source:
            raise ValueError('同一原片不能同时用于 train 和 val。')


def _crop(shapes, w, h):
    pts = np.array([p for s in shapes for p in s['points']], dtype=np.int64)
    lo, hi = pts.min(axis=0), pts.max(axis=0) + 1
    side = min(max(w, h), math.ceil(1.25 * int(max(hi-lo))))
    def origin(a, b, limit):
        return (limit-side)//2 if side > limit else max(0, min((int(a+b)-side)//2, limit-side))
    return origin(lo[0], hi[0], w), origin(lo[1], hi[1], h), side


def _transform(shape, crop):
    if crop is None:
        return {'kind': shape['kind'], 'points': [[int(x), int(y)] for x,y in shape['points']]}
    left, top, size = crop
    def project(p, origin):
        return min(255, max(0, math.floor((p-origin+0.5)*256/size)))
    return {'kind': shape['kind'], 'points': [[project(x,left), project(y,top)] for x,y in shape['points']]}


def _image(fr, crop):
    h,w = fr.shape[:2]
    if crop is None:
        return cv2.copyMakeBorder(fr, 0, h%2, 0, w%2, cv2.BORDER_REPLICATE)
    x,y,s = crop
    roi = fr[max(0,y):min(h,y+s), max(0,x):min(w,x+s)]
    roi = cv2.copyMakeBorder(roi, max(0,-y), max(0,y+s-h), max(0,-x), max(0,x+s-w), cv2.BORDER_REPLICATE)
    return cv2.resize(roi, (256,256), interpolation=cv2.INTER_AREA if s>=256 else cv2.INTER_LINEAR)


def _writer(path, size, fps, stack):
    stream = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), fps, size)
    stack.callback(stream.release)
    if not stream.isOpened():
        raise OSError('无法创建 FFV1 视频。')
    return stream


def _verify(path, n, size):
    stream = cv2.VideoCapture(str(path))
    try:
        for _ in range(n):
            ok, img = stream.read()
            if not ok or img.shape[1::-1] != size:
                raise OSError('导出校验失败，未保存。')
        if stream.read()[0]:
            raise OSError('导出帧数不符。')
    finally:
        stream.release()


def export_span(source, start, end, keys, dest, split, local, mode, clip_len=12, absent=(), breaks=(), explicit_only=False):
    """Export inclusive absolute frame range; return (pairs committed, unused tail)."""
    from lab.region_editor import MODES
    if split not in ('train','val') or not all(isinstance(v, Integral) for v in (start,end,clip_len)) or clip_len <= 0 or start < 0 or end < start:
        raise ValueError('无效的数据集划分、区间或窗口长度。')
    nclips, tail = divmod(end-start+1, clip_len)
    if not nclips:
        raise ValueError(f'区间至少需要 {clip_len} 帧。')
    modes = [(k,b,s) for k,(b,s) in MODES.items() if b in (4,8,16) and s==0] if local else [(mode,*MODES[mode])]
    if local and len(modes)!=3:
        raise ValueError('三档模式配置不完整。')
    source, root = Path(source).resolve(), Path(dest).resolve()
    _split_check(root, split, source)
    cap = cv2.VideoCapture(str(source))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
        w,h = (int(cap.get(v)) for v in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or end >= count or min(w,h)<=0 or not math.isfinite(fps) or fps<=0:
            raise ValueError('无法读取视频参数，或区间超过片长。')
        _validate_keys(keys,count,w,h)
        absent = set(absent)
        if not all(isinstance(i,Integral) and 0<=i<count for i in absent):
            raise ValueError('无目标帧超出原片。')
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES,start):
            raise ValueError('无法定位起始帧。')
        root.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            stage=Path(tmp); sides=('gt','lq','meta')
            for side in sides: (stage/side).mkdir()
            for k in range(nclips):
                first = start + k*clip_len
                shapes = [None if i in absent else (keys.get(i) if explicit_only else shape_at(keys, i, breaks)) for i in range(first,first+clip_len)]
                visible = [s for s in shapes if s is not None]
                # A blank local clip still needs a crop, but never a painted mask.
                crop = _crop(visible or [keys[min(keys, key=lambda t: abs(t-first))]],w,h) if local else None
                size = (256,256) if local else (w+w%2,h+h%2)
                mapped = [None if s is None else _transform(s,crop) for s in shapes]; boxes=[]
                for s in mapped:
                    if s is None:
                        boxes.append(None);continue
                    x,y,bx,by = cv2.boundingRect(np.asarray(mask_for(s,size[1],size[0]), dtype=np.uint8))
                    if not bx or not by: raise ValueError('选区为空，请调整标注。')
                    boxes.append([x,y,x+bx,y+by])
                group=uuid4().hex
                with ExitStack() as stack:
                    jobs=[]
                    for name,block,sigma in modes:
                        ident=f'{group}_{block}'
                        paths=[stage/t/(ident+'.avi') for t in ('gt','lq')]
                        jobs.append((ident,name,block,sigma,paths,*[_writer(p,size,fps,stack) for p in paths]))
                    for shape in mapped:
                        ok,frame=cap.read()
                        if not ok or frame.shape[:2]!=(h,w): raise OSError('无法完整解码所选区间，未保存。')
                        gt=_image(frame,crop)
                        for _,_,block,sigma,_,gw,lw in jobs:
                            gw.write(gt); lw.write(gt if shape is None else apply_shape(gt,shape,block,sigma))
                for ident,name,_,_,paths,_,_ in jobs:
                    for p in paths: _verify(p,clip_len,size)
                    meta=dict(group=group, source=str(source), start_frame=first,end_frame=first+clip_len-1,frames=clip_len,fps=fps,mode=name,source_wh=[w,h],canvas_wh=list(size),shapes=mapped,boxes_xyxy=boxes)
                    if crop: meta['crop_xywh']=[*crop,crop[2]]
                    (stage/'meta'/(ident+'.json')).write_text(json.dumps(meta,ensure_ascii=False),encoding='utf-8')
            _split_check(root, split, source)
            committed=[]
            try:
                for side in sides:
                    target=root/split/side; target.mkdir(parents=True,exist_ok=True)
                    for p in (stage/side).iterdir():
                        dst=target/p.name
                        if dst.exists(): raise FileExistsError(dst)
                        p.rename(dst); committed.append(dst)
            except BaseException:
                for p in reversed(committed): p.unlink(missing_ok=True)
                raise
    finally:
        cap.release()
    return nclips*len(modes), tail
