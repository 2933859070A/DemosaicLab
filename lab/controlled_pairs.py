"""Build controlled lossless pairs from two independent clean source videos."""
import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 24, (256, 256))
    if not w.isOpened():
        raise RuntimeError(f'Cannot write FFV1: {path}')
    return w


def degrade(img, box, block, sigma):
    x, y, w, h = box
    out = img.copy()
    roi = img[y:y+h, x:x+w]
    if block:
        # Partial cells at the right/bottom edge use only pixels inside the ROI.
        for j in range(0, h, block):
            for i in range(0, w, block):
                cell = roi[j:j+block, i:i+block]
                out[y+j:y+j+cell.shape[0], x+i:x+i+cell.shape[1]] = np.rint(cell.mean(axis=(0, 1))).astype(np.uint8)
    else:
        out[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for split in ('train', 'val'):
        p.add_argument('--'+split, type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--clips', type=int, default=4, help='non-overlapping clips per source')
    p.add_argument('--frames', type=int, default=12)
    p.add_argument('--blocks', type=int, nargs='+', default=[4, 8, 16])
    p.add_argument('--sigma', type=float, default=4)
    p.add_argument('--box', type=int, nargs=4, default=[64, 64, 128, 128], metavar=('X','Y','W','H'))
    a = p.parse_args()
    x,y,w,h = a.box
    if min(a.frames,a.clips,*a.blocks,w,h)<1 or min(x,y)<0 or x+w>256 or y+h>256 or not np.isfinite(a.sigma) or not 0<a.sigma<=64 or len(set(a.blocks))!=len(a.blocks):
        p.error('invalid sizes, ROI, sigma, or duplicate block sizes')
    hashes = {split:digest(getattr(a,split)) for split in ('train','val')}
    if hashes['train']==hashes['val']:
        p.error('use different original videos for train and val')
    profiles={f'block_{b}':(b,0) for b in a.blocks}
    profiles[f'blur_{a.sigma:g}']=(0,a.sigma)
    a.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for split in hashes:
        path=getattr(a,split).resolve()
        cap=cv2.VideoCapture(str(path))
        try:
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n<a.clips*a.frames: raise ValueError(f'too short/unreadable: {path}')
            for k in range(a.clips):
                start=(k*n//a.clips + ((k+1)*n//a.clips-k*n//a.clips-a.frames)//2)
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,start): raise RuntimeError(f'seek failed: {start}')
                with ExitStack() as stack:
                    streams={}
                    for name in profiles:
                        for side in ('lq','gt'):
                            stream=writer(a.out/name/split/side/f'{k:04d}.avi'); stack.callback(stream.release); streams[name,side]=stream
                    for _ in range(a.frames):
                        ok,img=cap.read()
                        if not ok: raise RuntimeError(f'decode failed: {path}, start {start}')
                        hh,ww=img.shape[:2]; d=min(hh,ww); top=(hh-d)//2; left=(ww-d)//2
                        gt=cv2.resize(img[top:top+d,left:left+d],(256,256),interpolation=cv2.INTER_AREA)
                        for name,(block,sigma) in profiles.items():
                            streams[name,'gt'].write(gt); streams[name,'lq'].write(degrade(gt,a.box,block,sigma))
                rows.append(dict(split=split,key=f'{k:04d}',source=str(path),source_sha256=hashes[split],start_frame=start,frames=a.frames))
        finally: cap.release()
    (a.out/'manifest.json').write_text(json.dumps(dict(version=1,opencv=cv2.__version__,canvas=256,preprocess='center square crop then INTER_AREA resize',box_xywh=a.box,profiles_block_sigma=profiles,clips=rows),ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(rows)*len(profiles)} pairs -> {a.out}')


if __name__=='__main__': main()
