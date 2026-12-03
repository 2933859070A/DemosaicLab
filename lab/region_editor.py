"""Interactive annotation of short, aligned training clips."""
import json
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from lab.controlled_pairs import degrade

ROOT = Path(__file__).resolve().parents[1]
MODES = {'细块 4 px': (4,0), '中块 8 px': (8,0), '粗块 16 px': (16,0), '高斯模糊 σ=4': (0,4)}


def box_at(keys, i):
    if not keys: return None
    times = sorted(keys)
    return tuple(round(float(np.interp(i,times,[keys[t][k] for t in times]))) for k in range(4))


def render(frame, keys, i, mode):
    box = box_at(keys, i)
    if not box: return frame
    x,y,r,b = box
    return degrade(frame,(x,y,r-x,b-y),*MODES[mode])


def export(frames, keys, mode, dest, split, source, start, fps):
    if not frames or not keys: raise ValueError('请先打开视频并拖框。')
    ident = uuid.uuid4().hex
    dest = Path(dest)/split
    dest.mkdir(parents=True, exist_ok=True)
    h,w = frames[0].shape[:2]
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        for side in ('gt','lq'):
            p=stage/(side+'.avi'); writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'FFV1'),fps,(w+w%2,h+h%2))
            try:
                if not writer.isOpened(): raise RuntimeError('无法打开 FFV1 无损编码器')
                for i,fr in enumerate(frames):
                    img=fr if side=='gt' else render(fr,keys,i,mode)
                    writer.write(cv2.copyMakeBorder(img,0,h%2,0,w%2,cv2.BORDER_REPLICATE))
            finally: writer.release()
            cap=cv2.VideoCapture(str(p))
            try:
                for fr in frames:
                    if not cap.read()[0]: raise RuntimeError('导出校验失败，未保存')
            finally: cap.release()
        meta=dict(source=str(source),start_frame=start,frames=len(frames),fps=fps,mode=mode,source_wh=[w,h],keyframes_xyxy=keys,boxes_xyxy=[box_at(keys,i) for i in range(len(frames))])
        (stage/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        for side,ext in [('meta','json'),('gt','avi'),('lq','avi')]:
            (dest/side).mkdir(exist_ok=True); (stage/(side+'.'+ext)).rename(dest/side/(ident+'.'+ext))
    return ident


def export_local(frames, keys, dest, split, source, start, fps):
    if not frames or not keys:
        raise ValueError('请先标注目标。')
    root = Path(dest)
    other = 'val' if split == 'train' else 'train'
    for record in (root / other / 'meta').glob('*.json'):
        info = json.loads(record.read_text(encoding='utf-8'))
        if Path(info['source']).resolve() == Path(source).resolve():
            raise ValueError('这部原片已用于另一集合，请保持同一原片只用于 train 或 val。')
    boxes = [box_at(keys, i) for i in range(len(frames))]
    h, w = frames[0].shape[:2]
    x, y = min(b[0] for b in boxes), min(b[1] for b in boxes)
    r, b = max(v[2] for v in boxes), max(v[3] for v in boxes)
    size = min(max(w,h), int(np.ceil(1.25 * max(r-x,b-y))))
    def origin(mid, limit):
        return min(max(mid-size//2,0),limit-size) if size<=limit else (limit-size)//2
    left, top = origin((x+r)//2,w), origin((y+b)//2,h)
    crops = []
    for fr in frames:
        part = fr[max(0,top):min(h,top+size),max(0,left):min(w,left+size)]
        part = cv2.copyMakeBorder(part,max(0,-top),max(0,top+size-h),max(0,-left),max(0,left+size-w),cv2.BORDER_REPLICATE)
        crops.append(cv2.resize(part,(256,256),interpolation=cv2.INTER_AREA if size>=256 else cv2.INTER_LINEAR))
    mapped = {i:(int(np.floor((a-left)*256/size)),int(np.floor((t-top)*256/size)),int(np.ceil((z-left)*256/size)),int(np.ceil((u-top)*256/size))) for i,(a,t,z,u) in enumerate(boxes)}
    group = uuid.uuid4().hex
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/split
        for mode in list(MODES)[:3]:
            key = export(crops,mapped,mode,tmp,split,source,start,fps)
            p = stage/'meta'/(key+'.json'); info=json.loads(p.read_text(encoding='utf-8'))
            info.update(group=group,source_wh=[w,h],original_keyframes_xyxy=keys,crop_xywh=[left,top,size,size],canvas_wh=[256,256]); p.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
        for side in ('meta','gt','lq'):
            out=root/split/side; out.mkdir(exist_ok=True,parents=True)
            for p in (stage/side).iterdir(): p.rename(out/p.name)
    return group


class Editor(tk.Tk):
    def __init__(self):
        super().__init__(); self.title('局部打码 · 训练对标注'); self.frames=[]; self.keys={}; self.src=None; self.anchor=None
        bar=ttk.Frame(self,padding=6); bar.pack(fill='x')
        ttk.Button(bar,text='打开视频',command=self.open).pack(side='left'); ttk.Label(bar,text='起始帧').pack(side='left',padx=6)
        self.first=tk.IntVar(value=0); self.spin=ttk.Spinbox(bar,from_=0,to=0,width=9,textvariable=self.first); self.spin.pack(side='left')
        ttk.Button(bar,text='载入此处 12 帧',command=self.load).pack(side='left'); self.mode=tk.StringVar(value=list(MODES)[1]); modes=ttk.Combobox(bar,textvariable=self.mode,values=list(MODES),state='readonly',width=16); modes.pack(side='left',padx=6); modes.bind('<<ComboboxSelected>>',lambda e:self.show())
        self.preview=tk.BooleanVar(value=True); ttk.Checkbutton(bar,text='预览打码',variable=self.preview,command=self.show).pack(side='left')
        self.canvas=tk.Canvas(self,width=800,height=450,bg='#202326',highlightthickness=0); self.canvas.pack(); self.canvas.bind('<Button-1>',self.down); self.canvas.bind('<B1-Motion>',self.drag); self.canvas.bind('<ButtonRelease-1>',self.up)
        self.pos=tk.IntVar(value=0); self.scale=tk.Scale(self,variable=self.pos,from_=0,to=11,orient='horizontal',command=lambda _:self.show(),label='片段内帧号'); self.scale.pack(fill='x')
        row=ttk.Frame(self,padding=6); row.pack(fill='x'); ttk.Button(row,text='删除当前帧标记',command=self.erase).pack(side='left'); self.split=tk.StringVar(value='train'); ttk.Combobox(row,values=['train','val'],state='readonly',width=6,textvariable=self.split).pack(side='left',padx=8); ttk.Button(row,text='导出训练对…',command=self.save).pack(side='right'); self.status=tk.StringVar(value='未打开视频'); ttk.Label(self,textvariable=self.status,padding=6).pack(anchor='w'); self.savedir=str(ROOT/'datasets'/'manual_pairs')
        ttk.Button(row,text='全片预览选段…',command=self.browse_video).pack(side='left',padx=4)
        ttk.Button(row,text='导出三档局部训练对…',command=lambda:self.save(True)).pack(side='right',padx=4)
    def browse_video(self):
        if not self.src: return self.open()
        cap=cv2.VideoCapture(self.src); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); last=n-12
        if not cap.isOpened() or last<0:
            cap.release(); return messagebox.showerror('预览失败','无法读取视频长度')
        win=tk.Toplevel(self); win.title('全片预览 · 选取片段'); win.transient(self); win.grab_set()
        view=ttk.Label(win,anchor='center'); view.pack(fill='both',expand=True)
        pos=tk.IntVar(value=min(last,self.start)); label=tk.StringVar(); ttk.Label(win,textvariable=label).pack()
        play=tk.StringVar(value='播放'); state={'timer':None,'playing':False,'shown':None}
        def cancel():
            if state['timer'] is not None: win.after_cancel(state['timer']); state['timer']=None
        def stop():
            cancel(); state['playing']=False; play.set('播放')
        def close():
            stop(); cap.release(); win.destroy()
        def stamp(i):
            t=int(i/self.fps); return f'{t//3600:02}:{t//60%60:02}:{t%60:02}'
        def draw():
            state['timer']=None; i=pos.get()
            if state['shown']!=i:
                if state['shown'] is None or i!=state['shown']+1:
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES,i):
                        stop(); label.set('无法定位此处'); state['shown']=None; return
                ok,img=cap.read()
                if not ok: stop(); label.set('此处无法解码'); state['shown']=None; return
                h,w=img.shape[:2]; s=min(700/w,380/h); dw,dh=max(1,round(w*s)),max(1,round(h*s)); rgb=cv2.cvtColor(cv2.resize(img,(dw,dh)),cv2.COLOR_BGR2RGB)
                view.photo=tk.PhotoImage(data=f'P6\n{dw} {dh}\n255\n'.encode()+rgb.tobytes(),format='PPM'); view.configure(image=view.photo); state['shown']=i
            label.set(f'{stamp(i)} / {stamp(n-1)}    第 {i} 帧');
            if state['playing'] and i<last: state['timer']=win.after(max(1,round(1000/self.fps)),advance)
            else: stop()
        def advance():
            state['timer']=None; pos.set(min(last,pos.get()+1)); draw()
        def scrub(_=None):
            stop(); state['timer']=win.after(75,draw)
        def toggle():
            if state['playing']: stop(); return
            cancel(); state['playing']=True; play.set('暂停'); draw()
        def jump(seconds):
            stop(); pos.set(max(0,min(last,pos.get()+round(seconds*self.fps)))); draw()
        def choose():
            stop(); draw()
            if state['shown']!=pos.get():return
            i=pos.get(); close(); self.first.set(i); self.load()
        tk.Scale(win,from_=0,to=last,variable=pos,orient='horizontal',showvalue=False,length=700,command=scrub).pack(fill='x'); row=ttk.Frame(win); row.pack(fill='x'); ttk.Button(row,textvariable=play,command=toggle).pack(side='left');
        for seconds in (-10,10): ttk.Button(row,text=f'{seconds:+d} 秒',command=lambda s=seconds:jump(s)).pack(side='left')
        ttk.Button(row,text='从这里取 12 帧',command=choose).pack(side='right'); win.protocol('WM_DELETE_WINDOW',close); win.bind('<Escape>',lambda e:close()); draw()
    def open(self):
        name=filedialog.askopenfilename(filetypes=[('视频','*.mp4 *.mkv *.avi *.mov *.webm *.ts *.wmv'),('全部','*.*')]);
        if name: self.load(name)
    def load(self, name=None):
        if self.keys and not messagebox.askyesno('切换片段','当前标记将被清空，继续吗？'): return
        src=name or self.src
        if not src:return
        cap=cv2.VideoCapture(src)
        try:
            start=0 if name else self.first.get(); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS)
            if start<0 or start+12>n: raise ValueError('起始帧之后至少需要 12 帧')
            if start and not cap.set(cv2.CAP_PROP_POS_FRAMES,start): raise ValueError('视频定位失败')
            frames=[]
            for i in range(12):
                ok,im=cap.read()
                if not ok:raise ValueError('无法读满连续 12 帧')
                frames.append(im)
            self.frames,self.src,self.start,self.fps=frames,src,start,fps if np.isfinite(fps) and fps>0 else 24; self.keys={}; self.first.set(start); self.spin.configure(to=n-12); self.pos.set(0); self.show()
        except Exception as e: messagebox.showerror('读取失败',str(e))
        finally:cap.release()
    def show(self):
        if not self.frames:return
        i=self.pos.get(); fr=self.frames[i]; h,w=fr.shape[:2]; s=min(800/w,450/h); self.dw,self.dh=max(1,round(w*s)),max(1,round(h*s)); self.ox,self.oy=(800-self.dw)//2,(450-self.dh)//2
        img=render(fr,self.keys,i,self.mode.get()) if self.preview.get() else fr; rgb=cv2.cvtColor(cv2.resize(img,(self.dw,self.dh)),cv2.COLOR_BGR2RGB); self.photo=tk.PhotoImage(data=f'P6\n{self.dw} {self.dh}\n255\n'.encode()+rgb.tobytes(),format='PPM'); c=self.canvas;c.delete('all');c.create_image(self.ox,self.oy,image=self.photo,anchor='nw'); box=box_at(self.keys,i)
        if box:
            x,y,r,b=box;c.create_rectangle(self.ox+x*self.dw/w,self.oy+y*self.dh/h,self.ox+r*self.dw/w,self.oy+b*self.dh/h,outline='#45ec95',width=2)
        self.status.set(f'{Path(self.src).name}  |  原片帧 {self.start+i}  |  片段内关键帧：{sorted(self.keys)}')
    def down(self,e):
        if self.frames and self.ox<=e.x<self.ox+self.dw and self.oy<=e.y<self.oy+self.dh:self.anchor=(e.x,e.y)
    def drag(self,e):
        if self.anchor:self.canvas.delete('drag');self.canvas.create_rectangle(*self.anchor,e.x,e.y,outline='yellow',tags='drag')
    def up(self,e):
        if not self.anchor:return
        h,w=self.frames[0].shape[:2]; ax,ay=self.anchor;self.anchor=None
        def coord(v,o,d,n):return max(0,min(n,round((v-o)*n/d)))
        x,r=sorted(coord(v,self.ox,self.dw,w) for v in (ax,e.x)); y,b=sorted(coord(v,self.oy,self.dh,h) for v in (ay,e.y));
        if r>x and b>y:self.keys[self.pos.get()]=(x,y,r,b)
        self.show()
    def erase(self):self.keys.pop(self.pos.get(),None);self.show()
    def save(self, local=False):
        if not self.keys:return messagebox.showinfo('尚无标记','请先在画面上拖框。')
        dest=filedialog.askdirectory(title='选择配对数据集根目录',initialdir=self.savedir if Path(self.savedir).exists() else str(ROOT/'datasets'))
        if dest:
            try:
                if local:
                    ident=export_local(self.frames,self.keys,dest,self.split.get(),self.src,self.start,self.fps)
                else:
                    ident=export(self.frames,self.keys,self.mode.get(),dest,self.split.get(),self.src,self.start,self.fps)
                self.savedir=dest;messagebox.showinfo('已导出',f'{dest}/{self.split.get()}\n样本组：{ident}')
            except Exception as e:messagebox.showerror('导出失败',str(e))

if __name__=='__main__': Editor().mainloop()
