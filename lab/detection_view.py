"""Read-only frame detection viewer: python -m lab.detection_view VIDEO."""
from __future__ import annotations

import argparse
import base64
import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from lab import matting


def load_detector(path=None):
    from lab.preview_detection import Detector
    return Detector(model_path=path) if path else Detector()


class Worker:
    """Only this thread owns the model and PyAV decoder; Tk owns both widgets and images."""
    def __init__(self, video, factory):
        self.video = video
        self.factory = factory
        self.commands = queue.Queue()
        self.results = queue.Queue()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, name='detection-preview', daemon=True)
        self.thread.start()

    def close(self):
        self.stopped.set()
        self.commands.put(None)

    def run(self):
        container = None
        try:
            import av
            container = av.open(str(self.video))
            track = container.streams.video[0]
            fps = float(track.average_rate or 25)
            estimate = int(track.frames or 0)
            if not estimate and track.duration and track.time_base:
                estimate = round(float(track.duration * track.time_base) * fps)
            if not estimate and container.duration:
                estimate = round(container.duration / av.time_base * fps)
            self.results.put(('info', fps, estimate))
            cache = {}
            cache_bytes = 0
            frames = iter(container.decode(track))
            position = -1
            detector = self.factory()
            while not self.stopped.is_set():
                command = self.commands.get()
                while command is not None and not self.commands.empty():
                    command = self.commands.get_nowait()
                if command is None: return
                serial, target = command
                if target in cache:
                    self.results.put(('frame', serial, target, *cache[target]))
                    continue
                if target <= position:
                    container.close(); container = av.open(str(self.video))
                    frames = iter(container.decode(video=0)); position = -1
                for frame in frames:
                    position += 1
                    if self.stopped.is_set(): return
                    if not self.commands.empty(): break
                    if position == target:
                        if frame.is_corrupt: raise ValueError('遇到损坏的视频帧。')
                        original = frame.to_ndarray(format='bgr24')
                        if hasattr(detector, 'detect'):
                            mask, count = detector.detect(original.copy())
                            overlay = original.copy()
                            selected = mask > 0
                            if selected.any():
                                pixels = overlay[selected].astype(np.uint16)
                                overlay[selected] = (pixels + (40, 255, 80)) // 2
                        else:
                            detected = detector(original.copy())
                            if isinstance(detected, tuple) and len(detected) == 3:
                                overlay, count, mask = detected
                            elif isinstance(detected, tuple) and len(detected) == 2:
                                overlay, count = detected
                                mask = None
                            else:
                                raise ValueError('检测器返回格式不正确。')
                        size = original.nbytes + overlay.nbytes + (0 if mask is None else mask.nbytes)
                        while cache and (cache_bytes + size > 96*1024**2 or len(cache) >= 32):
                            old = cache.pop(next(iter(cache)))
                            cache_bytes -= sum(item.nbytes for item in old if hasattr(item, 'nbytes'))
                        if size <= 96*1024**2:
                            cache[position] = (original, overlay, count, mask)
                            cache_bytes += size
                        self.results.put(('frame', serial, position, original, overlay, count, mask))
                        break
                else:
                    self.results.put(('end', serial, position + 1))
        except Exception as exc:
            if not self.stopped.is_set(): self.results.put(('error', str(exc) or type(exc).__name__))
        finally:
            if container is not None: container.close()


class DetectionView:
    def __init__(self, root, video, detector_factory=load_detector, edits_file=None):
        self.root = root
        root.title('马赛克检测预览 · ' + Path(video).name)
        root.geometry('960x680'); root.minsize(640, 380)
        root.columnconfigure(0, weight=1); root.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(root, bg='#202124', highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        toolbar = ttk.Frame(root, padding=6); toolbar.grid(row=1, sticky='ew')
        self.play_button = ttk.Button(toolbar, text='播放', command=self.toggle_play)
        self.play_button.pack(side='left')
        ttk.Button(toolbar,text='← 上一帧',command=lambda:self.step(-1)).pack(side='left',padx=4)
        ttk.Button(toolbar,text='下一帧 →',command=lambda:self.step(1)).pack(side='left')
        self.number = tk.StringVar(root,'1'); ttk.Label(toolbar,text='帧号').pack(side='left',padx=(14,3))
        self.entry = ttk.Entry(toolbar,textvariable=self.number,width=9); self.entry.pack(side='left')
        ttk.Button(toolbar,text='跳转',command=self.jump).pack(side='left',padx=3)
        self.edit_mode = tk.BooleanVar(root, False)
        self.erase_mode = tk.BooleanVar(root, False)
        self.brush_size = tk.IntVar(root, 24)
        self._brush_pos = None
        self._brush_drag = False
        self._last_paint_point = None
        self._edited_masks: dict[int, np.ndarray] = {}
        self.edits_path = Path(edits_file).resolve() if edits_file else None
        if self.edits_path is not None:
            try:
                from lab.detection_edits import load_edits
                self._edited_masks = load_edits(self.edits_path, video)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                messagebox.showwarning('检测标注', f'无法载入标注文件：{exc}', parent=root)
                self._edited_masks = {}
                self.edits_path = None
        self.show_original = tk.BooleanVar(root,False)
        ttk.Checkbutton(toolbar,text='编辑检测',variable=self.edit_mode,command=self.draw).pack(side='left', padx=(12,2))
        ttk.Checkbutton(toolbar,text='擦除',variable=self.erase_mode,command=self.draw).pack(side='left')
        ttk.Label(toolbar,text='笔刷').pack(side='left',padx=(6,2))
        ttk.Spinbox(toolbar,from_=2,to=160,textvariable=self.brush_size,width=4).pack(side='left')
        self.save_edits_button = ttk.Button(toolbar,text='保存标注…',command=self.save_edits)
        self.save_edits_button.pack(side='left',padx=(8,2))
        ttk.Button(toolbar,text='恢复自动',command=self.restore_auto).pack(side='left')
        ttk.Checkbutton(toolbar,text='查看原帧',variable=self.show_original,command=self.draw).pack(side='right')
        self.status = tk.StringVar(root,'正在加载视频和检测模型…')
        self.dragging = False
        self.timeline = ttk.Scale(root, from_=1, to=2, orient='horizontal', state='disabled')
        self.timeline.grid(row=2, column=0, sticky='ew', padx=9)
        self.timeline.bind('<ButtonPress-1>', self._scrub_begin)
        self.timeline.bind('<ButtonRelease-1>', self._scrub_end)
        ttk.Label(root,textvariable=self.status,padding=(8,3),wraplength=800).grid(row=3,sticky='ew')
        self.playing = self.closed = self.failed = self.busy = False
        self.pending_timer = self.play_timer = None
        self.index = -1; self.total = None; self.fps = 25.; self.serial = 0; self.target = 0
        self.pair = self.photo = None
        self.detected_mask = self.current_mask = None
        self.canvas.bind('<Configure>', lambda _e:self.draw())
        self.canvas.bind('<Motion>', self._brush_motion)
        self.canvas.bind('<Leave>', lambda _e:self._hide_brush())
        self.canvas.bind('<Button-1>', lambda e:self._paint(e, start=True))
        self.canvas.bind('<B1-Motion>', lambda e:self._paint(e))
        self.canvas.bind('<ButtonRelease-1>', lambda _e:self._end_paint())
        self.entry.bind('<Return>',lambda _e:self.jump())
        for key, action in (('<space>',self.toggle_play),('<Left>',lambda:self.step(-1)),('<Right>',lambda:self.step(1))):
            root.bind(key,lambda e,fn=action: fn() if e.widget is not self.entry else None)
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.worker = Worker(video, detector_factory)
        self.request(0); self.poll()

    def _scrub_begin(self, _event):
        if self.timeline.instate(['disabled']): return
        self.stop_play(); self.dragging = True

    def _scrub_end(self, _event):
        if self.dragging:
            self.dragging = False
            self.request(round(self.timeline.get())-1)

    def request(self, index):
        if self.failed or self.closed: return
        self.target = max(0, index); self.serial += 1; self.busy = True
        self.requested_at = time.monotonic(); self.worker.commands.put((self.serial,self.target))
        if self.index >= 0:
            self.status.set(f'当前显示第 {self.index+1} 帧；正在检测第 {self.target+1} 帧…')
        self.number.set(str(self.target+1))

    def stop_play(self):
        self.playing = False; self.play_button.configure(text='播放')
        if self.play_timer is not None:
            self.root.after_cancel(self.play_timer); self.play_timer = None

    def toggle_play(self):
        if self.closed or self.failed:return
        if self.playing:
            self.stop_play()
            if self.busy and self.index >= 0:
                self.serial += 1
                self.busy = False
                self.target = self.index
                self.number.set(str(self.index+1))
                self.status.set(f'第 {self.index+1} 帧　｜　检测区域：{self.last_count}')
            return
        self.playing = True; self.play_button.configure(text='暂停')
        if not self.busy: self.advance()

    def advance(self):
        self.play_timer = None
        if self.playing:self.request(self.index+1)

    def step(self, delta):
        self.stop_play(); self.request((self.target if self.busy else self.index) + delta)

    def jump(self):
        self.stop_play()
        try:
            number = int(self.number.get())
            if number < 1: raise ValueError
        except ValueError:
            self.status.set('请输入从 1 开始的帧号。'); return
        self.canvas.focus_set(); self.request(number-1)

    def poll(self):
        self.pending_timer = None
        while not self.closed:
            try: msg = self.worker.results.get_nowait()
            except queue.Empty: break
            if msg[0]=='info':
                self.fps=max(.1,min(240.,msg[1]))
                if msg[2]>1:self.timeline.configure(to=msg[2],state='normal')
                continue
            if msg[0]=='error':
                self.stop_play(); self.busy=False; self.failed=True; self.status.set('预览失败：'+msg[1]); break
            if msg[1]!=self.serial:continue
            self.busy=False
            if msg[0]=='end':
                self.stop_play(); self.total=msg[2]
                if self.total and self.index != self.total-1:
                    self.request(self.total-1)
                elif self.total:
                    self.number.set(str(self.index+1)); self.status.set(f'已到末帧（共 {self.total} 帧）｜检测区域：{self.last_count}')
                else: self.failed=True; self.status.set('没有可解码的视频帧。')
                continue
            _,_,self.index,original,overlay,self.last_count,mask = msg
            self.pair=(original,overlay)
            self.detected_mask = None if mask is None else (mask > 0).astype(np.uint8) * 255
            saved = self._edited_masks.get(self.index)
            if saved is not None and self.pair[0].shape[:2] != saved.shape:
                self._edited_masks.pop(self.index, None)
                self.status.set(f'第 {self.index+1} 帧标注尺寸不符，已忽略。')
                saved = None
            self.current_mask = saved if saved is not None else (self.detected_mask.copy() if self.detected_mask is not None else None)
            self.draw()
            if not self.dragging:
                if self.index+1 > float(self.timeline.cget('to')):
                    self.timeline.configure(to=self.index+1,state='normal')
                self.timeline.set(self.index+1)
            if self.root.focus_get() is not self.entry:self.number.set(str(self.index+1))
            self.status.set(f'第 {self.index+1} 帧　｜　检测区域：{self.last_count}')
            if self.playing:
                ms=max(1,round((1/self.fps-(time.monotonic()-self.requested_at))*1000))
                self.play_timer=self.root.after(ms,self.advance)
        if not self.closed and not self.failed:self.pending_timer=self.root.after(15,self.poll)

    def _canvas_rect(self):
        if self.pair is None:
            return None
        height, width = self.pair[0].shape[:2]
        canvas_w, canvas_h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(width, height, canvas_w, canvas_h) < 2:
            return None
        scale = min(canvas_w / width, canvas_h / height)
        draw_w, draw_h = width * scale, height * scale
        return (canvas_w - draw_w) / 2, (canvas_h - draw_h) / 2, draw_w, draw_h, scale

    def _image_point(self, event):
        rect = self._canvas_rect()
        if rect is None:
            return None
        left, top, draw_w, draw_h, scale = rect
        if not (left <= event.x < left + draw_w and top <= event.y < top + draw_h):
            return None
        return int((event.x - left) / scale), int((event.y - top) / scale)

    def _brush_motion(self, event):
        self._brush_pos = (event.x, event.y)
        self._draw_brush_cursor()

    def _hide_brush(self):
        self._brush_pos = None
        self.canvas.delete('brush-cursor')

    def _draw_brush_cursor(self):
        self.canvas.delete('brush-cursor')
        if not self.edit_mode.get() or self._brush_pos is None:
            return
        rect = self._canvas_rect()
        if rect is None:
            return
        radius = max(1.5, int(self.brush_size.get()) * rect[4] / 2)
        x, y = self._brush_pos
        self.canvas.create_oval(x-radius, y-radius, x+radius, y+radius,
                                outline='#111111', width=3, tags='brush-cursor')
        self.canvas.create_oval(x-radius, y-radius, x+radius, y+radius,
                                outline='#ffffff', width=1, tags='brush-cursor')

    def _paint(self, event, start=False):
        if not self.edit_mode.get() or self.current_mask is None or self.index < 0:
            return
        if start:
            self.stop_play()
            self._brush_drag = True
            self._last_paint_point = None
        if not self._brush_drag:
            return
        point = self._image_point(event)
        if point is None:
            return
        value = 0 if self.erase_mode.get() else 255
        radius = max(1, int(self.brush_size.get()) // 2)
        previous = self._last_paint_point or point
        distance = max(abs(point[0] - previous[0]), abs(point[1] - previous[1]))
        steps = max(1, int(distance / max(1, radius // 2)))
        for index in range(1, steps + 1):
            x = round(previous[0] + (point[0] - previous[0]) * index / steps)
            y = round(previous[1] + (point[1] - previous[1]) * index / steps)
            cv2.circle(self.current_mask, (x, y), radius, value, -1)
        self._last_paint_point = point
        self._edited_masks[self.index] = self.current_mask.copy()
        self.draw()
        count = int(np.count_nonzero(self.current_mask))
        self.status.set(f'第 {self.index+1} 帧｜检测掩膜 {count} 像素｜有未保存编辑')

    def _end_paint(self):
        self._brush_drag = False
        self._last_paint_point = None

    def restore_auto(self):
        if self.index not in self._edited_masks:
            return
        del self._edited_masks[self.index]
        self.current_mask = self.detected_mask.copy() if self.detected_mask is not None else None
        self.draw()
        self.status.set(f'第 {self.index+1} 帧｜已恢复自动检测结果')

    def save_edits(self):
        if not self._edited_masks:
            self.status.set('还没有手动编辑的检测帧。')
            return None
        initial = self.edits_path or Path(self.worker.video).with_name(Path(self.worker.video).stem + '_detection_edits.json')
        path = filedialog.asksaveasfilename(parent=self.root, title='保存检测标注',
            defaultextension='.json', initialdir=str(Path(initial).parent), initialfile=Path(initial).name,
            filetypes=[('检测标注 JSON', '*.json')])
        if not path:
            return None
        if self.pair is None:
            self.status.set('没有已解码的视频帧。')
            return None
        height, width = self.pair[0].shape[:2]
        frames = {}
        for index, mask in sorted(self._edited_masks.items()):
            ok, encoded = cv2.imencode('.png', mask)
            if not ok:
                self.status.set(f'第 {index+1} 帧掩膜编码失败。')
                return None
            frames[str(index)] = base64.b64encode(encoded.tobytes()).decode('ascii')
        payload = {'version': 1, 'source': str(Path(self.worker.video).resolve()),
                   'width': width, 'height': height, 'frames': frames}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
        self.edits_path = Path(path)
        self.status.set(f'已保存 {len(frames)} 帧手动检测标注。')
        return self.edits_path


    def draw(self):
        if self.pair is None:
            return
        if self.show_original.get():
            bgr = self.pair[0]
        else:
            bgr = self.pair[0].copy()
            if self.current_mask is not None:
                selected = self.current_mask > 0
                pixels = bgr[selected].astype(np.uint16)
                bgr[selected] = (pixels + (40, 255, 80)) // 2
        image = Image.fromarray(bgr[:, :, ::-1])
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(width, height) < 2:
            return
        scale = min(width / image.width, height / image.height)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(image, master=self.root)
        self.canvas.delete('preview')
        self.canvas.create_image(width / 2, height / 2, image=self.photo, tags='preview')
        self._draw_brush_cursor()


    def close(self):
        if self.closed:return
        self.closed=True; self.stop_play(); self.worker.close()
        if self.pending_timer is not None:self.root.after_cancel(self.pending_timer)
        self.root.destroy()


def main():
    parser=argparse.ArgumentParser(description='只读马赛克检测预览')
    parser.add_argument('video',type=Path); parser.add_argument('--detector',type=Path); parser.add_argument('--edits',type=Path)
    args=parser.parse_args(); root=tk.Tk(); view=DetectionView(root,args.video,lambda:load_detector(args.detector), edits_file=args.edits)
    root.mainloop()
    view.worker.thread.join(timeout=2)


if __name__=='__main__':main()
