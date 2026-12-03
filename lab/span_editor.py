"""Whole-video timeline and keyframed shape annotation."""
import copy
import queue
import threading
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from types import SimpleNamespace
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from lab import matting
from lab.annotation_help import help_button
from lab.draft_recovery import fill_drafts, reacquire_shape
from lab.editor_preferences import EditorPreferences, alt_modifier_mask
from lab.region_editor import MODES, ROOT
from lab.roi_shapes import apply_shape, mask_for, shape_at, track_shape, transform_shape
from lab.span_export import export_span
from lab.timeline_marks import Timeline

def foreground_shape(image_bgr, box):
    """Matte the selected object inside a pixel box and return a polygon ROI."""
    x0, y0, x1, y1 = (int(value) for value in box)
    height, width = image_bgr.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if min(x1-x0, y1-y0) < 12:
        raise ValueError('目标框太小，至少需要 12×12 像素。')
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mask = matting.target_mask(rgb, (x0, y0, x1, y1))
    radius = max(2, min(12, round(min(x1 - x0, y1 - y0) * 0.05)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    mask = cv2.dilate(mask, kernel, iterations=1)
    points = matting.mask_polygon(mask)
    if points is None:
        raise ValueError('抠图没有提取到足够大的前景轮廓。')
    return {'kind': 'poly', 'points': points.astype(int).tolist()}


VIDEO_SUFFIXES = ('.mp4', '.ts', '.mts', '.m2ts', '.mkv', '.avi', '.wmv', '.mov', '.webm', '.m4v', '.mpg', '.mpeg')
OPEN_DIR = 'span.open_video'
EXPORT_DIR = {False: 'span.export_single', True: 'span.export_local'}


class SpanEditor(tk.Tk):
    def __init__(self, prefs=None):
        super().__init__()
        self.title('局部打码标注')
        try:
            self.tk.call('tk', 'scaling', max(1.0, float(self.tk.call('tk', 'scaling'))))
            base_font = tkfont.nametofont('TkDefaultFont')
            base_font.configure(size=max(10, round(base_font.cget('size') * 1.08)))
            for name in ('TkTextFont', 'TkMenuFont', 'TkHeadingFont', 'TkCaptionFont', 'TkSmallCaptionFont'):
                font = tkfont.nametofont(name)
                font.configure(size=max(10, round(font.cget('size') * 1.08)))
            self.option_add('*Font', base_font)
        except tk.TclError:
            pass
        self.geometry('1100x780')
        self.minsize(900, 600)
        self.prefs = prefs if prefs is not None else EditorPreferences()
        self._alt_mask = alt_modifier_mask(self)
        self.cap = self.im = self.timer = self.anchor = self.move = None
        self.decoded_next = self.cached_frame = None
        self.idx, self.n, self.fps = -1, 0, 24
        self.keys, self.candidates, self.history = {}, {}, {}
        self.absent = set()
        self.track_breaks = set()
        self.inherited = set()
        self.auto_keys = set()
        self.interval_start = self.interval_end = None
        self.inherit = tk.BooleanVar(value=False)
        self.poly = []
        self.playing = self.tracking = False
        self.busy = False
        self.pos, self.a, self.b, self.length = (tk.IntVar(value=i) for i in (0, 0, 0, 12))
        self.kind = tk.StringVar(value='矩形')
        self.select_target = tk.BooleanVar(value=False)
        self.brush_mode = tk.StringVar(value='off')
        self.brush_radius = tk.IntVar(value=8)
        self._brush_mask = None
        self._brush_shape = None
        self._brush_last = None
        self._brush_cursor = None
        self.mode = tk.StringVar(value=list(MODES)[1])
        self.split = tk.StringVar(value='train')
        self.preview = tk.BooleanVar(value=True)
        self.jump_to = tk.StringVar(value='0')
        self.status = tk.StringVar(value='打开视频，拖动时间轴选段')
        self.time = tk.StringVar(value='未打开视频')
        self._hotkey_buttons = {}
        self._build_widgets()
        self._refresh_hotkey_labels()
        self.prefs.bind_hotkeys(self, dict(play=self.toggle, finish=self._finish_by_key,
                                          carry=lambda: self._run_edit_key(self.carry),
                                          prev=lambda: self.goto(self.pos.get()-1),
                                          next=self.next_frame, inherit=self.toggle_inherit,
                                          trim=lambda: self._run_edit_key(self.trim_after),
                                          grow=lambda: self._run_edit_key(lambda: self.adjust(1, False)),
                                          shrink=lambda: self._run_edit_key(lambda: self.adjust(-1, False)),
                                          rotate_left=lambda: self._run_edit_key(lambda: self.adjust(-1, True)),
                                          rotate_right=lambda: self._run_edit_key(lambda: self.adjust(1, True)),
                                          assist=lambda: self._run_edit_key(self.assist),
                                          track=lambda: self._run_edit_key(self.track_forward)))
        self.bind('<Control-z>', self._undo_by_key)
        for var in (self.pos, self.a, self.b):
            var.trace_add('write', self._refresh_timeline)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self._setup_drop()

    def _build_widgets(self):
        def row():
            frame = ttk.Frame(self, padding=3)
            frame.pack(fill='x')
            return frame

        def hint(frame, name):
            help_button(frame, name, side='left', padx=(0, 3))

        def button(frame, text, command, with_hint=True, key_action=None):
            def invoke():
                self._focus_preview()
                return command()
            btn = ttk.Button(frame, text=text, command=invoke)
            btn.pack(side='left', padx=2)
            if key_action:
                self._hotkey_buttons[key_action] = btn, text
            if with_hint:
                hint(frame, text)

        def combo(frame, var, values, width, topic, on_select=None):
            box = ttk.Combobox(frame, textvariable=var, values=values, state='readonly', width=width)
            box.pack(side='left', padx=2)
            def resume_preview():
                if str(self.tk.call('focus')) in ('', str(box)):
                    self._focus_preview()

            def selected(_):
                if on_select:
                    on_select()
                # Tk can restore the combobox focus when the native popup closes.
                self.after_idle(resume_preview)

            box.bind('<<ComboboxSelected>>', selected)
            box.bind('<Escape>', self._focus_preview)
            hint(frame, topic)
            return box

        bar = row()
        button(bar, '打开视频', self.open)
        button(bar, '播放 / 暂停', self.toggle, key_action='play')
        button(bar, '−1 帧', lambda: self.goto(self.pos.get()-1), key_action='prev')
        button(bar, '+1 帧', self.next_frame, key_action='next')
        ttk.Label(bar, textvariable=self.time).pack(side='left', padx=6)
        self.jump_entry = ttk.Entry(bar, textvariable=self.jump_to, width=8)
        self.jump_entry.pack(side='left')
        for key in ('<Return>', '<KP_Enter>'):
            self.jump_entry.bind(key, self.jump)
        self.jump_entry.bind('<Escape>', self._focus_preview)
        button(bar, '跳至帧', self.jump)

        self.canvas = tk.Canvas(self, width=800, height=420, bg='#202326', highlightthickness=0, takefocus=True)
        self.canvas.pack(fill='both', expand=True)
        for event, method in (('<Configure>', self.resize_preview), ('<Button-1>', self.down),
                              ('<B1-Motion>', self.drag), ('<ButtonRelease-1>', self.up),
                              ('<Motion>', self.brush_motion), ('<Leave>', self.brush_leave),
                              ('<Button-3>', self.right_click), ('<Control-MouseWheel>', self.wheel_scale),
                              ('<Shift-MouseWheel>', self.wheel_rotate)):
            self.canvas.bind(event, method)

        bar = row()
        self.timeline = Timeline(bar, self._queue_seek)
        self.timeline.pack(side='left', fill='x', expand=True)
        ttk.Label(bar, text='蓝：选段  棕：草稿').pack(side='left', padx=4)
        hint(bar, '时间轴')
        def bind_numeric_return(field):
            for key in ('<Return>', '<KP_Enter>', '<Escape>'):
                field.bind(key, self._focus_preview)

        bar = row()
        for text, var, attr in (('设为起点', self.a, 'sa'), ('设为终点', self.b, 'sb')):
            button(bar, text, lambda v=var: self.set_bound(v), with_hint=False)
            spin = ttk.Spinbox(bar, textvariable=var, from_=0, to=0, width=9)
            spin.pack(side='left')
            setattr(self, attr, spin)
            bind_numeric_return(spin)
            hint(bar, text)
        ttk.Label(bar, text='每片帧数').pack(side='left')
        length = ttk.Spinbox(bar, textvariable=self.length, from_=2, to=30, width=4)
        length.pack(side='left')
        bind_numeric_return(length)
        hint(bar, '每片帧数')
        button(bar, '快捷键设置', self._configure_hotkeys)

        bar = row()
        combo(bar, self.kind, ['矩形', '自定义多边形'], 13, '形状', self.clear_draft)
        ttk.Checkbutton(bar, text='框选前景目标（抠图）', variable=self.select_target,
                        command=self._focus_preview).pack(side='left', padx=4)
        ttk.Label(bar, text='抠图画笔').pack(side='left', padx=(4, 0))
        ttk.Radiobutton(bar, text='增加', variable=self.brush_mode, value='add').pack(side='left')
        ttk.Radiobutton(bar, text='擦除', variable=self.brush_mode, value='erase').pack(side='left')
        ttk.Radiobutton(bar, text='关闭', variable=self.brush_mode, value='off').pack(side='left')
        ttk.Spinbox(bar, from_=2, to=80, textvariable=self.brush_radius, width=4).pack(side='left', padx=2)
        bar = row()
        button(bar, '撤销顶点', self.undo_vertex)
        button(bar, '完成多边形', self.finish_poly, key_action='finish')
        button(bar, '删除本帧标注', self.erase)
        button(bar, '撤销本帧修改', self.undo_frame)
        ttk.Label(bar, text='调整轮廓').pack(side='left', padx=(5, 0))
        hint(bar, '调整轮廓')
        bar = row()
        button(bar, '沿用上一帧', self.carry, key_action='carry')
        button(bar, '辅助跟踪下一帧', self.assist, key_action='assist')
        button(bar, '连续跟踪', self.track_forward, key_action='track')
        button(bar, '自动补全跟踪草稿', self.autofill)
        bar = row()
        inherit_box = ttk.Checkbutton(bar, text='选框继承', variable=self.inherit, command=self._focus_preview)
        inherit_box.pack(side='left', padx=2)
        self._hotkey_buttons['inherit'] = inherit_box, '选框继承'
        button(bar, '取消此帧后的选框', self.trim_after, with_hint=False, key_action='trim')
        for action, label, steps, rotate in [('shrink','缩小',-1,False), ('grow','放大',1,False),
                                             ('rotate_left','左旋',-1,True), ('rotate_right','右旋',1,True)]:
            button(bar, label, lambda n=steps,r=rotate: self.adjust(n,r), with_hint=False, key_action=action)
        bar = row()
        self.smooth_start = None
        self.key_draw = None
        self.drawn_start = self.drawn_end = None
        self.key_status = tk.StringVar(value='尚未选择端点')
        button(bar, '当前框设为起点', lambda: self.select_key_box('start'), with_hint=False)
        button(bar, '当前框设为终点', lambda: self.select_key_box('end'), with_hint=False)
        button(bar, '清空端点', self.clear_key_pair, with_hint=False)
        ttk.Label(bar, textvariable=self.key_status).pack(side='left', padx=6)
        self.interval_start = self.interval_end = None
        interval_bar = row()
        button(interval_bar, '标记区间起帧', lambda: self.mark_interval_endpoint('start'), with_hint=False)
        button(interval_bar, '标记区间止帧', lambda: self.mark_interval_endpoint('end'), with_hint=False)
        button(interval_bar, '双向生成区间', self.select_key_box_interval, with_hint=False)
        button(interval_bar, '复核补全漏帧', self.recheck_interval, with_hint=False)
        bar = row()
        update_preview = lambda: self.paint(update_status=False)
        combo(bar, self.mode, list(MODES), 15, '打码模式', update_preview)

        def toggle_preview():
            update_preview()
            self._focus_preview()

        ttk.Checkbutton(bar, text='预览打码', variable=self.preview,
                        command=toggle_preview).pack(side='left')
        hint(bar, '预览打码')
        combo(bar, self.split, ['train', 'val'], 5, '数据划分')
        bar = row()
        button(bar, '导出单档整帧', lambda: self.save(False))
        button(bar, '导出三档局部', lambda: self.save(True))
        ttk.Label(self, textvariable=self.status, padding=4).pack(anchor='w')

    def _setup_drop(self):
        from lab.video_drop import install_video_drop
        if install_video_drop(self.canvas, self._drop_video):
            self.status.set('打开视频，或从资源管理器拖一个视频到画面区')

    def _focus_preview(self, event=None):
        self.canvas.focus_set()
        return 'break' if event is not None else None

    def _refresh_hotkey_labels(self):
        for action, (button, title) in self._hotkey_buttons.items():
            key = self.prefs.key_label(action)
            button.configure(text=f'{title} [{key}]' if self.prefs.hotkeys[action] else title)

    def _configure_hotkeys(self):
        self.stop()

        def closed():
            self._refresh_hotkey_labels()
            self._focus_preview()

        return self.prefs.configure_hotkeys(self, on_close=closed)

    def _run_edit_key(self, command):
        # A key immediately after a timeline click should act on the selected
        # frame even if the debounced preview seek has not happened yet.
        if not self.busy and self.cap is not None and self.idx != self.pos.get():
            if not self.goto(self.pos.get()):
                return True
        return command()

    def _finish_by_key(self):
        if not self.poly or self.idx != self.pos.get():
            if not self.busy:
                self.status.set('请先在画面上点出多边形的顶点，再按完成键。')
            return True
        return self.finish_poly()

    def _undo_by_key(self, event):
        if self.prefs._blocked(self, event):
            return None
        self.undo_frame()
        return 'break'

    def stop(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        self.playing = self.tracking = False

    def close(self):
        if self.busy:
            return messagebox.showinfo('正在处理', '请等待当前操作完成。', parent=self)
        self.stop()
        if self.cap:
            self.cap.release()
        self.destroy()

    def open(self):
        if self.busy:
            return
        self.stop()
        p = filedialog.askopenfilename(parent=self, initialdir=self.prefs.directory(OPEN_DIR, ROOT),
                                       filetypes=[('视频', ' '.join('*'+ext for ext in VIDEO_SUFFIXES)), ('全部', '*.*')])
        if p and self.load(p):
            self.prefs.remember(OPEN_DIR, Path(p).parent)

    def _drop_video(self, paths):
        if self.busy:
            self.status.set('正在处理，请完成后再拖入视频。')
            return
        if len(paths) != 1:
            self.status.set('请一次只拖入一个视频文件。')
            return
        p = Path(paths[0])
        if not p.is_file() or p.suffix.lower() not in VIDEO_SUFFIXES:
            self.status.set('请拖入可读取的视频文件，而不是目录或其他文件。')
            return
        if self.load(p):
            self.prefs.remember(OPEN_DIR, p.parent)
            # A successful user-initiated drop can leave Explorer active.
            self.lift()
            self.canvas.focus_force()

    def load(self, p):
        if self.busy:
            return False
        self.stop()
        if (self.keys or self.candidates or self.poly or self.absent) and not messagebox.askyesno(
                '切换原片', '打开新片会清空当前标记，继续吗？', parent=self):
            return False
        cap = cv2.VideoCapture(str(p))
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        ok, im = cap.read()
        if not ok or not np.isfinite(count) or count < 1:
            cap.release()
            messagebox.showerror('打开失败', '未能读取视频长度或第一帧。', parent=self)
            return False
        if self.cap:
            self.cap.release()
        self.cap, self.src, self.n = cap, str(Path(p).resolve()), int(count)
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if np.isfinite(fps) and fps > 0 else 24
        self.decoded_next, self.cached_frame = 1, None
        self.keys.clear()
        self.drawn_start = self.drawn_end = self.key_draw = None
        self.key_status.set('尚未选择端点')
        self.smooth_start = None
        self.inherited.clear()
        self.auto_keys.clear()
        self.absent.clear()
        self.track_breaks.clear()
        self.candidates.clear()
        self.history.clear()
        self._reset_gesture()
        self.jump_to.set('0')
        self.sa.configure(to=self.n-1)
        self.sb.configure(to=self.n-1)
        self.a.set(0)
        self.b.set(min(self.n-1, 11))
        self.idx = -1
        self.title('局部打码标注 · '+Path(p).name)
        self._show_frame(0, im)
        self.canvas.focus_set()
        return True

    def jump(self, event=None):
        if self.cap and not self.busy:
            try:
                i = int(self.jump_to.get().strip())
            except ValueError:
                i = -1
            if 0 <= i < self.n:
                if self.goto(i):
                    self.canvas.focus_set()
            else:
                self.status.set(f'请输入 0 到 {self.n-1} 之间的整数帧号。')
        return 'break'

    def _read_frame(self, i):
        if not self.cap or not 0 <= i < self.n:
            return None
        if i == self.idx and self.im is not None:
            return self.im
        if self.cached_frame is not None and self.cached_frame[0] == i:
            return self.cached_frame[1]
        if i != self.decoded_next and not self.cap.set(cv2.CAP_PROP_POS_FRAMES, i):
            self.decoded_next = None
            return None
        ok, image = self.cap.read()
        self.decoded_next = i+1 if ok else None
        if not ok:
            return None
        self.cached_frame = (i, image)
        return image

    def _show_frame(self, i, image):
        if self.idx != i:
            self._reset_gesture()
        self.idx, self.im = i, image
        self.pos.set(i)
        self.paint()

    def goto(self, i):
        if self.busy or not self.cap:
            return False
        self.stop()
        return self.display(min(self.n-1, max(0, int(i))))

    def display(self, i):
        frame = self._read_frame(i)
        if frame is None:
            self.stop()
            self.pos.set(max(0, self.idx))
            self.status.set(f'无法定位或解码第 {i} 帧，仍停留在当前画面。')
            return False
        self._show_frame(i, frame)
        return True

    def _bounds(self):
        try:
            a, b = self.a.get(), self.b.get()
        except tk.TclError:
            return None
        return (a, b) if 0 <= a <= b < self.n else None

    def _refresh_timeline(self, *_):
        bounds = self._bounds()
        start, end = bounds or (None, None)
        marks = (i for i in self.candidates if bounds and start <= i <= end)
        self.timeline.update_marks(self.n, self.pos.get(), start, end, marks)
        self.timeline.update_interval(self.interval_start, self.interval_end)

    def _queue_seek(self, i):
        if not self.cap or self.busy:
            return
        self.stop()
        self.pos.set(i)
        if i != self.idx:
            self.timer = self.after(55, self.seek_now)

    def seek_now(self):
        self.timer = None
        self.display(self.pos.get())

    def toggle(self):
        if self.busy or not self.cap:
            return
        was_playing = self.playing
        self.stop()
        if not was_playing:
            self.playing = True
            self.step(self.pos.get(), advance=False)

    def step(self, i, advance=True):
        self.timer = None
        if not self.playing:
            return
        previous = self.idx
        if not self.display(i):
            return
        if advance:
            self._inherit_next(previous, i)
        if i+1 < self.n:
            self.timer = self.after(max(1, round(1000/self.fps)), lambda: self.step(i+1))
        else:
            self.stop()

    def toggle_inherit(self):
        self.inherit.set(not self.inherit.get())

    def _inherit_next(self, previous, i):
        if (self.inherit.get() and i == previous+1 and previous in self.keys and i not in self.keys
                and i not in self.candidates and i not in self.absent):
            self._put_shape(i, self.keys[previous])
            self.inherited.add(i)
            self.paint()

    def next_frame(self):
        if not self.cap or self.busy:
            return False
        self.stop()
        if self.pos.get() != self.idx and not self.goto(self.pos.get()):
            return False
        previous = self.idx
        if previous+1 < self.n and self.display(previous+1):
            self._inherit_next(previous, self.idx)

    def trim_after(self):
        if not self._editing_ready():
            return False
        self.stop()
        targets = sorted(i for i in self.inherited if i > self.idx)
        if not targets:
            self.status.set('当前帧之后没有未经修改的继承框。')
            return
        if not messagebox.askyesno('取消此帧后的选框', f'清除第 {self.idx} 帧之后的 {len(targets)} 个自动继承框？当前帧、手工修改和跟踪结果会保留。', parent=self):
            return
        for i in targets:
            self.remember(i)
            self.keys.pop(i, None)
            self.inherited.discard(i)
        self.paint(); self.status.set(f'已清除 {len(targets)} 个继承框。')

    def clear_key_pair(self):
        self.drawn_start = self.drawn_end = None
        self.interval_start = self.interval_end = None
        self.timeline.update_interval(None, None)

    def select_key_box(self, role, strict=False):
        self.stop()
        if not self._editing_ready() or self.poly or self.idx not in self.keys:
            self.key_status.set('当前帧没有已确认的框。')
            return
        other = self.drawn_end if role == 'start' else self.drawn_start
        if other is None or other not in self.keys:
            self.drawn_start = self.idx if role == 'start' else None
            self.drawn_end = self.idx if role == 'end' else None
            self.key_status.set(f'已选第 {self.idx} 帧，等待另一端')
            return
        if other == self.idx:
            self.key_status.set('请为两端选择不同帧。')
            return
        a, index = sorted((other,self.idx))
        first, box = self.keys[a], self.keys[index]
        from lab.roi_shapes import keyframe_span
        if any(a < i < index for i in self.absent):
            self.key_status.set('中间有明确无目标帧，请分段选择。')
            return
        try:
            from lab.roi_shapes import blend_shapes, keyframe_span, shapes_consistent, track_shape
            forward = {}
            current = copy.deepcopy(first)
            previous_frame = self._read_frame(a)
            if previous_frame is not None:
                for frame_index in range(a + 1, index):
                    frame = self._read_frame(frame_index)
                    guess = track_shape(previous_frame, frame, current) if frame is not None else None
                    if guess is None:
                        forward = None
                        break
                    forward[frame_index] = guess
                    current, previous_frame = guess, frame
            backward = {}
            current = copy.deepcopy(box)
            next_frame = self._read_frame(index)
            if next_frame is not None:
                for frame_index in range(index - 1, a, -1):
                    frame = self._read_frame(frame_index)
                    guess = track_shape(next_frame, frame, current) if frame is not None else None
                    if guess is None:
                        backward = None
                        break
                    backward[frame_index] = guess
                    current, next_frame = guess, frame
            pending = {}
            for frame_index in range(a + 1, index):
                if strict and frame_index in self.keys and frame_index not in self.inherited and frame_index not in self.auto_keys:
                    continue
                left_shape = forward.get(frame_index) if forward is not None else None
                right_shape = backward.get(frame_index) if backward is not None else None
                amount = (frame_index-a)/(index-a)
                if left_shape is not None and right_shape is not None:
                    height, width = self._read_frame(frame_index).shape[:2]
                    if shapes_consistent(left_shape, right_shape, width, height):
                        merged = blend_shapes(left_shape, right_shape, amount, width, height)
                        if merged is not None:
                            pending[frame_index] = merged
            missing = (index - a - 1) - len(pending)
            if missing and not strict:
                pending = keyframe_span(first, box, a, index)
                missing = 0
        except ValueError as exc:
            self.key_status.set(str(exc))
            return
        for i in (a, index):
            if i in self.inherited or i in self.auto_keys:
                self.remember(i); self.inherited.discard(i); self.auto_keys.discard(i)
        for i,s in pending.items():
            self._put_shape(i,s); self.inherited.add(i)
        self.paint()
        self.drawn_start, self.drawn_end = a, index
        self.key_status.set((f'第 {a} 至 {index} 帧：双向通过 {len(pending)} 帧，留空 {missing} 帧（可能遮挡或证据不足）'
                             if strict else f'第 {a} 至 {index} 帧：已生成 {len(pending)} 个中间框'))

    def mark_interval_endpoint(self, role):
        if not self._editing_ready() or self.poly or self.idx not in self.keys:
            self.key_status.set('当前帧没有已确认的框，无法标记区间端点。')
            return
        other = self.interval_end if role == 'start' else self.interval_start
        if other == self.idx:
            self.key_status.set('区间起止帧必须不同。')
            return
        if role == 'start':
            self.interval_start = self.idx
        else:
            self.interval_end = self.idx
        self.key_status.set(f'{"起" if role == "start" else "止"}帧：第 {self.idx} 帧')
        self.timeline.update_interval(self.interval_start, self.interval_end)

    def select_key_box_interval(self):
        """Run strict forward/backward tracking between separate interval anchors."""
        if self.interval_start is None or self.interval_end is None:
            self.key_status.set('请先分别标记区间起帧和止帧。')
            return
        start, end = sorted((self.interval_start, self.interval_end))
        if start not in self.keys or end not in self.keys or start == end:
            self.key_status.set('两端都必须有已确认的目标框，并且处于不同帧。')
            return
        if any(start < i < end for i in self.absent):
            self.key_status.set('区间含明确无目标帧，请分段选择。')
            return
        self.drawn_start, self.drawn_end = start, None
        if not self.goto(end):
            self.key_status.set('无法读取区间终点帧。')
            return
        self.select_key_box('end', strict=True)

    def recheck_interval(self):
        """Retry only open gaps between accepted interior anchors."""
        if self.drawn_start is None or self.drawn_end is None:
            self.key_status.set('请先完成区间双向生成。')
            return
        start, end = self.drawn_start, self.drawn_end
        anchors = sorted(i for i in self.keys if start <= i <= end and i not in self.inherited)
        before = len(self.inherited)
        for left, right in zip(anchors, anchors[1:]):
            if right - left < 2:
                continue
            self.drawn_start, self.drawn_end = left, None
            if self.goto(right):
                self.select_key_box('end', strict=True)
        self.drawn_start, self.drawn_end = start, end
        self.key_status.set(f'区间复核完成：新增 {len(self.inherited) - before} 帧；未通过帧保持留空。')

    def mark_smooth_start(self):
        self.stop()
        if not self._editing_ready() or self.poly or self.idx not in self.keys:
            self.status.set('请先在起始帧画好或确认选框。')
            return
        self.smooth_start = self.idx
        self.status.set(f'平滑起帧：{self.idx}。到后面的帧校准选框，再点「平滑至当前帧」。')

    def smooth_to_current(self):
        self.stop()
        a, b = self.smooth_start, self.idx
        if (not self._editing_ready() or self.poly or a not in self.keys or b not in self.keys
                or b <= a):
            self.status.set('需要先设起帧，再到后面的帧画好或确认终点框。')
            return
        if (any(a < i < b for i in self.absent | self.candidates.keys()) or
                any(a < i <= b for i in self.track_breaks)):
            self.status.set('区间内有无目标帧、草稿或失跟断点，请分段平滑。')
            return
        anchors = sorted({a,b} | {i for i in self.keys if a < i < b and i not in self.inherited and i not in self.auto_keys})
        pending = {}
        for left,right in zip(anchors, anchors[1:]):
            if right-left < 2:
                continue
            s,t = self.keys[left],self.keys[right]
            from lab.roi_shapes import keyframe_span, track_shape
            try:
                current = copy.deepcopy(s)
                previous_frame = self._read_frame(left)
                tracked = {}
                for frame_index in range(left + 1, right):
                    frame = self._read_frame(frame_index)
                    guess = track_shape(previous_frame, frame, current) if frame is not None else None
                    if guess is None:
                        tracked = None
                        break
                    tracked[frame_index] = guess
                    current, previous_frame = guess, frame
                pending.update(tracked if tracked is not None else keyframe_span(s,t,left,right))
            except ValueError as exc:
                self.status.set(str(exc))
                return
        for i in (a,b):
            if i in self.inherited or i in self.auto_keys:
                self.remember(i); self.inherited.discard(i); self.auto_keys.discard(i)
        changed = 0
        for i,out in pending.items():
            if self.keys.get(i) != out:
                self._put_shape(i,out); self.inherited.add(i)
                changed += 1
        self.paint()
        reason = '' if changed else ('；中间框已与插值一致' if pending else '；没有可插值的中间帧')
        self.status.set(f'第 {a}–{b} 帧：实际更新 {changed} 帧，保留 {len(anchors)} 个关键帧{reason}。')

    def set_bound(self, var):
        if self.goto(self.pos.get()):
            var.set(self.idx)

    def visible(self, i):
        if i < 0 or i in self.absent:
            return None
        return self.candidates.get(i) or self.keys.get(i)

    def _failed_draft(self, target, shape):
        self.candidates[target] = copy.deepcopy(shape)
        self.track_breaks.add(target + 1)

    def _put_shape(self, i, shape, remember=True, automatic=False):
        if remember:
            self.remember(i)
        if automatic:
            self.auto_keys.add(i)
        else:
            self.auto_keys.discard(i)
        self.keys[i] = copy.deepcopy(shape)
        self.inherited.discard(i)
        self.absent.discard(i)
        self.candidates.pop(i, None)

    def commit(self, shape, manual=True):
        self._put_shape(self.idx, shape, remember=manual)

    def remember(self, i=None):
        i = self.idx if i is None else i
        state = (copy.deepcopy(self.keys.get(i)), i in self.absent, copy.deepcopy(self.candidates.get(i)), i in self.inherited)
        self.history.setdefault(i, []).append(state)

    def undo_frame(self):
        if not self._editing_ready():
            return
        self.stop()
        i = self.idx
        changes = self.history.get(i)
        if not changes:
            return
        shape, blank, draft, inherited = changes.pop()
        if inherited:
            self.inherited.add(i)
        else:
            self.inherited.discard(i)
        self.keys.pop(i, None)
        self.candidates.pop(i, None)
        self.absent.discard(i)
        if shape is not None:
            self.keys[i] = shape
        if blank:
            self.absent.add(i)
        if draft is not None:
            self.candidates[i] = draft
        self.clear_draft()

    def carry(self):
        if not self._editing_ready():
            return False
        self.stop()
        i = self.idx
        shape = self.candidates.get(i) or self.visible(i-1)
        if shape is None:
            self.status.set('上一帧没有轮廓，请在当前帧画一个。')
            return
        self.commit(shape)
        self.clear_draft()
        self.canvas.focus_set()
        self.status.set('已沿用上一帧：可在框内左拖调整，确认位置后再继续跟踪。')

    def resize_preview(self, _):
        self.anchor = self.move = None
        self.paint(update_status=False)

    def paint(self, update_status=True):
        self._refresh_timeline()
        if self.im is None:
            return
        h, w = self.im.shape[:2]
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        scale = min(cw/w, ch/h)
        self.dw, self.dh = max(1, round(w*scale)), max(1, round(h*scale))
        self.ox, self.oy = (cw-self.dw)//2, (ch-self.dh)//2
        shape = self._brush_shape if self._brush_last is not None and self._brush_shape is not None else (self.move[2] if self.move else self.visible(self.idx))
        img = self.im
        if shape:
            img = apply_shape(img, shape, *MODES[self.mode.get()]) if self.preview.get() else img.copy()
            contours, _ = cv2.findContours(mask_for(shape, h, w), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color = (66, 123, 203) if self.idx in self.candidates else (100, 240, 90)
            cv2.drawContours(img, contours, -1, color, max(1, round(2/scale)))
        rgb = cv2.cvtColor(cv2.resize(img, (self.dw, self.dh)), cv2.COLOR_BGR2RGB)
        self.photo = tk.PhotoImage(data=f'P6\n{self.dw} {self.dh}\n255\n'.encode()+rgb.tobytes(), format='PPM')
        self.canvas.delete('all')
        self.canvas.create_image(self.ox, self.oy, anchor='nw', image=self.photo)
        pts = [(self.ox+x*self.dw/w, self.oy+y*self.dh/h) for x, y in self.poly]
        for x, y in pts:
            self.canvas.create_oval(x-2, y-2, x+2, y+2, fill='yellow')
        if len(pts) > 1:
            self.canvas.create_line(*(v for point in pts for v in point), fill='yellow', width=2)
        if self._brush_cursor is not None and self.brush_mode.get() != 'off':
            cx, cy = self._brush_cursor
            dx = max(1, int(self.brush_radius.get())) * self.dw / max(1, w)
            dy = max(1, int(self.brush_radius.get())) * self.dh / max(1, h)
            self.canvas.create_oval(cx-dx, cy-dy, cx+dx, cy+dy,
                                    outline='#ffe36e', width=2, tags='brush-cursor')

        def stamp(i):
            t = int(i/self.fps)
            return f'{t//3600:02}:{t//60%60:02}:{t%60:02}'

        self.time.set(f'{stamp(self.idx)} / {stamp(self.n-1)} · 第 {self.idx} 帧')
        if update_status:
            state = ('本帧明确无目标' if self.idx in self.absent else
                     '跟踪草稿，待确认' if self.idx in self.candidates else
                     '本帧已标注' if self.idx in self.keys else '插值／沿用预览' if shape else '无标记')
            self.status.set(f'关键帧 {len(self.keys)} 个 · {state}')

    def _editing_ready(self):
        return not self.busy and self.im is not None and self.idx == self.pos.get()

    def in_image(self, e):
        return (self._editing_ready() and self.ox <= e.x < self.ox+self.dw
                and self.oy <= e.y < self.oy+self.dh)

    def _point(self, x, y):
        h, w = self.im.shape[:2]
        return [max(0, min(w-1, int((x-self.ox)*w/self.dw))),
                max(0, min(h-1, int((y-self.oy)*h/self.dh)))]

    def point(self, e):
        return self._point(e.x, e.y)

    def _reset_gesture(self):
        self.poly = []
        self.anchor = self.move = None

    def clear_draft(self):
        self._reset_gesture()
        self.paint()

    def brush_leave(self, _event=None):
        self._brush_cursor = None
        self.canvas.delete('brush-cursor')

    def brush_motion(self, event):
        if self.brush_mode.get() == 'off' or not self._editing_ready() or not self.in_image(event):
            self.brush_leave()
            return
        self._brush_cursor = (event.x, event.y)
        self.canvas.delete('brush-cursor')
        diameter_x = 2 * max(1, int(self.brush_radius.get())) * self.dw / max(1, self.im.shape[1])
        diameter_y = 2 * max(1, int(self.brush_radius.get())) * self.dh / max(1, self.im.shape[0])
        self.canvas.create_oval(event.x - diameter_x / 2, event.y - diameter_y / 2,
                                event.x + diameter_x / 2, event.y + diameter_y / 2,
                                outline='#ffe36e', width=2, tags='brush-cursor')

    def _brush_apply(self, event):
        if self.brush_mode.get() == 'off' or not self._editing_ready():
            return False
        shape = self.visible(self.idx) if self._brush_mask is None else self._brush_shape
        if shape is None and self._brush_mask is None:
            self.status.set('请先框选并完成抠图目标，再使用画笔。')
            return False
        if self._brush_mask is None:
            self._brush_mask = mask_for(shape, self.im.shape[0], self.im.shape[1]).copy()
            self._brush_shape = shape
        x, y = self.point(event)
        radius = max(1, int(round(self.brush_radius.get() / 2)))
        value = 255 if self.brush_mode.get() == 'add' else 0
        cv2.circle(self._brush_mask, (x, y), radius, value, -1)
        from lab import matting
        points = matting.mask_polygon(self._brush_mask)
        self._brush_shape = ({'kind': 'poly', 'points': points.astype(int).tolist()}
                             if points is not None else None)
        self.paint(update_status=False)
        self.brush_motion(event)
        return True

    def down(self, e):
        if not self.in_image(e):
            return
        self.stop()
        self.canvas.focus_set()
        p = self.point(e)
        if self.brush_mode.get() != 'off':
            if self._brush_apply(e):
                self._brush_last = p
                return
        if self.key_draw == ('start', self.idx) or self.key_draw == ('end', self.idx):
            self.anchor = (e.x, e.y)
            return
        if self.select_target.get():
            self.anchor = (e.x, e.y)
            return
        shape = self.visible(self.idx)
        alt = bool(getattr(e, 'state', 0) & self._alt_mask)
        if shape and not self.poly and not alt and mask_for(shape, *self.im.shape[:2])[p[1], p[0]]:
            self.move = (p, shape, shape)
        elif self.kind.get() == '自定义多边形':
            self.poly.append(p)
            self.paint()
        else:
            self.anchor = (e.x, e.y)

    def drag(self, e):
        if not self._editing_ready():
            return
        if self._brush_last is not None and self.brush_mode.get() != 'off':
            current = self.point(e)
            x0, y0 = self._brush_last
            x1, y1 = current
            steps = max(1, int(np.hypot(x1-x0, y1-y0) / max(1, self.brush_radius.get()//2)))
            for step in range(1, steps + 1):
                point = (round(x0+(x1-x0)*step/steps), round(y0+(y1-y0)*step/steps))
                event = SimpleNamespace(x=self.ox+point[0]*self.dw/self.im.shape[1],
                                        y=self.oy+point[1]*self.dh/self.im.shape[0])
                self._brush_apply(event)
            self._brush_last = current
            return
        if self.move:
            p = self.point(e)
            origin, shape, last = self.move
            h, w = self.im.shape[:2]
            xs, ys = zip(*shape['points'])
            # Clamp each axis so a copied contour touching an edge can still slide.
            dx = max(-min(xs), min(w-1-max(xs), p[0]-origin[0]))
            dy = max(-min(ys), min(h-1-max(ys), p[1]-origin[1]))
            moved = transform_shape(shape, w, h, dx=dx, dy=dy)
            self.move = (origin, shape, moved or last)
            self.paint(update_status=False)
        elif self.anchor:
            self.canvas.delete('draft')
            draw = self.canvas.create_oval if self.kind.get() == '椭圆' else self.canvas.create_rectangle
            draw(*self.anchor, e.x, e.y, outline='yellow', tags='draft')

    def up(self, e):
        if not self._editing_ready():
            return
        if self._brush_last is not None:
            self.drag(e)
            shape = self._brush_shape
            mask = self._brush_mask
            self._brush_last = None
            self._brush_mask = self._brush_shape = None
            if shape is not None:
                self.commit(shape)
            elif mask is not None and not np.any(mask):
                self.erase()
            self.paint()
            return
        if self.move:
            self.drag(e)
            _, old, new = self.move
            self.move = None
            if new != old:
                self.commit(new)
            self.paint()
        elif self.anchor:
            x, y = self._point(*self.anchor)
            r, b = self.point(e)
            self.anchor = None
            if r != x and b != y:
                key_mode = self.key_draw == ('start',self.idx) or self.key_draw == ('end',self.idx)
                box = {'kind': 'ellipse' if not key_mode and self.kind.get() == '椭圆' else 'rect',
                       'points': [[min(x,r),min(y,b)], [max(x,r),max(y,b)]]}
                if self.select_target.get() and not key_mode:
                    try:
                        box = foreground_shape(self.im, (box['points'][0][0], box['points'][0][1], box['points'][1][0] + 1, box['points'][1][1] + 1))
                    except (FileNotFoundError, RuntimeError, ValueError) as exc:
                        self.status.set(f'抠图不可用，保留矩形框：{exc}')
                if key_mode:
                    self.finish_key_box(box)
                else:
                    self.commit(box)
            self.paint()

    def wheel(self, e, rotate):
        if not self.in_image(e) or self.poly or self.move or self.anchor:
            return 'break'
        delta = getattr(e, 'delta', 0)
        if delta:
            self.adjust((1 if delta > 0 else -1)*max(1, min(12, abs(delta)//120)), rotate)
        return 'break'

    def adjust(self, steps, rotate):
        if not self._editing_ready() or self.poly or self.move or self.anchor:
            return False
        self.stop()
        shape = self.visible(self.idx)
        if shape is None:
            self.status.set('本帧没有可调整的选框。')
            return
        from lab.roi_shapes import adjust_shape
        h, w = self.im.shape[:2]
        result = adjust_shape(shape, w, h, steps, rotate)
        if result is not None and result != shape:
            self.commit(result)
            self.paint()
        else:
            self.status.set('该步调整已达到画面或像素尺寸限制。')

    def wheel_scale(self, e):
        return self.wheel(e, False)

    def wheel_rotate(self, e):
        return self.wheel(e, True)

    def right_click(self, e):
        if self.in_image(e):
            if self.poly:
                self.undo_vertex()
            else:
                self.erase()
        return 'break'

    def undo_vertex(self):
        if self._editing_ready() and self.poly:
            self.poly.pop()
            self.paint()

    def finish_poly(self):
        if not self._editing_ready():
            return False
        if len(self.poly) < 3 or abs(cv2.contourArea(np.int32(self.poly))) < 1:
            return messagebox.showinfo('自定义轮廓', '请沿轮廓依次点至少三个不共线的顶点。', parent=self)
        self.commit({'kind': 'poly', 'points': self.poly})
        self.clear_draft()

    def erase(self):
        if not self._editing_ready():
            return
        self.stop()
        self.remember()
        self.keys.pop(self.idx, None)
        self.inherited.discard(self.idx)
        self.absent.add(self.idx)
        self.candidates.pop(self.idx, None)
        self.clear_draft()

    def assist(self):
        if not self._editing_ready():
            return False
        self.stop()
        if self.poly:
            self.status.set('请先完成当前多边形。')
            return
        here = self.idx
        # While looking at a failed draft, A retries it from the preceding frame.
        retry = here in self.candidates
        target = here if retry else here+1
        origin = target-1
        shape = None if origin in self.candidates else self.visible(origin)
        if not shape:
            self.status.set('相邻参考帧没有可用轮廓。请先画框，或沿用上一帧后再试。')
            return
        if target >= self.n:
            self.status.set('已到视频最后一帧。')
            return
        old, frame = self._read_frame(origin), self._read_frame(target)
        if old is None or frame is None:
            self.status.set(f'无法读取第 {origin} 或 {target} 帧，未更改标注。')
            return
        if target in self.absent or target in self.keys:
            self._show_frame(target, frame)
            self.status.set('本帧已有标记，辅助跟踪未覆盖它。')
            return
        guess = track_shape(old, frame, shape) or reacquire_shape(old, frame, shape)
        if guess is None:
            self._failed_draft(target, shape)
            self._show_frame(target, frame)
            self.status.set(f'第 {target} 帧仍未找到目标，已带入上一帧的框。请框内左拖修正，或点「沿用上一帧」确认。')
        else:
            self._put_shape(target, guess, automatic=True)
            self._show_frame(target, frame)
            self.status.set(f'第 {target} 帧已找回轮廓；检查或调整后，可以继续连续跟踪。')
        self.canvas.focus_set()

    def track_forward(self):
        if self.busy:
            return False
        was_running = self.tracking
        self.stop()
        if was_running:
            self.status.set('连续跟踪已暂停。')
            return
        bounds = self._bounds()
        if (not self._editing_ready() or not bounds or not bounds[0] <= self.idx < bounds[1]
                or self.idx not in self.keys or self.idx in self.absent or self.poly):
            self.status.set('请在选段终点前确认当前帧的轮廓，再开始连续跟踪。')
            return
        end = bounds[1]
        self.tracking = True

        def advance():
            self.timer = None
            if not self.tracking:
                return
            i, target = self.idx, self.idx+1
            if target in self.absent:
                self.stop()
                self.status.set(f'第 {target} 帧已设为无目标，跟踪停在第 {i} 帧。')
                return
            if target in self.candidates:
                self.stop()
                self.status.set(f'第 {target} 帧是未确认草稿。请从第 {i} 帧使用「辅助跟踪下一帧」。')
                return
            frame = self._read_frame(target)
            if frame is None:
                self.stop()
                self.status.set(f'第 {target} 帧解码失败，跟踪停在第 {i} 帧。')
                return
            if target not in self.keys:
                shape = self.keys[i]
                guess = track_shape(self.im, frame, shape) or reacquire_shape(self.im, frame, shape)
                if guess is None:
                    self.stop()
                    self._failed_draft(target, shape)
                    self._refresh_timeline()
                    self.status.set(f'第 {target} 帧连续跟踪失败，已停在第 {i} 帧。请用「辅助跟踪下一帧」重试。')
                    return
                self._put_shape(target, guess, remember=False, automatic=True)
            self._show_frame(target, frame)
            if target >= end:
                self.stop()
                self.status.set('已跟踪至选段终点。')
            else:
                self.timer = self.after(15, advance)

        self.status.set('连续跟踪中，再次点击或按对应快捷键可暂停。')
        self.timer = self.after(1, advance)

    def _run_worker(self, notice, operation, finish):
        self.busy = True
        self.status.set(notice)
        results = queue.SimpleQueue()

        def worker():
            try:
                results.put((True, operation()))
            except Exception as exc:
                results.put((False, str(exc)))

        def poll():
            try:
                ok, result = results.get_nowait()
            except queue.Empty:
                self.after(80, poll)
                return
            self.busy = False
            finish(ok, result)

        threading.Thread(target=worker, daemon=True).start()
        self.after(80, poll)

    def autofill(self):
        if self.busy:
            return
        self.stop()
        bounds = self._bounds()
        if not bounds:
            self.status.set('请先设定有效的导出区间。')
            return
        start, end = bounds
        drafts = {i for i in self.candidates if start <= i <= end}
        if not drafts:
            self.status.set('选段内没有需要补全的跟踪草稿。')
            return
        source, keys, absent = self.src, copy.deepcopy(self.keys), set(self.absent)

        def finish(ok, result):
            if not ok:
                self.status.set('草稿补全失败，未修改标注。')
                messagebox.showerror('自动补全跟踪草稿', result, parent=self)
                return
            for i, shape in result.items():
                if i in self.candidates and i not in self.keys and i not in self.absent:
                    self._put_shape(i, shape, automatic=True)
            remaining = sorted(drafts.intersection(self.candidates))
            if remaining and not self.poly:
                self.goto(remaining[0])
            else:
                self.paint()
            summary = f'双向匹配补全 {len(result)} 帧。'
            if remaining:
                summary += f' 还有 {len(remaining)} 帧需要手动补正（首个：第 {remaining[0]} 帧）。'
            self.status.set(summary)

        self._run_worker(f'正在检查 {len(drafts)} 帧草稿的前后画面…',
                         lambda: fill_drafts(source, start, end, keys, drafts, absent), finish)

    def save(self, local):
        if self.busy:
            return
        self.stop()
        bounds = self._bounds()
        try:
            n = self.length.get()
        except tk.TclError:
            n = 0
        if not bounds or not 2 <= n <= 30 or bounds[1]-bounds[0]+1 < n:
            return messagebox.showerror('区间错误', '起止范围须在原片内，且至少包含一个完整切片（每片 2–30 帧）。', parent=self)
        a, b = bounds
        if any(a <= i <= b for i in self.candidates):
            return messagebox.showinfo('未确认草稿', '区间含未确认的跟踪草稿，请先补全、手动调整、沿用或右键清除。', parent=self)
        if self.poly or not any(a <= i <= b for i in self.keys):
            return messagebox.showinfo('标注未完成', '请完成多边形，并在选中区间内至少标记一帧。', parent=self)
        action = EXPORT_DIR[local]
        dest = filedialog.askdirectory(parent=self, title='选择配对数据集根目录',
                                      initialdir=self.prefs.directory(action, ROOT/'datasets'), mustexist=True)
        if not dest:
            return
        count, tail = divmod(b-a+1, n)
        pairs = count*(3 if local else 1)
        if not messagebox.askyesno('确认导出', f'第 {a}–{b} 帧（含两端），导出 {pairs} 对 × {n} 帧。末尾不足一片的 {tail} 帧不导出。', parent=self):
            return
        self.prefs.remember(action, dest)
        source, split, mode = self.src, self.split.get(), self.mode.get()
        keys, absent = copy.deepcopy(self.keys), set(self.absent)
        breaks = set(self.track_breaks)

        def finish(ok, result):
            if ok:
                self.status.set('导出完成')
                messagebox.showinfo('导出', f'{result[0]} 对已保存至 {Path(dest)/split}，尾部跳过 {result[1]} 帧。', parent=self)
            else:
                self.status.set('导出失败')
                messagebox.showerror('导出', result, parent=self)

        self._run_worker('正在导出…', lambda: export_span(source, a, b, keys, dest, split, local, mode, n, absent=absent, breaks=breaks, explicit_only=True), finish)


if __name__ == '__main__':
    SpanEditor().mainloop()
