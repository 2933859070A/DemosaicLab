"""Simple tkinter desktop UI for DemosaicLab."""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from lab import PYTHON as PY, PORTABLE

ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = ROOT / "models" / "pretrained" / "lada_mosaic_restoration_model_generic_v1.2.pth"

MODEL_LABELS = [
    ("Lada v1.2 预训练", PRETRAINED),
    ("自定义权重...", None),
]

PROFILES = ["mixed", "pixel_coarse", "pixel_medium", "pixel_fine", "blur_soft"]
VIDEO_TYPES = [("视频", "*.mp4 *.mkv *.avi *.mov *.webm *.ts *.mts *.m2ts"), ("所有文件", "*.*")]
IMAGE_TYPES = [("图片", "*.jpg *.jpeg *.png *.webp *.bmp"), ("所有文件", "*.*")]


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        try:
            self.tk.call('tk', 'scaling', 1.35)
        except tk.TclError:
            pass
        style = ttk.Style(self)
        try:
            base_font = tkfont.nametofont('TkDefaultFont')
            base_font.configure(size=max(10, round(base_font.cget('size') * 1.15)))
            for name in ('TkTextFont', 'TkMenuFont', 'TkHeadingFont', 'TkCaptionFont', 'TkSmallCaptionFont'):
                font = tkfont.nametofont(name)
                font.configure(size=max(10, round(font.cget('size') * 1.15)))
            self.option_add('*Font', base_font)
        except tk.TclError:
            pass
        default_font = tkfont.nametofont('TkDefaultFont')
        for widget_style in ('TButton', 'TLabel', 'TCheckbutton', 'TRadiobutton', 'TEntry', 'TCombobox', 'TSpinbox', 'TNotebook.Tab', 'TLabelframe.Label', 'TMenubutton'):
            style.configure(widget_style, font=default_font)
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        width, height = min(1120, screen_w - 80), min(860, screen_h - 100)
        self.geometry(f'{max(900, width)}x{max(700, height)}')
        self.minsize(900, 700)

        self.proc: subprocess.Popen | None = None
        self.log_queue: queue.Queue[str] = queue.Queue()
        self._log_timer = None
        self._gpu_timer = None
        self._closing = False
        self._task_state_path = ROOT / 'tmp' / 'last_task.json'
        self._task_started_at = None
        self.start_buttons: list[ttk.Button] = []
        from lab.editor_preferences import EditorPreferences
        self.prefs = EditorPreferences()
        self.custom_models: dict[str, Path] = {}
        self.selected_models: dict[str, str] = {'image': MODEL_LABELS[0][0], 'video': MODEL_LABELS[0][0]}

        self._build_header()
        self._build_tabs()
        self._build_log()
        self._poll_log()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- layout ----------
    def _build_header(self) -> None:
        frame = ttk.Frame(self, padding=(12, 10, 12, 4))
        frame.pack(fill="x")
        title_font = tkfont.nametofont('TkDefaultFont').copy()
        title_font.configure(family='Microsoft YaHei UI', size=18, weight='bold')
        ttk.Label(frame, text="DemosaicLab", font=title_font).pack(side="left")
        ttk.Label(frame, text="本地训练 / 图片 / 视频去马赛克", foreground="#666").pack(side="left", padx=12)
        ttk.Button(frame, text="检查环境", command=self.check_env).pack(side="right")
        ttk.Button(frame, text="打开项目文件夹", command=lambda: os.startfile(str(ROOT))).pack(side="right", padx=6)

        status = ttk.Frame(self, padding=(12, 0, 12, 6))
        status.pack(fill="x")
        self.status_var = tk.StringVar(value="就绪。第一次使用请点右上角“检查环境”。")
        ttk.Label(status, textvariable=self.status_var, foreground="#0a6").grid(row=0, column=0, sticky='w')
        self.progress_phase = tk.StringVar(value='')
        ttk.Label(status, textvariable=self.progress_phase, foreground='#555').grid(row=0, column=1, sticky='e')
        self.task_progress = ttk.Progressbar(status, mode='determinate', maximum=100, length=240)
        self.task_progress.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(3, 0))
        status.columnconfigure(0, weight=1)

    def _build_tabs(self) -> None:
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=12, pady=4)
        self.tab_image = ttk.Frame(self.nb, padding=12)
        self.tab_video = ttk.Frame(self.nb, padding=12)
        self.tab_train = ttk.Frame(self.nb, padding=12)
        self.tab_data = ttk.Frame(self.nb, padding=12)
        self.tab_speculative = ttk.Frame(self.nb, padding=12)
        self.nb.add(self.tab_image, text="图片修复")
        self.nb.add(self.tab_video, text="视频修复")
        self.nb.add(self.tab_train, text="训练模型")
        self.nb.add(self.tab_data, text="数据准备")
        self.nb.add(self.tab_speculative, text="推测补全训练")
        self._build_image_tab()
        self._build_video_tab()
        self._build_train_tab()
        self._build_data_tab()
        self._build_speculative_tab()

    def _row(self, parent, row: int, label: str, widget) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=6, padx=(0, 8))
        widget.grid(row=row, column=1, sticky="ew", pady=6)

    def _pick(self, action, dialog, *, directory=False, fallback=ROOT, **options):
        selected = dialog(parent=self, initialdir=self.prefs.directory(action, fallback), **options)
        if selected:
            self.prefs.remember(action, Path(selected) if directory else Path(selected).parent)
        return selected

    def _browse_file(self, var: tk.StringVar, types, action: str) -> None:
        p = self._pick(action, filedialog.askopenfilename, filetypes=types)
        if p:
            var.set(p)

    def _browse_dir(self, var: tk.StringVar, action: str) -> None:
        p = self._pick(action, filedialog.askdirectory, directory=True)
        if p:
            var.set(p)

    def _build_image_tab(self) -> None:
        f = self.tab_image
        f.columnconfigure(1, weight=1)
        self.img_in = tk.StringVar()
        self.img_out = tk.StringVar()
        self.img_model = tk.StringVar(value=MODEL_LABELS[0][0])
        self.img_mode = tk.StringVar(value="auto")
        self.img_box = tk.StringVar()

        ttk.Label(f, text="输入带马赛克的图片/目录").grid(row=0, column=0, sticky="w", pady=6)
        ttk.Entry(f, textvariable=self.img_in).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="选图片", command=lambda: self._browse_file(self.img_in, IMAGE_TYPES, 'main.image.open')).grid(row=0, column=2)
        ttk.Button(f, text="选目录", command=lambda: self._browse_dir(self.img_in, 'main.image.input_dir')).grid(row=0, column=3, padx=4)

        ttk.Label(f, text="输出").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Entry(f, textvariable=self.img_out).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="选目录", command=lambda: self._browse_dir(self.img_out, 'main.image.output_dir')).grid(row=1, column=2)
        ttk.Button(f, text="另存为", command=self._image_save_as).grid(row=1, column=3, padx=4)

        ttk.Label(f, text="模型").grid(row=2, column=0, sticky="w", pady=6)
        cb = ttk.Combobox(f, textvariable=self.img_model, values=[m[0] for m in MODEL_LABELS], state="readonly")
        cb.grid(row=2, column=1, sticky="ew", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self._maybe_custom(self.img_model))

        mode = ttk.LabelFrame(f, text="检测方式", padding=8)
        mode.grid(row=3, column=0, columnspan=4, sticky="ew", pady=10)
        ttk.Radiobutton(mode, text="自动检测马赛克", variable=self.img_mode, value="auto").pack(side="left")
        ttk.Radiobutton(mode, text="手动框选", variable=self.img_mode, value="box").pack(side="left", padx=16)
        ttk.Radiobutton(mode, text="整张图", variable=self.img_mode, value="full").pack(side="left")
        ttk.Label(mode, text="框: x0,y0,x1,y1").pack(side="left", padx=(24, 6))
        ttk.Entry(mode, textvariable=self.img_box, width=22).pack(side="left")

        self.img_sr = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text='局部超分（反投影，仅放大时）', variable=self.img_sr).grid(row=4, column=0, sticky='w')
        self.img_spec = tk.BooleanVar(value=False)
        self.spec_model = tk.StringVar(value=str(ROOT / 'models' / 'trained' / 'speculative_completion.pth'))
        spec_controls = ttk.Frame(f)
        spec_controls.grid(row=4, column=1, columnspan=3, sticky='ew')
        ttk.Checkbutton(spec_controls, text='推测补全（实验，默认关闭）', variable=self.img_spec).pack(side='left')
        ttk.Entry(spec_controls, textvariable=self.spec_model, width=30).pack(side='left', fill='x', expand=True, padx=5)
        ttk.Button(spec_controls, text='选择模型…', command=self._browse_speculative_model).pack(side='left')
        self.btn_img = ttk.Button(f, text="开始修复图片", command=self.run_image)
        self.btn_img.grid(row=5, column=0, columnspan=4, pady=14, ipadx=20, ipady=4)
        self.start_buttons.append(self.btn_img)

    def _build_video_tab(self) -> None:
        f = self.tab_video
        f.columnconfigure(1, weight=1)
        self.vid_in = tk.StringVar()
        self.vid_out = tk.StringVar()
        self.vid_model = tk.StringVar(value=MODEL_LABELS[0][0])
        self.vid_clip = tk.StringVar(value="180")
        self.vid_gap = tk.StringVar(value="0")
        self.vid_min_duration = tk.StringVar(value="1")
        self.vid_detection_conf = tk.StringVar(value="0.15")
        self.vid_min_area = tk.StringVar(value="0")
        self.vid_max_area = tk.StringVar(value="0")
        self.vid_detection_edits = tk.StringVar(value="")
        self.vid_resume = tk.BooleanVar(value=False)
        self.vid_checkpoint_frames = tk.StringVar(value="300")
        self.vid_scene_detection = tk.BooleanVar(value=False)
        self.vid_engine = tk.StringVar(value='source' if PORTABLE else 'exe')

        ttk.Label(f, text="输入带马赛克的视频/目录").grid(row=0, column=0, sticky="w", pady=6)
        ttk.Entry(f, textvariable=self.vid_in).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="选视频", command=lambda: self._browse_file(self.vid_in, VIDEO_TYPES, 'main.video.open')).grid(row=0, column=2)
        ttk.Button(f, text="选目录", command=lambda: self._browse_dir(self.vid_in, 'main.video.input_dir')).grid(row=0, column=3, padx=4)

        ttk.Label(f, text="输出").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Entry(f, textvariable=self.vid_out).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="选目录", command=lambda: self._browse_dir(self.vid_out, 'main.video.output_dir')).grid(row=1, column=2)
        ttk.Button(f, text="另存为", command=self._video_save_as).grid(row=1, column=3, padx=4)

        ttk.Label(f, text="模型").grid(row=2, column=0, sticky="w", pady=6)
        cb = ttk.Combobox(f, textvariable=self.vid_model, values=[m[0] for m in MODEL_LABELS], state="readonly")
        cb.grid(row=2, column=1, sticky="ew", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self._maybe_custom(self.vid_model))

        ttk.Label(f, text="单段最长帧数").grid(row=3, column=0, sticky="w", pady=6)
        clip_controls = ttk.Frame(f)
        clip_controls.grid(row=3, column=1, sticky="w", padx=6)
        ttk.Spinbox(clip_controls, from_=8, to=300, textvariable=self.vid_clip, width=8).pack(side='left')
        ttk.Button(clip_controls, text='?', width=2, command=lambda: messagebox.showinfo(
            '单段最长帧数',
            '这是连续马赛克片段交给视频修复模型的最大帧数，不是每批图片数量，也不是整段视频长度。\n\n'
            '数值调大：模型能利用更长的时间上下文，长时间出现的马赛克可能更连贯；但显存/内存占用会增加，处理速度可能下降。\n\n'
            '数值调小：占用较低，但长片段会被拆开，分段处更容易出现细节或亮度跳动。默认 180 帧；一般先保持默认，只有显存不足或片段边界不稳定时再调整。',
            parent=self)).pack(side='left', padx=(4, 0))

        ttk.Label(f, text="视频引擎").grid(row=4, column=0, sticky="w", pady=6)
        eng = ttk.Combobox(f, textvariable=self.vid_engine, values=["exe", "source"], state="readonly", width=10)
        eng.grid(row=4, column=1, sticky="w", padx=6)
        ttk.Label(f, text="exe=已安装 Lada；source=项目内置源码", foreground="#777").grid(row=4, column=1, columnspan=2, sticky="e")

        self.vid_sr = tk.BooleanVar(value=False)
        self.vid_spec = tk.BooleanVar(value=False)
        self.vid_spec_model = tk.StringVar(value=str(ROOT / 'models' / 'trained' / 'speculative_completion.pth'))
        previous_engine = self.vid_engine.get()
        engine_locked = False
        def sync_engine(*_):
            nonlocal previous_engine, engine_locked
            required = self.vid_sr.get() or self.vid_spec.get()
            if required and not engine_locked:
                previous_engine = self.vid_engine.get()
                self.vid_engine.set('source')
                eng.configure(state='disabled')
            elif engine_locked and not required:
                eng.configure(state='readonly')
                self.vid_engine.set(previous_engine)
            engine_locked = required
        self.vid_sr.trace_add('write', sync_engine)
        self.vid_spec.trace_add('write', sync_engine)
        modes = ttk.Frame(f)
        modes.grid(row=3, column=2, columnspan=2, sticky='w')
        ttk.Checkbutton(modes, text='局部超分', variable=self.vid_sr).pack(side='left')
        self.sr_modes = {
            '反投影': None,
            'BVPP 4× 标准': 'bvpp4', 'BVPP 4× 去闪烁': 'bvpp4af',
            'BVPP 8× 标准': 'bvpp8', 'BVPP 8× 去闪烁': 'bvpp8af',
            'TG 8× 标准': 'tg8', 'TG 8× 去闪烁': 'tg8af',
            'TG 12× 标准': 'tg12', 'TG 12× 去闪烁': 'tg12af',
        }
        self.vid_sr_mode = tk.StringVar(value='反投影')
        sr_choice = ttk.Combobox(modes, textvariable=self.vid_sr_mode, values=tuple(self.sr_modes), width=10, state='disabled')
        sr_choice.pack(side='left', padx=3)
        self.sr_help = ttk.Button(modes, text='?', width=2, command=lambda: messagebox.showinfo(
            '局部超分模式简介',
            f'当前选择：{self.vid_sr_mode.get()}\n\n'
            '反投影：不用模型。仅在修复区域需要放大时迭代校正，可作为对照。\n\n'
            '可选：BVPP 4× 标准 / BVPP 4× 去闪烁 / BVPP 8× 标准 / BVPP 8× 去闪烁 / TG 8× 标准 / TG 8× 去闪烁 / TG 12× 标准 / TG 12× 去闪烁。\n\n'
            'BVPP：BasicVSR++ 利用连续帧做局部超分，初次尝试建议从 4× 标准开始。\n\n'
            'TG：TecoGAN 递归利用前帧信息，可与 BVPP 同倍率比较纹理和闪烁。倍率越高越吃显存，12× 会先缩小较大输入，不一定更清晰。\n\n'
            '标准 / 去闪烁：去闪烁是 JavPlayer 的 AF 权重，专门抑制连续帧的亮度跳动，细节可能略软。JavPlayer 的 [BVPP1Xdf] 就是 4× 去闪烁缩回原尺寸，这里对应「BVPP 4× 去闪烁」。\n\n'
            '倍率只指局部模型，输出视频尺寸不变。BVPP 和 TG 均调用 JavPlayer，建议先试短片。', parent=self))
        self.sr_help.pack(side='left')
        self.vid_sr.trace_add('write', lambda *_: sr_choice.configure(state='readonly' if self.vid_sr.get() else 'disabled'))
        actions = ttk.Frame(f)
        actions.grid(row=5, column=0, columnspan=4, sticky='w', pady=6)
        ttk.Label(actions, text='检测模型').pack(side='left')
        self.vid_detector = tk.StringVar(value='v4-fast（快速）')
        self.vid_rfdetr_path = tk.StringVar(value='')
        ttk.Combobox(actions, textvariable=self.vid_detector, state='readonly', width=19,
                     values=('v4-fast（快速）', 'v4-accurate（精细）', 'RF-DETR v6（备用）')).pack(side='left', padx=6)
        self.vid_rfdetr_picker = ttk.Button(actions, text='ONNX…', command=self._pick_rfdetr_weights)
        self.vid_rfdetr_picker.pack(side='left', padx=(0, 6))
        self.vid_detector.trace_add('write', lambda *_: self.vid_rfdetr_picker.state(
            ['!disabled'] if self.vid_detector.get().startswith('RF-DETR') else ['disabled']))
        self.vid_rfdetr_picker.state(['disabled'])
        ttk.Button(actions, text='?', width=2, command=lambda: messagebox.showinfo(
            '检测模型',
            'v4-fast：当前默认，速度快，适合日常批量处理。\n\n'
            'v4-accurate：同系列精细权重，可能检出更多边缘区域，速度和显存开销更高。\n\n'
            'RF-DETR v6：直接读取本机指定的 rfdetr-v6.onnx（只读）。请用旁边的「ONNX…」按钮选择文件；此模型不会随本软件打包。它只负责检测马赛克区域，修复仍使用“模型”栏选定的权重。',
            parent=self)).pack(side='left', padx=(0, 8))
        ttk.Label(actions, text='漏检补齐').pack(side='left')
        ttk.Spinbox(actions, from_=0, to=12, textvariable=self.vid_gap, width=3).pack(side='left', padx=(3, 0))
        ttk.Button(actions, text='?', width=2, command=lambda: messagebox.showinfo(
            '漏检补齐',
            '检测模型偶尔会漏掉一帧或几帧。设置为 1 或 2 后，同一位置的短暂漏检会沿用上一帧的掩膜。\n\n'
            '0 = 关闭，最保守；数值越大越不容易断片，但如果目标真的消失，也可能多修几帧。建议先试 1。',
            parent=self)).pack(side='left', padx=(2, 8))
        ttk.Label(actions, text='最短帧').pack(side='left')
        ttk.Spinbox(actions, from_=1, to=120, textvariable=self.vid_min_duration, width=4).pack(side='left', padx=(3, 0))
        ttk.Button(actions, text='?', width=2, command=lambda: messagebox.showinfo(
            '最短帧',
            '过滤只出现很短时间的误检。设置为 2 表示至少有 2 个真实检测帧才处理；补齐出来的帧不会冒充真实检测。\n\n'
            '1 = 不过滤；画面里有很多一闪而过的误检时可设为 2 或 3。',
            parent=self)).pack(side='left', padx=(2, 8))
        ttk.Checkbutton(actions, text='切镜头分段', variable=self.vid_scene_detection).pack(side='left')
        ttk.Button(actions, text='?', width=2, command=lambda: messagebox.showinfo(
            '切镜头分段',
            '检测明显硬切镜头，在切点结束旧的马赛克跟踪，避免一个修复片段跨过两个镜头。\n\n'
            '默认关闭。快速推拉、闪光或大面积亮度变化可能被当成切镜；遇到这种情况请关闭。',
            parent=self)).pack(side='left', padx=(2, 8))
        preview = ttk.Button(actions, text='逐帧检测预览…', command=self.open_detection_preview)
        preview.pack(side='left', padx=(0, 12))
        self.start_buttons.append(preview)
        ttk.Button(actions, text="把当前模型安装到 Lada",
                   command=self.install_to_lada).pack(side='left')
        ttk.Checkbutton(actions, text='推测补全（实验）', variable=self.vid_spec).pack(side='left', padx=(8, 0))
        ttk.Button(actions, text='?', width=2, command=lambda: messagebox.showinfo(
            '推测补全', '默认关闭。启用后先完成 Lada 马赛克修复，再用独立推测模型只修改检测/标注掩膜内的区域。它生成的是基于训练数据的估计细节，不保证等于原片；建议保留中间结果并做 A/B 对比。', parent=self)).pack(side='left', padx=(3, 0))

        advanced = ttk.LabelFrame(f, text='检测高级设置', padding=(6, 3))
        spec_row = ttk.Frame(f)
        spec_row.grid(row=6, column=0, columnspan=4, sticky='ew', padx=6, pady=(0, 4))
        ttk.Label(spec_row, text='推测补全权重').pack(side='left')
        ttk.Entry(spec_row, textvariable=self.vid_spec_model, width=52).pack(side='left', fill='x', expand=True, padx=6)
        ttk.Button(spec_row, text='选择模型…', command=self._browse_video_speculative_model).pack(side='left')

        advanced.grid(row=7, column=0, columnspan=4, sticky='ew', padx=6, pady=(0, 4))
        ttk.Label(advanced, text='置信阈值').grid(row=0, column=0, sticky='w')
        ttk.Spinbox(advanced, from_=0.01, to=0.99, increment=0.01, textvariable=self.vid_detection_conf, width=6).grid(row=0, column=1, sticky='w', padx=(3, 2))
        ttk.Button(advanced, text='?', width=2, command=lambda: messagebox.showinfo(
            '置信阈值', '分数低于该值的检测会被丢弃。调低会多检出、也可能增加误检；调高会更保守、也可能漏掉弱马赛克。默认 0.15。', parent=self)).grid(row=0, column=2, padx=(0, 10))
        ttk.Label(advanced, text='最小面积 px').grid(row=0, column=3, sticky='w')
        ttk.Spinbox(advanced, from_=0, to=10000000, increment=100, textvariable=self.vid_min_area, width=9).grid(row=0, column=4, sticky='w', padx=(3, 2))
        ttk.Button(advanced, text='?', width=2, command=lambda: messagebox.showinfo(
            '最小面积', '过滤面积小于该值的检测掩膜，适合去掉小误检。0 表示不限制。面积按原视频像素计算。', parent=self)).grid(row=0, column=5, padx=(0, 10))
        ttk.Label(advanced, text='最大面积 px').grid(row=0, column=6, sticky='w')
        max_area_controls = ttk.Frame(advanced)
        max_area_controls.grid(row=0, column=7, sticky='w', padx=(3, 2))
        ttk.Spinbox(max_area_controls, from_=0, to=10000000, increment=100, textvariable=self.vid_max_area, width=9).pack(side='left')
        ttk.Button(max_area_controls, text='?', width=2, command=lambda: messagebox.showinfo(
            '最大面积', '过滤面积大于该值的检测，避免把大块干净画面误当成马赛克。0 表示不限制；最大值不能小于最小值。', parent=self)).pack(side='left', padx=(3, 0))
        ttk.Label(advanced, text='手动标注').grid(row=1, column=0, sticky='w', pady=(4, 0))
        edit_entry = ttk.Entry(advanced, textvariable=self.vid_detection_edits, width=48)
        edit_entry.grid(row=1, column=1, columnspan=7, sticky='ew', padx=3, pady=(4, 0))
        ttk.Button(advanced, text='选择 JSON…', command=lambda: self._browse_detection_edits()).grid(row=1, column=8, padx=3, pady=(4, 0))
        ttk.Button(advanced, text='?', width=2, command=lambda: messagebox.showinfo(
            '手动标注 JSON', '先点“逐帧检测预览…”，勾选“编辑检测”，用画笔涂出或擦除检测区域，再点“保存标注…”生成 JSON。这里选择的是这个文件。它只覆盖明确编辑过的帧；没有写入的帧仍使用自动检测。文件包含源视频路径、画面尺寸和逐帧二值掩膜，换视频或尺寸后不会误套用。', parent=self)).grid(row=1, column=9, padx=(0, 3), pady=(4, 0))
        ttk.Checkbutton(advanced, text='可恢复处理', variable=self.vid_resume).grid(row=2, column=0, sticky='w', pady=(5, 0))
        ttk.Label(advanced, text='检查点帧数').grid(row=2, column=1, sticky='e', pady=(5, 0))
        ttk.Spinbox(advanced, from_=30, to=3000, increment=30, textvariable=self.vid_checkpoint_frames, width=8).grid(row=2, column=2, sticky='w', padx=3, pady=(5, 0))
        ttk.Button(advanced, text='?', width=2, command=lambda: messagebox.showinfo(
            '可恢复处理', '开启后会把视频拆成无损检查点片段。中断后再次使用相同参数可跳过已经完成的片段。默认关闭；目前仅支持普通视频修复，不兼容参考增强、局部超分和 JavPlayer 超分。', parent=self)).grid(row=2, column=3, padx=(0, 8), pady=(5, 0))

        self.btn_vid = ttk.Button(f, text="开始修复视频", command=self.run_video)
        self.btn_vid.grid(row=8, column=2, columnspan=2, pady=10, ipadx=20, ipady=4)
        self.start_buttons.append(self.btn_vid)

    def _build_train_tab(self) -> None:
        from lab.annotation_help import help_button

        f = self.tab_train
        f.columnconfigure(1, weight=1)

        def option_label(row, title):
            cell = ttk.Frame(f)
            cell.grid(row=row, column=0, sticky='ew', pady=3)
            ttk.Label(cell, text=title).pack(side='left')
            help_button(cell, title, side='right', padx=(6, 0))

        self.tr_profile = tk.StringVar(value="mixed")
        self.tr_stage = tk.StringVar(value="1")
        self.tr_iters = tk.StringVar(value="3000")
        self.tr_frames = tk.StringVar(value="12")
        self.tr_workers = tk.StringVar(value="2")
        self.tr_data = tk.StringVar(value=str(ROOT / "datasets" / "clips"))
        self.tr_paired = tk.BooleanVar(value=False)

        option_label(0, '马赛克类型')
        ttk.Combobox(f, textvariable=self.tr_profile, values=PROFILES, state="readonly").grid(row=0, column=1, sticky="w", padx=6)

        option_label(1, '阶段')
        stages = ('1  像素训练：优先还原轮廓和颜色（推荐）', '2  感知 + GAN 微调：增强纹理，可能有假细节')
        stage_choice = ttk.Combobox(f, values=stages, state='readonly', width=48)
        stage_choice.current(0)
        stage_choice.grid(row=1, column=1, columnspan=2, sticky='w', padx=6)
        stage_choice.bind('<<ComboboxSelected>>', lambda _: self.tr_stage.set(str(stage_choice.current()+1)))

        self.tr_iters_label = tk.StringVar(value='训练步数（batch 更新）')
        step_cell = ttk.Frame(f)
        step_cell.grid(row=2, column=0, sticky='ew', pady=3)
        ttk.Label(step_cell, textvariable=self.tr_iters_label).pack(side='left')
        help_button(step_cell, '训练步数（batch 更新）', side='right', padx=(6, 0))
        ttk.Spinbox(f, from_=100, to=200000, increment=100, textvariable=self.tr_iters, width=10).grid(row=2, column=1, sticky="w", padx=6)

        option_label(3, '每次帧数')
        ttk.Spinbox(f, from_=2, to=30, textvariable=self.tr_frames, width=8).grid(row=3, column=1, sticky="w", padx=6)

        option_label(4, 'DataLoader workers')
        ttk.Spinbox(f, from_=0, to=8, textvariable=self.tr_workers, width=8).grid(row=4, column=1, sticky="w", padx=6)

        option_label(5, '数据目录')
        ttk.Entry(f, textvariable=self.tr_data).grid(row=5, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="选目录", command=lambda: self._browse_dir(self.tr_data, 'main.train.dataset')).grid(row=5, column=2)

        paired = ttk.Frame(f)
        paired.grid(row=6, column=0, columnspan=3, sticky='w', pady=3)
        ttk.Checkbutton(paired, text="真实配对数据（目录下需有 train/lq、train/gt、val/lq、val/gt）",
                        variable=self.tr_paired).pack(side='left')
        help_button(paired, '真实配对数据', side='left', padx=(6, 0))

        self.tr_weights = tk.StringVar()
        option_label(7, '起始权重（可选）')
        ttk.Entry(f, textvariable=self.tr_weights).grid(row=7, column=1, sticky="ew", padx=6)
        controls = ttk.Frame(f)
        controls.grid(row=7, column=2)
        def choose_weights():
            selected = self._pick('main.train.weights', filedialog.askopenfilename, title="选择已有训练检查点或 Lada 导出版", fallback=ROOT / "experiments" / "basicvsrpp", filetypes=[("模型权重", "*.pth")])
            if selected:
                self.tr_weights.set(selected)
        ttk.Button(controls, text="选择权重…", command=choose_weights).pack(side="left")
        ttk.Button(controls, text="清空", command=lambda: self.tr_weights.set("")).pack(side="left")

        self.tr_resume = tk.BooleanVar(value=False)
        self.tr_resume_dir = tk.StringVar()
        def sync_resume_label(*_):
            self.tr_iters_label.set('本次追加步数' if self.tr_resume.get() else '训练步数（batch 更新）')
        self.tr_resume.trace_add('write', sync_resume_label)
        resume_row = ttk.Frame(f)
        resume_row.grid(row=8, column=0, columnspan=3, sticky='ew', pady=(4, 2))
        ttk.Checkbutton(resume_row, text='恢复已有实验（恢复优化器和训练进度）',
                        variable=self.tr_resume).pack(side='left')
        help_button(resume_row, '恢复已有实验', side='left', padx=(3, 8))
        ttk.Entry(resume_row, textvariable=self.tr_resume_dir).pack(side='left', fill='x', expand=True, padx=4)
        ttk.Button(resume_row, text='选择实验目录…', command=self._browse_train_resume).pack(side='left', padx=(2, 0))

        self.btn_train = ttk.Button(f, text="开始训练", command=self.run_train)
        self.btn_train.grid(row=9, column=0, columnspan=2, pady=8, ipadx=30, ipady=4, sticky='w')
        controls = ttk.Frame(f)
        controls.grid(row=9, column=2, sticky='e', pady=8)
        ttk.Button(controls, text='训练记录与模型…', command=self.open_model_registry).pack(side='left')
        ttk.Button(controls, text='扫描更新', command=self.refresh_model_registry).pack(side='left', padx=(6, 0))
        self.start_buttons.extend([self.btn_train])

    def _build_data_tab(self) -> None:
        f = self.tab_data
        f.columnconfigure(1, weight=1)
        self.dp_videos = tk.StringVar()
        self.dp_images = tk.StringVar()
        self.dp_out = tk.StringVar(value=str(ROOT / "datasets" / "clips"))
        self.dp_clips = tk.StringVar(value="300")
        self.dp_frames = tk.StringVar(value="32")
        self.dp_val = tk.StringVar(value="0.06")

        ttk.Label(f, text="干净视频目录（可选）").grid(row=0, column=0, sticky="w", pady=6)
        ttk.Entry(f, textvariable=self.dp_videos).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="选目录", command=lambda: self._browse_dir(self.dp_videos, 'main.prepare.videos')).grid(row=0, column=2)

        ttk.Label(f, text="干净图片目录（可选）").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Entry(f, textvariable=self.dp_images).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="选目录", command=lambda: self._browse_dir(self.dp_images, 'main.prepare.images')).grid(row=1, column=2)

        ttk.Label(f, text="输出数据集目录").grid(row=2, column=0, sticky="w", pady=6)
        ttk.Entry(f, textvariable=self.dp_out).grid(row=2, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="选目录", command=lambda: self._browse_dir(self.dp_out, 'main.prepare.output')).grid(row=2, column=2)

        ttk.Label(f, text="片段数量").grid(row=3, column=0, sticky="w", pady=6)
        ttk.Spinbox(f, from_=10, to=5000, increment=10, textvariable=self.dp_clips, width=10).grid(row=3, column=1, sticky="w", padx=6)

        ttk.Label(f, text="每段帧数").grid(row=4, column=0, sticky="w", pady=6)
        ttk.Spinbox(f, from_=8, to=120, textvariable=self.dp_frames, width=8).grid(row=4, column=1, sticky="w", padx=6)

        ttk.Label(f, text="验证集比例").grid(row=5, column=0, sticky="w", pady=6)
        ttk.Entry(f, textvariable=self.dp_val, width=8).grid(row=5, column=1, sticky="w", padx=6)

        ttk.Label(f, text="从干净视频/图片抽训练片段。图片会作为静态片段；视频更适合学连续帧。",
                  foreground="#666").grid(row=6, column=0, columnspan=3, sticky="w", pady=12)

        self.btn_data = ttk.Button(f, text="开始生成数据集", command=self.run_prepare)
        self.btn_data.grid(row=7, column=0, columnspan=2, pady=8, ipadx=20, ipady=4, sticky='w')
        ttk.Button(f, text="局部打码标注",
                   command=lambda: subprocess.Popen([sys.executable, '-m', 'lab.span_editor'], cwd=ROOT)).grid(
                       row=7, column=2, padx=(12, 0), pady=8, sticky='w')
        self.start_buttons.append(self.btn_data)

    def _build_log(self) -> None:
        frame = ttk.LabelFrame(self, text="运行日志", padding=6)
        frame.pack(fill="both", expand=True, padx=12, pady=(4, 10))
        log_font = tkfont.nametofont('TkFixedFont')
        log_font.configure(size=max(9, round(log_font.cget('size') * 1.12)))
        self.log_text = tk.Text(frame, height=11, wrap="none", state="disabled",
                                font=log_font, bg="#111", fg="#ddd", insertbackground="#ddd")
        y = ttk.Scrollbar(frame, orient="vertical", command=self.log_text.yview)
        x = ttk.Scrollbar(frame, orient="horizontal", command=self.log_text.xview)
        self.log_text.configure(yscrollcommand=y.set, xscrollcommand=x.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        y.grid(row=0, column=1, sticky="ns")
        x.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        bar = ttk.Frame(frame)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(bar, text="清空日志", command=self.clear_log).pack(side="left")
        self.btn_stop = ttk.Button(bar, text="停止当前任务", command=self.stop_task, state="disabled")
        self.btn_stop.pack(side="left", padx=8)
        ttk.Label(bar, text=f"项目: {ROOT}", foreground="#777").pack(side="right")

    # ---------- helpers ----------
    def log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def set_busy(self, busy: bool) -> None:
        for b in self.start_buttons:
            b.configure(state="disabled" if busy else "normal")
        self.btn_stop.configure(state="normal" if busy else "disabled")

    def _on_close(self) -> None:
        if self.proc and messagebox.askyesno("退出", "任务还在运行，确定终止并退出？"):
            self.stop_task()
        self.destroy()

    def _maybe_custom(self, var: tk.StringVar) -> None:
        tab = 'image' if var is self.img_model else 'video'
        if not var.get().startswith("自定义"):
            self.selected_models[tab] = var.get()
            return
        p = self._pick(f'main.{tab}.model', filedialog.askopenfilename, fallback=ROOT / 'models',
                       title="选择 .pth 权重", filetypes=[("PyTorch 权重", "*.pth"), ("所有文件", "*.*")])
        if p:
            self.custom_models[tab] = Path(p)
            self.selected_models[tab] = f"自定义: {Path(p).name}"
        var.set(self.selected_models[tab])

    def model_path(self, var: tk.StringVar) -> Path | None:
        val = var.get()
        for label, path in MODEL_LABELS:
            if val == label and path is not None:
                return path
        custom = self.custom_models.get('image' if var is self.img_model else 'video')
        if custom and custom.exists():
            return custom
        messagebox.showwarning("模型", "请选择一个模型，或先选择自定义 .pth 权重。")
        return None

    def _image_save_as(self) -> None:
        p = self._pick("main.image.save_as", filedialog.asksaveasfilename, defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if p:
            self.img_out.set(p)

    def _video_save_as(self) -> None:
        p = self._pick("main.video.save_as", filedialog.asksaveasfilename, defaultextension=".mp4", filetypes=[("MP4", "*.mp4"), ("MKV", "*.mkv")])
        if p:
            self.vid_out.set(p)

    def _start(self, args: list[str], title: str) -> None:
        if self.proc:
            messagebox.showwarning("忙", "已有任务在运行，请先等待或点停止。")
            return
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        self.log("\n" + "=" * 80)
        self.log("$ " + " ".join(str(a) for a in args))
        self.status_var.set(f"正在运行：{title}")
        self.progress_phase.set('启动任务…')
        self.task_progress['value'] = 0
        self.set_busy(True)
        try:
            self._task_state_path.write_text(json.dumps({
                'version': 1, 'title': title, 'args': [str(a) for a in args],
                'started_at': time.time(), 'status': 'running', 'last_progress': None,
            }, ensure_ascii=False, indent=2), encoding='utf-8')
        except (OSError, TypeError):
            pass
        try:
            self.proc = subprocess.Popen(
                [str(PY), "-m", "lab.cli", *args],
                cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=flags,
            )
        except Exception as e:  # noqa: BLE001
            self.proc = None
            self.set_busy(False)
            self.status_var.set("启动失败")
            self.log(f"[错误] 无法启动：{e}")
            messagebox.showerror("启动失败", str(e))
            return
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self._poll_gpu()

    def _poll_gpu(self):
        self._gpu_timer = None
        if self._closing or not self.proc:
            return
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=0.8, creationflags=0x08000000 if os.name == 'nt' else 0)
            line = result.stdout.strip().splitlines()[0] if result.returncode == 0 and result.stdout.strip() else ''
            if line:
                used, total = [part.strip() for part in line.split(',', 1)]
                self.progress_phase.set(self.progress_phase.get().split('｜显存')[0] + f'｜显存 {used}/{total} MiB')
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        if self.proc and not self._closing:
            self._gpu_timer = self.after(1500, self._poll_gpu)

    def _reader(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self.log_queue.put(line.rstrip())
        code = proc.wait()
        self.log_queue.put(f"__DONE__{code}")

    def destroy(self) -> None:
        # _on_close and test cleanup can both reach here; Tk raises once already gone.
        if getattr(self, '_destroyed', False):
            return
        self._destroyed = True
        self._closing = True
        if self._log_timer is not None:
            self.after_cancel(self._log_timer)
            self._log_timer = None
        if self._gpu_timer is not None:
            self.after_cancel(self._gpu_timer)
            self._gpu_timer = None
        try:
            super().destroy()
        except tk.TclError:
            pass

    def _poll_log(self) -> None:
        self._log_timer = None
        try:
            while not self._closing:
                line = self.log_queue.get_nowait()
                if line.startswith("__DONE__"):
                    code = int(line.split("__DONE__", 1)[1])
                    self.proc = None
                    if self._gpu_timer is not None:
                        self.after_cancel(self._gpu_timer)
                        self._gpu_timer = None
                    try:
                        state = json.loads(self._task_state_path.read_text(encoding='utf-8'))
                        state['status'] = 'completed' if code == 0 else 'failed'
                        state['finished_at'] = time.time()
                        state['exit_code'] = code
                        self._task_state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
                    except (OSError, ValueError, TypeError):
                        pass
                    self.set_busy(False)
                    if code == 0:
                        self.status_var.set("完成。")
                        self.progress_phase.set('任务完成')
                        self.task_progress['value'] = 100
                        self.log("[完成] 任务结束。")
                    else:
                        self.status_var.set(f"任务失败（退出码 {code}）")
                        self.progress_phase.set('任务失败')
                        self.log(f"[失败] 退出码 {code}")
                        messagebox.showerror("失败", f"任务结束，退出码 {code}。详见日志。")
                else:
                    if line.startswith('@@PROGRESS|'):
                        fields = dict(item.split('=', 1) for item in line.split('|')[1:] if '=' in item)
                        current = int(fields.get('current', '0')); total = int(fields.get('total', '0'))
                        percent = min(100, round(current * 100 / total)) if total else 0
                        eta = fields.get('eta', '?')
                        speed = fields.get('speed', '?')
                        vram = fields.get('vram', 'n/a')
                        self.task_progress['value'] = percent
                        self.progress_phase.set(f"{fields.get('stage', '处理中')} {percent}%｜{current}/{total or '?'}帧｜{speed} 帧/s｜剩余 {eta}s｜显存 {vram}")
                        try:
                            state = json.loads(self._task_state_path.read_text(encoding='utf-8'))
                            state['last_progress'] = fields
                            self._task_state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
                        except (OSError, ValueError, TypeError):
                            pass
                        continue
                    match = re.search(r'Processing video:\s*(\d+)%.*?Processed:\s*([^|]+)\|\s*Remaining:\s*([^|]+)\|\s*Speed:\s*([^\r\n]+)', line)
                    if match:
                        percent, processed, remaining, speed = match.groups()
                        self.task_progress['value'] = int(percent)
                        self.progress_phase.set(f'视频修复 {percent}%｜已处理 {processed.strip()}｜剩余 {remaining.strip()}｜速度 {speed.strip()}')
                        self.status_var.set('正在处理视频…')
                    elif line.startswith('Processing audio'):
                        self.task_progress['value'] = 100
                        self.progress_phase.set('正在合并音频…')
                        self.status_var.set('即将完成…')
                    self.log(line)
        except queue.Empty:
            pass
        if not self._closing:
            self._log_timer = self.after(120, self._poll_log)

    def stop_task(self) -> None:
        if not self.proc:
            return
        self.log("[停止] 正在终止任务...")
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                               capture_output=True, creationflags=0x08000000)
            else:
                self.proc.terminate()
        except Exception as e:  # noqa: BLE001
            self.log(f"[停止] 失败: {e}")

    # ---------- actions ----------
    def check_env(self) -> None:
        self._start(["doctor", "--deep"], "环境检查")

    def run_image(self) -> None:
        src = self.img_in.get().strip()
        if not src:
            messagebox.showwarning("图片", "请选择输入图片或目录。")
            return
        model = self.model_path(self.img_model)
        if not model:
            return
        out = self.img_out.get().strip()
        if not out:
            p = Path(src)
            out = str(p.with_name(p.stem + '_restored.png')) if p.is_file() else str(p / 'restored')
        args = ["infer-image", "--input", src, "--output", out, "--model", str(model)]
        if self.img_sr.get(): args.append('--local-sr')
        if self.img_spec.get():
            path = Path(self.spec_model.get().strip().strip('"'))
            if not path.is_file():
                messagebox.showwarning('推测补全', '请选择存在的推测补全模型权重。', parent=self)
                return
            args += ['--speculative-model', str(path.resolve())]
        if self.img_mode.get() == "full":
            args.append("--full")
        elif self.img_mode.get() == "box":
            box = self.img_box.get().strip()
            if not box:
                messagebox.showwarning("图片", "手动框选需要填写 x0,y0,x1,y1。")
                return
            args += ["--box", box]
        self._start(args, "图片修复")

    def _browse_speculative_model(self):
        selected = self._pick('main.speculative.model', filedialog.askopenfilename,
                              title='选择推测补全模型', fallback=ROOT / 'models' / 'trained',
                              filetypes=[('PyTorch 权重', '*.pth'), ('所有文件', '*.*')])
        if selected:
            self.spec_model.set(selected)

    def _browse_video_speculative_model(self):
        selected = self._pick('main.video.speculative.model', filedialog.askopenfilename,
                              title='选择推测补全模型权重', fallback=ROOT / 'models' / 'trained',
                              filetypes=[('PyTorch 权重', '*.pth'), ('所有文件', '*.*')])
        if selected:
            self.vid_spec_model.set(selected)

    def _pick_rfdetr_weights(self):
        current = self.vid_rfdetr_path.get().strip()
        fallback = Path(current).parent if current else (ROOT / 'models/pretrained' if PORTABLE else Path(r'G:\\AI\\jasna\\model_weights'))
        if not fallback.is_dir():
            fallback = ROOT / 'models' / 'pretrained'
        selected = self._pick('main.video.rfdetr', filedialog.askopenfilename,
                              title='选择本地 RF-DETR v6 ONNX 权重', fallback=fallback,
                              filetypes=[('ONNX 模型', '*.onnx')])
        if not selected:
            return
        path = Path(selected).expanduser().resolve()
        if path.suffix.lower() != '.onnx' or not path.is_file():
            messagebox.showwarning('检测模型', '请选择存在的 RF-DETR v6 .onnx 文件。', parent=self)
            return
        self.vid_rfdetr_path.set(str(path))
        self.status_var.set(f'已选择 RF-DETR 权重：{path.name}')

    def _browse_detection_edits(self):
        selected = self._pick('main.video.detection_edits', filedialog.askopenfilename,
                              title='选择检测标注 JSON', filetypes=[('检测标注 JSON', '*.json')])
        if selected:
            self.vid_detection_edits.set(selected)

    def _video_detector_args(self):
        if self.vid_detector.get().startswith('RF-DETR'):
            candidate = Path(self.vid_rfdetr_path.get().strip().strip('"')).expanduser() if self.vid_rfdetr_path.get().strip() else None
            if candidate is None or not candidate.is_file() or candidate.suffix.lower() != '.onnx':
                messagebox.showwarning('检测模型不可用',
                                       '请选择本机已有的 RF-DETR v6 rfdetr-v6.onnx 文件；此模型不会随软件打包。',
                                       parent=self)
                return None
            return ['--detector', str(candidate.resolve())]
        variant = 'v4_accurate' if self.vid_detector.get().startswith('v4-accurate') else 'v4_fast'
        filename = f'lada_mosaic_detection_model_{variant}.pt'
        from lab.infer_video import find_lada_cli
        folders = [ROOT / 'models' / 'pretrained']
        if not PORTABLE:
            try:
                folders.append(find_lada_cli().parent / '_internal' / 'model_weights')
            except FileNotFoundError:
                pass
        for folder in folders:
            candidate = folder / filename
            if candidate.is_file():
                return ['--detector', str(candidate.resolve())]
        messagebox.showwarning('检测模型不可用', f'未找到所选检测权重：{filename}', parent=self)
        return None

    def open_detection_preview(self) -> None:
        src = self.vid_in.get().strip().strip('"')
        if not src or not Path(src).is_file():
            src = self._pick('main.video.preview', filedialog.askopenfilename,
                             title='选择要预览检测结果的视频', filetypes=VIDEO_TYPES)
            if not src:
                return
            self.vid_in.set(src)
        args = self._video_detector_args()
        if args is not None:
            edits = self.vid_detection_edits.get().strip().strip('"')
            command = ['detection-preview', str(Path(src).resolve()), *args]
            if edits:
                command += ['--edits', str(Path(edits).resolve())]
            self._start(command, '逐帧检测预览')

    def run_video(self) -> None:
        src = self.vid_in.get().strip()
        if not src:
            messagebox.showwarning("视频", "请选择输入视频或目录。")
            return
        model = self.model_path(self.vid_model)
        if not model:
            return
        jav_mode = self.sr_modes[self.vid_sr_mode.get()] if self.vid_sr.get() else None
        out = self.vid_out.get().strip()
        if not out:
            p = Path(src)
            suffix = '_' + jav_mode if jav_mode else ''
            out = str(p.with_name(p.stem + '_restored' + suffix + '.mp4')) if p.is_file() else str(p / 'restored')
        detection_edits = self.vid_detection_edits.get().strip().strip('"')
        if self.vid_resume.get() and (self.vid_sr.get() or self.vid_spec.get() or detection_edits):
            messagebox.showwarning('可恢复处理', '当前断点续处理仅支持普通视频修复；请关闭局部超分和推测补全，并清空手动检测标注。', parent=self)
            return
        if detection_edits:
            if not Path(detection_edits).is_file():
                messagebox.showwarning('检测标注', '所选检测标注 JSON 不存在。', parent=self)
                return
            args_detection_edits = ['--detection-edits', detection_edits]
        else:
            args_detection_edits = []
        det_args = self._video_detector_args()
        if det_args is None:
            return
        args = ["infer-video", "--input", src, "--output", out, "--model", str(model), *det_args,
                "--max-clip-length", self.vid_clip.get().strip() or "180",
                "--max-detection-gap", self.vid_gap.get().strip() or "0",
                "--min-detection-duration", self.vid_min_duration.get().strip() or "1",
                "--detection-confidence", self.vid_detection_conf.get().strip() or "0.15",
                "--min-detection-area", self.vid_min_area.get().strip() or "0",
                "--max-detection-area", self.vid_max_area.get().strip() or "0",
                "--checkpoint-frames", self.vid_checkpoint_frames.get().strip() or "300",
                "--scene-detection" if self.vid_scene_detection.get() else "--no-scene-detection",
                "--engine", 'source' if (self.vid_sr.get() or self.vid_spec.get() or self.vid_detector.get().startswith('RF-DETR') or bool(detection_edits) or self.vid_resume.get()) else self.vid_engine.get(),
                *args_detection_edits]
        if self.vid_resume.get():
            args.append('--resume')
        if jav_mode:
            args.extend(['--jav-sr', jav_mode])
        elif self.vid_sr.get():
            args.append('--local-sr')
        if self.vid_spec.get():
            path = Path(self.vid_spec_model.get().strip().strip('"'))
            if not path.is_file():
                messagebox.showwarning('推测补全', '请选择存在的推测补全模型权重。', parent=self)
                return
            args.extend(['--speculative-model', str(path.resolve()), '--speculative-strength', '100'])
        self._start(args, "视频修复")

    def install_to_lada(self) -> None:
        model = self.model_path(self.vid_model)
        if not model:
            return
        if not messagebox.askyesno("安装到 Lada", f"把\n{model.name}\n复制到 Lada 的 model_weights？"):
            return
        try:
            from lab.install_lada import install
            dest = install(str(model), force=True)
            name = dest.stem.replace("lada_mosaic_restoration_model_", "")
            messagebox.showinfo(
                "已安装",
                f"已复制到：\n{dest}\n\n"
                f"重启 Lada 后，在“设置 -> 马赛克修复模型”里选择：\nbasicvsrpp-{name}",
            )
        except BaseException as e:  # noqa: BLE001
            messagebox.showerror("安装失败", str(e))

    def open_model_registry(self):
        self.refresh_model_registry(show=True)

    def refresh_model_registry(self, show=False):
        try:
            from lab.model_registry import write_index
            destination, payload = write_index(ROOT / 'experiments' / 'basicvsrpp')
            self.status_var.set(f'已更新训练模型记录：{len(payload["runs"])} 个实验')
            if show:
                lines = []
                for item in payload['runs']:
                    exported = '已导出' if item.get('exported') else '未导出'
                    lines.append(f"{item['name']}｜迭代 {item['latest_iteration']}｜{exported}")
                messagebox.showinfo('训练记录与模型', '\n'.join(lines) if lines else '还没有找到训练实验。\n\n记录文件：' + str(destination), parent=self)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror('模型记录', str(exc), parent=self)

    def _browse_train_resume(self):
        selected = self._pick('main.train.resume', filedialog.askdirectory,
                              directory=True, title='选择已有训练实验目录',
                              fallback=ROOT / 'experiments' / 'basicvsrpp')
        if selected:
            path = Path(selected)
            if not list(path.glob('iter_*.pth')):
                messagebox.showwarning('恢复训练', '所选目录没有 iter_*.pth 检查点。请选择一个已完成或中断的训练实验目录。', parent=self)
                return
            self.tr_resume_dir.set(str(path.resolve()))

    def run_train(self) -> None:
        resume_dir = Path(self.tr_resume_dir.get().strip().strip('"')) if self.tr_resume.get() else None
        if resume_dir is not None:
            checkpoints = list(resume_dir.glob('iter_*.pth')) if resume_dir.is_dir() else []
            if not checkpoints:
                messagebox.showerror('无法恢复训练', '请选择包含 iter_*.pth 的训练实验目录。', parent=self)
                return
            if self.tr_weights.get().strip():
                messagebox.showwarning('恢复训练', '恢复已有实验时不使用“起始权重”；请清空起始权重，或关闭恢复选项。', parent=self)
                return
            try:
                metadata = json.loads((resume_dir / 'run_metadata.json').read_text(encoding='utf-8'))
                latest_iter = max(int(p.stem.split('_')[-1]) for p in checkpoints)
                target_iter = int(self.tr_iters.get())
            except (OSError, ValueError, TypeError, KeyError):
                messagebox.showerror('无法恢复训练', '无法读取训练记录、检查点编号或目标训练步数。', parent=self)
                return
            expected = {
                'profile': self.tr_profile.get(),
                'stage': int(self.tr_stage.get()),
                'frames': int(self.tr_frames.get()),
                'paired': bool(self.tr_paired.get()),
                'dataset_root': str(Path(self.tr_data.get()).resolve()),
            }
            mismatches = [f'{key}: 原实验 {metadata.get(key)!r}，当前设置 {value!r}'
                          for key, value in expected.items()
                          if metadata.get(key) != value]
            if mismatches:
                messagebox.showerror('训练设置不一致', '恢复训练必须使用原实验的主要设置：\n' + '\n'.join(mismatches), parent=self)
                return
            if target_iter <= 0:
                messagebox.showwarning('追加步数无效', '恢复训练时请输入大于 0 的本次追加步数。', parent=self)
                return
            target_total_iter = latest_iter + target_iter
        total_iters = target_total_iter if resume_dir is not None else int(self.tr_iters.get())
        args = ["train", "--profile", self.tr_profile.get(), "--stage", self.tr_stage.get(),
                "--iters", str(total_iters), "--frames", self.tr_frames.get(),
                "--workers", self.tr_workers.get(), "--data-root", self.tr_data.get()]
        if self.tr_paired.get():
            args.append("--paired")
        selection = self.tr_weights.get().strip().strip('"')
        from datetime import datetime
        from uuid import uuid4
        if resume_dir is not None:
            run_dir = resume_dir.resolve()
            archive = None
            try:
                metadata = json.loads((run_dir / 'run_metadata.json').read_text(encoding='utf-8'))
                candidate = metadata.get('archive_dir')
                if candidate:
                    archive = Path(candidate)
            except (OSError, ValueError, TypeError):
                pass
            archive = archive or (ROOT / 'models' / 'my_models' / f'{run_dir.name}_resume')
            args.extend(['--work-dir', str(run_dir), '--archive-dir', str(archive), '--resume'])
            summary = (f'恢复实验：{run_dir}\n当前已完成 {latest_iter} 步，本次追加 {target_iter} 步，'
                       f'累计目标 {target_total_iter} 步\n继续使用原优化器和训练状态')
        else:
            action = 'ft' if selection else 'new'
            name = f'{self.tr_profile.get()}_{action}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}'
            run_dir = ROOT / 'experiments' / 'basicvsrpp' / name
            archive = ROOT / 'models' / 'my_models' / name
            args.extend(['--work-dir', str(run_dir), '--archive-dir', str(archive)])
            summary = '新建模型：以 Lada v1.2 预训练权重初始化'
            if not selection and self.tr_stage.get() == '2':
                args.extend(['--load-from', str(PRETRAINED)])
            if selection:
                weight = Path(selection).resolve()
                if weight.suffix.lower() != '.pth' or not weight.is_file():
                    messagebox.showerror('无法开始训练', '请选择存在的 .pth 权重文件。')
                    return
                args.extend(['--load-from', str(weight)])
                if self.tr_stage.get() == '1':
                    args.extend(['--lr', '5e-6'])
                summary = f'继承权重：{weight}'
        summary += f'\n训练存档：{run_dir}\n推理模型归档：{archive}'
        if not messagebox.askyesno('开始训练', f'{summary}\n本轮训练 {self.tr_iters.get()} 步，确定开始？'):
            return
        self._start(args, "模型训练")

    def _build_speculative_tab(self) -> None:
        f = self.tab_speculative
        f.columnconfigure(1, weight=1)
        self.spec_data = tk.StringVar(value=str(ROOT / 'datasets' / 'clips'))
        self.spec_init = tk.StringVar()
        self.spec_model = tk.StringVar(value=str(ROOT / 'models' / 'trained' / 'speculative_completion.pth'))
        self.spec_epochs = tk.StringVar(value='2')
        self.spec_lr = tk.StringVar(value='0.0002')

        ttk.Label(f, text='标注配对数据集根目录').grid(row=0, column=0, sticky='w', pady=6)
        ttk.Entry(f, textvariable=self.spec_data).grid(row=0, column=1, sticky='ew', padx=6)
        ttk.Button(f, text='选择目录…', command=lambda: self._browse_dir(self.spec_data, 'main.speculative.dataset')).grid(row=0, column=2)
        ttk.Label(f, text='起始权重（可选）').grid(row=1, column=0, sticky='w', pady=6)
        ttk.Entry(f, textvariable=self.spec_init).grid(row=1, column=1, sticky='ew', padx=6)
        ttk.Button(f, text='选择权重…', command=lambda: self._browse_file(self.spec_init, [('PyTorch 权重', '*.pth'), ('所有文件', '*.*')], 'main.speculative.init')).grid(row=1, column=2)
        ttk.Label(f, text='输出模型权重（待生成）').grid(row=2, column=0, sticky='w', pady=6)
        ttk.Entry(f, textvariable=self.spec_model).grid(row=2, column=1, sticky='ew', padx=6)
        ttk.Button(f, text='另存为…', command=self._save_speculative_model_as).grid(row=2, column=2)
        ttk.Label(f, text='训练轮数').grid(row=3, column=0, sticky='w', pady=6)
        ttk.Spinbox(f, from_=1, to=100, textvariable=self.spec_epochs, width=8).grid(row=3, column=1, sticky='w', padx=6)
        ttk.Label(f, text='学习率').grid(row=4, column=0, sticky='w', pady=6)
        ttk.Entry(f, textvariable=self.spec_lr, width=12).grid(row=4, column=1, sticky='w', padx=6)
        ttk.Button(f, text='?', width=2, command=lambda: messagebox.showinfo(
            '推测补全训练说明',
            '学习率决定每次权重更新的步幅：首次训练通常可用 0.0002，继续训练已有推测补全权重时建议降低到 0.00005 或 0.00002。\n\n'
            '起始权重只能选择推测补全模型自己的 .pth，不能直接加载 Lada 权重。\n\n'
            '当前版本采用保守的掩膜内 L1 训练，没有照搬普通 Lada 的 GAN 阶段；它学习的是估计细节，不保证等于原片。', parent=self)).grid(row=4, column=2, padx=(6, 0))
        ttk.Label(f, text='需要局部标注工具导出的配对数据集，包含 train/meta、val/meta、lq 和 gt。训练输入会先经过 Lada v1.2。',
                  foreground='#666', wraplength=760).grid(row=5, column=0, columnspan=3, sticky='w', pady=12)
        self.btn_spec_train = ttk.Button(f, text='训练推测补全模型', command=self.run_speculative_train)
        self.btn_spec_train.grid(row=6, column=0, columnspan=3, sticky='w', pady=8, ipadx=20, ipady=4)
        self.start_buttons.append(self.btn_spec_train)

    def _save_speculative_model_as(self):
        path = self._pick('main.speculative.output', filedialog.asksaveasfilename,
                          title='保存推测补全模型', fallback=ROOT / 'models' / 'trained',
                          defaultextension='.pth', filetypes=[('PyTorch 权重', '*.pth')])
        if path:
            self.spec_model.set(path)

    def run_speculative_train(self) -> None:
        root = Path(self.spec_data.get().strip())
        if not root.is_dir() or not (root / 'train' / 'meta').is_dir():
            messagebox.showwarning('推测补全训练', '请选择局部标注导出的数据集根目录，且其中必须包含 train/meta。', parent=self)
            return
        output = Path(self.spec_model.get().strip())
        if output.suffix.lower() != '.pth':
            messagebox.showwarning('推测补全训练', '输出模型必须使用 .pth 扩展名。', parent=self)
            return
        args = ['speculative-train', '--data-root', str(root), '--output', str(output),
                '--epochs', self.spec_epochs.get().strip() or '2', '--lr', self.spec_lr.get().strip() or '0.0002', '--device', 'cuda',
                '--lada-model', str(PRETRAINED)]
        initial = self.spec_init.get().strip().strip('"')
        if initial:
            path = Path(initial)
            if not path.is_file():
                messagebox.showwarning('推测补全训练', '起始权重文件不存在。', parent=self)
                return
            args += ['--init', str(path.resolve())]
        self._start(args, '训练推测补全模型')

    def run_prepare(self) -> None:
        v = self.dp_videos.get().strip()
        im = self.dp_images.get().strip()
        if not v and not im:
            messagebox.showwarning("数据准备", "至少选择一个干净视频目录或干净图片目录。")
            return
        args = ["prepare", "--out", self.dp_out.get(), "--clips", self.dp_clips.get(),
                "--clip-frames", self.dp_frames.get(), "--val-ratio", self.dp_val.get()]
        if v:
            args += ["--videos", v]
        if im:
            args += ["--images", im]
        self._start(args, "生成训练数据")


def main() -> None:
    if not PY.exists():
        messagebox.showerror("错误", f"找不到虚拟环境：\n{PY}")
        return
    App().mainloop()


if __name__ == "__main__":
    main()
