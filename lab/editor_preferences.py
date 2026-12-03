"""Project-local preferences shared by the desktop file pickers and ROI editor."""
from __future__ import annotations

import hashlib
import json
import os
import string
import tempfile
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

DEFAULT_KEYS = dict(finish='Return', carry='q', prev='Left', next='Right', assist='a', track='t', play='space',
                    inherit='i', trim='', grow='', shrink='', rotate_left='', rotate_right='')
LABELS = dict(finish='完成多边形', carry='沿用上一帧', prev='上一帧', next='下一帧', assist='辅助跟踪下一帧', track='连续跟踪／暂停', play='播放／暂停',
              inherit='切换播放继承', trim='截断后续继承', grow='放大轮廓', shrink='缩小轮廓', rotate_left='向左旋转轮廓', rotate_right='向右旋转轮廓')
KEY_CHOICES = ('', 'space', 'Return', 'Left', 'Right', 'Up', 'Down', 'Home', 'End', *string.ascii_lowercase, *string.digits, *(f'F{i}' for i in range(1, 13)))
KEY_LABEL = {'':'未设置', 'space':'空格', 'Return':'Enter', 'Left':'←', 'Right':'→', 'Up':'↑', 'Down':'↓'}
DEFAULT_FOLDER = Path(__file__).resolve().parents[1] / 'settings' / 'editor'


def alt_modifier_mask(widget):
    # In Win32 Tk, Mod1 (0x08) means Num Lock, not Alt. Alt is a separate bit.
    return 0x20000 if widget.tk.call('tk', 'windowingsystem') == 'win32' else 0x20008


def _load(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, UnicodeError):
        return None


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.flush()
        except BaseException:
            f.close(); tmp.unlink(missing_ok=True); raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _validate(mapping):
    if not isinstance(mapping, dict) or set(mapping) != set(DEFAULT_KEYS):
        raise ValueError('动作列表不完整。')
    used = {}
    for action, key in mapping.items():
        if key not in KEY_CHOICES:
            raise ValueError('不支持该按键。')
        if key and key in used:
            raise ValueError(f'「{LABELS[used[key]]}」与「{LABELS[action]}」使用了同一个键。')
        if key:
            used[key] = action
    return dict(mapping)


class EditorPreferences:
    def __init__(self, folder=None):
        self.folder = Path(folder) if folder is not None else DEFAULT_FOLDER
        try:
            saved = _load(self.folder/'hotkeys.json')
            if isinstance(saved, dict) and saved.keys() <= DEFAULT_KEYS.keys():
                # An older profile may already own a new action's preferred key.
                # Carry every saved assignment forward, including intentional blanks.
                for action, key in DEFAULT_KEYS.items():
                    if action not in saved:
                        saved[action] = key if key not in saved.values() else ''
            self.hotkeys = _validate(saved)
        except ValueError:
            self.hotkeys = DEFAULT_KEYS.copy()
        self._bindings = {}

    def _directory_file(self, action):
        token = hashlib.sha256(action.encode('utf-8')).hexdigest()[:32]
        return self.folder / 'dialogs' / (token + '.json')

    def directory(self, action, fallback):
        state = _load(self._directory_file(action))
        path = state.get('directory') if isinstance(state, dict) else None
        try:
            if isinstance(path,str) and path and Path(path).is_dir():
                return path
        except (OSError, ValueError):
            pass
        return str(fallback)

    def remember(self, action, directory):
        """Remember existing directories; a canceled dialog or unwritable profile is harmless."""
        if not directory:
            return False
        try:
            path = Path(directory).resolve()
            if not path.is_dir():
                return False
            _save(self._directory_file(action), {'action':action, 'directory':str(path)})
        except (ValueError, OSError):
            return False
        return True

    def set_hotkeys(self, mapping):
        # Validate before changing live bindings, so a collision cannot disable shortcuts.
        keys = _validate(mapping)
        _save(self.folder/'hotkeys.json', keys)
        self.hotkeys = keys

    def key_label(self, action):
        key = self.hotkeys[action]
        return KEY_LABEL.get(key, key.upper())

    @staticmethod
    def _blocked(root, event):
        try:
            if root.tk.call('grab','current',root._w):
                return True
            for w in (event.widget, root.focus_get()):
                if w is None:
                    continue
                if w.winfo_toplevel() != root:
                    return True
                if w.winfo_class() in ('Entry','TEntry','Text','Spinbox','TSpinbox','Combobox','TCombobox','Listbox','Menu'):
                    return True
                if w.winfo_class() in ('Button','TButton','Checkbutton','TCheckbutton','TRadiobutton') and event.keysym in ('Return','space'):
                    return True
        except (AttributeError, tk.TclError, KeyError):
            return True
        return False

    def bind_hotkeys(self, root, callbacks):
        """Bind zero-argument actions. False declines an event, otherwise stop propagation."""
        if root in self._bindings:
            root.unbind('<KeyPress>', self._bindings.pop(root))
        blocked_modifiers = 0x01 | 0x04 | 0x80 | alt_modifier_mask(root)

        def dispatch(event):
            # Bare keys only. Caps Lock and Num Lock are not modifiers here.
            if event.state & blocked_modifiers or self._blocked(root,event):
                return None
            key = event.keysym
            if len(key) == 1:
                key = key.lower()
            if key == 'KP_Enter':
                key = 'Return'
            for action, configured in self.hotkeys.items():
                callback = callbacks.get(action)
                if configured and configured == key and callback is not None:
                    return None if callback() is False else 'break'
            return None
        self._bindings[root] = root.bind('<KeyPress>', dispatch, add='+')
        return dispatch

    def configure_hotkeys(self, root, on_close=None):
        """Open a modal settings window. Changes apply only after successful Save."""
        window = tk.Toplevel(root); window.title('标注快捷键'); window.transient(root); window.resizable(False,False)
        container = ttk.Frame(window,padding=12); container.pack(fill='both',expand=True)
        variables = {}; names = {KEY_LABEL.get(k,k): k for k in KEY_CHOICES}
        for i,(action,title) in enumerate(LABELS.items()):
            ttk.Label(container,text=title).grid(row=i,column=0,sticky='w',padx=(0,16),pady=3)
            key=self.hotkeys[action]; var=tk.StringVar(window,value=KEY_LABEL.get(key,key)); variables[action]=var
            ttk.Combobox(container,textvariable=var,values=tuple(names),state='readonly',width=12).grid(row=i,column=1,sticky='ew',pady=3)
        footer=ttk.Frame(container); footer.grid(row=len(LABELS),column=0,columnspan=2,sticky='ew',pady=(8,0))
        def reset():
            for action,key in DEFAULT_KEYS.items():variables[action].set(KEY_LABEL.get(key,key))
        def close():
            window.destroy()
            if on_close is not None:
                on_close()

        def save():
            try:
                self.set_hotkeys({a:names[var.get()] for a,var in variables.items()})
            except (ValueError,OSError) as exc:
                messagebox.showwarning('无法保存快捷键',str(exc),parent=window);return
            close()
        ttk.Button(footer,text='恢复默认',command=reset).pack(side='left');ttk.Button(footer,text='取消',command=close).pack(side='right');ttk.Button(footer,text='保存',command=save).pack(side='right',padx=4)
        window.protocol('WM_DELETE_WINDOW', close)
        window.bind('<Escape>',lambda e:close());window.grab_set();window.focus_set()
        return window
