"""Windows Explorer file drops scoped to a single Tk widget (standard library)."""
from collections import deque
import ctypes as C
import sys
import tkinter as tk


POLL_MS = 40
# A native subclass procedure must outlive the HWND, even if callers keep no reference.
_hooks = {}


def install_video_drop(canvas, callback):
    """Install on the Tk thread. Deliver a tuple of Unicode paths on that thread at idle."""
    if sys.platform != 'win32' or not callable(callback):
        return False
    try:
        hwnd = canvas.winfo_id()
        if hwnd in _hooks:
            _hooks[hwnd]['callback'] = callback
            return True
        shell = C.WinDLL('shell32')
        common = C.WinDLL('comctl32')
        ptr, uint, uptr, iptr = C.c_void_p, C.c_uint, C.c_size_t, C.c_ssize_t
        proc_type = C.WINFUNCTYPE(iptr, ptr, uint, uptr, iptr, uptr, uptr)
        common.SetWindowSubclass.argtypes = [ptr, proc_type, uptr, uptr]
        common.SetWindowSubclass.restype = C.c_int
        common.RemoveWindowSubclass.argtypes = [ptr, proc_type, uptr]
        common.RemoveWindowSubclass.restype = C.c_int
        common.DefSubclassProc.argtypes = [ptr, uint, uptr, iptr]
        common.DefSubclassProc.restype = iptr
        shell.DragAcceptFiles.argtypes = [ptr, C.c_int]
        shell.DragAcceptFiles.restype = None
        shell.DragQueryFileW.argtypes = [ptr, uint, C.POINTER(C.c_wchar), uint]
        shell.DragQueryFileW.restype = uint
        shell.DragFinish.argtypes = [ptr]
        shell.DragFinish.restype = None
    except (OSError, AttributeError, tk.TclError):
        return False

    owner = canvas.winfo_toplevel()
    pending = deque()
    state = {'callback': callback, 'timer': None, 'active': True}

    def deliver():
        state['timer'] = None
        if not state['active']:
            return
        try:
            if pending:
                state['callback'](pending.popleft())
        finally:
            if state['active']:
                state['timer'] = owner.after(POLL_MS, deliver)

    def stop_delivery(event):
        if event.widget is canvas:
            state['active'] = False
            pending.clear()
            timer = state['timer']
            state['timer'] = None
            if timer is not None:
                owner.after_cancel(timer)

    @proc_type
    def proc(window, message, wp, lp, ident, data):
        if message == 0x0233:  # WM_DROPFILES; receiver owns HDROP until DragFinish.
            # Explorer's message can be dispatched inside Tcl_DoOneEvent while
            # _tkinter is outside Python. Even after_idle() here re-enters Tcl
            # and can clobber its saved Python thread state. Only copy the paths.
            try:
                if state['active']:
                    files = []
                    for i in range(shell.DragQueryFileW(wp, 0xffffffff, None, 0)):
                        length = shell.DragQueryFileW(wp, i, None, 0)
                        if length:
                            buf = C.create_unicode_buffer(length + 1)
                            if shell.DragQueryFileW(wp, i, buf, length + 1):
                                files.append(buf.value)
                    if files:
                        pending.append(tuple(files))
            finally:
                shell.DragFinish(wp)
            return 0
        if message == 0x0082:  # WM_NCDESTROY; never let callbacks survive handle reuse.
            state['active'] = False
            pending.clear()
            common.RemoveWindowSubclass(window, proc, ident)
            _hooks.pop(hwnd, None)
        return common.DefSubclassProc(window, message, wp, lp)

    state['proc'] = proc
    if not common.SetWindowSubclass(hwnd, proc, id(state), 0):
        return False
    _hooks[hwnd] = state
    canvas.bind('<Destroy>', stop_delivery, add='+')
    state['timer'] = owner.after(POLL_MS, deliver)
    shell.DragAcceptFiles(hwnd, True)
    return True
