"""Seekable editor time bar with range flags and interval endpoints."""
import tkinter as tk


class Timeline(tk.Canvas):
    RANGE = '#4d82c6'
    START = '#168a70'
    END = '#7852a5'
    DRAFT = '#a86f43'
    CURSOR = '#172e4e'
    PAD = 17

    def __init__(self, parent, seek):
        super().__init__(parent, height=28, width=200, bg='#f3f5f8', highlightthickness=0, takefocus=True)
        self.seek = seek
        self.state = (0, 0, None, None, ())
        self.interval = (None, None)
        self.bind('<Configure>', lambda _: self.draw())
        self.bind('<Button-1>', self._click)
        self.bind('<B1-Motion>', self._scrub)

    def update_marks(self, count, cursor, start, end, drafts):
        state = (count, cursor, start, end, tuple(sorted(drafts)))
        if state != self.state:
            self.state = state
            self.draw()

    def update_interval(self, start, end):
        marks = (start, end)
        if marks != self.interval:
            self.interval = marks
            self.draw()

    def _track(self):
        pad = min(self.PAD, (max(1, self.winfo_width()) - 1) // 2)
        return pad, max(1, self.winfo_width() - 1 - 2 * pad)

    def x_at(self, frame):
        left, span = self._track()
        return left + span * frame / max(1, self.state[0] - 1)

    def draw(self):
        self.delete('all')
        count, cursor, start, end, drafts = self.state
        x0, span = self._track()
        self.create_line(x0, 16, x0 + span, 16, fill='#9ca8b7', width=4, tags='track')
        if not count:
            return
        if start is not None and end is not None and 0 <= start <= end < count:
            self.create_line(self.x_at(start), 16, self.x_at(end), 16, fill=self.RANGE, width=5, tags='range')
        interval_start, interval_end = self.interval
        if interval_start is not None and interval_end is not None and 0 <= interval_start <= interval_end < count:
            self.create_line(self.x_at(interval_start), 16, self.x_at(interval_end), 16, fill='#d28b2c', width=3, tags='interval')
        for index, color in ((interval_start, '#d06a00'), (interval_end, '#b44cc2')):
            if index is not None and 0 <= index < count:
                x = self.x_at(index)
                self.create_line(x, 1, x, 14, fill=color, width=3, tags='interval-endpoint')
        for x in {round(self.x_at(i)) for i in drafts if 0 <= i < count}:
            self.create_line(x, 20, x, 27, fill=self.DRAFT, width=3, tags='draft')
        if 0 <= cursor < count:
            x = self.x_at(cursor)
            self.create_line(x, 11, x, 23, fill=self.CURSOR, width=2, tags='cursor')
        for index, tag, sign, color in ((start, 'start', 1, self.START), (end, 'end', -1, self.END)):
            if index is None or not 0 <= index < count:
                continue
            x = self.x_at(index)
            self.create_line(x, 3, x, 18, fill=color, width=2, tags=tag)
            self.create_polygon(x + sign * 2, 8, x + sign * 10, 3, x + sign * 10, 13,
                                fill='', outline=color, width=2, tags=tag)

    def _click(self, event):
        self.focus_set()
        if event.y >= 20 and self.state[4]:
            nearest = min(self.state[4], key=lambda i: abs(self.x_at(i) - event.x))
            if abs(self.x_at(nearest) - event.x) <= 5:
                self.seek(nearest)
                return 'break'
        return self._scrub(event)

    def _scrub(self, event):
        count = self.state[0]
        if count:
            left, span = self._track()
            i = round((event.x - left) * (count - 1) / span)
            self.seek(max(0, min(i, count - 1)))
        return 'break'
