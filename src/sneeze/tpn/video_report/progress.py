"""Single-line progress on a terminal, with no pre-counting or extra I/O."""

import os
import threading
import time


def _clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours}:" if hours else "") + f"{minutes:02}:{seconds:02}"


def _columns(out):
    try:
        return max(1, os.get_terminal_size(out.fileno()).columns - 1)
    except (AttributeError, OSError, ValueError):
        return 79


class Progress:
    """The scanner updates counters. A timer redraws during slow reads."""

    def __init__(self, out, total=None):
        self.out = out
        self.total = total
        self.done = self.folders = self.files = self.candidates = 0
        self.stage = "Discovering" if total is None else "Processing"
        self._stop = threading.Event()
        self._width = 0
        self._tick = 0
        self._unicode = (getattr(out, "encoding", "") or "").lower() in {
            "utf-8",
            "utf8",
        }
        try:
            self.terminal = (
                total != 0
                and os.environ.get("TERM") != "dumb"
                and getattr(out, "isatty", lambda: False)()
            )
        except (OSError, ValueError):
            self.terminal = False

    def advance(self):
        self.done += 1
        if not self.terminal and self.done % 25 == 0:
            print(
                f"Checked {self.done}/{self.total}", file=self.out, flush=True
            )

    def _line(self, seconds, width, final=False):
        elapsed = _clock(seconds)
        label = self.stage
        if width < 56:
            label = "Scan" if self.total is None else "Work"
        # Leave room for the animation, even on a narrow SSH terminal.
        room = width - len(elapsed) - len(label) - 14
        if self.total is None:
            choices = (
                f"{self.folders:,} folders  {self.files:,} files  "
                f"{self.candidates:,} video candidates",
                f"{self.folders:,} dirs  {self.files:,} files  "
                f"{self.candidates:,} found",
                f"{self.files:,} files  {self.candidates:,} found",
            )
            details = next(
                (s for s in choices if len(s) <= room),
                f"{self.candidates:,} found",
            )
        else:
            pct = self.done * 100 // self.total
            details = f"{pct:3}%  {self.done:,}/{self.total:,}"
            if len(details) > room:
                details = f"{pct:3}%"
        space = width - len(label) - len(details) - len(elapsed) - 6
        if space < 4:
            return f"{label}  {elapsed}  {details}"[:width]

        size = min(32, space)
        solid, fill = ("█", "░") if self._unicode else ("#", "-")
        if self.total is None and not final:
            pulse = ("▒▓█▓▒" if self._unicode else "=###=")[: size - 1]
            travel = size - len(pulse)
            offset = abs(self._tick % (travel * 2) - travel)
            bar = (fill * offset + pulse).ljust(size, fill)
        else:
            n = size if final else self.done * size // self.total
            bar = (solid * n).ljust(size, fill)
        return f"{label}  {bar}  {details}  {elapsed}"

    def _draw(self, final=False, failed=False):
        try:
            width = _columns(self.out)
            line = (
                ""
                if failed
                else self._line(time.monotonic() - self._start, width, final)
            )
            text = line.ljust(min(self._width, width))
            self.out.write("\r" + text + ("\n" if final else ""))
            self.out.flush()
            self._width = len(line)
        except (OSError, ValueError):
            self._stop.set()

    def _animate(self):
        while not self._stop.wait(0.1):
            self._tick += 1
            self._draw()

    def __enter__(self):
        if self.terminal:
            self._start = time.monotonic()
            self._draw()
            self._thread = threading.Thread(
                target=self._animate,
                name="video-report-progress",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, kind, *_):
        if self.terminal:
            self._stop.set()
            self._thread.join()
            self._draw(final=True, failed=kind is not None)
