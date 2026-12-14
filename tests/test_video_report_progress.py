"""Progress tests never open real media or depend on a physical console."""

import io
import sys
import threading

import pytest

from sneeze.tpn.video_report import catalog, cloud, media, progress, scan
from sneeze.tpn.video_report.settings import Settings


class Terminal(io.StringIO):
    encoding = "utf-8"

    def __init__(self):
        super().__init__()
        self.refreshed = threading.Event()

    def isatty(self):
        return True

    def write(self, text):
        size = super().write(text)
        if self.getvalue().count("\r") >= 2:
            self.refreshed.set()
        return size


@pytest.fixture
def tty(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    return Terminal()


def test_indeterminate_bar_animates_during_stall(tty):
    with progress.Progress(tty) as bar:
        # No counters or redraw calls while the filesystem is busy.
        assert tty.refreshed.wait(3)
        first, second = tty.getvalue().split("\r")[1:3]
        assert first != second
        assert "Discovering" in second and "%" not in second
        bar.folders, bar.files, bar.candidates = 5, 13, 2
    final = tty.getvalue().rsplit("\r", 1)[1]
    assert "5 folders  13 files  2 video candidates" in final
    assert final.endswith("\n") and not bar._thread.is_alive()


def test_determinate_bar_elapsed_and_narrow_windows(tty):
    bar = progress.Progress(tty, total=10)
    for _ in range(4):
        bar.advance()
    line = bar._line(3661.2, 80)
    assert all(s in line for s in ["Processing", "40%", "4/10", "1:01:01"])
    discovery = progress.Progress(tty)
    discovery.files = 999999
    for width in (15, 32, 40, 62, 75, 120):
        for state in (bar, discovery):
            frame = state._line(123, width)
            assert len(frame) <= width
            if width >= 40:
                assert "░" in frame


@pytest.mark.parametrize("error", [KeyboardInterrupt, ValueError])
def test_error_or_interrupt_ends_cleanly(tty, error):
    with pytest.raises(error), progress.Progress(tty, total=10) as bar:
        bar.advance()
        raise error
    assert not bar._thread.is_alive()
    assert tty.getvalue().endswith("\n")
    assert "100%" not in tty.getvalue()


def test_redirected_and_dumb_logs_skip_animation(tty, monkeypatch):
    monkeypatch.setenv("TERM", "dumb")
    for out in (tty, io.StringIO()):
        with progress.Progress(out) as bar:
            assert not bar.terminal
        with progress.Progress(out, total=30) as bar:
            for _ in range(30):
                bar.advance()
        assert out.getvalue() == "Checked 25/30\n"


def test_ascii_terminal_and_empty_work(tty):
    tty.encoding = "cp1252"
    with progress.Progress(tty) as bar:
        assert bar.terminal
    assert tty.getvalue().isascii()
    before = tty.getvalue()
    with progress.Progress(tty, total=0) as bar:
        assert not bar.terminal
    assert tty.getvalue() == before


def test_progress_order_and_cloud_prompt(tty, monkeypatch, tmp_path):
    root = tmp_path.resolve() / "clips"
    root.mkdir()
    (root / "a.mov").touch()
    (root / "b.mp4").touch()
    (root / "notes.txt").touch()
    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(cloud, "describe", lambda *_: ("Test", "online"))
    monkeypatch.setattr(cloud, "hydrate", lambda _: pytest.fail("download"))
    monkeypatch.setattr(
        media.Tools, "find", lambda _: media.Tools("probe", "tool", None)
    )
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    def prompt(_):
        assert tty.getvalue().endswith("\n")
        assert not any(
            t.name == "video-report-progress" for t in threading.enumerate()
        )
        return "n"

    monkeypatch.setattr("builtins.input", prompt)
    with catalog.writer(tmp_path / "report.html", create=True) as cat:
        roots = cat.begin([str(root)])
        scan.scan(cat, roots, Settings(jobs=1), tty)
    output = tty.getvalue()
    assert output.index("Discovering") < output.index("cloud item")
    assert output.index("cloud item") < output.index("Processing")
    assert "3 files  2 video candidates" in output
    assert "100%  2/2" in output and "2 skipped" in output
    assert "Checked " not in output
