"""Cloud classification and transfer controls without real provider access."""

import io
import os
import subprocess
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from sneeze.tpn.video_report import catalog, cloud, media, scan
from sneeze.tpn.video_report.settings import Settings


def test_interrupt_drops_waiting_download(monkeypatch, tmp_path):
    # Both workers are running. Cancelling the second future alone would
    # allow another download to begin as soon as the first releases the gate.
    root = tmp_path.resolve() / "movies"
    root.mkdir()
    for i in range(2):
        (root / f"{i}.mov").write_bytes(b"stub")
    calls = []
    both = threading.Barrier(2)
    started = threading.Event()
    worker = scan.inspect

    def inspect(*args):
        both.wait(timeout=5)
        return worker(*args)

    def download(path):
        calls.append(path)
        started.set()
        assert cloud._worker.cancel.wait(5)

    def interrupt(*args, **kwargs):
        assert started.wait(5)
        raise KeyboardInterrupt

    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(cloud, "describe", lambda *_: ("Cloud", "online"))
    monkeypatch.setattr(cloud, "hydrate", download)
    monkeypatch.setattr(scan, "inspect", inspect)
    monkeypatch.setattr(scan, "wait", interrupt)
    monkeypatch.setattr(
        media.Tools, "find", lambda _: media.Tools("probe", "tool", None)
    )
    with catalog.writer(tmp_path / "movies.html", create=True) as cat:
        roots = cat.begin([str(root)])
        with pytest.raises(KeyboardInterrupt):
            scan.scan(
                cat,
                roots,
                Settings(cloud="download", download_jobs=1),
                io.StringIO(),
            )
        assert cat.index() == {}
    assert len(calls) == 1


@pytest.mark.parametrize("kind", ["provider", "media"])
def test_running_helper_stops_on_cancel(monkeypatch, kind):
    stop = threading.Event()
    started = threading.Event()
    processes = []
    launch = subprocess.Popen

    def observe(*args, **kwargs):
        if os.name == "nt":
            assert kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW
        child = launch(*args, **kwargs)
        processes.append(child)
        started.set()
        return child

    monkeypatch.setattr(cloud.subprocess, "Popen", observe)
    with ThreadPoolExecutor(
        max_workers=1, initializer=cloud.init_worker, initargs=(stop,)
    ) as pool:
        cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
        if kind == "media":
            task = pool.submit(media.run, cmd)
        else:
            task = pool.submit(
                cloud.provider_run, cmd, timeout=15, payload=b"request"
            )
        assert started.wait(5)
        stop.set()
        with pytest.raises(CancelledError):
            task.result(timeout=5)
    assert processes[0].poll() is not None


def test_hash_stops_before_next_block():
    stop = threading.Event()
    reads = []

    class Stream(io.BytesIO):
        def read(self, size):
            assert not reads, "Read past the cancellation request"
            reads.append(size)
            stop.set()
            return b"chunk"

    path = SimpleNamespace(open=lambda _: Stream())
    with ThreadPoolExecutor(
        max_workers=1, initializer=cloud.init_worker, initargs=(stop,)
    ) as pool:
        with pytest.raises(CancelledError):
            pool.submit(media.checksum, path).result(timeout=5)
    assert reads == [1024 * 1024]


def test_helper_retains_payload_after_timeout_poll():
    command = (
        "import sys,time; data=sys.stdin.buffer.read(); "
        "time.sleep(0.4); sys.stdout.buffer.write(data)"
    )
    with ThreadPoolExecutor(
        max_workers=1,
        initializer=cloud.init_worker,
        initargs=(threading.Event(),),
    ) as pool:
        result = pool.submit(
            cloud.provider_run,
            [sys.executable, "-c", command],
            timeout=5,
            payload=b"hello",
            check=True,
        ).result(timeout=10)
    assert result.stdout == b"hello"


@pytest.mark.parametrize(
    ("attrs", "state", "expected"),
    [
        (32, 0, ("", "local")),
        (0x80000, 1, ("OneDrive", "local")),
        (0x100000, 1, ("OneDrive", "local")),
        (0x40000, 0, ("OneDrive", "online")),
        (0x400000, 1, ("OneDrive", "online")),
        (0x1000, 0, ("OneDrive", "online")),
        (0x400, 0x11, ("OneDrive", "online")),
        (0x400, 0x31, ("OneDrive", "online")),
        (0x400, 0xFFFFFFFF, ("OneDrive", "online")),
    ],
)
def test_windows_states(monkeypatch, attrs, state, expected):
    path = Path("OneDrive - Sample", "film.mp4")
    monkeypatch.setattr(cloud, "_win_find", lambda p: (attrs, state))
    assert cloud._win_status(path, SimpleNamespace()) == expected


def test_windows_ambiguous_cloud_tag(monkeypatch):
    path = Path("iCloudDrive", "video.mov")
    monkeypatch.setattr(cloud, "_win_find", lambda p: (0x400, 0))
    info = SimpleNamespace(st_reparse_tag=0x9000301A)
    assert cloud._win_status(path, info) == ("iCloud Drive", "online")

    def denied(_):
        raise PermissionError

    monkeypatch.setattr(cloud, "_win_find", denied)
    assert cloud._win_status(path, info)[1] == "online"


def test_macos_dataless_and_legacy(monkeypatch):
    path = Path("movie.mov")
    monkeypatch.setattr(cloud.sys, "platform", "darwin")
    monkeypatch.setattr(cloud, "_mac_status", lambda p: ("", "local"))
    assert cloud.describe(path, SimpleNamespace(st_flags=0)) == ("", "local")
    info = SimpleNamespace(st_flags=cloud.SF_DATALESS)
    assert cloud.describe(path, info) == ("File Provider", "online")
    legacy = Path(".movie.mov.icloud")
    assert cloud.logical_path(legacy) == path
    assert cloud.describe(legacy, info) == ("iCloud Drive", "online")
    with pytest.raises(OSError, match="provider"):
        cloud.hydrate(path)


def test_hydrate_rechecks_state(monkeypatch, tmp_path):
    path = tmp_path / "movie.mov"
    path.touch()
    requests = []
    states = iter(["online", "local"])
    monkeypatch.setattr(cloud.sys, "platform", "darwin")
    monkeypatch.setattr(
        cloud, "_mac_status", lambda p: ("iCloud Drive", "online")
    )
    monkeypatch.setattr(cloud, "_mac_request", requests.append)
    monkeypatch.setattr(
        cloud, "describe", lambda *a: ("iCloud", next(states))
    )
    monkeypatch.setattr(cloud.time, "sleep", lambda _: None)
    cloud.hydrate(path)
    assert requests == [path]
    assert next(states, None) is None


def test_hydrate_timeout(monkeypatch, tmp_path):
    path = tmp_path / "movie.mov"
    path.touch()
    monkeypatch.setattr(cloud.sys, "platform", "win32")
    monkeypatch.setattr(
        cloud.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0)
    )
    monkeypatch.setattr(cloud, "describe", lambda *a: ("OneDrive", "online"))
    ticks = iter([1, 302])
    monkeypatch.setattr(cloud.time, "monotonic", lambda: next(ticks))
    with pytest.raises(TimeoutError):
        cloud.hydrate(path)


def test_native_local_file(tmp_path):
    path = tmp_path / "sample.mp4"
    path.write_bytes(b"sample")
    assert cloud.describe(path, path.stat()) == ("", "local")
    assert path.read_bytes() == b"sample"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_protection_inherited():
    result = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import sys, subprocess; "
            "from sneeze.tpn.video_report import cloud; cloud.protect(); "
            "subprocess.run([sys.executable, '-c', "
            "'import ctypes; print(ctypes.CDLL(None).getiopolicy_np(3,0))'])",
        ],
        env=os.environ.copy(),
    )
    assert result.strip() == b"1"
