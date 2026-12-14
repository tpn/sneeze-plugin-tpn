"""Cloud classification and transfer controls without real provider access."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sneeze.tpn.video_report import cloud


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
