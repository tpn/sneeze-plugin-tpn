"""Use synthetic PhotoKit responses. Never request actual library access."""

import io
import json
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

from sneeze.tpn.video_report import catalog, cloud, media, photos, scan
from sneeze.tpn.video_report.settings import Settings


@pytest.fixture
def movie():
    return dict(
        photoId="sample/L0/001",
        signature=["sample", "1"],
        originalSignature=["sample", "movie.mov", "movie", "6000"],
        name="movie.mov",
        edited=True,
        status="local",
        duration=20,
    )


@pytest.fixture
def helper(monkeypatch, tmp_path, movie):
    calls = []

    def request(action, **fields):
        calls.append((action, fields))
        if action == "export":
            name = url2pathname(urlparse(fields["destination"]).path)
            Path(name).write_bytes(fields["version"].encode())
            return {"exported": True}
        return {"rows": [dict(movie)]}

    monkeypatch.setattr(photos, "_request", request)
    monkeypatch.setattr(photos, "_workspace", lambda: tmp_path)
    monkeypatch.setattr(
        photos.shutil, "disk_usage", lambda p: SimpleNamespace(free=40 << 30)
    )
    yield calls
    photos.cleanup()


def test_discovery_preserves_unknown_size(helper):
    (row,) = photos.discover()
    assert row["source"] == "Apple Photos"
    assert row["size"] is None
    assert row["edited"] and row["duration"] == 20
    assert helper == [("discover", {})]


def test_skipped_download_has_warning(movie, helper):
    movie["status"] = "online"
    (row,) = photos.discover()
    assert "download" in row["notes"][0]
    assert row["size"] is None and not row.get("md5")
    assert helper == [("discover", {})]


@pytest.mark.parametrize("policy", ["skip", "download"])
@pytest.mark.parametrize("current_local", [True, False])
def test_consent_for_each_timeline(
    monkeypatch, movie, helper, tmp_path, policy, current_local
):
    movie.update(
        status="online",
        currentLocal=current_local,
        originalLocal=not current_local,
        currentSize=1000 if current_local else None,
        originalSize=None if current_local else 6000,
    )
    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(
        media.Tools, "find", lambda _: media.Tools("probe", "tool", None)
    )

    def inspect(path, tools, info):
        version = path.read_text()
        return dict(md5=version, frames=[version], size=info.st_size)

    monkeypatch.setattr(media, "inspect_video", inspect)
    out = io.StringIO()
    with catalog.writer(tmp_path / "reports.html", create=True) as cat:
        cat.begin([scan.PHOTOS])
        scan.scan(cat, [scan.PHOTOS], Settings(cloud=policy), out)
        (row,) = cat.rows(cat.pending)
    exports = {
        f["version"]: f["download"] for a, f in helper if a == "export"
    }
    local = "current" if current_local else "original"
    remote = "original" if current_local else "current"
    assert exports[local] is False
    if policy == "download":
        assert "Known size 0 bytes, 1 unknown" in out.getvalue()
        assert exports[remote] is True
        assert row["status"] == "local"
    else:
        assert remote not in exports and row["status"] == "online"
        assert row["incomplete"] and "skipped" in row["notes"][0]
        assert bool(row.get("frames")) == current_local
        assert bool(row.get("md5")) != current_local


def test_cancellation_between_versions(monkeypatch, movie, helper):
    stop = threading.Event()
    calls = []

    def inspect(row, version, tools, download):
        calls.append(version)
        stop.set()
        return dict(size=1)

    monkeypatch.setattr(photos, "_inspect", inspect)
    movie.update(status="online", currentLocal=False, originalLocal=False)
    with ThreadPoolExecutor(
        max_workers=1, initializer=cloud.init_worker, initargs=(stop,)
    ) as pool:
        task = pool.submit(photos.inspect, movie, None, True)
        with pytest.raises(CancelledError):
            task.result(timeout=5)
    assert calls == ["current"]


def test_large_file_uses_free_space(movie, helper, tmp_path):
    movie["originalSize"] = 30 << 30
    with photos.open_media(movie, "original") as path:
        assert path.is_file()
    assert helper[-1][1]["limit"] == 40 << 30
    photos.cleanup()
    movie["originalSize"] = 41 << 30
    with (
        pytest.raises(OSError, match="space"),
        photos.open_media(movie, "original"),
    ):
        pytest.fail("Export exceeds available space")
    assert sum(action == "export" for action, _ in helper) == 1
    assert not list(tmp_path.iterdir())


def test_current_and_original(monkeypatch, movie, helper, tmp_path):
    def fake_inspect(path, tools, info):
        original = path.read_bytes() == b"original"
        return dict(
            md5="a" if original else "b",
            duration=60 if original else 20,
            size=6000 if original else 2000,
            frames=[{"time": 6 if original else 2}],
            path=str(path),
            uri=path.as_uri(),
            filesystem={"test": 1},
            fileCreated="temporary",
            probe={
                "format": {"filename": str(path)},
                "streams": [{"tags": {"uri": path.as_uri()}}],
            },
            extra={"SourceFile": str(path), "QuickTime:Model": "Camera"},
        )

    monkeypatch.setattr(photos.media, "inspect_video", fake_inspect)
    row = photos.inspect(movie, None, False)
    assert row["md5"] == row["original"]["md5"] == "a"
    assert row["size"] == 2000 and row["originalSize"] == 6000
    assert row["duration"] == 20 and row["original"]["duration"] == 60
    assert row["frames"] == [{"time": 2}]
    assert row["original"]["frames"] == [{"time": 6}]
    assert row["extra"] == {"QuickTime:Model": "Camera"}
    assert "path" not in row and "uri" not in row
    assert "filename" not in row["probe"]["format"]
    assert "fileCreated" not in row and "fileCreated" not in row["original"]
    assert row["probe"]["streams"][0]["tags"]["uri"] is None
    assert not list(tmp_path.iterdir())
    assert [
        (f["version"], f["download"]) for a, f in helper if a == "export"
    ] == [("current", False), ("original", False)]
    helper.clear()
    movie["signature"] = ["sample", "2"]
    again = photos.inspect(movie, None, False, previous=row)
    assert again["md5"] == "a"
    assert [f["version"] for a, f in helper if a == "export"] == ["current"]


def test_edit_failure_is_not_an_original_fallback(monkeypatch, movie, helper):
    def render(row, version, tools, download):
        if version == "current":
            raise OSError("edit unavailable")
        return dict(md5="a", size=6000, duration=60, frames=["original"])

    monkeypatch.setattr(photos, "_inspect", render)
    row = photos.inspect(movie, None, True)
    assert row["incomplete"] and row["duration"] == 20
    assert row["original"]["duration"] == 60
    assert row["original"]["frames"] and "frames" not in row
    assert "Edit unavailable" in row["notes"][0]


def test_no_edit_needs_only_original(monkeypatch, movie, helper):
    movie["edited"] = False
    monkeypatch.setattr(
        photos.media,
        "inspect_video",
        lambda *a: dict(md5="a", duration=60, size=6000),
    )
    row = photos.inspect(movie, None, True)
    assert row["md5"] == "a" and "original" not in row
    assert [f["version"] for a, f in helper if a == "export"] == ["original"]


def test_revalidate_seeks_and_release(monkeypatch, movie, helper):
    with photos.open_media(movie, "current") as first:
        assert first.read_bytes() == b"current"
        with photos.open_media(movie, "current") as second:
            assert first == second
    with photos.open_media(movie, "current") as third:
        assert third == first
    assert sum(action == "export" for action, _ in helper) == 1
    assert sum(action == "authorized" for action, _ in helper) == 3
    assert first.is_file()
    monkeypatch.setattr(photos, "_request", lambda *a, **kw: {"rows": []})
    with pytest.raises(PermissionError), photos.open_media(movie, "current"):
        pytest.fail("Revoked footage was served")
    assert not first.exists()


def test_changed_asset_rejected(movie, helper):
    stale = dict(movie, signature=["sample", "old"])
    with pytest.raises(PermissionError), photos.open_media(stale, "current"):
        pytest.fail("Stale footage was served")
    assert not any(action == "export" for action, _ in helper)


def test_failed_export_cleans_up(monkeypatch, movie, helper, tmp_path):
    def failed(*args):
        (args[2] / "partial.mov").touch()
        raise TimeoutError

    monkeypatch.setattr(photos, "_export", failed)
    with pytest.raises(TimeoutError), photos.open_media(movie, "original"):
        pytest.fail("Failed export was served")
    assert not list(tmp_path.iterdir())


def test_denial_and_version(monkeypatch, movie):
    monkeypatch.setattr(photos, "build", lambda: "helper")

    def response(result):
        return SimpleNamespace(stdout=json.dumps(result))

    monkeypatch.setattr(
        photos.subprocess,
        "run",
        lambda *a, **kw: response({"v": 1, "error": "Allow Photos access"}),
    )
    assert photos.authorized([movie["photoId"]]) == set()
    with pytest.raises(PermissionError):
        list(photos.discover())
    monkeypatch.setattr(
        photos.subprocess, "run", lambda *a, **kw: response({"v": 2})
    )
    with pytest.raises(OSError, match="Unsupported"):
        list(photos.discover())


@pytest.mark.skipif(sys.platform == "darwin", reason="non-Mac only")
def test_non_mac_no_compile():
    with pytest.raises(OSError, match="macOS"):
        list(photos.discover())


@pytest.mark.skipif(sys.platform != "darwin", reason="Mac helper only")
def test_helper_build_and_protocol():
    status = photos._request("status")
    assert status["v"] == 1 and isinstance(status["authorized"], bool)
    if not status["authorized"]:
        assert not photos.authorized(["synthetic-id-0"])
