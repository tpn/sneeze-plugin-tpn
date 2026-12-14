"""Use synthetic PhotoKit responses. Never request actual library access."""

import io
import json
import plistlib
import subprocess
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

from sneeze.tpn.video_report import (
    catalog,
    cloud,
    media,
    photos,
    report,
    scan,
)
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


def test_approved_exports_overlap_in_private_directories(
    monkeypatch, movie, helper, tmp_path
):
    both = threading.Barrier(2, timeout=5)
    request = photos._request

    def export(action, **fields):
        if action == "export":
            assert fields["download"]
            both.wait()
        return request(action, **fields)

    def discover():
        for ident in ("first", "second"):
            yield dict(movie, status="online", edited=False, photoId=ident)

    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(photos, "_request", export)
    monkeypatch.setattr(photos, "authorized", lambda ids, *_: set(ids))
    monkeypatch.setattr(photos, "discover", discover)
    monkeypatch.setattr(
        media.Tools, "find", lambda _: media.Tools("p", "f", None)
    )
    monkeypatch.setattr(
        media, "inspect_video", lambda *a: dict(size=8, md5="ok")
    )
    options = Settings(cloud="download", jobs=1, download_jobs=2)
    with catalog.writer(tmp_path / "view.html", create=True) as cat:
        roots = cat.begin([scan.PHOTOS])
        scan.scan(cat, roots, options, io.StringIO())
        rows = list(cat.rows(cat.pending))
    assert len(rows) == 2 and all(r["status"] == "local" for r in rows)
    destinations = {
        Path(url2pathname(urlparse(f["destination"]).path)).parent
        for _, f in helper
    }
    assert len(destinations) == 2
    assert not any(path.exists() for path in destinations)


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


@pytest.mark.parametrize("cancel", [False, True])
def test_wait_for_scan_export_space(
    monkeypatch, movie, helper, tmp_path, cancel
):
    movie.update(edited=False, originalSize=6 << 30)
    monkeypatch.setattr(
        photos.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 << 30)
    )
    started = threading.Event()
    waiting = threading.Event()
    release = threading.Event()
    stop = threading.Event()
    wait = photos._SPACE.wait

    def observe(timeout):
        waiting.set()
        return wait(timeout)

    def extract(path, tools, info):
        started.set()
        assert release.wait(5)
        return dict(size=info.st_size, md5="ok")

    monkeypatch.setattr(photos._SPACE, "wait", observe)
    monkeypatch.setattr(media, "inspect_video", extract)
    with ThreadPoolExecutor(
        max_workers=2, initializer=cloud.init_worker, initargs=(stop,)
    ) as pool:
        first = pool.submit(photos._inspect, movie, "original", None, False)
        try:
            assert started.wait(5)
            next_row = dict(movie, photoId="second")
            other = pool.submit(
                photos._inspect, next_row, "original", None, False
            )
            assert waiting.wait(5)
            assert len(helper) == 1
            if cancel:
                stop.set()
                with pytest.raises(CancelledError):
                    other.result(timeout=5)
        finally:
            release.set()
        assert first.result(timeout=5)["md5"] == "ok"
        if not cancel:
            assert other.result(timeout=5)["md5"] == "ok"
    assert len(helper) == (1 if cancel else 2)
    assert not photos._reservations
    assert not list(tmp_path.iterdir())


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


@pytest.fixture
def photo_report(tmp_path, monkeypatch, movie):
    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(
        report.registry.config, "SNEEZE_DATA_DIR", str(tmp_path / "data")
    )
    monkeypatch.setattr(report, "settings", lambda _: Settings())
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(
        report.daemon,
        "publication",
        lambda _: pytest.fail("Unexpected publication"),
    )
    monkeypatch.setattr(
        report, "scan", lambda *a, **kw: pytest.fail("Unexpected scan")
    )
    output = tmp_path / "example.html"
    with catalog.writer(output, create=True) as cat:
        cat.begin([])
        for ident in (movie["photoId"], "gone", "changed"):
            row = dict(movie, photoId=ident)
            cat.put(scan.PHOTOS + "/" + ident, row, [scan.PHOTOS])
        cat.put("file", dict(status="local", name="file.mov"), ["file"])
        header = dict(id=cat.id, roots=[scan.PHOTOS], count=4)
        digest = report.save_report(cat, header, cat.rows(cat.pending))
        cat.publish(header, digest)

    def run(action):
        out = io.StringIO()
        inputs = [str(tmp_path)] if action == "amend" else []
        report.execute(
            inputs, {action: True, "output": str(output)}, out, out
        )

    return output, run


@pytest.mark.parametrize(
    "action", ["render", "publish", "amend", "refresh", "prune_missing"]
)
def test_denial_hides_photos_without_modifying_report(
    photo_report, monkeypatch, action
):
    output, run = photo_report

    def denied(action, **fields):
        assert action == "authorized"
        raise PermissionError("Allow Photos access")

    monkeypatch.setattr(photos, "_request", denied)
    database = catalog.database(output)
    before = database.read_bytes(), output.read_bytes()
    with catalog.writer(output) as cat:
        row = next(r for r in cat.rows(cat.active) if r.get("photoId"))
    assert catalog.lookup(output, row["id"]) is None
    assert [r["name"] for r in catalog.published(output)["rows"]] == [
        "file.mov"
    ]
    with pytest.raises(PermissionError, match="Allow Photos access"):
        run(action)
    assert before == (database.read_bytes(), output.read_bytes())
    assert not report.registry.reports()


def test_late_denial_preserves_checkpoint_and_retry(
    photo_report, monkeypatch, movie
):
    output, run = photo_report
    before = output.read_bytes()

    def revoked(action, ids):
        if not ids:
            return {"rows": []}
        raise PermissionError("Allow Photos access")

    monkeypatch.setattr(photos, "_request", revoked)
    with pytest.raises(PermissionError):
        run("render")
    assert output.read_bytes() == before
    with catalog.writer(output) as cat:
        assert cat.pending is not None
        assert list(cat.rows(cat.active)) == list(cat.rows(cat.pending))
    checkpoint = catalog.database(output).read_bytes()
    with pytest.raises(PermissionError):
        run("resume")
    assert catalog.database(output).read_bytes() == checkpoint

    def restored(action, ids):
        changed = dict(movie, photoId="changed", signature=["new"])
        return {"rows": [movie, changed] if ids else []}

    monkeypatch.setattr(photos, "_request", restored)
    run("resume")
    with catalog.writer(output) as cat:
        assert cat.pending is None
        assert {r.get("photoId") for r in cat.rows(cat.active)} == {
            movie["photoId"],
            None,
        }
    assert catalog.published(output)["count"] == 2


def test_only_finder_tag_values_are_read(monkeypatch):
    key = "com.apple.metadata:_kMDItemUserTags"

    def read(path, name=None):
        if name is None:
            return b"other\0" + key.encode() + b"\0"
        assert name == key
        return plistlib.dumps(
            ["Blue\n4", 2, "Movie"], fmt=plistlib.FMT_BINARY
        )

    monkeypatch.setattr(cloud, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(cloud, "_mac_xattr", read)
    assert cloud.filesystem_metadata("sample", SimpleNamespace()) == {
        "Extended attributes": [key, "other"],
        "Finder tags": ["Blue", "Movie"],
    }
    monkeypatch.setattr(
        cloud,
        "_mac_xattr",
        lambda path, name=None: (
            b'<?xml version="1.0"?><plist>' if name else key.encode()
        ),
    )
    fields = cloud.filesystem_metadata("sample", SimpleNamespace())
    assert fields == {"Extended attributes": [key]}
    bad_date = (
        b'<?xml version="1.0"?><plist><array>'
        b"<date>invalid</date></array></plist>"
    )
    monkeypatch.setattr(
        cloud,
        "_mac_xattr",
        lambda path, name=None: bad_date if name else key.encode(),
    )
    fields = cloud.filesystem_metadata("sample", SimpleNamespace())
    assert fields == {"Extended attributes": [key]}


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin xattr ABI")
def test_darwin_attributes_on_synthetic_file(tmp_path):
    sample = tmp_path / "movie \u6771.mov"
    sample.touch()
    key = "com.apple.metadata:_kMDItemUserTags"

    def write(name, data):
        subprocess.run(
            ["/usr/bin/xattr", "-wx", name, data.hex(), sample], check=True
        )

    write("other", b"unrelated data")
    write(key, plistlib.dumps(["Blue\n4", "Movie"], fmt=plistlib.FMT_BINARY))
    fields = cloud.filesystem_metadata(sample, sample.stat())
    assert key in fields["Extended attributes"]
    assert "other" in fields["Extended attributes"]
    assert "unrelated data" not in str(fields)
    assert fields["Finder tags"] == ["Blue", "Movie"]
    link = tmp_path / "link"
    link.symlink_to(sample)
    assert "Finder tags" not in cloud.filesystem_metadata(link, link.lstat())
    write(key, b"invalid")
    assert "Finder tags" not in cloud.filesystem_metadata(
        sample, sample.stat()
    )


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
