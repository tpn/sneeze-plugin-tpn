"""Private, synthetic HTTP fixtures. No personal reports or certificates."""

import hashlib
import http.client
import io
import json
import os
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sneeze import config
from sneeze.tpn import video_report
from sneeze.tpn.video_report import (
    catalog,
    cloud,
    daemon,
    registry,
    report,
    server,
)
from sneeze.tpn.video_report.media import signature
from sneeze.tpn.video_report.settings import Settings


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    for name in ("SNEEZE_RUN_DIR", "SNEEZE_DATA_DIR", "SNEEZE_CONF_DIR"):
        value = str(tmp_path / name)
        monkeypatch.setattr(config, name, value)
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", config.SNEEZE_RUN_DIR)
    return Settings(
        tls=False, host="127.0.0.1", public_host="127.0.0.1", port=8765
    )


@pytest.fixture
def viewer(isolated):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return replace(isolated, port=port)


@pytest.fixture
def local_report(isolated, tmp_path, monkeypatch):
    output = tmp_path / "Shared.html"
    monkeypatch.setattr(report, "settings", lambda _: isolated)
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(server, "control", lambda *_: server.origin(isolated))

    def scan(cat, *args, **kwargs):
        if not cat.index():
            cat.put("movie", dict(status="local", name="sample.mp4"), [])
        return []

    monkeypatch.setattr(report, "scan", scan)

    def invoke(*args, **options):
        out = io.StringIO()
        report.execute(args, dict(options, output=str(output)), out, out)
        return out.getvalue()

    invoke.output = output
    return invoke


def test_conflicting_listener_blocks_publication(
    isolated, local_report, tmp_path, monkeypatch
):
    lan = replace(isolated, host="0.0.0.0", tls=True, port=443)
    status = dict(
        phase="ready",
        bound=lan.host,
        config=daemon._fingerprint(daemon._options(lan)),
    )
    monkeypatch.setattr(daemon, "_state", lambda _: status)
    monkeypatch.setattr(daemon, "_active", lambda _: True)
    with pytest.raises(RuntimeError, match="restart"):
        local_report(tmp_path)
    assert not local_report.output.exists()
    assert not registry.reports()
    assert catalog.published(local_report.output) is None

    # The scan is recoverable once the user selects a matching listener.
    status.update(
        bound=isolated.host,
        config=daemon._fingerprint(daemon._options(isolated)),
    )
    monkeypatch.setattr(daemon, "_verify", lambda *_: None)
    register = registry.register

    def check_guard(*args, **kwargs):
        with daemon._lock(daemon._runtime() / "control.lock") as free:
            assert not free
        return register(*args, **kwargs)

    with monkeypatch.context() as guarded:
        guarded.setattr(registry, "register", check_guard)
        local_report(resume=True)
    saved = local_report.output.read_bytes()
    before = catalog.published(local_report.output)
    assert registry.locate(before["id"]) == local_report.output

    # A different listener may have started during a later scan. Even
    # --no-serve would update an already published report immediately.
    status.update(
        bound=lan.host, config=daemon._fingerprint(daemon._options(lan))
    )
    with pytest.raises(RuntimeError, match="restart"):
        local_report(refresh=True, no_serve=True)
    assert local_report.output.read_bytes() == saved
    assert catalog.published(local_report.output) == before


@pytest.mark.parametrize("legacy_pending", [False, True])
def test_publish_retries_after_viewer_restart_without_scanning(
    isolated, local_report, tmp_path, monkeypatch, legacy_pending
):
    local_report(tmp_path, no_serve=True)
    output = local_report.output
    saved = output.read_bytes()
    before = catalog.published(output)
    with catalog.writer(output) as cat:
        if legacy_pending:
            # Older versions copied the active rows before checking the
            # listener, then left this checkpoint behind on failure.
            cat.begin([])
        pending = cat.pending

    def unexpected_scan(*args, **kwargs):
        pytest.fail("Publishing a finished scan must not read media")

    status = dict(phase="ready", bound=isolated.host, config="old-viewer")
    monkeypatch.setattr(report, "scan", unexpected_scan)
    monkeypatch.setattr(daemon, "_active", lambda _: True)
    monkeypatch.setattr(daemon, "_state", lambda _: status)
    monkeypatch.setattr(daemon, "_verify", lambda *_: None)
    with pytest.raises(RuntimeError, match="(?s)--restart.*--publish") as err:
        local_report(publish=True, host="127.0.0.1")
    assert "same --config, host, port and TLS options" in str(err.value)
    with catalog.writer(output) as cat:
        assert cat.pending == pending
    assert output.read_bytes() == saved
    assert catalog.published(output) == before
    assert registry.locate(before["id"]) is None

    status["config"] = daemon._fingerprint(daemon._options(isolated))
    local_report(publish=True)
    with catalog.writer(output) as cat:
        assert cat.pending is None and cat.matches_snapshot()
    after = catalog.published(output)
    assert after["rows"] == before["rows"]
    assert after["roots"] == before["roots"]
    assert after["serverUrl"] == server.origin(isolated)
    assert registry.locate(before["id"]) == output


@pytest.mark.parametrize("retry", [False, True])
def test_interrupted_publish_can_resume_privately_or_reannotate(
    local_report, tmp_path, monkeypatch, retry
):
    local_report(tmp_path, no_serve=True)
    output = local_report.output
    with catalog.writer(output) as cat:
        cat.begin([])
        original = dict(name="movie.mp4", status="local", md5="x", size=1)
        cat.put("movie", original.copy(), [])
        cat.put("._movie.mp4", dict(original, name="._movie.mp4"), [])
        cat.annotate()
        cat.publish(cat.header(), cat.digest())
    with monkeypatch.context() as patch:

        def interrupt(*args):
            raise KeyboardInterrupt

        patch.setattr(catalog.Catalog, "annotate", interrupt)
        with pytest.raises(KeyboardInterrupt):
            local_report(publish=True)
    assert not registry.reports()[0]["published"]
    if retry:
        local_report(publish=True)
    else:
        local_report(resume=True, no_serve=True)
    with catalog.writer(output) as cat:
        assert cat.pending is None
        (row,) = cat.rows(cat.active)
        assert not row.get("duplicate")
    assert bool(registry.reports()[0]["published"]) is retry


@pytest.mark.parametrize("change", ["prune", "revision", "ignored"])
def test_publish_preserves_changed_legacy_checkpoint(
    local_report, tmp_path, change
):
    local_report(tmp_path, no_serve=True)
    output = local_report.output
    with catalog.writer(output) as cat:
        cat.begin([])
        if change == "prune":
            cat.remove("movie")
        elif change == "revision":
            cat.put("movie", cat.load(cat.index()["movie"]), [])
        else:
            # This change is invisible to both cat.rows and cat.index.
            cat.put("hidden", dict(name="._clip.mp4", status="ignored"), [])
    database = catalog.database(output)
    before = database.read_bytes(), output.read_bytes()
    reports = registry.reports()
    with pytest.raises(ValueError, match="(?s)--resume.*--publish"):
        local_report(publish=True)
    assert before == (database.read_bytes(), output.read_bytes())
    assert registry.reports() == reports


@pytest.mark.parametrize("protocol", [None, 2])
def test_legacy_viewer_requires_restart_before_publication(
    isolated, local_report, tmp_path, monkeypatch, protocol
):
    options = daemon._options(isolated)
    if protocol is not None:
        options = {"protocol": protocol, "options": options}
    encoded = json.dumps(options, sort_keys=True).encode()
    status = dict(
        phase="ready",
        pid=1,
        url=server.origin(isolated),
        bound=isolated.host,
        config=hashlib.sha256(encoded).hexdigest(),
    )
    stopped = []
    monkeypatch.setattr(daemon, "_state", lambda _: status)
    monkeypatch.setattr(daemon, "_active", lambda _: True)
    monkeypatch.setattr(daemon, "_stop", lambda _, s: stopped.append(s))
    monkeypatch.setattr(daemon, "_verify", lambda *_: pytest.fail("reuse"))
    out = io.StringIO()
    with pytest.raises(RuntimeError, match="--restart"):
        daemon.control("serve", isolated, out)
    with pytest.raises(RuntimeError, match="--restart"):
        local_report(tmp_path)
    assert not registry.reports()
    assert not local_report.output.exists()
    assert daemon.control("status", None, out) == status["url"]
    daemon.control("stop", None, out)
    assert stopped == [status]


def test_controls_survive_broken_settings(isolated, tmp_path, monkeypatch):
    config_file = tmp_path / "invalid.toml"
    config_file.write_text("unfinished =", encoding="utf-8")
    monkeypatch.setenv("SNE_VIDEO_REPORT_CONFIG", str(config_file))
    status = dict(phase="ready", pid=1, url=server.origin(isolated))
    stopped = []
    monkeypatch.setattr(daemon, "_state", lambda _: status)
    monkeypatch.setattr(daemon, "_active", lambda _: True)
    monkeypatch.setattr(daemon, "_stop", lambda _, s: stopped.append(s))
    out = io.StringIO()
    report.execute([], {"status": True}, out, out)
    assert status["url"] in out.getvalue()
    report.execute([], {"stop": True}, out, out)
    assert stopped == [status]
    with pytest.raises(ValueError):
        report.execute([], {"serve": True}, out, out)


def test_publication_pins_catalog_across_registries(
    local_report, tmp_path, monkeypatch
):
    monkeypatch.setattr(catalog, "now", lambda: "2026-01-01T00:00:00+00:00")
    local_report(tmp_path)
    output = local_report.output
    data = catalog.published(output)
    rid = data["id"]
    row = data["rows"][0]
    published = registry.publication(rid)
    assert published["digest"]
    assert catalog.lookup(output, row["id"], rid, published) == row
    with monkeypatch.context() as other:
        other.setattr(config, "SNEEZE_DATA_DIR", str(tmp_path / "registry-b"))
        private = tmp_path / "private"
        private.mkdir()
        assert "Local only" in local_report(
            private, amend=True, no_serve=True
        )
        assert registry.locate(rid) is None
    current = catalog.published(output)
    assert current["generated"] == data["generated"]
    assert current["serverUrl"] is None
    assert current["rows"] == [row]
    # Exercise both request routes without opening a listener.
    handler = object.__new__(server.Viewer)
    handler.server = SimpleNamespace(hosts={"localhost"}, ready=True)
    handler.headers = http.client.HTTPMessage()
    handler.headers["Host"] = "localhost"
    for method, path in [
        ("GET", f"/reports/{rid}/"),
        ("HEAD", f"/media/{rid}/{row['id']}/current/{row['revision']}"),
        ("GET", f"/media/{rid}/{row['id']}/current/{row['revision']}"),
    ]:
        handler.command, handler.path = method, path
        handler.requestline = f"{method} {path} HTTP/1.1"
        with pytest.raises(server._Problem) as exc:
            handler._dispatch()
        assert exc.value.code == 404
    assert "Local only" in local_report(refresh=True)
    assert registry.locate(rid) is None
    local_report(publish=True)
    assert catalog.lookup(output, row["id"], rid, registry.publication(rid))


def test_legacy_registry_upgrade(local_report, tmp_path):
    registry_dir = tmp_path / "SNEEZE_DATA_DIR" / "video-report"
    registry_dir.mkdir(parents=True)
    db = sqlite3.connect(registry_dir / "index.sqlite3")
    db.execute("""
        CREATE TABLE reports (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, output TEXT UNIQUE,
            generated TEXT NOT NULL, count INTEGER, published INTEGER
        )
    """)
    db.close()
    local_report(tmp_path)
    data = catalog.published(local_report.output)
    old = registry.publication(data["id"])
    assert old["digest"]
    old["digest"] = None
    assert catalog.published(local_report.output, data["id"], old) == data
    old["generated"] = "earlier"
    assert catalog.published(local_report.output, data["id"], old) is None


def request(settings, path="/", method="GET", **headers):
    if settings.tls:
        conn = http.client.HTTPSConnection(
            "127.0.0.1",
            settings.port,
            timeout=5,
            context=ssl.create_default_context(cafile=settings.cert),
        )
    else:
        conn = http.client.HTTPConnection(
            "127.0.0.1", settings.port, timeout=5
        )
    try:
        conn.request(method, path, headers=headers)
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


@pytest.fixture
def movie(viewer, tmp_path):
    output = tmp_path / "Report.html"
    path = (tmp_path / "video.mp4").resolve()
    path.write_bytes(b"0123456789")
    info = path.stat()
    row = dict(
        name=path.name,
        path=str(path),
        status="local",
        format="mp4",
        size=info.st_size,
        signature=signature(info),
        mtimeNs=str(info.st_mtime_ns),
    )
    with catalog.writer(output, create=True) as cat:
        cat.begin([])
        cat.put("movie", row, [])
        meta = dict(
            id=cat.id,
            title="<Sunday>",
            count=1,
            generated="2026-01-03T14:00:00+00:00",
        )
        cat.publish(meta, "digest")
    hashes = {
        "": catalog.fingerprint(meta),
        row["id"]: catalog.fingerprint(row),
    }
    registry.register(output, meta, hashes=hashes)
    with server.ViewerServer(viewer, None) as listener:
        thread = threading.Thread(target=listener.serve_forever, args=(0.05,))
        thread.start()
        try:
            url = f"/media/{cat.id}/{row['id']}/current/{row['revision']}"
            yield SimpleNamespace(
                row=row,
                url=url,
                path=path,
                output=output,
                meta=meta,
                hashes=hashes,
                report=f"/reports/{cat.id}/",
            )
        finally:
            listener.shutdown()
            thread.join()


def test_registry_updates(viewer, movie):
    movie.output.write_text("Untrusted local file", encoding="utf-8")
    _, picker_headers, picker = request(viewer)
    assert b"&lt;Sunday&gt;" in picker
    assert b'id="theme"' in picker and b'<script nonce="' in picker
    assert "script-src 'nonce-" in picker_headers["Content-Security-Policy"]
    code, headers, body = request(viewer, movie.report)
    assert code == 200
    assert b"Untrusted local file" not in body
    assert b'<script nonce="' in body
    assert "script-src 'nonce-" in headers["Content-Security-Policy"]
    assert "connect-src 'self'" in headers["Content-Security-Policy"]
    second = movie.meta | dict(id="second", title="New report")
    registry.register(movie.output.with_name("New.html"), second)
    assert b"New report" in request(viewer)[2]
    registry.register(movie.output, movie.meta, False)
    registry.register(movie.output, movie.meta)
    assert b"Sunday" not in request(viewer)[2]
    assert request(viewer, movie.url)[0] == 404
    assert request(viewer, movie.report)[0] == 404
    registry.register(movie.output, movie.meta, True, hashes=movie.hashes)
    assert request(viewer, movie.url)[0] == 200
    with pytest.raises(ValueError, match="another catalog"):
        registry.register(movie.output.with_name("Copy.html"), movie.meta)
    registry.register(movie.output, movie.meta | dict(id="third"))
    assert request(viewer, movie.url)[0] == 404


def test_withdraw_while_catalog_is_offline(viewer, movie):
    database = catalog.database(movie.output)
    backup = database.with_suffix(".offline")
    report_id = movie.meta["id"]
    assert registry.check(movie.output, report_id)["published"]
    assert registry.check(movie.output.with_name("Other.html"), "new") is None
    with pytest.raises(ValueError, match="another catalog"):
        registry.check(movie.output.with_name("Other.html"), report_id)
    with pytest.raises(ValueError, match="another catalog"):
        registry.check(movie.output, "new")
    with pytest.raises(ValueError, match="No registered report"):
        registry.withdraw(movie.output.with_name("Other.html"))
    database.rename(backup)
    output = movie.output
    if os.name == "nt":
        output = output.with_name(output.name.swapcase())
    assert not registry.withdraw(output)["published"]
    assert not registry.withdraw(output)["published"]
    assert b"Sunday" not in request(viewer)[2]
    backup.rename(database)
    # The scan finishing after withdrawal must honor the latest decision.
    registry.register(movie.output, movie.meta)
    assert request(viewer, movie.url, "HEAD")[0] == 404
    assert request(viewer, movie.report)[0] == 404
    registry.register(movie.output, movie.meta, True, hashes=movie.hashes)
    assert request(viewer, movie.url)[0] == 200


@pytest.mark.parametrize("target", ["header", "payload", "missing_hashes"])
def test_modified_catalog_cannot_expose_media(viewer, movie, target):
    # Keep the report ID, generation, revision and stored digest unchanged.
    assert request(viewer, movie.url, "HEAD")[0] == 200
    if target == "missing_hashes":
        registry.register(movie.output, movie.meta)
    else:
        db = sqlite3.connect(catalog.database(movie.output))
        try:
            with db:
                if target == "header":
                    db.execute(
                        "UPDATE scans SET header=?",
                        (catalog.encode(movie.meta | {"title": "changed"}),),
                    )
                else:
                    new_row = movie.row | {"name": "changed.mp4"}
                    db.execute(
                        "UPDATE payloads SET data=?",
                        (catalog.encode(new_row),),
                    )
        finally:
            db.close()
    assert request(viewer, movie.url, "HEAD")[0] == 404
    assert request(viewer, movie.url)[0] == 404
    assert request(viewer, movie.report)[0] == 404


def test_routes_and_revisions(viewer, movie):
    assert request(viewer, "/", Host="other.invalid")[0] == 421
    assert request(viewer, movie.url, "POST")[0] == 405
    for url in (
        "/control",
        "/stop",
        "/../",
        "//",
        movie.url + "/extra",
        movie.url + "?foo=bar",
        movie.url.replace("current", "file"),
    ):
        assert request(viewer, url)[0] == 404
    assert request(viewer, movie.url + "1")[0] == 409
    assert request(viewer, movie.url + "1", "HEAD")[0] == 409
    movie.path.write_bytes(b"replacement")
    assert request(viewer, movie.url)[0] == 409
    assert request(viewer, movie.url, "HEAD")[0] == 409
    movie.path.unlink()
    assert request(viewer, movie.url)[0] == 404
    assert request(viewer, movie.url, "HEAD")[0] == 404


def test_http_seeking(viewer, movie):
    with socket.create_connection((viewer.host, viewer.port)) as aborted:
        aborted.sendall(
            f"GET {movie.url} HTTP/1.1\r\nHost: {viewer.host}:{viewer.port}"
            "\r\n\r\n".encode("ascii")
        )
    code, headers, body = request(viewer, movie.url)
    assert (code, body) == (200, b"0123456789")
    assert headers["Content-Type"] == "video/mp4"
    assert headers["Accept-Ranges"] == "bytes"
    assert headers["Content-Length"] == "10"
    assert "no-store" in headers["Cache-Control"]
    for header, expected, bounds in [
        ("bytes=0-0", b"0", "0-0"),
        ("bytes=1-4", b"1234", "1-4"),
        ("bytes=-3", b"789", "7-9"),
        ("bytes=8-", b"89", "8-9"),
        ("bytes=7-120", b"789", "7-9"),
        ("bytes=-200", b"0123456789", "0-9"),
    ]:
        code, headers, body = request(viewer, movie.url, Range=header)
        assert (code, body) == (206, expected)
        assert headers["Content-Range"] == f"bytes {bounds}/10"
        assert int(headers["Content-Length"]) == len(expected)
    for header in ("bytes=-0", "bytes=10-", "bytes=8-7", "bytes=A-B"):
        code, headers, body = request(viewer, movie.url, Range=header)
        assert (code, body) == (416, b"")
        assert headers["Content-Range"] == "bytes */10"
    for header in ("bytes=0-1,5-6", "other=2-6"):
        assert request(viewer, movie.url, Range=header)[0] == 200
    with pytest.raises(ValueError):
        server.byte_range("bytes=0-", 0)


def test_cloud_probe_then_play(viewer, movie, monkeypatch):
    downloads = []
    monkeypatch.setattr(cloud, "hydrate", downloads.append)
    monkeypatch.setattr(
        cloud,
        "describe",
        lambda *_: ("Provider", "local" if downloads else "online"),
    )
    code, headers, body = request(viewer, movie.url, "HEAD", Range="bytes=1-")
    assert (code, body) == (200, b"")
    assert headers["Content-Length"] == "10"
    assert not downloads
    assert request(viewer, movie.url, Range="bytes=1-")[0] == 206
    assert request(viewer, movie.url, Range="bytes=-1")[0] == 206
    assert downloads == [movie.path]


def test_unverified_online_candidates(viewer, movie, monkeypatch):
    from sneeze.tpn.video_report import media

    calls = []
    row = movie.row | dict(status="online", incomplete=True)
    monkeypatch.setattr(catalog, "lookup", lambda *_: row)
    monkeypatch.setattr(
        cloud,
        "describe",
        lambda *_: ("Cloud", "local" if calls else "online"),
    )
    monkeypatch.setattr(cloud, "hydrate", lambda _: calls.append("download"))

    def detect(path, tools):
        assert path == movie.path and tools.ffprobe == viewer.ffprobe
        calls.append("probe")
        if calls.count("probe") > 1:
            return {"format": {"format_name": "mov,mp4"}}, {}
        return None

    monkeypatch.setattr(media, "probe", detect)
    assert request(viewer, movie.url, "HEAD")[0] == 200
    assert not calls
    code, _, body = request(viewer, movie.url)
    assert code == 415
    assert movie.path.read_bytes() not in body
    assert calls == ["download", "probe"]
    assert request(viewer, movie.url, Range="bytes=0-1")[2] == b"01"
    assert request(viewer, movie.url, Range="bytes=4-5")[2] == b"45"
    assert calls == ["download", "probe", "probe"]
    row["size"] = None
    assert request(viewer, movie.url)[0] == 409
    assert request(viewer, movie.url, "HEAD")[0] == 409
    for state in ("missing", "unavailable", "error"):
        row["status"] = state
        assert request(viewer, movie.url)[0] == 404


def test_photos_versions_and_permission(viewer, movie, monkeypatch):
    opened = []

    @contextmanager
    def open_media(row, version):
        opened.append(version)
        yield movie.path

    monkeypatch.setattr(
        video_report,
        "photos",
        SimpleNamespace(open_media=open_media),
        raising=False,
    )
    photo = movie.row | dict(photoId="asset", edited=True)
    monkeypatch.setattr(catalog, "lookup", lambda *_: photo)
    code, headers, body = request(viewer, movie.url, "HEAD")
    assert (code, body) == (200, b"")
    assert "Content-Length" not in headers
    original = movie.url.replace("current", "original")
    code, headers, body = request(viewer, original, "HEAD")
    assert (code, body) == (200, b"")
    assert "Content-Length" not in headers
    assert "Content-Type" not in headers
    photo["originalSize"] = 41
    assert request(viewer, original, "HEAD")[1]["Content-Length"] == "41"
    photo["original"] = {"format": "mov", "size": 41}
    assert request(viewer, original, "HEAD")[1]["Content-Type"] == (
        "video/quicktime"
    )
    assert not opened
    for version in ("current", "original"):
        path = movie.url.replace("current", version)
        assert request(viewer, path, Range="bytes=0-")[0] == 206
    assert opened == ["current", "original"]
    monkeypatch.setattr(catalog, "lookup", lambda *_: None)
    assert request(viewer, movie.url)[0] == 404


def control(action, settings):
    return server.control(action, settings, io.StringIO())


def test_lifecycle(viewer):
    assert control("status", viewer) is None
    try:
        with ThreadPoolExecutor(2) as pool:
            urls = list(
                pool.map(lambda _: control("serve", viewer), range(2))
            )
        assert urls == [server.origin(viewer)] * 2
        assert request(viewer)[0] == 200
        with pytest.raises(RuntimeError, match="restart"):
            control("serve", replace(viewer, public_host="localhost"))
        assert control("status", viewer) == urls[0]
        assert control("restart", viewer) == urls[0]
        assert request(viewer)[0] == 200
    finally:
        control("stop", viewer)
    assert control("stop", viewer) is None
    assert control("status", viewer) is None


def test_reuse_requires_same_registry(viewer, tmp_path, monkeypatch):
    try:
        control("serve", viewer)
        monkeypatch.setattr(
            config, "SNEEZE_DATA_DIR", str(tmp_path / "other")
        )
        with pytest.raises(RuntimeError, match="restart"):
            control("serve", viewer)
        assert control("restart", viewer) == server.origin(viewer)
        assert control("serve", viewer) == server.origin(viewer)
    finally:
        control("stop", viewer)


def test_launcher_exit(viewer):
    try:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "from sneeze.tpn.video_report import server\n"
                "from sneeze.tpn.video_report.settings import Settings\n"
                "s = Settings(tls=False, host='127.0.0.1', "
                "public_host='127.0.0.1', port=int(sys.argv[1]))\n"
                "server.control('serve', s, sys.stdout)",
                str(viewer.port),
            ],
            check=True,
            capture_output=True,
            timeout=45,
        )
        assert control("status", viewer) == server.origin(viewer)
        assert request(viewer)[0] == 200
    finally:
        control("stop", viewer)


def test_abrupt_child_exit(viewer, monkeypatch):
    children = []
    launch = subprocess.Popen

    def capture(*args, **kwargs):
        child = launch(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", capture)
    try:
        control("serve", viewer)
        (child,) = children
        child.terminate()
        child.wait(timeout=10)
        # A stale record must neither block a new worker nor target a PID.
        assert control("status", viewer) is None
        assert control("serve", viewer) == server.origin(viewer)
        assert request(viewer)[0] == 200
    finally:
        control("stop", viewer)


def test_busy_or_unsafe_listener(viewer):
    with socket.socket() as sock:
        sock.bind((viewer.host, viewer.port))
        sock.listen()
        with pytest.raises(RuntimeError, match="port"):
            control("serve", viewer)
    assert control("status", viewer) is None
    with pytest.raises(ValueError, match="HTTPS"):
        server.tls_context(replace(viewer, host="0.0.0.0"), None)
    with pytest.raises(ValueError, match="certificate"):
        server.tls_context(replace(viewer, tls=True), None)


@pytest.fixture
def encrypted_viewer(viewer, tmp_path):
    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("OpenSSL CLI required for temporary test certificate")
    pem = tmp_path / "local.cert"
    key = tmp_path / "local.key"
    cfg = tmp_path / "test.cnf"
    cfg.write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=san\n"
        "[dn]\nCN=localhost\n[san]\n"
        "subjectAltName=DNS:localhost,IP:127.0.0.1\n",
        encoding="ascii",
    )
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-config",
            cfg,
            "-passout",
            "stdin",
            "-out",
            pem,
            "-keyout",
            key,
        ],
        input=b"temporary-test-only\n",
        capture_output=True,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    return replace(viewer, tls=True, cert=str(pem), key=str(key))


def test_tls_unlock_and_hostname(encrypted_viewer, monkeypatch):
    tls = encrypted_viewer
    try:
        monkeypatch.setattr(daemon, "_passphrase", lambda: "wrong")
        with pytest.raises(RuntimeError, match="TLS"):
            control("serve", tls)
        monkeypatch.setattr(
            daemon, "_passphrase", lambda: "temporary-test-only"
        )
        with pytest.raises(RuntimeError, match="hostname"):
            control("serve", replace(tls, public_host="other.invalid"))
        assert control("serve", tls) == server.origin(tls)
        monkeypatch.setattr(
            daemon, "_passphrase", lambda: pytest.fail("repeat")
        )
        assert control("serve", tls) == server.origin(tls)
        assert request(tls)[0] == 200
        # A raw EOF on a close-delimited response fails strict TLS clients.
        ctx = ssl.create_default_context(cafile=tls.cert)
        with (
            socket.create_connection((tls.host, tls.port), timeout=5) as raw,
            ctx.wrap_socket(
                raw,
                server_hostname=tls.public_host,
                suppress_ragged_eofs=False,
            ) as stream,
        ):
            host = f"{tls.public_host}:{tls.port}"
            stream.sendall(f"GET / HTTP/1.0\r\nHost: {host}\r\n\r\n".encode())
            response = b"".join(iter(lambda: stream.recv(4096), b""))
            assert b"Media Viewer" in response
        for item in daemon._runtime().iterdir():
            if item.name.startswith("state"):
                assert b"temporary-test-only" not in item.read_bytes()
    finally:
        control("stop", tls)


@pytest.fixture
def file_unlock(encrypted_viewer, tmp_path, monkeypatch):
    def no_prompt(*args, **kwargs):
        pytest.fail("A configured passphrase file must not prompt")

    monkeypatch.setattr("getpass.getpass", no_prompt)
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    path = tmp_path / "private unlock.txt"
    tls = replace(encrypted_viewer, tls_passphrase_file=str(path))
    return tls, path


def check_private_output(path, out, capsys, error=""):
    captured = capsys.readouterr()
    normal = out.getvalue() + captured.out + captured.err
    for state in daemon._runtime().glob("state*"):
        normal += state.read_text(encoding="utf-8")
    assert path.name not in normal
    for secret in ("temporary-test-only", "incorrect-test-only"):
        assert secret not in normal
        assert secret not in str(error)


def test_tls_passphrase_file_start_and_reuse(file_unlock, capsys):
    tls, path = file_unlock
    path.write_bytes(b"temporary-test-only\r\n")
    path.chmod(0o600)
    out = io.StringIO()
    try:
        url = server.origin(tls)
        assert server.control("serve", tls, out) == url
        assert request(tls)[0] == 200
        initial = daemon._state(daemon._runtime())["instance"]
        assert server.control("status", None, out) == url
        check_private_output(path, out, capsys)

        # A running worker has already unlocked its key. Reuse must not
        # depend on the file still being available or readable.
        path.unlink()
        assert server.control("serve", tls, out) == url
        path.mkdir()
        assert server.control("serve", tls, out) == url
        assert daemon._state(daemon._runtime())["instance"] == initial
        assert request(tls)[0] == 200
        check_private_output(path, out, capsys)
    finally:
        server.control("stop", None, out)
    check_private_output(path, out, capsys)


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "wrong"])
def test_tls_passphrase_file_failure(file_unlock, capsys, missing):
    tls, path = file_unlock
    if missing:
        failure, message = ValueError, "Cannot read TLS passphrase file"
    else:
        path.write_bytes(b"incorrect-test-only\n")
        path.chmod(0o600)
        failure, message = RuntimeError, "TLS failed"
    out = io.StringIO()
    try:
        with pytest.raises(failure, match=message) as exc:
            server.control("serve", tls, out)
        assert server.control("status", None, out) is None
        check_private_output(path, out, capsys, error=exc.value)
    finally:
        server.control("stop", None, out)
