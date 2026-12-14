"""Private, synthetic HTTP fixtures. No personal reports or certificates."""

import http.client
import io
import shutil
import socket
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
from sneeze.tpn.video_report import catalog, cloud, daemon, registry, server
from sneeze.tpn.video_report.media import signature
from sneeze.tpn.video_report.settings import Settings


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    for name in ("SNEEZE_RUN_DIR", "SNEEZE_DATA_DIR", "SNEEZE_CONF_DIR"):
        value = str(tmp_path / name)
        monkeypatch.setattr(config, name, value)
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", config.SNEEZE_RUN_DIR)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return Settings(
        tls=False, host="127.0.0.1", public_host="127.0.0.1", port=port
    )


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
    registry.register(output, meta)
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
                report=f"/reports/{cat.id}/",
            )
        finally:
            listener.shutdown()
            thread.join()


def test_registry_updates(viewer, movie):
    movie.output.write_text("Untrusted local file", encoding="utf-8")
    assert b"&lt;Sunday&gt;" in request(viewer)[2]
    code, headers, body = request(viewer, movie.report)
    assert code == 200
    assert b"Untrusted local file" not in body
    assert b'<script nonce="' in body
    assert "script-src 'nonce-" in headers["Content-Security-Policy"]
    second = movie.meta | dict(id="second", title="New report")
    registry.register(movie.output.with_name("New.html"), second)
    assert b"New report" in request(viewer)[2]
    registry.register(movie.output, movie.meta, False)
    registry.register(movie.output, movie.meta)
    assert b"Sunday" not in request(viewer)[2]
    assert request(viewer, movie.url)[0] == 404
    assert request(viewer, movie.report)[0] == 404
    registry.register(movie.output, movie.meta, True)
    assert request(viewer, movie.url)[0] == 200
    with pytest.raises(ValueError, match="another catalog"):
        registry.register(movie.output.with_name("Copy.html"), movie.meta)
    registry.register(movie.output, movie.meta | dict(id="third"))
    assert request(viewer, movie.url)[0] == 404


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
    movie.path.write_bytes(b"replacement")
    assert request(viewer, movie.url)[0] == 409
    movie.path.unlink()
    assert request(viewer, movie.url)[0] == 404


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


def test_tls_unlock_and_hostname(viewer, tmp_path, monkeypatch):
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
    )
    tls = replace(viewer, tls=True, cert=str(pem), key=str(key))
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
        for item in daemon._runtime().iterdir():
            if item.name.startswith("state"):
                assert b"temporary-test-only" not in item.read_bytes()
    finally:
        control("stop", tls)
