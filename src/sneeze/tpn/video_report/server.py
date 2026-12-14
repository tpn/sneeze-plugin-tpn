"""Read-only report picker and seekable, revision-specific streams."""

import html
import ipaddress
import os
import re
import secrets
import socket
import ssl
import stat
import subprocess
import threading
from contextlib import contextmanager, suppress
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from . import registry
from .media import signature

CONTENT_TYPES = {
    "mp4": "video/mp4",
    "m4v": "video/mp4",
    "mov": "video/quicktime",
    "quicktime": "video/quicktime",
    "webm": "video/webm",
    "matroska": "video/matroska",
    "mkv": "video/matroska",
    "avi": "video/x-msvideo",
    "ogg": "video/ogg",
    "ogv": "video/ogg",
    "mpeg": "video/mpeg",
    "mpg": "video/mpeg",
    "mpegts": "video/mp2t",
    "ts": "video/mp2t",
    "3gp": "video/3gpp",
    "wmv": "video/x-ms-wmv",
}
_ID = registry.ID.pattern
_REPORT = re.compile(rf"/reports/({_ID})/?")
_MEDIA = re.compile(rf"/media/({_ID})/({_ID})/(current|original)/({_ID})")
_DOWNLOAD = threading.Lock()
_RENDER = threading.BoundedSemaphore(2)


def origin(settings):
    """The advertised host and the local listen address can differ."""
    host = settings.public_host or settings.host
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        host = host.encode("idna").decode("ascii").lower()
        if not all(
            re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", part)
            for part in host.split(".")
        ):
            raise ValueError("Invalid public host") from None
    else:
        if address.is_unspecified:
            raise ValueError("Set public_host to a client-visible hostname")
        if address.version == 6:
            host = f"[{host}]"
    scheme, default = ("https", 443) if settings.tls else ("http", 80)
    suffix = "" if settings.port == default else f":{settings.port}"
    return f"{scheme}://{host}{suffix}"


def control(action, settings, out):
    """Keep process controls local. No management routes on the listener."""
    from .daemon import control as run_control

    return run_control(action, settings, out)


def tls_context(settings, password):
    if not settings.tls:
        if (
            settings.host != "localhost"
            and not ipaddress.ip_address(settings.host).is_loopback
        ):
            raise ValueError("Non-loopback listeners require HTTPS")
        return None
    if not settings.cert or not settings.key:
        raise ValueError("HTTPS requires certificate and key paths")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(
        Path(settings.cert).expanduser(),
        Path(settings.key).expanduser(),
        password=password,
    )
    return context


def byte_range(header, size):
    """Ignore unsupported units and multipart ranges. Raise for 416."""
    if not header:
        return None
    unit, sep, spec = header.strip().partition("=")
    if unit.lower() != "bytes" or not sep or "," in spec:
        return None
    match = re.fullmatch(r"([0-9]*)-([0-9]*)", spec.strip())
    if not match:
        raise ValueError("Malformed byte range")
    left, right = match.groups()
    if left:
        start = int(left)
        end = min(int(right), size - 1) if right else size - 1
    else:
        start, end = max(0, size - int(right)), size - 1
    if not 0 <= start <= end < size:
        raise ValueError("Unsatisfiable byte range")
    return start, end


def _picker():
    entries = []
    for item in registry.reports():
        if not item["published"] or not registry.ID.fullmatch(item["id"]):
            continue
        title = html.escape(item["title"])
        date = html.escape(str(item["generated"])[:19].replace("T", " "))
        label = "video" if item["count"] == 1 else "videos"
        entries.append(
            f'<a href="/reports/{item["id"]}/"><strong>{title}</strong>'
            f"<span>{item['count']:,} {label} · {date} UTC</span></a>"
        )
    body = "".join(entries) or "<p>No published reports.</p>"
    theme = Path(__file__).with_name("theme.js").read_text(encoding="utf-8")
    start = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Media Viewer</title>
<style>
:root{color-scheme:light;background:#f5f7fa;color:#172438;
--card:white;--line:#dbe1e8;--muted:#566173}
:root[data-theme=dark]{color-scheme:dark;background:#10151c;color:#edf2f8;
--card:#19212b;--line:#344150;--muted:#afbdcb}
body{font:16px/1.55 system-ui,sans-serif;max-width:52rem;
margin:8vh auto;padding:0 5vw}
header,a{display:flex;flex-wrap:wrap;gap:.5em 1em;
justify-content:space-between;align-items:center}
h1{letter-spacing:-.04em;font-size:clamp(1.3rem,5vw,2rem)}
a,select{background:var(--card);border:1px solid var(--line);
border-radius:12px;color:inherit}
select{font:inherit;font-size:.9rem;padding:.45rem .7rem}
a{padding:1.2rem;margin:1rem 0;text-decoration:none;overflow-wrap:anywhere}
a:hover,a:focus,select:focus{border-color:#de512d}
span{font-size:.9rem;color:var(--muted)}
</style><header><h1>Media Viewer</h1>
<select id="theme" aria-label="Theme">
<option value="system">System</option>
<option value="light">Light</option>
<option value="dark">Dark</option>
</select></header>"""
    return (
        start
        + f"<script>{theme}</script>"
        + '<nav aria-label="Reports">'
        + body
        + "</nav>"
    )


class _Problem(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def _check(row, info):
    if not stat.S_ISREG(info.st_mode):
        raise _Problem(404, "Original unavailable")
    if row.get("signature"):
        match = signature(info) == row["signature"]
    else:
        match = (
            row.get("status") == "online"
            and row.get("size") == info.st_size
            and str(row.get("mtimeNs")) == str(info.st_mtime_ns)
        )
    if not match:
        raise _Problem(409, "Original changed. Refresh the report.")


@contextmanager
def _open_checked(path, row=None):
    # Compare the actual opened descriptor with both the current directory
    # entry and the recorded identity. Never follow a replacement symlink.
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise _Problem(404, "Original unavailable")
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise _Problem(404, "Not a regular file")
    if row is not None:
        _check(row, before)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        actual = os.fstat(stream.fileno())
        if not (
            stat.S_ISREG(actual.st_mode)
            and os.path.samestat(actual, before)
            and os.path.samestat(actual, path.lstat())
            and path.resolve(strict=True) == path
        ):
            raise _Problem(409, "Original changed. Refresh the report.")
        if row is not None:
            _check(row, actual)
        yield stream, actual.st_size


@lru_cache(maxsize=128)
def _probe(path, revision, identity, ffprobe):
    """A skipped cloud candidate might be a document, even with a suffix."""
    from . import media

    if not ffprobe:
        raise _Problem(503, "FFprobe unavailable")
    try:
        result = media.probe(path, SimpleNamespace(ffprobe=ffprobe))
    except (ValueError, subprocess.SubprocessError):
        result = None
    if not result:
        raise _Problem(415, "No video stream found")
    formats = result[0]["format"]["format_name"].split(",")
    suffix = path.suffix[1:].lower()
    return suffix if suffix in formats else formats[0]


def _entry_info(row):
    """Check the recorded directory entry without reading movie content."""
    if row["status"] == "online" and row.get("size") is None:
        # A legacy .icloud stub describes a different file than the
        # downloaded movie. A scan must establish its source identity.
        raise _Problem(409, "Download and refresh this report first.")
    path = Path(row["path"])
    if (
        not path.is_absolute()
        or path.parent.resolve(strict=True) != path.parent
    ):
        raise _Problem(404, "Original unavailable")
    info = path.lstat()
    _check(row, info)
    return path, info


def _media_headers(row, version):
    """HEAD must not open, probe, export or hydrate a video."""
    if not row.get("photoId"):
        _, info = _entry_info(row)
        mime = None if row.get("stale") else _mime(row.get("format"), row)
        return mime, info.st_size
    if row.get("edited"):
        if version == "current":
            # The next PhotoKit export can differ from the last render.
            return None, None
        if not row.get("original"):
            return None, row.get("originalSize")
        row = row["original"]
    return _mime(row.get("format"), row), row.get("size")


@contextmanager
def _media(row, version, ffprobe):
    if row.get("photoId"):
        from . import photos

        with photos.open_media(row, version) as path:
            with _open_checked(path) as (stream, size):
                yield stream, size, _mime(path.suffix[1:], row)
        return

    from . import cloud

    path, info = _entry_info(row)
    if cloud.describe(path, info)[1] == "online":
        with _DOWNLOAD:
            path, info = _entry_info(row)
            if cloud.describe(path, info)[1] == "online":
                cloud.hydrate(path)
                if cloud.describe(path, path.lstat())[1] != "local":
                    raise _Problem(503, "Cloud item not yet available")
    with _open_checked(path, row) as (stream, size):
        fmt = row.get("format")
        if row.get("incomplete") or row.get("stale") or not fmt:
            with _DOWNLOAD:
                info = os.fstat(stream.fileno())
                _check(row, info)
                if not os.path.samestat(info, path.lstat()):
                    raise _Problem(409, "Original changed before inspection")
                fmt = _probe(
                    path, row["revision"], tuple(signature(info)), ffprobe
                )
                _check(row, os.fstat(stream.fileno()))
                if not os.path.samestat(info, path.lstat()):
                    raise _Problem(409, "Original changed during inspection")
        yield stream, size, _mime(fmt, row)


def _mime(fmt, row):
    suffix = Path(row.get("name") or "").suffix[1:].lower()
    key = (fmt or "").split(",")[0].lower()
    if key == "matroska" and suffix == "webm":
        key = "webm"
    return CONTENT_TYPES.get(
        key, CONTENT_TYPES.get(suffix, "application/octet-stream")
    )


class Viewer(BaseHTTPRequestHandler):
    server_version = "MediaViewer"
    sys_version = ""

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        scripts = getattr(self, "_scripts", "'none'")
        self.send_header(
            "Content-Security-Policy",
            f"default-src 'none'; script-src {scripts}; "
            "style-src 'unsafe-inline'; img-src data:; "
            "media-src 'self'; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'none'",
        )
        self._sent = True
        super().end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        self.send_response(405)
        self.send_header("Allow", "GET, HEAD")
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_OPTIONS = do_PUT = do_DELETE = do_PATCH = do_POST

    def do_GET(self):
        try:
            self._dispatch()
        except _Problem as exc:
            if not getattr(self, "_sent", False):
                self.send_error(exc.code, str(exc))
        except Exception as exc:
            # Do not disclose host paths, catalog internals or subprocess
            # diagnostics to a remote browser. A stream may already be open.
            if not getattr(self, "_sent", False):
                if isinstance(exc, FileNotFoundError):
                    self.send_error(404, "Resource unavailable")
                else:
                    self.send_error(503, "Cannot open this resource")

    def _dispatch(self):
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in self.server.hosts:
            raise _Problem(421, "Unexpected host")
        if not self.server.ready and (self.command, self.path) != (
            "HEAD",
            "/",
        ):
            raise _Problem(503, "Starting viewer")
        # Do not accept paths normalized by the base handler, encoded paths,
        # absolute URLs, query parameters, or filesystem names.
        if self.requestline.split()[1] != self.path:
            raise _Problem(404, "Unknown route")
        if self.path == "/":
            return self._html(iter((_picker(),)), scripted=True)
        report_match = _REPORT.fullmatch(self.path)
        media_match = _MEDIA.fullmatch(self.path)
        match = report_match or media_match
        entry = media_match[2] if media_match else None
        if not match or not (record := registry.publication(match[1], entry)):
            raise _Problem(404, "Report unavailable")
        from . import catalog

        output = Path(record["output"])
        if report_match:
            from . import report

            with _RENDER:
                data = catalog.published(output, match[1], record)
                if not data or data.get("id") != match[1]:
                    raise _Problem(404, "Report unavailable")
                data["serverUrl"] = self.server.origin
                return self._html(report.parts(data, data["rows"]), True)
        _, entry, version, revision = match.groups()
        row = catalog.lookup(output, entry, match[1], record)
        if not row or row.get("status") not in ("local", "online"):
            raise _Problem(404, "Movie unavailable")
        if row.get("revision") != revision:
            raise _Problem(409, "Stale link. Reopen the report.")
        if self.command == "HEAD":
            return self._headers(200, *_media_headers(row, version))
        with _media(row, version, self.server.ffprobe) as (
            stream,
            size,
            mime,
        ):
            self._send_media(stream, size, mime)

    def _headers(self, code, mime, size):
        self.send_response(code)
        self.send_header("Accept-Ranges", "bytes")
        if mime:
            self.send_header("Content-Type", mime)
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def _html(self, parts, scripted=False):
        # Preflight the template before sending headers. The response is
        # close-delimited so it never needs a second full copy of the JSON.
        first = next(parts)
        if scripted:
            nonce = secrets.token_hex(16)
            self._scripts = f"'nonce-{nonce}'"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        if self.command == "GET":
            for part in chain((first,), parts):
                if scripted:
                    part = part.replace(
                        "<script>", f'<script nonce="{nonce}">'
                    )
                self.wfile.write(part.encode("utf-8"))
            # For close-delimited HTML, clients need TLS close_notify to
            # distinguish a complete page from a truncated response.
            if isinstance(self.connection, ssl.SSLSocket):
                self.wfile.flush()
                with suppress(OSError):
                    self.connection.settimeout(0.25)
                    self.connection.unwrap()

    def _send_media(self, stream, size, mime):
        fields = self.headers.get_all("Range", [])
        header = fields[0] if len(fields) == 1 else None
        try:
            interval = byte_range(header, size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if interval:
            start, end = interval
            remaining = end - start + 1
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(remaining))
            self.send_header("Content-Type", mime)
            self.end_headers()
            stream.seek(start)
        else:
            self._headers(200, mime, size)
            remaining = size
        while remaining:
            block = stream.read(min(256 * 1024, remaining))
            if not block:
                break
            self.wfile.write(block)
            remaining -= len(block)


class ViewerServer(ThreadingHTTPServer):
    """Bound the number of connection threads, including TLS handshakes."""

    allow_reuse_address = os.name != "nt"
    allow_reuse_port = False

    def __init__(self, settings, context):
        self.ready = True
        self.context = context
        self.ffprobe = getattr(settings, "ffprobe", "ffprobe")
        self.slots = threading.BoundedSemaphore(24)
        self.address_family = (
            socket.AF_INET6 if ":" in settings.host else socket.AF_INET
        )
        self.origin = origin(settings)
        netloc = urlsplit(self.origin).netloc.lower()
        self.hosts = {netloc}
        if settings.port == (443 if settings.tls else 80):
            self.hosts.add(f"{netloc}:{settings.port}")
        super().__init__((settings.host, settings.port), Viewer)

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(
                socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1
            )
        super().server_bind()

    def get_request(self):
        conn, peer = super().get_request()
        conn.settimeout(30)
        if self.context:
            conn = self.context.wrap_socket(
                conn, server_side=True, do_handshake_on_connect=False
            )
        return conn, peer

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        # A TLS client may abort or timeout before sending any HTTP bytes.
        pass
