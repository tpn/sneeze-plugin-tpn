"""One viewer per local account. No remote process-control endpoint.

A control lock serializes short CLI actions. A different lifetime lock is
owned by the child itself. Its OS release on exit, rather than a recorded
PID, determines whether an instance remains active. A unique stop marker
can request shutdown of that instance only.
"""

import errno
import getpass
import hashlib
import http.client
import json
import os
import re
import secrets
import ssl
import subprocess
import sys
import threading
import time
import warnings
from contextlib import contextmanager, suppress
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from sneeze import config

from . import cloud
from .server import ViewerServer, origin, tls_context
from .settings import executable

# Bump when an older worker cannot enforce the current publication rules.
# Version 3 excludes hidden Finder entries from reports and their hashes.
VIEWER_PROTOCOL = 3


def _runtime():
    folder = Path(config.SNEEZE_RUN_DIR) / "video-report" / "server"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink() or folder.is_junction():
        raise ValueError("Invalid viewer control directory")
    if os.name != "nt":
        info = folder.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Make the viewer control directory owner-only")
    return folder


@contextmanager
def _lock(path, wait=0):
    """Closing the handle frees the lock, including on abnormal exit."""
    deadline = time.monotonic() + wait
    with path.open("a+b") as handle:
        handle.seek(0)
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                if time.monotonic() >= deadline:
                    yield False
                    return
                time.sleep(0.05)
            else:
                yield True
                return


def _active(root):
    with _lock(root / "service.lock") as free:
        return not free


def _write(root, **state):
    tmp = root / "state.tmp"
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(state, stream)
    # On Windows a simultaneous reader can briefly deny rename.
    for attempt in range(10):
        try:
            tmp.replace(root / "state.json")
            break
        except PermissionError:
            if os.name != "nt" or attempt == 9:
                raise
            time.sleep(0.02)


def _state(root):
    try:
        return json.loads((root / "state.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _fingerprint(options):
    identity = {"protocol": VIEWER_PROTOCOL, "options": options}
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()


def _verify(host, settings):
    """Exercise the actual listener before declaring a successful start."""
    target = urlsplit(origin(settings))
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    # Connect locally, even if DNS for the public alias is not deployed yet.
    # Anchor only this self-check at the configured chain. Actual devices
    # must still have a trusted root of their own.
    check = http.client.HTTPConnection(host, settings.port, timeout=5)
    try:
        check.connect()
        if settings.tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.hostname_checks_common_name = False
            # Trust the last configured issuer for the self-test. Loading
            # the entire chain as trust anchors would also trust the leaf
            # directly and could hide a broken or expired intermediate.
            chain = re.findall(
                rb"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----",
                Path(settings.cert).read_bytes(),
                flags=re.DOTALL,
            )
            if not chain:
                raise ssl.SSLError("Missing PEM certificate")
            ctx.load_verify_locations(cadata=chain[-1].decode("ascii"))
            ctx.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
            check.sock = ctx.wrap_socket(
                check.sock, server_hostname=target.hostname
            )
        check.request("HEAD", "/", headers={"Host": target.netloc})
        if check.getresponse().status != 200:
            raise RuntimeError("Viewer readiness check failed")
    finally:
        check.close()


def _worker():
    """Read only a single startup envelope and optional one-time unlock."""
    root = _runtime()
    message = json.loads(sys.stdin.buffer.readline())
    options = message["options"]
    settings = SimpleNamespace(**options)
    instance = message["instance"]
    stop = root / f"stop-{instance}"

    def unlock():
        _write(root, instance=instance, phase="unlock")
        value = sys.stdin.buffer.readline()
        if not value:
            raise RuntimeError("TLS unlock cancelled")
        return json.loads(value)

    with _lock(root / "service.lock") as acquired:
        if not acquired:
            return
        try:
            cloud.protect()
            context = tls_context(settings, unlock)
            sys.stdin.close()
            with ViewerServer(settings, context) as server:
                server.ready = False
                thread = threading.Thread(
                    target=server.serve_forever, args=(0.15,), daemon=True
                )
                thread.start()
                try:
                    host = server.server_address[0]
                    _verify(host, settings)
                    server.ready = True
                    _write(
                        root,
                        phase="ready",
                        instance=instance,
                        url=server.origin,
                        bound=host,
                        pid=os.getpid(),
                        config=_fingerprint(options),
                    )
                    while thread.is_alive() and not stop.exists():
                        time.sleep(0.2)
                finally:
                    server.shutdown()
        except ssl.SSLCertVerificationError:
            error = "Check the HTTPS hostname, certificate dates and chain"
        except ssl.SSLError:
            error = "TLS failed. Check the certificate, key and passphrase"
        except FileNotFoundError:
            error = "Cannot find the configured certificate or private key"
        except PermissionError:
            error = "Permission denied. Check the port and TLS file access"
        except OSError as exc:
            if (
                exc.errno == errno.EADDRINUSE
                or getattr(exc, "winerror", None) == 10048
            ):
                error = f"Viewer port {settings.port} is already in use"
            else:
                error = f"Viewer startup failed (OS error {exc.errno})"
        except Exception:
            error = "Viewer startup failed. Check TLS and local settings"
        else:
            _write(root, instance=instance, phase="stopped")
            return
        finally:
            stop.unlink(missing_ok=True)
        _write(root, phase="error", instance=instance, error=error)


def _file_passphrase(filename):
    """Read a single secret only when OpenSSL requests a key unlock."""
    try:
        path = Path(filename).expanduser()
        if not path.is_file():
            raise ValueError(
                "Cannot read TLS passphrase file. Check its path."
            )
        with path.open("rb") as source:
            raw = source.read(8193)
    except (OSError, RuntimeError):
        raise ValueError(
            "Cannot read TLS passphrase file. Check its path and permissions."
        ) from None
    if len(raw) > 8192:
        raise ValueError("TLS passphrase file exceeds 8 KiB")
    # Windows PowerShell can write UTF-16LE with a BOM. Accept that and
    # UTF-8 with or without a BOM, retaining meaningful spaces.
    encoding = (
        "utf-16"
        if raw.startswith((b"\xff\xfe", b"\xfe\xff"))
        else "utf-8-sig"
    )
    try:
        text = raw.decode(encoding)
    except UnicodeError:
        raise ValueError(
            "TLS passphrase file must use UTF-8 or BOM-marked UTF-16"
        ) from None
    text = text.removesuffix("\n").removesuffix("\r")
    if not text or any(c in text for c in "\r\n\0"):
        raise ValueError("TLS passphrase file must contain one nonempty line")
    return text


def _passphrase():
    if not sys.stdin or not sys.stdin.isatty():
        raise RuntimeError(
            "Start --serve in a terminal to unlock the HTTPS key"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass("TLS key passphrase: ")
        except (getpass.GetPassWarning, EOFError) as exc:
            raise RuntimeError(
                "Cannot securely read the TLS passphrase"
            ) from exc


def _start(root, options, *, passphrase_file=""):
    instance = secrets.token_hex(16)
    kwargs = (
        {"creationflags": subprocess.DETACHED_PROCESS}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    # No secret enters argv, environment, the state file or a log. A
    # detached process must not inherit the caller's SSH file descriptors.
    env = cloud.process_env()
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(entry)
            for entry in env["PYTHONPATH"].split(os.pathsep)
            if entry
        )
    env["SNEEZE_DATA_DIR"] = options["data_dir"]
    env["SNEEZE_RUN_DIR"] = str(Path(config.SNEEZE_RUN_DIR).absolute())
    proc = subprocess.Popen(
        [sys.executable, "-P", "-m", "sneeze.tpn.video_report.daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        env=env,
        cwd=root,
        **kwargs,
    )
    try:
        with proc.stdin as pipe:

            def send(value):
                pipe.write((json.dumps(value) + "\n").encode())
                pipe.flush()

            send(dict(instance=instance, options=options))
            unlocked = False
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                exited = proc.poll() is not None
                state = _state(root)
                if state.get("instance") == instance:
                    if state["phase"] == "ready" and not exited:
                        # Embedders may outlive the service. Reap its process
                        # without keeping an ordinary CLI invocation alive.
                        threading.Thread(
                            target=proc.wait, daemon=True
                        ).start()
                        return state
                    if state["phase"] == "error":
                        raise RuntimeError(state["error"])
                    if state["phase"] == "unlock" and not unlocked:
                        send(
                            _file_passphrase(passphrase_file)
                            if passphrase_file
                            else _passphrase()
                        )
                        unlocked = True
                        deadline = time.monotonic() + 25
                if exited:
                    raise RuntimeError(
                        "Viewer stopped before it became ready"
                    )
                time.sleep(0.08)
            raise RuntimeError("Timed out starting the HTTPS viewer")
    except BaseException:
        # This handle refers to our own child, never a PID from a file.
        if proc.poll() is None:
            with suppress(OSError):
                proc.terminate()
            with suppress(subprocess.TimeoutExpired):
                proc.wait(5)
        raise


def _stop(root, status):
    instance = status["instance"]
    (root / f"stop-{instance}").touch()
    deadline = time.monotonic() + 10
    while _active(root):
        if time.monotonic() > deadline:
            raise RuntimeError("Viewer did not acknowledge shutdown")
        time.sleep(0.1)


@contextmanager
def _controller():
    root = _runtime()
    with _lock(root / "control.lock", wait=30) as acquired:
        if not acquired:
            raise RuntimeError("Another server command is still running")
        status = _state(root) if _active(root) else None
        if status is not None and status.get("phase") != "ready":
            raise RuntimeError("Viewer is still starting or stopping")
        yield root, status


def _options(settings):
    options = {
        name: getattr(settings, name)
        for name in ("tls", "host", "public_host", "port")
    }
    # Reuse only a worker reading this CLI's publication registry.
    options["data_dir"] = str(Path(config.SNEEZE_DATA_DIR).resolve())
    options["ffprobe"] = (
        executable(getattr(settings, "ffprobe", "ffprobe"), optional=True)
        or ""
    )
    for name in ("cert", "key"):
        path = getattr(settings, name)
        options[name] = (
            str(Path(path).expanduser().absolute()) if path else ""
        )
    return options


def _check_listener(status, options):
    if not status.get("bound") or status.get("config") != _fingerprint(
        options
    ):
        raise RuntimeError(
            "Running viewer has different settings or an incompatible "
            "version. Use --restart to reload the viewer."
        )
    try:
        _verify(status["bound"], SimpleNamespace(**options))
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise RuntimeError(
            "Viewer verification failed. Check TLS and --restart."
        ) from exc


@contextmanager
def publication(settings):
    """Exclude listener changes while making a generation visible."""
    with _controller() as (_, status):
        if status:
            _check_listener(status, _options(settings))
        yield


def control(action, settings, out):
    if action not in ("serve", "stop", "restart", "status"):
        raise ValueError("Invalid server action")
    with _controller() as (root, status):
        if status and action in ("stop", "restart"):
            _stop(root, status)
            status = None
        if action in ("serve", "restart"):
            options = _options(settings)
            if status:
                _check_listener(status, options)
            else:
                origin(settings)
                status = _start(
                    root,
                    options,
                    passphrase_file=settings.tls_passphrase_file,
                )
        if status:
            print(
                f"Media Viewer running (PID {status['pid']}) "
                f"at {status['url']}/",
                file=out,
                flush=True,
            )
            return status["url"]
        print("Media Viewer stopped.", file=out, flush=True)
        return None


if __name__ == "__main__":
    _worker()
