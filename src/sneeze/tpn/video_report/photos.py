"""macOS System Photo Library bridge and private, leased playback exports."""

import atexit
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from . import cloud, media
from .cloud import process_env

_SUPPORT = Path.home() / "Library/Application Support/Sneeze"
_CACHE = Path.home() / "Library/Caches/org.sneeze.video-report.photos"
_IDLE = 300
_LOCK = threading.RLock()
_SPACE = threading.Condition(_LOCK)
_reservations = {}


def _private(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (
        path.is_symlink()
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise OSError(
            f"Photos workspace must be private to its owner: {path}"
        )
    return path


@cache
def build():
    """Build on demand. Ordinary folder scans never require Xcode."""
    if sys.platform != "darwin":
        raise OSError("Apple Photos requires macOS 12 or later")
    import fcntl

    swift = Path(__file__).with_name("PhotosHelper.swift")
    plist = swift.with_suffix(".plist")
    tag = hashlib.sha256(swift.read_bytes() + plist.read_bytes()).hexdigest()
    base = _private(_SUPPORT / "Photos" / tag)
    app = base / "Sneeze Photos.app"
    binary = Path("Contents/MacOS/SneezePhotos")

    def run(*args):
        try:
            subprocess.run(
                args,
                env=process_env(),
                check=True,
                timeout=180,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )
        except (subprocess.SubprocessError, OSError) as error:
            raise OSError(
                "Could not build or verify the Photos helper. "
                "Check Xcode Command Line Tools."
            ) from error

    with (base / ".build").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not app.exists():
            with tempfile.TemporaryDirectory(dir=base) as temp:
                work = Path(temp) / app.name
                (work / binary).parent.mkdir(parents=True)
                shutil.copyfile(plist, work / "Contents/Info.plist")
                run(
                    "/usr/bin/swiftc",
                    "-swift-version",
                    "5",
                    "-target",
                    f"{platform.machine()}-apple-macosx12.0",
                    "-O",
                    swift,
                    "-o",
                    work / binary,
                    "-Xlinker",
                    "-sectcreate",
                    "-Xlinker",
                    "__TEXT",
                    "-Xlinker",
                    "__info_plist",
                    "-Xlinker",
                    plist,
                )
                run("/usr/bin/codesign", "--force", "--sign", "-", work)
                work.rename(app)
        run("/usr/bin/codesign", "--verify", "--strict", app)
    return app / binary


def _request(action, **fields):
    payload = json.dumps({"v": 1, "action": action, **fields}).encode()
    timeout = {"discover": 3600, "export": 1230, "authorize": 130}.get(
        action, 60
    )
    try:
        process = cloud.provider_run(
            [build()],
            payload=payload,
            timeout=timeout,
            check=True,
        )
        result = json.loads(process.stdout)
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("Apple Photos timed out") from error
    except (subprocess.CalledProcessError, ValueError) as error:
        raise OSError(
            "Photos helper failed. Check the Mac session."
        ) from error
    if not isinstance(result, dict) or result.get("v") != 1:
        raise OSError("Unsupported Photos helper response")
    if error := result.get("error"):
        if error.startswith("Allow Photos access"):
            raise PermissionError(error)
        raise OSError(error)
    return result


def discover():
    """Enumerate visible videos with all PhotoKit network access disabled."""
    for row in _request("discover")["rows"]:
        row.update(libraryId="system", source="Apple Photos", cloud="iCloud")
        row.setdefault("created", None)
        row.setdefault("modified", None)
        row.setdefault("size", None)
        row.setdefault("originalSize", None)
        if row["status"] == "online":
            row["notes"] = [
                "Some Photos media requires a download or could not be "
                "verified locally. Previews and metadata may be incomplete."
            ]
        yield row


def _versions(row):
    return ("current", "original") if row["edited"] else ("original",)


def _local(row, version):
    return row.get(version + "Local", row["status"] == "local")


def download_sizes(row):
    """Include only the versions that may require network access."""
    return [
        row.get(version + "Size")
        for version in _versions(row)
        if not _local(row, version)
    ]


def has_local_version(row):
    return any(_local(row, version) for version in _versions(row))


def require_access(*, prompt=False):
    """Check library access before creating or updating a scan checkpoint."""
    if prompt:
        _request("authorize")
    else:
        # Check permission and library availability without fetching media
        # or asking for fresh permission on an unrelated report action.
        _request("authorized", ids=[])


def authorized(ids: list[str], signatures=None, strict=False) -> set[str]:
    """Hide denied assets from readers. Writers must distinguish denial."""
    if not ids:
        return set()
    denial = None
    try:
        rows = _request("authorized", ids=ids)["rows"]
    except PermissionError as error:
        denial = error
        rows = []
    if not isinstance(rows, list):
        raise OSError("Invalid Photos authorization response")
    expected = set(ids)
    allowed = {
        r["photoId"]
        for r in rows
        if r["photoId"] in expected
        and (
            signatures is None
            or signatures.get(r["photoId"]) == r["signature"]
        )
    }
    actual = {r["photoId"]: tuple(r["signature"]) for r in rows}
    with _LOCK:
        for key, item in list(_leases.items()):
            if key[0] in expected and actual.get(key[0]) != key[1]:
                item.invalid = True
        _sweep()
    if strict and denial is not None:
        raise denial
    return allowed


def _check(row):
    ident = row["photoId"]
    if ident not in authorized([ident], {ident: row["signature"]}):
        raise PermissionError("Photos access lost or movie changed")


@dataclass
class _Lease:
    path: Path
    users: int = 0
    expires: float = 0
    invalid: bool = False


_leases = {}
_folder = None
_dir_fd = None
_timer = None


def _workspace():
    """Lease a private directory. Recover abandoned exports after a crash."""
    global _folder, _dir_fd
    if _folder is not None:
        return _folder
    import fcntl

    base = _private(_CACHE)
    with (base / ".lock").open("a") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        for old in base.glob("exports-*"):
            if not old.is_dir() or old.is_symlink():
                continue
            fd = os.open(old, os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                shutil.rmtree(old, ignore_errors=True)
            finally:
                os.close(fd)
        path = Path(tempfile.mkdtemp(dir=base, prefix="exports-"))
        _dir_fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
        fcntl.flock(_dir_fd, fcntl.LOCK_EX)
        _folder = path
        return path


def _sweep():
    global _timer
    with _LOCK:
        if _timer:
            _timer.cancel()
            _timer = None
        now = time.monotonic()
        for key, item in list(_leases.items()):
            if not item.users and (item.invalid or item.expires <= now):
                shutil.rmtree(item.path.parent, ignore_errors=True)
                del _leases[key]
        waiting = [
            item.expires for item in _leases.values() if not item.users
        ]
        if waiting:
            _timer = threading.Timer(max(0.1, min(waiting) - now), _sweep)
            _timer.daemon = True
            _timer.start()


@atexit.register
def cleanup():
    global _folder, _dir_fd
    with _LOCK:
        for item in _leases.values():
            item.invalid = True
        _sweep()
        if _folder is not None and not _leases and not _reservations:
            shutil.rmtree(_folder, ignore_errors=True)
            os.close(_dir_fd)
            _folder = _dir_fd = None


def _export(row, version, folder, download):
    """Use available disk space, releasing idle exports before a large job."""
    if version == "current" and row["edited"]:
        ext = ".mov"
    else:
        ext = Path(row["name"]).suffix.lower()
        if ext not in media.VIDEO_EXTENSIONS:
            ext = ".mov"
    path = folder / ("video" + ext)
    limit = shutil.disk_usage(folder).free
    known = row.get("originalSize") or 0
    if known > limit or limit == 0:
        with _LOCK:
            for item in _leases.values():
                if not item.users:
                    item.invalid = True
            _sweep()
            limit = shutil.disk_usage(folder).free
    if limit <= 0 or (version == "original" and known > limit):
        raise OSError("Not enough free space for temporary Photos media")
    response = _request(
        "export",
        photoId=row["photoId"],
        signature=row["signature"],
        version=version,
        destination=path.as_uri(),
        download=download,
        limit=limit,
    )
    if (
        not response.get("exported")
        or path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= limit
    ):
        raise OSError("Photos returned an invalid export")
    return path


@contextmanager
def open_media(row, version):
    """An explicit playback request authorizes this version's download."""
    if version not in {"current", "original"}:
        raise ValueError("Invalid Photos version")
    key = (row["photoId"], tuple(row["signature"]), version)
    with _LOCK:
        _check(row)
        _sweep()
        item = _leases.get(key)
        if item and item.invalid:
            raise PermissionError("This Photos export is no longer available")
        if item is None:
            temp = Path(tempfile.mkdtemp(dir=_workspace()))
            try:
                item = _Lease(_export(row, version, temp, True))
                _leases[key] = item
            except BaseException:
                shutil.rmtree(temp, ignore_errors=True)
                raise
        item.users += 1
    try:
        yield item.path
    finally:
        with _LOCK:
            item.users -= 1
            item.expires = time.monotonic() + _IDLE
            _sweep()


@contextmanager
def _scan_folder(row, version):
    """Reserve known space until this version's private export is gone."""
    ticket = object()
    needed = row.get(version + "Size") or 1
    with _SPACE:
        workspace = _workspace()
        # Wait before acquiring a worker slot. An earlier export may need
        # that very slot to finish processing and free the disk space.
        while _reservations:
            cloud.check_cancelled()
            available = shutil.disk_usage(workspace).free
            if available >= needed + sum(_reservations.values()):
                break
            _SPACE.wait(timeout=0.25)
        cloud.check_cancelled()
        _reservations[ticket] = needed
    try:
        with tempfile.TemporaryDirectory(dir=workspace) as temp:
            yield Path(temp)
    finally:
        with _SPACE:
            del _reservations[ticket]
            _SPACE.notify_all()


def _inspect(row, version, tools, download):
    with _scan_folder(row, version) as temp:
        if download:
            with cloud.work_slot(download=True):
                path = _export(row, version, temp, True)
        with cloud.work_slot():
            if not download:
                path = _export(row, version, temp, False)
            cloud.check_cancelled()
            video = media.inspect_video(path, tools, path.stat())
    if not video:
        raise OSError("Photos returned no video stream")
    # Keep resource metadata, omitting all paths and timestamps generated
    # solely by our temporary export.
    for key in (
        "path",
        "uri",
        "name",
        "signature",
        "fileCreated",
        "modified",
        "filesystem",
    ):
        video.pop(key, None)
    video.get("probe", {}).get("format", {}).pop("filename", None)
    video["extra"] = {
        key: value
        for key, value in video.get("extra", {}).items()
        if key.split(":")[-1] != "SourceFile"
        and not key.startswith(("System:", "File:File", "File:Directory"))
    }
    return _strip_temp_paths(video, path)


def _strip_temp_paths(value, path):
    """Drop private export references even in tool-specific nested fields."""
    prefix = str(path.parent)
    uri = path.parent.as_uri()

    def clean(item):
        if isinstance(item, dict):
            return {key: clean(val) for key, val in item.items()}
        if isinstance(item, list):
            return [clean(val) for val in item]
        if isinstance(item, str) and (prefix in item or uri in item):
            return None
        return item

    return clean(value)


def inspect(row, tools, allow_download: bool, *, previous=None):
    """Keep edits and originals separate even if one timeline fails."""
    result = dict(row)
    notes = []
    for version in _versions(row):
        cloud.check_cancelled()
        local = _local(row, version)
        if not local and not allow_download:
            # Never replace missing edited frames with the original.
            if previous and previous.get("signature") == row["signature"]:
                if version == "current":
                    result = previous | result
                    result["size"] = previous.get("size")
                    result.pop("md5", None)
                    result.pop("original", None)
                elif previous.get("original"):
                    result["original"] = dict(previous["original"])
                    result["original"].pop("md5", None)
                    result["originalSize"] = previous.get("originalSize")
            result["incomplete"] = True
            label = "Edit" if version == "current" else "Original"
            notes.append(f"{label} download skipped. Details may be cached.")
            continue
        try:
            reusable = (
                previous
                and version == "original"
                and row["edited"]
                and row.get("originalSignature")
                and previous.get("originalSignature")
                == row["originalSignature"]
                and previous.get("original", {}).get("md5")
            )
            if reusable:
                video = previous["original"]
            else:
                # Only versions that were online at the prompt get consent.
                video = _inspect(
                    row, version, tools, allow_download and not local
                )
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            result["incomplete"] = True
            if version == "current":
                notes.append("Edit unavailable. Select Original explicitly.")
            else:
                notes.append("Original video unavailable.")
            if isinstance(error, TimeoutError):
                notes.append("Photos timed out.")
            continue
        if version == "original":
            result["originalSize"] = video["size"]
            result["md5"] = video["md5"]
            if row["edited"]:
                result["original"] = video
                continue
        result.update(video)
        if version == "current":
            result.pop("md5", None)
        notes.extend(video.get("notes", []))
    cloud.check_cancelled()
    _check(row)
    result["notes"] = notes
    if not result.get("incomplete"):
        result["status"] = "local"
    return result


def main():
    actions = {"build", "status", "authorize"}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        raise SystemExit("Choose build, status or authorize.")
    action = sys.argv[1]
    try:
        print(build() if action == "build" else json.dumps(_request(action)))
    except OSError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
