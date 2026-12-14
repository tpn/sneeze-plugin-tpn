"""Inspect provider state before content access. Never change pin settings."""

import ctypes
import os
import plistlib
import stat
import subprocess
import sys
import threading
import time
from concurrent.futures import CancelledError
from contextlib import contextmanager, nullcontext, suppress
from functools import cache
from pathlib import Path
from xml.parsers.expat import ExpatError

from .settings import PREFIX

# WinNT.h and Darwin sys/stat.h. Some CPython builds omit these constants.
WINDOWS_ATTRIBUTES = {
    0x1000: "Offline",
    0x40000: "Recall on open",
    0x80000: "Pinned",
    0x100000: "Unpinned",
    0x400000: "Recall on data access",
}
SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)
_worker = threading.local()


def init_worker(cancel, downloads=None, processing=None):
    """Share cancellation and stage limits only within this scan."""
    _worker.cancel = cancel
    _worker.downloads = downloads
    _worker.processing = processing


@contextmanager
def work_slot(*, download=False):
    """Recheck cancellation after waiting for a transfer or media slot."""
    stage = "downloads" if download else "processing"
    with getattr(_worker, stage, None) or nullcontext():
        check_cancelled()
        yield


def check_cancelled():
    event = getattr(_worker, "cancel", None)
    if event is not None and event.is_set():
        raise CancelledError


def provider_run(args, *, timeout, payload=None, check=False):
    """Stop the active provider or media tool when a scan is cancelled."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if getattr(_worker, "cancel", None) is None:
        return subprocess.run(
            args,
            creationflags=flags,
            input=payload,
            stdin=None if payload is not None else subprocess.DEVNULL,
            env=process_env(),
            capture_output=True,
            timeout=timeout,
            check=check,
        )
    check_cancelled()
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        args,
        creationflags=flags,
        env=process_env(),
        stdin=subprocess.PIPE if payload is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        try:
            while True:
                check_cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(args, timeout)
                try:
                    out, err = proc.communicate(
                        payload, timeout=min(0.25, remaining)
                    )
                    break
                except subprocess.TimeoutExpired:
                    # communicate retains its input and partial output.
                    payload = None
        except BaseException:
            proc.kill()
            proc.communicate()
            raise
        result = subprocess.CompletedProcess(args, proc.returncode, out, err)
        if check:
            result.check_returncode()
        return result


def process_env():
    return {k: v for k, v in os.environ.items() if not k.startswith(PREFIX)}


def protect():
    """Prevent implicit APFS downloads, including in spawned media tools."""
    if sys.platform == "darwin":
        # sys/resource.h: VFS_MATERIALIZE_DATALESS_FILES, PROCESS, OFF.
        lib = ctypes.CDLL(None, use_errno=True)
        if lib.setiopolicy_np(3, 0, 1) != 0 or lib.getiopolicy_np(3, 0) != 1:
            raise OSError("Cannot disable automatic cloud downloads")


def logical_path(path: Path) -> Path:
    if (
        sys.platform == "darwin"
        and path.name.startswith(".")
        and path.name.endswith(".icloud")
        and len(path.name) > 8
    ):
        return path.with_name(path.name[1:-7])
    return path


def _win_name(path):
    for part in path.parts:
        name = part.casefold()
        if name == "onedrive" or name.startswith("onedrive - "):
            return "OneDrive"
        if name in {"iclouddrive", "icloud drive"}:
            return "iCloud Drive"
        if name in {"icloudphotos", "icloud photos"}:
            return "iCloud Photos (Windows copy)"
    return "Windows Cloud Files"


def _win_path(path):
    name = os.path.abspath(path)
    prefix = "\\\\?\\"
    if name.startswith(prefix) or len(name) < 248:
        return name
    if name.startswith("\\\\"):
        return prefix + "UNC\\" + name[2:]
    return prefix + name


def _win_find(path):
    """Read the directory entry. RECALL_ON_OPEN is absent from plain stat."""
    from ctypes import wintypes as w

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    find = k.FindFirstFileW
    find.argtypes = [w.LPCWSTR, ctypes.POINTER(w.WIN32_FIND_DATAW)]
    find.restype = w.HANDLE
    k.FindClose.argtypes = [w.HANDLE]
    data = w.WIN32_FIND_DATAW()
    handle = find(_win_path(path), ctypes.byref(data))
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    k.FindClose(handle)
    attrs = data.dwFileAttributes
    if not attrs & 0x400:
        return attrs, 0
    try:
        cf = ctypes.WinDLL("cldapi")
        state = cf.CfGetPlaceholderStateFromFindData
        state.argtypes = [ctypes.POINTER(w.WIN32_FIND_DATAW)]
        state.restype = w.DWORD
        return attrs, state(ctypes.byref(data))
    except (OSError, AttributeError):
        return attrs, 0xFFFFFFFF


def _win_status(path, info):
    try:
        attrs, state = _win_find(path)
    except OSError:
        return _win_name(path), "online"
    attrs |= getattr(info, "st_file_attributes", 0)
    # Offline, recall on open or data access, partial, or invalid state.
    if attrs & (0x1000 | 0x40000 | 0x400000) or state & 0x30:
        return _win_name(path), "online"
    # A cloud reparse tag with an inconsistent provider result is uncertain.
    tag = getattr(info, "st_reparse_tag", 0)
    if tag & 0xFFFF0FFF == 0x9000001A and not state & 1:
        return _win_name(path), "online"
    if state & 1 or attrs & (0x80000 | 0x100000):
        return _win_name(path), "local"
    return "", "local"


def _win_hydrate(path):
    """Run in a subprocess to bound a blocked synchronous provider call."""
    from ctypes import wintypes as w

    _, state = _win_find(path)
    if not state & 1 or state == 0xFFFFFFFF:
        raise OSError("Unsupported cloud provider")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    create = k.CreateFileW
    create.argtypes = [
        w.LPCWSTR,
        w.DWORD,
        w.DWORD,
        w.LPVOID,
        w.DWORD,
        w.DWORD,
        w.HANDLE,
    ]
    create.restype = w.HANDLE
    k.CloseHandle.argtypes = [w.HANDLE]
    cf = ctypes.WinDLL("cldapi").CfHydratePlaceholder
    cf.argtypes = [
        w.HANDLE,
        ctypes.c_int64,
        ctypes.c_int64,
        w.DWORD,
        w.LPVOID,
    ]
    cf.restype = ctypes.c_long
    # Read data and attributes, share all, open the existing reparse point.
    handle = create(_win_path(path), 0x81, 7, None, 3, 0x00200000, None)
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        result = cf(handle, 0, -1, 0, None)
        if result:
            code = result & 0xFFFFFFFF
            raise OSError(f"Cloud download failed (HRESULT {code:#x})")
    finally:
        k.CloseHandle(handle)


@cache
def _foundation():
    cf = ctypes.CDLL(
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    )
    ptr = ctypes.c_void_p
    create = cf.CFURLCreateFromFileSystemRepresentation
    create.argtypes = [ptr, ctypes.c_char_p, ctypes.c_long, ctypes.c_bool]
    create.restype = ptr
    get = cf.CFURLCopyResourcePropertyForKey
    get.argtypes = [ptr, ptr, ctypes.POINTER(ptr), ptr]
    get.restype = ctypes.c_bool
    cf.CFRelease.argtypes = [ptr]
    cf.CFRelease.restype = None
    cf.CFEqual.argtypes = [ptr, ptr]
    cf.CFEqual.restype = ctypes.c_bool
    return cf


def _mac_status(path):
    cf = _foundation()
    raw = os.fsencode(path.absolute())
    url = cf.CFURLCreateFromFileSystemRepresentation(None, raw, len(raw), 0)
    if not url:
        raise OSError("Invalid cloud item URL")

    def matches(key, expected):
        value = ctypes.c_void_p()
        const = ctypes.c_void_p.in_dll
        if not cf.CFURLCopyResourcePropertyForKey(
            url, const(cf, key), ctypes.byref(value), None
        ):
            return None
        # A successful read with no iCloud property is a regular file.
        if not value:
            return False
        try:
            return cf.CFEqual(value, const(cf, expected))
        finally:
            cf.CFRelease(value)

    try:
        managed = matches("kCFURLIsUbiquitousItemKey", "kCFBooleanTrue")
        if managed is False:
            return "", "local"
        if managed is None:
            return "File Provider", "online"
        key = "kCFURLUbiquitousItemDownloadingStatus"
        current = matches(key + "Key", key + "Current")
        return "iCloud Drive", "local" if current else "online"
    finally:
        cf.CFRelease(url)


def describe(path: Path, info: os.stat_result) -> tuple[str, str]:
    """Treat unknown provider states as online for the consent decision."""
    if sys.platform == "win32":
        return _win_status(path, info)
    if sys.platform == "darwin":
        if logical_path(path) != path:
            return "iCloud Drive", "online"
        provider, status = _mac_status(path)
        if info.st_flags & SF_DATALESS:
            return provider or "File Provider", "online"
        if not provider and "CloudStorage" in path.parts:
            provider = "File Provider"
        return provider, status
    return "", "local"


def _mac_request(path):
    script = """
    ObjC.import('Foundation')
    function run(argv) {
        const url = $.NSURL.fileURLWithPath(argv[0])
        const error = Ref()
        if (!$.NSFileManager.defaultManager
              .startDownloadingUbiquitousItemAtURLError(url, error)) {
            throw Error(ObjC.unwrap(error[0].localizedDescription))
        }
    }
    """
    provider_run(
        ["/usr/bin/osascript", "-l", "JavaScript", "-e", script, str(path)],
        check=True,
        timeout=30,
    )


def hydrate(path: Path):
    """Request only this approved item and verify it before extraction."""
    deadline = time.monotonic() + 300
    if sys.platform == "win32":
        result = provider_run(
            [
                sys.executable,
                "-c",
                "import sys; from sneeze.tpn.video_report.cloud import "
                "_win_hydrate; _win_hydrate(sys.argv[1])",
                str(path),
            ],
            timeout=300,
        )
        if result.returncode:
            raise OSError("Cloud download refused or unsupported")
    elif sys.platform == "darwin":
        # Called with the logical URL, including for legacy .icloud stubs.
        if _mac_status(path)[0] != "iCloud Drive":
            raise OSError("Download this item in its provider and retry")
        _mac_request(path)
    else:
        raise OSError("Unsupported cloud provider")
    while True:
        check_cancelled()
        try:
            if describe(path, path.stat())[1] == "local":
                return
        except FileNotFoundError:
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError("Cloud item did not become locally available")
        time.sleep(0.5)


@cache
def _mac_xattrs():
    """Bind Darwin's sys/xattr.h variants, absent from macOS CPython."""
    lib = ctypes.CDLL(None, use_errno=True)
    ptr, text = ctypes.c_void_p, ctypes.c_char_p
    size, opt = ctypes.c_size_t, ctypes.c_int
    lib.listxattr.argtypes = [text, ptr, size, opt]
    lib.getxattr.argtypes = [text, text, ptr, size, ctypes.c_uint32, opt]
    lib.listxattr.restype = lib.getxattr.restype = ctypes.c_ssize_t
    return lib


def _mac_xattr(path, name=None):
    lib = _mac_xattrs()
    raw = os.fsencode(path)

    def read(buffer, length):
        # XATTR_NOFOLLOW prevents following a replaced leaf.
        if name is None:
            return lib.listxattr(raw, buffer, length, 1)
        return lib.getxattr(raw, os.fsencode(name), buffer, length, 0, 1)

    size = read(None, 0)
    # Skip oversized metadata, unsupported filesystems and concurrent edits.
    if not 0 <= size <= 1024 * 1024:
        raise OSError("Extended attributes unavailable or too large")
    if not size:
        return b""
    buffer = ctypes.create_string_buffer(size)
    length = read(buffer, size)
    if not 0 <= length <= size:
        raise OSError("Extended attributes changed")
    return buffer.raw[:length]


def filesystem_metadata(path, info):
    fields = {}
    flags = getattr(info, "st_file_attributes", 0)
    if flags:
        fields["Windows attributes"] = hex(flags)
        cloud = [v for k, v in WINDOWS_ATTRIBUTES.items() if flags & k]
        if cloud:
            fields["Cloud attributes"] = cloud
    if tag := getattr(info, "st_reparse_tag", 0):
        fields["Reparse tag"] = hex(tag)
    if sys.platform == "darwin" or hasattr(os, "listxattr"):
        tag_key = "com.apple.metadata:_kMDItemUserTags"
        with suppress(OSError):
            if sys.platform == "darwin":
                names = _mac_xattr(path).split(b"\0")
                keys = [os.fsdecode(name) for name in names if name]
            else:
                keys = os.listxattr(path)
            fields["Extended attributes"] = sorted(keys)
        # Do not dump arbitrary xattr or alternate data stream contents.
        if tag_key not in fields.get("Extended attributes", []):
            return fields
        with suppress(
            OSError,
            ValueError,
            plistlib.InvalidFileException,
            ExpatError,
            # plistlib may raise these for malformed XML dates and values.
            AttributeError,
            TypeError,
            OverflowError,
            RecursionError,
        ):
            if sys.platform == "darwin":
                data = _mac_xattr(path, tag_key)
            else:
                data = os.getxattr(path, tag_key)
            names = plistlib.loads(data)
            if isinstance(names, list):
                fields["Finder tags"] = [
                    item.split("\n")[0]
                    for item in names
                    if isinstance(item, str)
                ]
    return fields
