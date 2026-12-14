"""Noninteractive decryption for encrypted viewer passphrase files."""

import ctypes
import subprocess
import sys

from . import cloud
from .settings import executable


def _gpg(raw):
    """Use the local GPG agent. Never launch a graphical pinentry."""
    try:
        process = cloud.provider_run(
            [
                executable("gpg"),
                "--no-options",
                "--batch",
                "--no-tty",
                "--pinentry-mode",
                "error",
                "--no-auto-key-retrieve",
                "--max-output",
                "8192",
                "--decrypt",
            ],
            payload=raw,
            timeout=10,
            check=True,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ValueError(
            "Cannot unlock the TLS passphrase with GPG. Check the local "
            "key and agent or supply a different --tls-passphrase-file."
        ) from None
    return process.stdout


def _dpapi(text):
    """Read a current-user PowerShell ConvertFrom-SecureString value."""
    if sys.platform != "win32":
        raise ValueError("A DPAPI passphrase file requires Windows")
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD),
            ("data", ctypes.POINTER(ctypes.c_ubyte)),
        ]

    try:
        data = bytes.fromhex(text)
    except ValueError:
        raise ValueError("Invalid DPAPI passphrase file") from None
    if not data:
        raise ValueError("Empty DPAPI passphrase file")
    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = Blob(len(data), buffer)
    result = Blob()
    # CRYPTPROTECT_UI_FORBIDDEN. Neither service nor CLI may prompt here.
    if not ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)
    ):
        raise ValueError(
            "Cannot decrypt the TLS passphrase. Recreate the DPAPI file "
            "on this computer as the current Windows user."
        )
    try:
        return ctypes.string_at(result.data, result.size).decode("utf-16-le")
    except UnicodeError:
        raise ValueError("Invalid DPAPI passphrase encoding") from None
    finally:
        ctypes.memset(result.data, 0, result.size)
        ctypes.windll.kernel32.LocalFree(result.data)


def _text(raw):
    if len(raw) > 8192:
        raise ValueError("TLS passphrase file exceeds 8 KiB")
    encoding = (
        "utf-16"
        if raw.startswith((b"\xff\xfe", b"\xfe\xff"))
        else "utf-8-sig"
    )
    try:
        return raw.decode(encoding)
    except UnicodeError:
        raise ValueError(
            "TLS passphrase file must use UTF-8 or BOM-marked UTF-16"
        ) from None


def decode(path, raw):
    """Detect armor after handling BOMs from PowerShell redirection."""
    text = _text(raw)
    armor = text.lstrip()
    if armor.startswith("-----BEGIN PGP MESSAGE-----"):
        text = _text(_gpg(armor.encode("utf-8")))
    text = text.removesuffix("\n").removesuffix("\r")
    if path.suffix.lower() == ".dpapi":
        text = _dpapi(text)
    if not text or any(c in text for c in "\r\n\0"):
        raise ValueError("TLS passphrase file must contain one nonempty line")
    return text
