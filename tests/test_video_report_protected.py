"""Protected passphrase inputs never require an interactive prompt."""

import subprocess
import sys
from pathlib import Path

import pytest

from sneeze.tpn.video_report import cloud, daemon, passphrases


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_armored_passphrase_uses_stdin(monkeypatch, tmp_path, encoding):
    path = tmp_path / "viewer.asc"
    raw = b"-----BEGIN PGP MESSAGE-----\nfixture"
    path.write_bytes(("\r\n" + raw.decode("ascii")).encode(encoding))
    monkeypatch.setattr(passphrases, "executable", lambda name: name)

    def run(args, **kwargs):
        assert args[0] == "gpg" and "--batch" in args and "--no-tty" in args
        assert args[args.index("--pinentry-mode") + 1] == "error"
        assert args[args.index("--max-output") + 1] == "8192"
        assert str(path) not in args and kwargs["payload"] == raw
        assert kwargs["check"] and kwargs["timeout"] > 0
        return subprocess.CompletedProcess(args, 0, b" test secret \n")

    monkeypatch.setattr(cloud, "provider_run", run)
    assert daemon._file_passphrase(path) == " test secret "


def test_gpg_error_does_not_echo_output(monkeypatch, tmp_path):
    path = tmp_path / "viewer.asc"
    path.write_bytes(b"-----BEGIN PGP MESSAGE-----\nfixture")
    monkeypatch.setattr(passphrases, "executable", lambda name: name)

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1, "test secret", output=b"test secret", stderr=b"test secret"
        )

    monkeypatch.setattr(cloud, "provider_run", fail)
    with pytest.raises(ValueError, match="GPG") as error:
        daemon._file_passphrase(path)
    assert "test secret" not in str(error.value)


def test_dpapi_wrapped_value_keeps_spaces(monkeypatch):
    def decrypt(text):
        assert text == "encoded"
        return "  value  "

    monkeypatch.setattr(passphrases, "_dpapi", decrypt)
    value = "encoded\r\n".encode("utf-16")
    assert passphrases.decode(Path("viewer.dpapi"), value) == "  value  "
    monkeypatch.setattr(passphrases, "_dpapi", lambda _: "one\ntwo")
    with pytest.raises(ValueError, match="nonempty line"):
        passphrases.decode(Path("viewer.dpapi"), value)


def test_bad_dpapi_never_treated_as_plaintext():
    error = "DPAPI" if sys.platform == "win32" else "Windows"
    with pytest.raises(ValueError, match=error):
        passphrases.decode(Path("viewer.dpapi"), b"invalid")
