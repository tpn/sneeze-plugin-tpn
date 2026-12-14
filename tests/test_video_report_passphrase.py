"""TLS file input stays in the interactive controller."""

import pytest

from sneeze.tpn.video_report import daemon, settings


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
@pytest.mark.parametrize("newline", ["", "\n", "\r\n"])
def test_passphrase_preserves_whitespace(tmp_path, encoding, newline):
    path = tmp_path / "key password"
    value = "  synthetic\t\u2603  "
    path.write_bytes((value + newline).encode(encoding))
    assert daemon._file_passphrase(str(path)) == value


@pytest.mark.parametrize(
    "raw",
    [b"", b"\r\n", b"test\nmore", b"test\x00", b"test\xff", b"x" * 8193],
)
def test_passphrase_file_rejects_invalid_input(tmp_path, raw):
    path = tmp_path / "password"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="TLS passphrase file") as raised:
        daemon._file_passphrase(str(path))
    assert "test" not in str(raised.value)


def test_passphrase_file_precedence_and_worker_privacy(tmp_path, monkeypatch):
    toml = tmp_path / "video-report.toml"
    toml.write_text('tls_passphrase_file = "from-toml"\n')
    args = {"config": str(toml)}
    key = "SNE_VIDEO_REPORT_TLS_PASSPHRASE_FILE"
    monkeypatch.delenv(key, raising=False)
    assert settings.settings(args).tls_passphrase_file == "from-toml"
    monkeypatch.setenv(key, "from-env")
    assert settings.settings(args).tls_passphrase_file == "from-env"
    args["tls_passphrase_file"] = "from-cli"
    configured = settings.settings(args)
    assert configured.tls_passphrase_file == "from-cli"
    assert "tls_passphrase_file" not in daemon._options(configured)
    assert key not in daemon.cloud.process_env()
