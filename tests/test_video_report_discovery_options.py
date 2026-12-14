"""Discovery, downloads and media processing have independent job limits."""

from unittest.mock import Mock

import pytest
from sneeze.cli import CommandLine

from sneeze.tpn.video_report import report, settings
from sneeze.tpn.video_report.commands import VideoReport


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SNEEZE_CONF_DIR", str(tmp_path))
    for key in (*vars(settings.Settings()), "config"):
        monkeypatch.delenv(settings.PREFIX + key.upper(), raising=False)
    monkeypatch.setenv("SNE_VIDEO_REPORT_PUBLIC_HOST", "viewer.test")
    return tmp_path / "video-report.toml"


@pytest.fixture
def read(config, monkeypatch):
    # Exercise Sneeze's parser without starting a scan or a listener.
    execute = Mock()
    monkeypatch.setattr(report, "execute", execute)

    def resolve(*args):
        CommandLine("sne", VideoReport, Mock()).run([*args, "Movies"])
        return settings.settings(execute.call_args.args[1])

    return resolve


def test_discovery_options_precedence(config, monkeypatch, read):
    def counts(*args):
        resolved = read(*args)
        return resolved.discovery_jobs, resolved.jobs

    assert counts() == (4, 2)
    config.write_text("discovery_jobs = 1\njobs = 3\n", encoding="utf-8")
    assert counts() == (1, 3)
    monkeypatch.setenv("SNE_VIDEO_REPORT_DISCOVERY_JOBS", "6")
    assert counts("--jobs", "7") == (6, 7)
    assert counts("--discovery-jobs", "32") == (32, 3)
    assert counts("-j", "8", "--discovery-jobs", "2") == (2, 8)


def test_download_options_precedence(config, monkeypatch, read):
    assert read().download_jobs == 2
    config.write_text("download_jobs = 1\n", encoding="utf-8")
    assert read().download_jobs == 1
    monkeypatch.setenv("SNE_VIDEO_REPORT_DOWNLOAD_JOBS", "7")
    assert read().download_jobs == 7
    s = read("-j", "3", "--discovery-jobs", "4", "--download-jobs", "32")
    assert (s.jobs, s.discovery_jobs, s.download_jobs) == (3, 4, 32)
    assert s.cloud == "ask"


@pytest.mark.parametrize("kind", ["discovery", "download"])
@pytest.mark.parametrize("value", ["0", "33", "-1", "2.5", "many"])
def test_invalid_worker_limit(read, monkeypatch, kind, value):
    with pytest.raises(ValueError, match=kind + "[-_]jobs"):
        read(f"--{kind}-jobs={value}")
    monkeypatch.setenv(f"SNE_VIDEO_REPORT_{kind.upper()}_JOBS", value)
    with pytest.raises(ValueError, match=kind + "[-_]jobs"):
        read()


@pytest.mark.parametrize("name", ["discovery_jobs", "download_jobs"])
def test_invalid_toml_worker_limit(config, name):
    config.write_text(f"{name} = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        settings.settings({})
