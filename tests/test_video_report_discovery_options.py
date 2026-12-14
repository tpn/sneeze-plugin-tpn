"""Directory traversal and media processing have independent job limits."""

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


def test_discovery_options_precedence(config, monkeypatch):
    def read(*args):
        # Exercise Sneeze's parser without starting a scan or a listener.
        execute = Mock()
        monkeypatch.setattr(report, "execute", execute)
        CommandLine("sne", VideoReport, Mock()).run([*args, "Movies"])
        options = execute.call_args.args[1]
        resolved = settings.settings(options)
        return resolved.discovery_jobs, resolved.jobs

    assert read() == (4, 2)
    config.write_text("discovery_jobs = 1\njobs = 3\n", encoding="utf-8")
    assert read() == (1, 3)
    monkeypatch.setenv("SNE_VIDEO_REPORT_DISCOVERY_JOBS", "6")
    assert read("--jobs", "7") == (6, 7)
    assert read("--discovery-jobs", "32") == (32, 3)
    assert read("-j", "8", "--discovery-jobs", "2") == (2, 8)


@pytest.mark.parametrize("value", ["0", "33", "-1", "2.5", "many"])
def test_invalid_discovery_jobs(config, monkeypatch, value):
    with pytest.raises(ValueError, match="discovery[-_]jobs"):
        settings.settings({"discovery_jobs": value})
    monkeypatch.setenv("SNE_VIDEO_REPORT_DISCOVERY_JOBS", value)
    with pytest.raises(ValueError, match="discovery[-_]jobs"):
        settings.settings({})


def test_invalid_toml_discovery_jobs(config):
    config.write_text("discovery_jobs = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="discovery_jobs"):
        settings.settings({})
