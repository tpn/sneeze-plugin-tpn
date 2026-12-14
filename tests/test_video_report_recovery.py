"""Recover the first HTML publication across successive interruptions."""

import io
from itertools import count
from pathlib import Path

import pytest

from sneeze import config
from sneeze.tpn.video_report import catalog, cloud, registry, report
from sneeze.tpn.video_report.settings import Settings


def _interrupt(*_):
    raise KeyboardInterrupt


@pytest.fixture
def interrupted(tmp_path, monkeypatch):
    output = tmp_path.resolve() / "Movies.html"
    source = output.with_name("sample.mov")
    source.write_bytes(b"synthetic")
    options = dict(output=str(output), no_serve=True)
    log = io.StringIO()
    monkeypatch.setattr(config, "SNEEZE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(report, "settings", lambda _: Settings())
    ticks = count()
    monkeypatch.setattr(
        catalog, "now", lambda: f"2030-01-01T00:00:{next(ticks):02d}+00:00"
    )

    def scan(cat, roots, *args, **kwargs):
        if not cat.index():
            cat.put("movie", dict(name=source.name, status="local"), roots)
        return []

    monkeypatch.setattr(report, "scan", scan)
    # First attempt installed the HTML, then stopped before SQLite commit.
    with monkeypatch.context() as patch:
        patch.setattr(catalog.Catalog, "publish", _interrupt)
        with pytest.raises(KeyboardInterrupt):
            report.execute([source], options, log, log)
    assert output.is_file()
    assert not registry.reports()

    def resume():
        report.execute([], dict(options, resume=True), log, log)

    return output, resume


def _interrupt_replace(monkeypatch, output, resume, *, after):
    replace = Path.replace
    staged = []

    def stop(temp, target):
        if target != output:
            return replace(temp, target)
        staged.append(temp.read_bytes())
        if after:
            replace(temp, target)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stop)
        with pytest.raises(KeyboardInterrupt):
            resume()
    return staged[0]


def _reject(output, resume, other):
    database = catalog.database(output)
    before = database.read_bytes()
    output.write_bytes(other)
    with pytest.raises(ValueError, match="unfinished scan"):
        resume()
    assert output.read_bytes() == other
    assert database.read_bytes() == before


@pytest.mark.parametrize("after", [False, True])
def test_resume_interrupted_on_either_side_of_rename(
    interrupted, monkeypatch, after
):
    output, resume = interrupted
    first = output.read_bytes()
    staged = _interrupt_replace(monkeypatch, output, resume, after=after)
    assert first != staged
    installed = staged if after else first
    assert output.read_bytes() == installed
    _reject(output, resume, b"unrelated HTML")
    output.write_bytes(installed)
    resume()
    with catalog.writer(output) as cat:
        assert cat.pending is None
        assert cat.matches_snapshot()
        assert "previousDigest" not in cat.header()
        assert cat.header()["count"] == 1
    assert not registry.reports()[0]["published"]


def test_retry_keeps_only_the_verified_file_and_latest_candidate(
    interrupted, monkeypatch
):
    output, resume = interrupted
    first = output.read_bytes()
    unused = _interrupt_replace(monkeypatch, output, resume, after=False)
    _interrupt_replace(monkeypatch, output, resume, after=False)
    assert output.read_bytes() == first
    _reject(output, resume, unused)
    output.write_bytes(first)
    with monkeypatch.context() as patch:
        patch.setattr(catalog.Catalog, "publish", _interrupt)
        with pytest.raises(KeyboardInterrupt):
            resume()
    installed = output.read_bytes()
    assert installed != first
    # Once replacement completes, the earlier snapshot is no longer valid.
    _reject(output, resume, first)
    output.write_bytes(installed)
    resume()
    assert catalog.published(output)["count"] == 1
