"""End-to-end CLI ownership, catalog recovery and cloud consent."""

import io
import sys

import pytest

from sneeze import config
from sneeze.tpn.video_report import (
    catalog,
    cloud,
    media,
    photos,
    registry,
    report,
    scan,
    settings,
)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SNEEZE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(settings, "SNEEZE_CONF_DIR", str(tmp_path / "conf"))
    monkeypatch.setattr(cloud, "describe", lambda *_: ("", "local"))
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(report.server, "control", lambda *_: "https://test")
    monkeypatch.setattr(
        media.Tools, "find", lambda _: media.Tools("ffprobe", "ffmpeg", None)
    )
    calls = []

    def fake(path, tools, info, **kwargs):
        calls.append(path)
        if path.read_bytes() == b"broken":
            raise ValueError("Bad header")
        return dict(
            signature=media.signature(info),
            md5=media.checksum(path),
            frames=[{"time": 0, "jpeg": "sample"}],
            extra={"tag": "</script><img src=x>"},
        )

    monkeypatch.setattr(media, "inspect_video", fake)

    def invoke(*inputs, **options):
        out = io.StringIO()
        options.setdefault("output", str(invoke.path))
        report.execute(list(inputs), options, out, out)
        return out.getvalue()

    invoke.path = tmp_path / "View #1.html"
    invoke.calls = calls
    invoke.read = lambda: catalog.published(invoke.path)
    return invoke


def clip(root, name="movie.mp4", data=b"short"):
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_bytes(data)
    return path


def test_overlaps_duplicates_moves_and_pruning(run, tmp_path, monkeypatch):
    a = clip(tmp_path / "Movies", "first #1.mp4")
    b = clip(tmp_path / "Movies", "second.mov")
    run(a.parent, a)
    first = run.read()
    assert len(first["rows"]) == len(run.calls) == 2
    assert all(r["duplicate"] for r in first["rows"])
    assert "</script><img" not in run.path.read_text(encoding="utf-8")
    assert "2 reused" in run(refresh=True)
    assert len(run.calls) == 2
    b.unlink()
    run(refresh=True)
    rows = run.read()["rows"]
    assert rows[1]["status"] == "missing" and rows[1]["frames"]
    assert rows[0]["moved"] == str(b)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    run(prune_missing=True)
    assert len(run.read()["rows"]) == 1
    assert a.is_file()


def test_amend_refresh_and_inaccessible_root(run, tmp_path):
    a = clip(tmp_path / "one")
    b = clip(tmp_path / "two", data=b"other")
    run(a.parent)
    a.write_bytes(b"changed")
    run(b, amend=True)
    assert run.calls == [a, b]
    run(refresh=True)
    assert run.calls == [a, b, a]
    a.parent.rename(tmp_path / "gone")
    run(refresh=True)
    assert run.read()["rows"][0]["status"] == "unavailable"
    assert "No confirmed" in run(prune_missing=True)
    (tmp_path / "gone").rename(a.parent)
    run(refresh=True)
    assert run.read()["rows"][0]["status"] == "local"
    run(force=True, refresh=True)
    assert len(run.calls) == 5


def test_catalog_recovers_publication_failure(run, tmp_path, monkeypatch):
    a = clip(tmp_path / "one")
    run(a)
    original = run.read()
    a.write_bytes(b"new version")
    with monkeypatch.context() as patch:

        def interrupted(*args):
            raise KeyboardInterrupt

        patch.setattr(catalog.Catalog, "publish", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run(refresh=True)
    assert run.read() == original
    assert "1 reused" in run(resume=True)
    assert len(run.calls) == 2
    assert run.read()["rows"][0]["md5"] == media.checksum(a)
    run.path.write_text("<script>broken</script>")
    assert "Rebuilding" in run(render=True)
    assert "broken</script>" not in run.path.read_text(encoding="utf-8")
    run.path.unlink()
    run(render=True)
    assert run.path.exists()
    assert len(run.calls) == 2


def test_no_serve_survives_interruption_and_unpublish(
    run, tmp_path, monkeypatch
):
    a = clip(tmp_path / "one")
    with monkeypatch.context() as patch:

        def fail(*args):
            raise KeyboardInterrupt

        patch.setattr(report, "save_report", fail)
        with pytest.raises(KeyboardInterrupt):
            run(a, no_serve=True)
    run(resume=True)
    assert run.read()["serverUrl"] is None
    rid = run.read()["id"]
    assert registry.locate(rid) is None
    run(publish=True)
    assert registry.locate(rid) == run.path
    run(unpublish=True)
    run(refresh=True)
    assert registry.locate(rid) is None
    assert run.path.exists()


def test_missing_and_corrupt_do_not_stop_scan(run, tmp_path):
    bad = clip(tmp_path / "videos", data=b"broken")
    clip(bad.parent, "other.mp4")
    assert "1 failed" in run(bad.parent)
    assert [r["status"] for r in run.read()["rows"]] == ["error", "local"]
    bad.write_bytes(b"fixed")
    assert "1 reused" in run(refresh=True)
    assert all(r["status"] == "local" for r in run.read()["rows"])


def test_cloud_prompt_and_eviction(run, tmp_path, monkeypatch):
    a = clip(tmp_path / "one")
    b = clip(a.parent, "also.mp4")
    online = {a, b}
    prompts = []
    monkeypatch.setattr(
        cloud,
        "describe",
        lambda p, _: ("Cloud", "online" if p in online else "local"),
    )
    monkeypatch.setattr(cloud, "hydrate", online.remove)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda q: prompts.append(q) or "n")
    run(a.parent)
    assert not run.calls and online == {a, b} and len(prompts) == 1
    assert all(r["status"] == "online" for r in run.read()["rows"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    run(refresh=True)
    assert not run.calls
    run(refresh=True, cloud="download")
    assert not online and len(run.calls) == 2
    online.add(b)
    run(refresh=True)
    assert len(run.calls) == 2
    row = next(r for r in run.read()["rows"] if r["name"] == b.name)
    assert row["status"] == "online" and row["frames"]


def test_cloud_identity_rechecked(run, tmp_path, monkeypatch):
    a = clip(tmp_path / "one")
    monkeypatch.setattr(cloud, "describe", lambda *_: ("Cloud", "online"))

    def replace(*_):
        a.write_bytes(b"replacement")
        return True

    monkeypatch.setattr(scan, "approve", replace)
    monkeypatch.setattr(cloud, "hydrate", lambda p: pytest.fail("download"))
    run(a)
    assert not run.calls and run.read()["rows"][0]["status"] == "error"


def test_removed_photo_not_published(run, tmp_path, monkeypatch):
    monkeypatch.setattr(photos, "authorized", lambda *args: set())
    with catalog.writer(run.path, create=True) as cat:
        cat.begin([])
        row = dict(photoId="id", signature=[1], status="online")
        cat.put("asset", row, [scan.PHOTOS])
        cat.publish(dict(id=cat.id, count=1), "test")
    assert run.read()["rows"] == []
    assert catalog.lookup(run.path, row["id"]) is None


def test_catalog_lock_and_independent_reports(run, tmp_path):
    a = clip(tmp_path / "one")
    run(a)
    with pytest.raises(ValueError, match="exists"):
        run(a)
    with catalog.writer(run.path):
        with pytest.raises(ValueError, match="Another scan"):
            run(refresh=True)
    run(a, output=None, reports_dir=str(tmp_path))
    run(a, output=None, reports_dir=str(tmp_path))
    assert len(registry.reports()) == 3


def test_options_and_settings(tmp_path, monkeypatch):
    cfg = tmp_path / "report.toml"
    cfg.write_text("jobs=1\nprobe_all=true\n")
    monkeypatch.setenv("SNE_VIDEO_REPORT_CONFIG", str(cfg))
    monkeypatch.setenv("SNE_VIDEO_REPORT_JOBS", "3")
    assert settings.settings({}).jobs == 3
    s = settings.settings(dict(jobs="4", no_probe_all=True))
    assert not s.probe_all and s.jobs == 4
    with pytest.raises(ValueError, match="loopback"):
        settings.settings(dict(no_tls=True))
    with pytest.raises(ValueError, match="explicitly"):
        monkeypatch.setenv("SNE_VIDEO_REPORT_CLOUD", "download")
        settings.settings({})
    with pytest.raises(ValueError, match="primary"):
        report.choose_action(dict(refresh=True, amend=True), False)
    with pytest.raises(ValueError, match="Select"):
        report.choose_action(dict(refresh=True), False)
    with pytest.raises(ValueError, match="requires"):
        report.choose_action(dict(force=True), True)


def test_media_numeric_and_dates():
    assert media.number("30000/1001") == pytest.approx(29.97, abs=0.001)
    assert media.number("0/0") is None
    assert media.created({}) == (None, None)
    assert media.created({"date": "2025-05-04T20:30:00+03:00"})[0].endswith(
        "+03:00"
    )
