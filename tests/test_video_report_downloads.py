"""File hydration and media extraction have independent concurrency limits."""

import io
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from sneeze.tpn.video_report import catalog, cloud, media, scan, settings


class Stage:
    """Hold each group until all permitted calls are inside the operation."""

    def __init__(self, limit):
        self.lock = threading.Lock()
        self.group = threading.Barrier(limit, timeout=10)
        self.active = self.peak = 0
        self.seen = set()

    @contextmanager
    def running(self, path):
        with self.lock:
            assert path not in self.seen
            self.seen.add(path)
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            # A timeout only breaks a deadlock if work is serialized.
            # Concurrency is measured by overlapping calls, not elapsed time.
            self.group.wait()
            yield
        except threading.BrokenBarrierError as exc:
            raise AssertionError(
                f"Expected {self.group.parties} concurrent calls, "
                f"observed {self.peak}"
            ) from exc
        finally:
            with self.lock:
                self.active -= 1


@pytest.mark.parametrize(
    "options, expected_downloads",
    [
        ({"jobs": 1}, 2),
        ({"jobs": 1, "download_jobs": 3}, 3),
        ({"jobs": 2, "download_jobs": 1}, 1),
    ],
)
def test_download_and_media_limits(
    tmp_path, monkeypatch, options, expected_downloads
):
    root = tmp_path.resolve() / "cloud"
    root.mkdir()
    # Six items give complete groups for every tested limit.
    paths = {root / f"{i}.mov" for i in range(6)}
    for path in paths:
        path.write_bytes(path.name.encode() * 1024)
    online = set(paths)
    state = threading.Lock()
    downloads = Stage(expected_downloads)
    processing = Stage(options["jobs"])

    def describe(path, info):
        with state:
            return "Cloud", "online" if path in online else "local"

    def hydrate(path):
        with downloads.running(path):
            assert path.is_file()
            with state:
                online.remove(path)

    def inspect(path, tools, info, **kwargs):
        with processing.running(path):
            assert describe(path, info)[1] == "local"
            return dict(md5=media.checksum(path), frames=[{"time": 0}])

    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(cloud, "describe", describe)
    monkeypatch.setattr(cloud, "hydrate", hydrate)
    monkeypatch.setattr(
        media.Tools, "find", lambda _: media.Tools("probe", "encode", None)
    )
    monkeypatch.setattr(media, "inspect_video", inspect)
    config = settings.Settings(cloud="download", discovery_jobs=1, **options)
    with catalog.writer(tmp_path / "Movies.html", create=True) as cat:
        roots = cat.begin([str(root)])
        assert not scan.scan(cat, roots, config, io.StringIO())
        rows = list(cat.rows(cat.pending))
    assert downloads.peak == expected_downloads
    assert processing.peak == options["jobs"]
    assert downloads.seen == processing.seen == paths
    assert not online
    assert {Path(r["path"]) for r in rows} == paths
    assert all(r["status"] == "local" and r["md5"] for r in rows)


def test_local_work_does_not_queue_behind_transfers(tmp_path, monkeypatch):
    folder = tmp_path.resolve() / "mixed"
    folder.mkdir()
    for name in ("a.mov", "b.mov", "z.mov"):
        (folder / name).touch()
    local = threading.Event()

    def describe(path, info):
        return "Cloud", "local" if path.name == "z.mov" else "online"

    def hydrate(path):
        assert local.wait(5), "Local media was blocked by queued downloads"
        raise OSError("Provider offline")

    def inspect(path, *args, **kwargs):
        assert path.name == "z.mov"
        local.set()
        return dict(md5="local", frames=[{"time": 0}])

    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(cloud, "describe", describe)
    monkeypatch.setattr(cloud, "hydrate", hydrate)
    monkeypatch.setattr(
        media.Tools, "find", lambda _: media.Tools("p", "f", None)
    )
    monkeypatch.setattr(media, "inspect_video", inspect)
    config = settings.Settings(
        cloud="download", discovery_jobs=1, jobs=1, download_jobs=1
    )
    with catalog.writer(tmp_path / "mixed.html", create=True) as cat:
        roots = cat.begin([str(folder)])
        issues = scan.scan(cat, roots, config, io.StringIO())
        rows = list(cat.rows(cat.pending))
    assert len(issues) == 2
    assert [r["status"] for r in rows] == ["error", "error", "local"]
