"""Exercise real spawned discovery workers against synthetic files."""

import builtins
import io
import multiprocessing
import os
import signal
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pytest

from sneeze.tpn.video_report import cloud, media, scan, settings
from sneeze.tpn.video_report.progress import Progress


def _forbid_content(patch, root):
    def guarded(open_file):
        def check(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(file)).absolute()
                if path.is_relative_to(root):
                    raise AssertionError(f"Discovery opened {path.name}")
            return open_file(file, *args, **kwargs)

        return check

    def forbidden(*args, **kwargs):
        raise AssertionError("Discovery must not hydrate or probe media")

    describe = cloud.describe

    def checked_describe(path, info):
        assert not path.name.startswith("._"), "Sidecar metadata requested"
        return describe(path, info)

    for module in (builtins, io, os):
        patch.setattr(module, "open", guarded(module.open))
    patch.setattr(cloud, "describe", checked_describe)
    patch.setattr(cloud, "hydrate", forbidden)
    patch.setattr(media, "run", forbidden)


def _protect_worker(root, markers):
    # Spawn imports this module afresh. Parent monkeypatches do not carry
    # over, so guard media reads in each actual worker as well.
    scan._init_discovery_worker()
    assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    patch = pytest.MonkeyPatch()
    _forbid_content(patch, root)
    describe = cloud.describe
    marker = markers / str(os.getpid())

    def record(path, info):
        if not marker.exists():
            marker.write_text(multiprocessing.get_start_method())
        return describe(path, info)

    patch.setattr(cloud, "describe", record)


def test_parallel_discovery_matches_serial(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "Video samples"
    nested = root / "nested"
    overlap = nested / "group"
    shared = overlap / "shared.webm"
    known = root / "unusual.other"
    ignored = root / "skip.txt"
    hidden = root / "Hidden.photoslibrary" / "Originals" / "private.mov"
    output = root / "Review.html"
    database = output.with_suffix(".sqlite3")
    sidecars = [
        root / "._Movie.mp4",
        nested / "._extensionless",
        overlap / "._known.other",
    ]
    flat = [root / f"clip {i:03d}.MP4" for i in range(135)]
    expected = [
        *flat,
        known,
        root / ".movie.mp4",
        root / "no-extension",
        nested / "one.mov",
        nested / "._folder" / "real.mov",
        shared,
    ]
    for path in (*expected, *sidecars, ignored, output, database, hidden):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic data")
    roots = {
        str(root): "directory",
        str(overlap): "directory",
        str(shared): "file",
    }
    # Prior indexing must not override the sidecar or output exclusions.
    indexed = {
        scan.identity(path) for path in (known, output, database, *sidecars)
    }
    markers = tmp_path / "workers"
    markers.mkdir()

    def pool(**kwargs):
        assert kwargs["max_workers"] == 3
        assert kwargs["mp_context"].get_start_method() == "spawn"
        assert kwargs["initializer"] is scan._init_discovery_worker
        kwargs["initializer"] = partial(_protect_worker, root, markers)
        return ProcessPoolExecutor(**kwargs)

    monkeypatch.setattr(scan, "ProcessPoolExecutor", pool)
    _forbid_content(monkeypatch, root)

    def discover(jobs):
        # A real Progress contains threading primitives. Sending it to
        # workers instead of updating it in the parent would fail to pickle.
        progress = Progress(io.StringIO())
        issues = []
        result = scan.discover(
            list(roots),
            output,
            False,
            issues,
            known=indexed,
            root_types=roots,
            progress=progress,
            discovery_jobs=jobs,
        )
        assert not issues
        assert set(result) == {scan.identity(p) for p in expected}
        assert progress.candidates == len(expected)
        # Count skip.txt and the output pair, plus two repeat visits to
        # shared.webm. Sidecars never contribute to either progress count.
        assert progress.files == len(expected) + 5
        assert progress.folders == 5
        return result

    serial = discover(1)
    assert not list(markers.iterdir())
    parallel = discover(3)
    workers = list(markers.iterdir())
    assert workers
    assert all(int(p.name) != os.getpid() for p in workers)
    assert all(p.read_text() == "spawn" for p in workers)
    assert list(parallel) == list(serial)
    assert parallel == serial
    assert parallel[scan.identity(shared)]["members"] == set(roots)
    assert parallel[scan.identity(shared)]["explicit"]
    assert parallel[scan.identity(shared)]["row"]["source"] == str(root)
    assert parallel[scan.identity(known)]["members"] == {str(root)}
    assert not parallel[scan.identity(known)]["explicit"]


def test_discovery_job_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SNEEZE_CONF_DIR", str(tmp_path))
    monkeypatch.delenv("SNE_VIDEO_REPORT_CONFIG", raising=False)
    monkeypatch.delenv("SNE_VIDEO_REPORT_DISCOVERY_JOBS", raising=False)
    assert settings.settings({}).discovery_jobs == 4
    for count in (1, 32):
        assert (
            settings.settings({"discovery_jobs": str(count)}).discovery_jobs
            == count
        )
    for count in (0, 33):
        with pytest.raises(ValueError, match="discovery-jobs"):
            settings.settings({"discovery_jobs": str(count)})


@pytest.mark.parametrize("failure", ["construct", "submit"])
def test_unavailable_workers_stop_before_publication(
    tmp_path, monkeypatch, failure
):
    class Unavailable:
        def __init__(self, **kwargs):
            if failure == "construct":
                raise PermissionError("no semaphores")

        def submit(self, *args):
            raise OSError("process limit")

        def shutdown(self, **kwargs):
            pass

    root = tmp_path.resolve()
    for name in ("a", "b"):
        (root / name).mkdir()
    monkeypatch.setattr(scan, "ProcessPoolExecutor", Unavailable)
    with pytest.raises(RuntimeError, match="--resume.*--discovery-jobs 1"):
        scan.discover(
            [str(root)], root / "out.html", False, [], discovery_jobs=2
        )
