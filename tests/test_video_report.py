"""End-to-end CLI ownership, catalog recovery and cloud consent."""

import io
import shutil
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
    monkeypatch.setattr(config, "SNEEZE_RUN_DIR", catalog.SNEEZE_RUN_DIR)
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
        # These provider mocks only exist in the test process.
        options.setdefault("discovery_jobs", 1)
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


def test_finder_sidecars_ignored_even_when_supplied(run, tmp_path):
    folder = tmp_path / "Movies"
    movie = clip(folder)
    sidecar = clip(folder, "._movie.mp4")
    clip(folder, "._notes")
    log = run(folder, sidecar, probe_all=True)
    assert "Skipped 1 Finder metadata file" in log
    assert run.calls == [movie]
    assert run.read()["roots"] == [str(folder)]
    assert [r["name"] for r in run.read()["rows"]] == [movie.name]
    assert sidecar.read_bytes() == b"short"


@pytest.mark.parametrize("action", ["refresh", "render", "publish"])
def test_old_finder_rows_disappear_without_processing(
    run, tmp_path, monkeypatch, action
):
    folder = tmp_path / "Movies"
    movie = clip(folder)
    sidecar = clip(folder, "._movie.mp4")
    with monkeypatch.context() as old:
        old.setattr(scan, "finder_sidecar", lambda _: False)
        run(folder)
    assert len(run.calls) == 2
    assert all(r["duplicate"] for r in run.read()["rows"])
    run.calls.clear()
    run(**{action: True})
    assert not run.calls
    (row,) = run.read()["rows"]
    assert row["name"] == movie.name and not row.get("duplicate")
    assert sidecar.read_bytes() == b"short"


def test_only_finder_inputs_never_create_or_republish(run, tmp_path):
    folder = tmp_path / "Videos"
    sidecar = clip(folder, "._movie.mov")
    with pytest.raises(ValueError, match="Only Finder"):
        run(sidecar)
    assert not run.path.exists()
    assert not catalog.database(run.path).exists()
    assert not registry.reports()

    run(clip(folder))
    before = run.path.read_bytes()
    with pytest.raises(ValueError, match="Only Finder"):
        run(sidecar, amend=True)
    assert run.path.read_bytes() == before
    assert len(run.calls) == 1


def test_icloud_uses_logical_finder_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert not scan.finder_sidecar(tmp_path / "._draft.mov.icloud")
    assert scan.finder_sidecar(tmp_path / ".._draft.mov.icloud")


@pytest.mark.parametrize("stub_first", [True, False])
def test_icloud_prefers_real_entry_when_stub_remains(
    tmp_path, monkeypatch, stub_first
):
    movie = clip(tmp_path, "_clip.mov")
    stub = clip(tmp_path, "._clip.mov.icloud")
    monkeypatch.setattr(sys, "platform", "darwin")
    # Simulate an empty attribute list without calling the host libc as Darwin.
    monkeypatch.setattr(cloud, "_mac_xattr", lambda path, name=None: b"")
    monkeypatch.setattr(
        cloud,
        "describe",
        lambda p, _: ("iCloud", "online" if p == stub else "local"),
    )
    paths = [stub, movie] if stub_first else [movie, stub]
    roots = list(map(str, paths))
    issues = []
    found = scan.discover(roots, tmp_path / "out.html", False, issues)
    assert not issues
    (item,) = found.values()
    assert item["members"] == set(roots)
    assert item["row"]["status"] == "local"
    assert item["row"]["size"] == movie.stat().st_size


def test_ignored_movie_keeps_its_cached_payload(run, tmp_path, monkeypatch):
    movie = clip(tmp_path / "Videos", "._interview.mp4")
    with monkeypatch.context() as old:
        old.setattr(scan, "finder_sidecar", lambda _: False)
        run(movie.parent)
    (before,) = run.read()["rows"]
    movie.unlink()
    for action in ("render", "publish", "refresh"):
        run(**{action: True})
        assert run.read()["rows"] == []
        assert run.read()["count"] == 0
        assert catalog.lookup(run.path, before["id"]) is None
        with catalog.writer(run.path) as cat:
            ref = cat.db.execute(
                "SELECT * FROM entries WHERE generation=? AND id=?",
                (cat.active, before["id"]),
            ).fetchone()
            assert ref["status"] == "ignored"
            assert cat.load(ref) == before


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


@pytest.mark.parametrize("action", ["refresh", "prune_missing"])
def test_publish_cannot_take_over_an_interrupted_operation(
    run, tmp_path, monkeypatch, action
):
    movie = clip(tmp_path / "Movies")
    run(movie.parent, no_serve=True)
    if action == "prune_missing":
        movie.unlink()
        run(refresh=True)
        assert run.read()["rows"][0]["status"] == "missing"
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr("builtins.input", lambda _: "yes")

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if action == "prune_missing":
            patch.setattr(catalog.Catalog, "remove", interrupt)
        else:
            patch.setattr(report, "scan", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(**{action: True})
    with catalog.writer(run.path) as cat:
        # Neither operation had a chance to change the copied rows.
        assert cat.pending is not None
        assert list(cat.rows(cat.pending)) == list(cat.rows(cat.active))
    database = catalog.database(run.path)
    before = database.read_bytes(), run.path.read_bytes()
    with pytest.raises(ValueError, match="(?s)--resume.*--publish"):
        run(publish=True)
    assert before == (database.read_bytes(), run.path.read_bytes())
    assert not registry.reports()[0]["published"]


@pytest.mark.parametrize("first", ["restart", "resume"])
def test_publish_recovery_actions_must_be_run_in_order(first):
    options = {first: True, "publish": True, "output": "My videos.html"}
    with pytest.raises(ValueError, match=f"(?s)--{first}.*--publish"):
        report.choose_action(options, False)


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


@pytest.mark.parametrize("after_rename", [False, True])
def test_first_resume_checks_existing_html(
    run, tmp_path, monkeypatch, after_rename
):
    movie = clip(tmp_path / "Movies")

    def interrupt(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if after_rename:
            patch.setattr(catalog.Catalog, "publish", interrupt)
        else:
            patch.setattr(report, "save_report", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(movie)
    original = run.path.read_bytes() if after_rename else None
    database = catalog.database(run.path)
    before = database.read_bytes()
    run.path.write_bytes(b"unrelated HTML")
    with pytest.raises(ValueError, match="unfinished scan"):
        run(resume=True)
    assert run.path.read_bytes() == b"unrelated HTML"
    assert database.read_bytes() == before
    assert not registry.reports()
    if original is None:
        run.path.unlink()
    else:
        run.path.write_bytes(original)
    run(resume=True)
    assert run.read()["count"] == 1
    assert len(run.calls) == 1


@pytest.mark.parametrize(
    "stage,withdraw_old,private",
    [
        ("save_report", False, True),
        ("publish", True, False),
        ("register", False, False),
        ("register", True, True),
    ],
)
def test_resume_replacement_with_stale_registration(
    run, tmp_path, monkeypatch, stage, withdraw_old, private
):
    run(clip(tmp_path / "original"))
    old = run.read()["id"]
    if withdraw_old:
        run(unpublish=True)
    run.path.unlink()
    catalog.database(run.path).unlink()

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    owner = {
        "save_report": report,
        "publish": catalog.Catalog,
        "register": registry,
    }[stage]
    with monkeypatch.context() as patch:
        patch.setattr(owner, stage, interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(clip(tmp_path / "replacement"), no_serve=private)
    assert registry.reports()[0]["id"] == old
    if stage == "register":
        # A committed replacement must still prove ownership of the HTML.
        saved = run.path.read_bytes()
        run.path.write_bytes(b"unrelated")
        with pytest.raises(ValueError, match="verify replacement"):
            run(resume=True)
        assert run.path.read_bytes() == b"unrelated"
        run.path.write_bytes(saved)

    run(resume=True)
    new = run.read()
    assert new["id"] != old
    assert registry.locate(old) is None
    assert new["roots"] == [str(tmp_path / "replacement" / "movie.mp4")]
    assert len(run.calls) == 2
    if private or stage == "register":
        assert new["serverUrl"] is None
        assert registry.locate(new["id"]) is None
        run(publish=True)
    assert registry.locate(new["id"]) == run.path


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


def test_preflight_output_before_mutating_catalog(run, tmp_path, monkeypatch):
    run(clip(tmp_path / "one"))
    database = catalog.database(run.path)
    before = database.read_bytes()
    copy = tmp_path / "copy" / run.path.name
    copy.parent.mkdir()
    shutil.copyfile(database, catalog.database(copy))
    copy.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="another catalog"):
        run(render=True, output=str(copy))
    with pytest.raises(ValueError, match="another catalog"):
        run(resume=True, output=str(copy))
    assert copy.read_bytes() == b"unrelated"
    assert catalog.database(copy).read_bytes() == before

    # The two HTML suffixes map to the same database. The name remains
    # protected even if the host registry is unavailable or recreated.
    monkeypatch.setattr(config, "SNEEZE_DATA_DIR", str(tmp_path / "fresh"))
    other = run.path.with_suffix(".htm")
    other.write_bytes(b"keep this document")
    with pytest.raises(ValueError, match="another HTML"):
        run(render=True, output=str(other))
    assert other.read_bytes() == b"keep this document"
    assert database.read_bytes() == before


def test_empty_replacement_mount_is_unavailable(run, tmp_path, monkeypatch):
    movie = clip(tmp_path / "drive")
    run(movie.parent)
    movie.parent.rename(tmp_path / "disconnected")
    movie.parent.mkdir()
    run(refresh=True)
    assert run.read()["rows"][0]["status"] == "unavailable"
    assert "No confirmed" in run(prune_missing=True)

    movie.parent.rmdir()
    (tmp_path / "disconnected").rename(movie.parent)
    movie.unlink()
    run(refresh=True)
    assert run.read()["rows"][0]["status"] == "missing"

    def change_volume(_):
        original = scan.parent_identity
        monkeypatch.setattr(
            scan,
            "parent_identity",
            lambda path: ["another-volume", original(path)[1]],
        )
        return "yes"

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", change_volume)
    run(prune_missing=True)
    assert len(run.read()["rows"]) == 1


def link_directory(link, target):
    if sys.platform == "win32":
        # A directory junction requires no elevated symlink privilege.
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize("action", ["unpublish", "forget"])
def test_revoke_prefers_registered_path_over_replaced_link(
    run, tmp_path, action
):
    movie = clip(tmp_path / "Movies")
    a = tmp_path / "A" / run.path.name
    b = tmp_path / "B" / run.path.name
    run(movie, output=str(a))
    run(movie, output=str(b))
    first, second = (catalog.published(p)["id"] for p in (a, b))
    a.parent.rename(tmp_path / "detached")
    link_directory(a.parent, b.parent)
    run(output=str(a), **{action: True})
    assert registry.locate(first) is None
    assert registry.locate(second) == b
    assert bool(registry.check(a, first)) == (action == "unpublish")
    # A directory alias without its own registration still resolves to B.
    alias = tmp_path / "alias"
    link_directory(alias, b.parent)
    run(output=str(alias / b.name), **{action: True})
    assert registry.locate(second) is None


def test_withdraw_resolves_link_before_parent(run, tmp_path, monkeypatch):
    movie = clip(tmp_path / "Movies")
    run(movie)
    neighbor = run.read()["id"]
    actual = tmp_path / "actual"
    child = actual / "child"
    child.mkdir(parents=True)
    link = tmp_path / "link"
    link_directory(link, child)
    output = link / ".." / run.path.name
    if sys.platform == "win32":
        # Win32 collapses '..' ahead of junctions. Simulate the POSIX
        # resolver's physical result for this one parent on Windows.
        resolve = type(output).resolve

        def posix_parent(path, strict=False):
            if path == output.parent:
                return actual
            return resolve(path, strict=strict)

        monkeypatch.setattr(type(output), "resolve", posix_parent)
    with pytest.raises(ValueError, match="No registered report"):
        run(unpublish=True, output=str(output))
    run(movie, output=str(output))
    target = catalog.published(actual / output.name)["id"]
    assert registry.locate(target) == actual / output.name
    run(unpublish=True, output=str(output))
    assert registry.locate(target) is None
    assert registry.locate(neighbor) == run.path


def test_withdraw_offline_requires_unambiguous_path(
    run, tmp_path, monkeypatch
):
    run(clip(tmp_path / "Movies"))
    rid = run.read()["id"]
    ambiguous = tmp_path / "offline" / ".." / run.path.name
    resolve = type(run.path).resolve

    def offline(path, strict=False):
        if path in (ambiguous.parent, run.path.parent):
            raise OSError("Drive offline")
        return resolve(path, strict=strict)

    monkeypatch.setattr(type(run.path), "resolve", offline)
    with pytest.raises(ValueError, match="registered output path"):
        run(unpublish=True, output=str(ambiguous))
    assert registry.locate(rid) == run.path
    run(unpublish=True)
    assert registry.locate(rid) is None


def test_ancestor_links_and_photos_boundaries(run, tmp_path):
    package = tmp_path / "Hidden.photoslibrary"
    clip(package / "Originals")
    link_directory(tmp_path / "alias", package)
    with pytest.raises(ValueError, match="library internals"):
        run(tmp_path / "alias" / "Originals")
    assert not catalog.database(run.path).exists()

    folder = tmp_path / "Real"
    movie = clip(folder / "Originals")
    link_directory(tmp_path / "ordinary", folder)
    run(tmp_path / "ordinary" / "Originals")
    assert run.read()["roots"] == [str(movie.parent)]
    assert run.calls == [movie]
    folder.rename(tmp_path / "Away")
    link_directory(folder, package)
    run(refresh=True)
    assert run.calls == [movie]
    assert run.read()["rows"][0]["status"] == "unavailable"


def test_parent_component_is_stored_as_a_canonical_root(run, tmp_path):
    movie = clip(tmp_path / "Movies")
    subfolder = movie.parent / "More"
    subfolder.mkdir()
    run(subfolder / "..")
    assert run.calls == [movie]
    assert run.read()["roots"] == [str(movie.parent)]


@pytest.mark.parametrize("online", [False, True])
def test_failed_or_skipped_replacement_loses_md5(
    run, tmp_path, monkeypatch, online
):
    movie = clip(tmp_path / "Movies")
    run(movie)
    assert run.read()["rows"][0]["md5"]
    movie.write_bytes(b"broken")
    if online:
        monkeypatch.setattr(
            cloud, "describe", lambda *_: ("Provider", "online")
        )
    run(refresh=True, cloud="skip")
    row = run.read()["rows"][0]
    assert row["status"] == ("online" if online else "error")
    assert not row.get("md5")
    assert row["stale"] and row["frames"]


def test_probe_all_refresh_rechecks_indexed_suffixes_only(run, tmp_path):
    movie = clip(tmp_path / "Movies", "movie.unusual")
    run(movie.parent, probe_all=True)
    clip(movie.parent, "other.unknown")
    assert "1 reused" in run(refresh=True)
    assert len(run.read()["rows"]) == 1
    assert run.read()["rows"][0]["status"] == "local"
    assert run.calls == [movie]


def test_withdraw_during_refresh_and_when_offline(run, tmp_path, monkeypatch):
    run(clip(tmp_path / "Movies"))
    rid = run.read()["id"]
    save = report.save_report

    def withdraw(*args):
        run(unpublish=True)
        assert registry.locate(rid) is None
        return save(*args)

    with monkeypatch.context() as patch:
        patch.setattr(report, "save_report", withdraw)
        run(refresh=True)
    assert registry.locate(rid) is None
    run(publish=True)
    assert registry.locate(rid) == run.path
    catalog.database(run.path).rename(tmp_path / "offline.sqlite3")
    monkeypatch.setenv("SNE_VIDEO_REPORT_CONFIG", str(tmp_path / "absent"))
    run(unpublish=True)
    assert registry.locate(rid) is None


@pytest.mark.parametrize("action", ["render", "refresh"])
def test_forget_offline_registration_after_move(
    run, tmp_path, monkeypatch, action
):
    old = tmp_path / "old" / run.path.name
    new = tmp_path / "new" / run.path.name
    run(clip(tmp_path / "Movies"), output=str(old))
    rid = catalog.published(old)["id"]
    assert registry.locate(rid) == old
    old.parent.rename(new.parent)
    paths = new, catalog.database(new)
    before = [path.read_bytes() for path in paths]
    with pytest.raises(ValueError, match="--forget"):
        run(output=str(new), **{action: True})
    with monkeypatch.context() as patch:
        patch.setenv("SNE_VIDEO_REPORT_CONFIG", str(tmp_path / "absent"))
        run(forget=True, output=str(old))
    assert not registry.reports()
    assert registry.locate(rid) is None
    assert [path.read_bytes() for path in paths] == before

    run(output=str(new), **{action: True})
    saved = catalog.published(new)
    assert saved["id"] == rid
    assert saved["serverUrl"] is None
    assert registry.locate(rid) is None
    assert not registry.check(new, rid)["published"]
    run(publish=True, output=str(new))
    assert registry.locate(rid) == new


def test_forget_preserves_local_files_and_requires_output(run, tmp_path):
    run(clip(tmp_path / "Movies"))
    paths = run.path, catalog.database(run.path)
    before = [path.read_bytes() for path in paths]
    with pytest.raises(ValueError, match="Select a report"):
        run(forget=True, output=None)
    with pytest.raises(ValueError, match="one primary"):
        run(forget=True, unpublish=True)
    assert len(registry.reports()) == 1
    run(forget=True)
    assert [path.read_bytes() for path in paths] == before
    assert not registry.reports()
    with registry._db() as db:
        assert not db.execute("SELECT 1 FROM published_hashes").fetchone()
    with pytest.raises(ValueError, match="No registered report"):
        run(forget=True)


def test_forget_during_refresh_does_not_register_again(
    run, tmp_path, monkeypatch
):
    run(clip(tmp_path / "Movies"))
    rid = run.read()["id"]
    save = report.save_report

    def forget(*args):
        run(forget=True)
        return save(*args)

    with monkeypatch.context() as patch:
        patch.setattr(report, "save_report", forget)
        run(refresh=True)
    assert not registry.reports()
    assert registry.locate(rid) is None
    run(render=True)
    assert not registry.check(run.path, rid)["published"]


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
