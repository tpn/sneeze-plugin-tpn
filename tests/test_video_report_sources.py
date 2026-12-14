"""Source scope, interrupted scans and extraction tool changes."""

import io
from contextlib import nullcontext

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
)
from sneeze.tpn.video_report.settings import Settings


@pytest.fixture
def run(tmp_path, monkeypatch):
    output = tmp_path / "Review.html"
    monkeypatch.setattr(config, "SNEEZE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(report, "settings", lambda _: Settings(cloud="skip"))
    monkeypatch.setattr(report.daemon, "publication", lambda _: nullcontext())
    monkeypatch.setattr(report.server, "control", lambda *_: "https://test")
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(cloud, "describe", lambda *_: ("", "local"))
    monkeypatch.setattr(
        media.Tools, "find", lambda _: media.Tools("probe", "encode", None)
    )
    inspected = []

    def inspect(path, tools, info, **kwargs):
        inspected.append(path)
        return dict(md5=media.checksum(path), frames=[{"time": 0}])

    monkeypatch.setattr(media, "inspect_video", inspect)

    def invoke(*inputs, **options):
        log = io.StringIO()
        report.execute(inputs, dict(options, output=str(output)), log, log)
        return catalog.published(output)

    invoke.output = output
    invoke.inspected = inspected
    return invoke


def omit_root_types(patch):
    header = catalog.Catalog.header

    def old_header(cat, generation=None):
        value = header(cat, generation)
        value.pop("rootTypes", None)
        return value

    patch.setattr(catalog.Catalog, "header", old_header)


@pytest.mark.parametrize("legacy", [False, True])
def test_file_refresh_does_not_authorize_descendants(
    run, tmp_path, monkeypatch, legacy
):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"one authorized clip")
    initial = run(source)
    assert registry.locate(initial["id"]) == run.output
    source.rename(tmp_path / "away.mp4")
    source.mkdir()
    other = source / "private.mp4"
    other.write_bytes(b"another movie")

    with monkeypatch.context() as patch:
        if legacy:
            omit_root_types(patch)
        run(refresh=True)

    refreshed = catalog.published(run.output)
    assert refreshed["rootTypes"] == {str(source): "file"}
    assert "--amend" in refreshed["issues"][0]
    assert [r["status"] for r in refreshed["rows"]] == ["unavailable"]
    run(refresh=True, force=True)
    assert run.inspected == [source]
    assert other.name not in run.output.read_text(encoding="utf-8")

    allowed = run(source, amend=True)
    assert allowed["rootTypes"] == {str(source): "directory"}
    assert run.inspected == [source, other]
    assert other.name in {r["name"] for r in allowed["rows"]}


@pytest.mark.parametrize("action", ["refresh", "render", "publish"])
def test_legacy_folder_with_only_finder_records(
    run, tmp_path, monkeypatch, action
):
    folder = tmp_path / "Movies"
    folder.mkdir()
    sidecar = folder / "._clip.mov"
    sidecar.write_bytes(b"old entry")
    with monkeypatch.context() as old:
        old.setattr(scan, "finder_sidecar", lambda _: False)
        run(folder)
    assert run.inspected == [sidecar]
    with monkeypatch.context() as old:
        omit_root_types(old)
        run(**{action: True})
    saved = catalog.published(run.output)
    assert saved["rootTypes"] == {str(folder): "directory"}
    assert saved["rows"] == []
    movie = folder / "clip.mov"
    movie.write_bytes(b"movie")
    assert run(refresh=True)["count"] == 1
    assert run.inspected == [sidecar, movie]


def test_legacy_literal_file_never_authorizes_icloud_directory(
    run, tmp_path, monkeypatch
):
    source = tmp_path / "._clip.mov.icloud"
    source.write_bytes(b"old file")
    with monkeypatch.context() as old:
        old.setattr(cloud, "logical_path", lambda p: p)
        old.setattr(scan, "finder_sidecar", lambda _: False)
        old.setattr(report, "finder_sidecar", lambda _: False)
        run(source)
    source.unlink()
    source.mkdir()
    (source / "child.mp4").write_bytes(b"not authorized")
    with monkeypatch.context() as patch:
        omit_root_types(patch)
        patch.setattr(
            cloud, "logical_path", lambda p: p.with_name("_clip.mov")
        )
        updated = run(refresh=True)
    assert "--amend" in updated["issues"][0]
    assert run.inspected == [source]
    assert updated["rows"] == []


def test_unverifiable_legacy_scope_requires_explicit_amend(
    run, tmp_path, monkeypatch
):
    folder = tmp_path / "empty"
    folder.mkdir()
    run(folder)
    movie = folder / "new.mov"
    movie.write_bytes(b"new")
    with monkeypatch.context() as patch:
        omit_root_types(patch)
        refreshed = run(refresh=True)
    assert "--amend" in refreshed["issues"][0]
    assert refreshed["rows"] == []
    assert not run.inspected
    run(folder, amend=True)
    assert run.inspected == [movie]


def test_resume_before_first_checkpoint_remembers_file_scope(
    run, tmp_path, monkeypatch
):
    source = tmp_path / "clip.mov"
    source.write_bytes(b"original")

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(report, "scan", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(source)
    source.rename(tmp_path / "old.mov")
    source.mkdir()
    (source / "another.mov").write_bytes(b"unapproved")
    resumed = run(resume=True)
    assert resumed["rootTypes"] == {str(source): "file"}
    assert "--amend" in resumed["issues"][0]
    assert resumed["rows"] == []
    assert not run.inspected


def test_directory_refresh_does_not_authorize_a_replacement_file(
    run, tmp_path
):
    root = tmp_path / "collection.mp4"
    root.mkdir()
    original = root / "first.mp4"
    original.write_bytes(b"first")
    run(root)
    root.rename(tmp_path / "old")
    root.write_bytes(b"new file")
    refreshed = run(refresh=True)
    assert "--amend" in refreshed["issues"][0]
    assert run.inspected == [original]
    assert refreshed["rootTypes"][str(root)] == "directory"
    run(root, amend=True)
    assert run.inspected == [original, root]


def test_recipe_change_reextracts_both_photos_versions(tmp_path, monkeypatch):
    asset = dict(
        name="edit.mov",
        photoId="item",
        status="local",
        edited=True,
        signature=["item", "1"],
        originalSignature=["item", "source.mov", "movie", "7"],
    )
    versions = []

    def inspect(row, version, tools, download):
        versions.append(version)
        extra = {"EXIF:Sample": "tag"} if tools.exiftool else {}
        return dict(size=7, md5=version, frames=[version], extra=extra)

    monkeypatch.setattr(catalog, "SNEEZE_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(cloud, "protect", lambda: None)
    monkeypatch.setattr(photos, "discover", lambda: [dict(asset)])
    monkeypatch.setattr(photos, "authorized", lambda ids, *_: set(ids))
    monkeypatch.setattr(photos, "_inspect", inspect)
    monkeypatch.setattr(
        media.Tools,
        "find",
        lambda s: media.Tools(
            "probe", "encode", None if s.exiftool == "off" else s.exiftool
        ),
    )
    with catalog.writer(tmp_path / "Photos.html", create=True) as cat:

        def refresh(exiftool):
            cat.begin([scan.PHOTOS])
            scan.scan(
                cat, [scan.PHOTOS], Settings(exiftool=exiftool), io.StringIO()
            )
            (row,) = cat.rows(cat.pending)
            cat.publish(dict(id=cat.id), "test")
            return row

        first = refresh("exiftool")
        assert first["original"]["extra"] == {"EXIF:Sample": "tag"}
        versions.clear()
        changed = refresh("off")
        assert versions == ["current", "original"]
        assert changed["extra"] == changed["original"]["extra"] == {}
        versions.clear()
        asset["signature"] = ["item", "2"]
        refresh("off")
        assert versions == ["current"]
