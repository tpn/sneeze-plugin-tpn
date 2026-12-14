"""Input handling for network catalogs, unusual stream types and CLI usage."""

from pathlib import PureWindowsPath

import pytest

from sneeze.tpn.video_report import catalog, media, report


def test_unc_uri_has_no_authority():
    unc = PureWindowsPath("//server/share/Trips #1/100%.sqlite3")
    assert catalog._sqlite_uri(unc, "ro") == (
        "file:////server/share/Trips%20%231/100%25.sqlite3?mode=ro"
    )
    local = PureWindowsPath("D:/Reports/Trip.sqlite3")
    assert catalog._sqlite_uri(local, "rw") == (
        "file:///D:/Reports/Trip.sqlite3?mode=rw"
    )


def test_unidentified_stream_keeps_video_and_audio(tmp_path, monkeypatch):
    movie = tmp_path.resolve() / "camera.ts"
    movie.write_bytes(b"synthetic")
    video = {"index": 0, "codec_type": "video"}
    audio = {"index": 2, "codec_type": "audio"}
    probe = {"streams": [video, {"index": 1}, audio]}
    monkeypatch.setattr(media, "probe", lambda *_: (probe, video))
    monkeypatch.setattr(media, "previews", lambda *_: [])
    tools = media.Tools("probe", "ffmpeg", None)
    row = media.inspect_video(movie, tools, movie.stat())
    assert row["audio"] == [audio]
    assert row["probe"] == probe


@pytest.mark.parametrize(
    "tag, angle, dimensions",
    [
        ("-90", -90, (360, 640)),
        ("270.0", 270, (360, 640)),
        ("180", 180, (640, 360)),
        ("nan", None, (640, 360)),
        ("invalid", None, (640, 360)),
    ],
)
def test_rotation_tags(tmp_path, monkeypatch, tag, angle, dimensions):
    movie = tmp_path.resolve() / "camera.nut"
    movie.write_bytes(b"synthetic")
    video = {
        "index": 0,
        "codec_type": "video",
        "width": 640,
        "height": 360,
        "tags": {"rotate": tag},
    }
    probe = {"streams": [video]}
    monkeypatch.setattr(media, "probe", lambda *_: (probe, video))
    monkeypatch.setattr(media, "previews", lambda *_: [])
    tools = media.Tools("probe", "ffmpeg", None)
    row = media.inspect_video(movie, tools, movie.stat())
    assert row["rotation"] == angle
    assert (row["displayWidth"], row["displayHeight"]) == dimensions
    assert row["probe"]["streams"][0]["tags"]["rotate"] == tag


def test_new_scan_help_explains_automatic_sharing():
    assert report.choose_action({}, True) == "create"
    with pytest.raises(ValueError, match="sne video-report.*--no-serve"):
        report.choose_action({"serve": True}, True)
