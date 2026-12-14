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


def test_new_scan_help_explains_automatic_sharing():
    assert report.choose_action({}, True) == "create"
    with pytest.raises(ValueError, match="sne video-report.*--no-serve"):
        report.choose_action({"serve": True}, True)
