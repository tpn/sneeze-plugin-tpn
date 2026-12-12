# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson

import subprocess

import pytest

from sneeze.tpn.video_upscale import media, runner


@pytest.mark.parametrize("failure", ["mux", "verification"])
@pytest.mark.parametrize("live", [True, False])
def test_completed_video_survives_finalization_failure(
    tmp_path, monkeypatch, failure, live
):
    source = tmp_path / "input.mp4"
    destination = tmp_path / "output.mp4"
    destination.write_bytes(b"previous result")

    def probe(path):
        if path != source:
            raise ValueError("verification failed")
        return [
            dict(
                codec_type="video",
                codec_name="h264",
                width=64,
                height=48,
                avg_frame_rate="30/1",
            ),
            dict(
                codec_type="audio",
                codec_name="aac",
                index=1,
                sample_rate="48000",
                time_base="1/48000",
                start_pts=0,
                duration_ts=3200,
            ),
        ]

    def render(command, **kwargs):
        if command[0] != "ffmpeg":
            command[-1].write_bytes(b"complete video")
            return
        if failure == "mux":
            command[-1].write_bytes(b"partial mux")
            raise subprocess.CalledProcessError(1, ["fixture mux"])
        command[-1].write_bytes(b"muxed output")

    monkeypatch.setenv("VSR_AUDIO", "aac")
    monkeypatch.setattr(media, "streams", probe)
    monkeypatch.setattr(media, "timestamps", lambda *_: (2, 0))
    monkeypatch.setattr(media.subprocess, "run", render)
    with (
        pytest.raises(RuntimeError, match=failure) as error,
        runner.staged_output(
            destination, True, print if live else None
        ) as candidate,
    ):
        stage = candidate.parent
        monkeypatch.setattr(media, "WORK", stage)
        media.main("turbo", source)

    assert destination.read_bytes() == b"previous result"
    assert not list(tmp_path.glob("*.live-*.mp4"))
    rendered = stage / "rendered.mp4"
    assert rendered.read_bytes() == b"complete video"
    assert str(rendered) in str(error.value)
    muxed = stage / "unverified.mp4"
    if failure == "verification":
        assert muxed.read_bytes() == b"muxed output"
        assert str(muxed) in str(error.value)
    else:
        assert not muxed.exists()
    assert not (stage / "muxing.mp4").exists()
    assert not candidate.exists()


def test_publish_failure_preserves_verified_video(tmp_path):
    destination = tmp_path / "output.mp4"
    with (
        pytest.raises(RuntimeError, match="File exists") as error,
        runner.staged_output(destination, False) as candidate,
    ):
        candidate.write_bytes(b"verified silent MP4")
        destination.write_bytes(b"created by another job")
    assert f"Verified output MP4: {candidate}" in str(error.value)
    assert candidate.read_bytes() == b"verified silent MP4"
    assert destination.read_bytes() == b"created by another job"


def test_cancel_during_finalization_removes_stage(tmp_path):
    destination = tmp_path / "output.mp4"
    with (
        pytest.raises(KeyboardInterrupt),
        runner.staged_output(destination, False) as candidate,
    ):
        candidate.with_name("rendered.mp4").write_bytes(b"complete video")
        raise KeyboardInterrupt
    assert list(tmp_path.iterdir()) == []
