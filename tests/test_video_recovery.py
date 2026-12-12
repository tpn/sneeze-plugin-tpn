# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson

import subprocess
import sys

import pytest

from sneeze.tpn.video_upscale import compare, media, runner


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


@pytest.mark.parametrize(
    ("last_action", "message"),
    [
        ("sys.exit(7)", "Video worker exited 7"),
        ("print('VSR_PROGRESS invalid 2')", "invalid literal"),
        ("print('VSR_PROGRESS 1 2')", "Incomplete video worker progress"),
    ],
)
def test_verified_silent_output_survives_monitor_failure(
    tmp_path, last_action, message
):
    destination = tmp_path / "output.mp4"
    with (
        pytest.raises(RuntimeError, match=message) as error,
        runner.staged_output(destination, False) as candidate,
    ):
        script = (
            "import sys\nfrom pathlib import Path\n"
            "verified = Path(sys.argv[1])\n"
            "silent = verified.with_name('unverified.mp4')\n"
            "silent.write_bytes(b'checked silent MP4')\n"
            "silent.replace(verified)\n" + last_action
        )
        runner.monitor(
            [sys.executable, "-c", script, str(candidate)],
            "test-worker",
            lambda _: None,
            False,
        )
    assert f"Verified output MP4: {candidate}" in str(error.value)
    assert candidate.read_bytes() == b"checked silent MP4"
    assert not destination.exists()


def test_cancel_during_finalization_removes_stage(tmp_path):
    destination = tmp_path / "output.mp4"
    with (
        pytest.raises(KeyboardInterrupt),
        runner.staged_output(destination, False) as candidate,
    ):
        candidate.with_name("rendered.mp4").write_bytes(b"complete video")
        raise KeyboardInterrupt
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("checked", "publish_conflict"),
    [(False, False), (True, False), (True, True)],
)
def test_preview_failure_reports_only_verified_comparison(
    tmp_path, monkeypatch, checked, publish_conflict
):
    source, render, destination = [
        tmp_path / name for name in ("source.mp4", "render.mp4", "out.mp4")
    ]
    source.touch()
    render.touch()

    def monitor(command, *args):
        (work,) = tmp_path.glob(".sne-upscale-*")
        assert runner.mount(work, "/output", True)[1] in command
        partial = work / "preview.mp4"
        partial.write_bytes(b"comparison")
        if checked:
            partial.replace(work / "verified.mp4")
        if publish_conflict:
            destination.write_bytes(b"concurrent output")
            return
        raise RuntimeError("comparison worker disconnected")

    monkeypatch.setattr(runner, "monitor", monitor)
    message = "File exists" if publish_conflict else "disconnected"
    with pytest.raises(RuntimeError, match=message) as error:
        compare.render_preview(
            source, [("turbo", render)], destination, print
        )
    if checked:
        (work,) = tmp_path.glob(".sne-upscale-*")
        candidate = work / "verified.mp4"
        assert f"Verified output MP4: {candidate}" in str(error.value)
        assert candidate.read_bytes() == b"comparison"
    else:
        assert not list(tmp_path.glob(".sne-upscale-*"))
        assert "Preserved files" not in str(error.value)
    if publish_conflict:
        assert destination.read_bytes() == b"concurrent output"
    else:
        assert not destination.exists()
