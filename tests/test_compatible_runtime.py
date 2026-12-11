# SPDX-License-Identifier: Apache-2.0
"""Exercise the converter's fallback and the MP4 consumed by sne uv."""

import json
import shutil
import subprocess
from decimal import Decimal
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sneeze.tpn.video_upscale import compatible, media


@pytest.mark.parametrize(
    ("system", "arch", "fast"),
    [
        ("win32", "ARM64", True),
        ("win32", "AMD64", False),
        ("linux", "aarch64", False),
    ],
)
def test_prepare_uses_fast_aac_for_windows_arm64(
    monkeypatch, system, arch, fast
):
    monkeypatch.setattr(media, "sys", SimpleNamespace(platform=system))
    monkeypatch.setattr(
        media, "platform", SimpleNamespace(machine=lambda: arch)
    )
    runtime = Mock(source="source.mov", output="ready.mp4")
    profile = SimpleNamespace(fps=24, filters="format=yuv420p")
    cpu = ["-c:v", "libx264"]
    compatible.encode(
        runtime, profile, "0", None, cpu, 0, True, 0, StringIO()
    )
    args = runtime.run.call_args.args[1]
    assert args[args.index("-b:a:0") + 1] == "192k"
    if fast:
        assert args[args.index("-aac_coder:a:0") + 1] == "fast"
    else:
        assert "-aac_coder:a:0" not in args


def test_probe_can_fall_back_before_opening_source():
    class Unavailable:
        def run(self, tool, args, *, nvenc):
            assert tool == "ffmpeg" and nvenc and "lavfi" in args
            raise RuntimeError("No capable devices found")

    runtime = Unavailable()
    profile = SimpleNamespace(width=320, height=240, fps=24)
    messages = StringIO()
    args = compatible.choose_encoder(runtime, "auto", profile, messages)
    assert "libx264" in args and "No capable devices" in messages.getvalue()
    with pytest.raises(RuntimeError, match="No capable devices"):
        compatible.choose_encoder(runtime, "nvenc", profile, messages)


@pytest.mark.parametrize(
    ("requested", "error", "retry"),
    [
        (
            "auto",
            "[h264_nvenc @ 0x1] OpenEncodeSessionEx failed: out of memory",
            True,
        ),
        (
            "nvenc",
            "[h264_nvenc @ 0x1] OpenEncodeSessionEx failed: out of memory",
            False,
        ),
        (
            "auto",
            "[vost#0:0/h264_nvenc @ 0x1] No space left on device",
            False,
        ),
    ],
)
def test_encoder_loss_after_preflight(
    tmp_path, monkeypatch, requested, error, retry
):
    source = tmp_path / "source.mkv"
    source.touch()
    output = tmp_path / "result.mp4"
    output.write_bytes(b"existing")
    monkeypatch.setattr(shutil, "which", lambda tool: tool)
    monkeypatch.setattr(
        compatible,
        "probe",
        lambda *_: {
            "format": {},
            "streams": [{"codec_type": "video", "index": 0}],
        },
    )
    profile = SimpleNamespace(width=320, height=240, fps=24, filters="")
    monkeypatch.setattr(compatible, "plan_profile", lambda _: profile)
    monkeypatch.setattr(compatible, "first_video_time", lambda *_: 0)
    calls = []

    def run(runtime, tool, args, **kwargs):
        if "lavfi" in args:
            return ""
        path = Path(runtime.output)
        assert not path.exists() and output.read_bytes() == b"existing"
        codec = args[args.index("-c:v") + 1]
        calls.append(codec)
        if codec == "h264_nvenc":
            path.write_bytes(b"partial")
            raise RuntimeError(error)
        path.write_bytes(b"completed")

    def verify(runtime, *_):
        assert Path(runtime.output).read_bytes() == b"completed"
        calls.append("verify")

    monkeypatch.setattr(compatible.SegmentRuntime, "run", run)
    monkeypatch.setattr(compatible, "verify", verify)
    args = source, output, "0", None, requested, True, StringIO(), StringIO()
    if retry:
        compatible.convert_compatible(*args)
        assert calls == ["h264_nvenc", "libx264", "verify"]
        assert output.read_bytes() == b"completed"
    else:
        with pytest.raises(RuntimeError) as caught:
            compatible.convert_compatible(*args)
        assert str(caught.value) == error
        assert calls == ["h264_nvenc"] and output.read_bytes() == b"existing"
    assert not list(tmp_path.glob(".sne-convert-*"))


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("ffprobe", "ffmpeg")),
    reason="FFmpeg and ffprobe required",
)
def test_trim_and_prepare_actual_mp4(tmp_path):
    source = tmp_path / "source.mkv"
    output = tmp_path / "prepared.mp4"
    # Two audio streams distinguish first-track selection from copying all.
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=245x133:rate=30000/1001:duration=0.8",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.8",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "1:a",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            source,
        ],
        check=True,
    )
    compatible.convert_compatible(
        source, output, "0.10", "0.60", "cpu", False, StringIO(), StringIO()
    )
    result = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                output,
            ]
        )
    )
    v, a = result["streams"]
    media.validate_source(v, "nvdec")
    assert (v["width"], v["height"]) == (246, 134)
    assert v["field_order"] == "progressive"
    assert v["avg_frame_rate"] == "30000/1001" and v["nb_frames"] == "15"
    assert a["codec_name"] == "aac"
    before = output.read_bytes()
    with pytest.raises(ValueError, match="exceeds"):
        compatible.convert_compatible(
            source, output, "100", None, "cpu", True, StringIO(), StringIO()
        )
    assert output.read_bytes() == before
    assert not list(tmp_path.glob(".sne-convert-*"))


@pytest.mark.parametrize(
    ("video", "container", "expected"),
    [
        (
            {"duration": "5", "start_time": "8"},
            {"duration": "10", "start_time": "6"},
            Decimal(7),
        ),
        ({"duration": "5"}, {"duration": "7", "start_time": "6"}, Decimal(7)),
        (
            {"duration": "N/A", "start_time": "8"},
            {"duration": "7"},
            Decimal(7),
        ),
        ({"duration": "5"}, {}, None),
    ],
)
def test_video_bounds_use_the_container_clock(video, container, expected):
    assert compatible.video_playback_end(video, container) == expected


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("ffprobe", "ffmpeg")),
    reason="FFmpeg and ffprobe required",
)
@pytest.mark.parametrize(
    ("video_delay", "audio_delay", "audio_length", "start", "end", "audio"),
    [
        ("2", "0", "7", "6", "7", True),
        ("0", "2", "1", "3.5", "4.5", False),
        ("0", "2", "1", "0", "1", False),
        ("0", "2", "1", "1.5", "2.5", True),
    ],
)
def test_staggered_track_bounds(
    tmp_path, video_delay, audio_delay, audio_length, start, end, audio
):
    source, output = tmp_path / "staggered.mov", tmp_path / "ready.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-itsoffset",
            video_delay,
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=192x128:rate=10:duration=5",
            "-itsoffset",
            audio_delay,
            "-f",
            "lavfi",
            "-i",
            f"sine=sample_rate=48000:duration={audio_length}",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-c:a",
            "pcm_s16le",
            "-fps_mode:v",
            "passthrough",
            source,
        ],
        check=True,
    )
    compatible.convert_compatible(
        source, output, start, end, "cpu", False, StringIO(), StringIO()
    )
    tracks = media.streams(output)
    assert [t["codec_type"] for t in tracks] == (
        ["video", "audio"] if audio else ["video"]
    )
    assert (
        tracks[0]["nb_frames"] == "10"
        and tracks[0]["start_time"] == "0.000000"
    )


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("ffprobe", "ffmpeg")),
    reason="FFmpeg and ffprobe required",
)
def test_exclusive_bounds_precede_cfr_and_preserve_frame_offset(tmp_path):
    source, output = tmp_path / "levels.mov", tmp_path / "ready.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=192x128:r=4:d=2,geq=lum='32+16*N':cb=128:cr=128",
            "-f",
            "lavfi",
            "-i",
            "sine=sample_rate=48000:duration=2",
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-c:a",
            "pcm_s16le",
            source,
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="no video frames"):
        compatible.convert_compatible(
            source,
            output,
            "0.01",
            "0.02",
            "cpu",
            False,
            StringIO(),
            StringIO(),
        )
    compatible.convert_compatible(
        source, output, "0.125", "0.626", "cpu", False, StringIO(), StringIO()
    )
    video, audio = media.streams(output)
    assert float(video["start_time"]) == pytest.approx(0.125)
    assert float(audio["start_time"]) == 0
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            output,
            "-map",
            "0:v",
            "-vf",
            "extractplanes=y",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    assert list(raw[:: 192 * 128]) == pytest.approx([48, 64], abs=2)
