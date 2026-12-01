# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Check actual frame selection and audio timing through FFmpeg."""

import json
import re
import shutil
import subprocess
from array import array
from io import StringIO

import pytest

from sneeze.tpn.video_upscale.segment import extract_segment
from sneeze.tpn.video_upscale.segment_options import (
    relative_duration,
    segment_options,
)


def ffmpeg(*args):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *args],
        capture_output=True,
        check=True,
    ).stdout


def streams(path):
    return json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]
        )
    )["streams"]


@pytest.fixture
def source(tmp_path):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    path = tmp_path / "source.mp4"
    # Sixteen different, uniform luma levels in a single GOP. A delayed
    # tone and a nonzero container origin expose independent A/V rebasing.
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "nullsrc=s=64x48:r=4:d=4,geq=lum='20+10*N':cb=128:cr=128",
        "-itsoffset",
        "1.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=400:sample_rate=48000:duration=1.5",
        "-c:v",
        "libx264",
        "-qp",
        "0",
        "-g",
        "16",
        "-sc_threshold",
        "0",
        "-c:a",
        "alac",
        "-output_ts_offset",
        "3",
        path,
    )
    return path


def extract(source, start, end, **options):
    args = segment_options([source], {"start": start, "end": end, **options})
    extract_segment(*args, StringIO(), duration=relative_duration(end))
    return args[1]


def frame_levels(path):
    data = ffmpeg(
        "-i",
        path,
        "-map",
        "0:v:0",
        "-vf",
        "extractplanes=y",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-",
    )
    return list(data[:: 64 * 48])


@pytest.mark.parametrize("codec", ["h264", "hevc"])
def test_off_keyframe_cut_uses_playback_clock(source, codec):
    original = frame_levels(source)
    assert original == list(range(20, 180, 10))
    # Frames at 0.75 through 2.25 seconds should survive both boundaries.
    clip = extract(source, "0.625", "+1.75", codec=codec)
    actual = frame_levels(clip)
    assert actual == pytest.approx(original[3:10], abs=2)
    tracks = streams(clip)
    assert [s["codec_name"] for s in tracks] == [codec, "aac"]
    assert float(tracks[0]["start_time"]) == pytest.approx(0.125, abs=0.001)

    # Include edit-list offsets and the AAC encoder's priming samples when
    # locating the first audible tone on the output presentation timeline.
    samples = array(
        "h",
        ffmpeg(
            "-copyts",
            "-i",
            clip,
            "-map",
            "0:a:0",
            "-af",
            "aresample=48000:first_pts=0",
            "-f",
            "s16le",
            "-",
        ),
    )
    first_tone = next(
        i for i, sample in enumerate(samples) if abs(sample) > 512
    )
    assert first_tone / 48000 == pytest.approx(1.5 - 0.625, abs=0.005)

    if codec == "h264":
        absolute = extract(
            source,
            ".625",
            "0:02.375",
            output=source.with_name("absolute.mp4"),
        )
        assert frame_levels(absolute) == actual


def test_before_first_audio_and_empty_range(source):
    first = extract(source, ".25", "1")
    assert frame_levels(first) == pytest.approx([30, 40, 50], abs=2)
    assert [s["codec_type"] for s in streams(first)] == ["video"]

    # Even forced replacement must preserve an existing file when a range
    # inside the source contains no presentation timestamp.
    before = first.read_bytes()
    with pytest.raises(ValueError, match="no video frames"):
        extract(source, ".51", ".74", output=first, force=True)
    assert first.read_bytes() == before
    assert not list(first.parent.glob(".sne-segment-*"))


def test_copy_preserves_compressed_video_and_audio(source):
    whole = extract(source, None, "+4", codec="copy")
    assert [s["codec_name"] for s in streams(whole)] == ["h264", "alac"]

    def packets(path, stream):
        return ffmpeg(
            "-i",
            path,
            "-map",
            f"0:{stream}",
            "-c",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        )

    for stream in ("v:0", "a:0"):
        assert packets(source, stream) == packets(whole, stream)


def test_copy_past_matroska_eof_preserves_destination(source):
    mkv = source.with_suffix(".mkv")
    ffmpeg("-i", source, "-map", "0:v:0", "-c", "copy", mkv)
    assert "duration" not in streams(mkv)[0]

    # FFmpeg can copy the preceding GOP into a new MP4 while marking every
    # packet as preroll. A packet count then suggests a playable segment.
    destination = source.with_name("previous.mp4")
    destination.write_bytes(b"original contents")
    with pytest.raises(ValueError, match="no (visible )?video frames"):
        extract(mkv, "5", None, codec="copy", output=destination, force=True)
    assert destination.read_bytes() == b"original contents"


@pytest.mark.parametrize("extension", ["mp4", "ts"])
def test_keyframe_copy_starts_at_previous_keyframe(source, extension):
    video = source.with_name(f"source-keyframes.{extension}")
    # Four independent GOPs at 0, 1, 2 and 3 seconds with no reordering.
    ffmpeg(
        "-i",
        source,
        "-map",
        "0:v:0",
        "-c:v",
        "libx264",
        "-qp",
        "0",
        "-g",
        "4",
        "-sc_threshold",
        "0",
        "-bf",
        "0",
        "-output_ts_offset",
        "3.5",
        video,
    )
    assert float(streams(video)[0]["start_time"]) >= 3.5
    original = frame_levels(video)

    def picture_slices(path):
        # MP4 and TS can use different start codes and insert delimiters
        # and parameter sets. Compare just the original H.264 slice bytes.
        coded = ffmpeg(
            "-i",
            path,
            "-map",
            "0:v:0",
            "-c",
            "copy",
            "-bsf:v",
            "h264_mp4toannexb,filter_units=pass_types=1|5",
            "-f",
            "h264",
            "-",
        )
        return re.split(rb"\x00{2,}\x01", coded)[1:]

    slices = picture_slices(video)
    assert len(slices) == 16
    for end, stop in (("+0.75", 11), ("3.25", 13)):
        clip = extract(video, "2.5", end, keyframe=True)
        assert frame_levels(clip) == original[8:stop]
        assert picture_slices(clip) == slices[8:stop]
