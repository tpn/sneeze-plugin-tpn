# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Check audio track selection and sample timing for video excerpts."""

import math
import shutil
import subprocess
from array import array
from fractions import Fraction

import pytest

from sneeze.tpn.video_upscale import media


def test_copy_requires_full_tracks_and_drop_skips_probing():
    track = {
        "index": 2,
        "sample_rate": "48000",
        "start_pts": 25,
        "duration_ts": 50,
        "time_base": "1/25",
    }
    assert media.clipped_audio_tracks(None, [track], 3, 1, "copy") == []
    assert (
        media.clipped_audio_tracks(None, [track], 3 - Fraction(1, 96000), 1)
        == []
    )
    assert media.clipped_audio_tracks(None, [{}], 0, 1, "drop") == []
    with pytest.raises(ValueError, match="--audio auto"):
        media.clipped_audio_tracks(None, [track], 2, 1, "copy")
    only = media.clipped_audio_tracks(None, [track], 0, 3, "copy")
    assert only[0]["clip_complete"]


def test_trimmed_audio_matches_source_timeline(tmp_path):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe are required")

    def ffmpeg(*args):
        return subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", *args],
            check=True,
            capture_output=True,
        ).stdout

    source, silent, output = [
        tmp_path / f"{s}.mp4" for s in ("source", "silent", "out")
    ]
    # Two tracks cross opposite ends, a third falls outside, and a fourth
    # fits entirely. Nonzero video and track origins exercise input seeking.
    inputs = ["-f", "lavfi", "-i", "color=size=64x64:rate=25:d=3"]
    delays = (0.2, 1.4, 0.1, 1.6)
    for freq, seconds in ((380, 1.8), (470, 1.5), (560, 0.2), (650, 0.2)):
        signal = (
            f"aevalsrc=0.2*sin(2*PI*({freq}*t+5*t*t)):s=48000:d={seconds}"
        )
        inputs.extend(["-f", "lavfi", "-i", signal])
    filters = ";".join(
        f"[{i}:a]asetpts=PTS+{delay}/TB[a{i}]"
        for i, delay in enumerate(delays, 1)
    )
    mapping = [arg for i in range(1, 5) for arg in ("-map", f"[a{i}]")]
    ffmpeg(
        *inputs,
        "-filter_complex",
        filters,
        "-map",
        "0:v",
        *mapping,
        "-c:v",
        "mpeg4",
        "-c:a",
        "alac",
        "-output_ts_offset",
        "3",
        source,
    )
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=size=64x64:rate=25:d=1",
        "-c:v",
        "mpeg4",
        silent,
    )

    def audio_tracks(path):
        return [
            track
            for track in media.streams(path)
            if track["codec_type"] == "audio"
        ]

    start, duration = Fraction(21, 5), Fraction(1)
    tracks = media.clipped_audio_tracks(
        source, audio_tracks(source), start, duration
    )
    assert [track["index"] for track in tracks] == [1, 2, 4]
    codecs = media.audio_plan(source, tracks, "auto", trim=True)
    assert codecs == ["aac", "aac", "copy"]
    media.finalize_audio(
        silent, source, output, tracks, codecs, start, duration, trim=True
    )
    rendered = audio_tracks(output)
    assert [s["codec_name"] for s in rendered] == ["aac", "aac", "alac"]
    assert [(s["start_pts"], s["duration_ts"]) for s in rendered] == [
        (0, 38400),
        (0, 48000),
        (19200, 9600),
    ]

    def samples(path, index):
        return array(
            "h",
            ffmpeg(
                "-i",
                path,
                "-map",
                f"0:{index}",
                "-c:a",
                "pcm_s16le",
                "-f",
                "s16le",
                "-",
            ),
        )

    for track, result in zip(tracks, rendered, strict=True):
        actual = samples(output, result["index"])
        original = samples(source, track["index"])
        offset = int(start * 48000) + result["start_pts"] - track["start_pts"]
        if result["codec_name"] == "alac":
            assert offset == 0 and actual == original
            continue
        # Compare actual decoded audio, including the silence before the
        # delayed tone. Ignore AAC transition samples at the outer edges.
        error = [
            sample - (original[i + offset] if i + offset >= 0 else 0)
            for i, sample in enumerate(actual)
            if 1024 <= i < result["duration_ts"] - 1024
        ]
        assert math.sqrt(sum(e * e for e in error) / len(error)) < 30

    # Audio without a duration in the container needs a decoded sample scan.
    unknown = dict(tracks[0])
    del unknown["duration_ts"]
    assert media.audio_bounds(source, unknown, start, start + duration) == (
        Fraction(16, 5),
        Fraction(5),
    )

    # A millisecond Matroska clock can put the apparent end of the last
    # coded packet several samples after its true decoded end. Cut on both
    # sides of that endpoint and require MP4 to preserve a one-sample tail.
    mkv = tmp_path / "coarse.mkv"
    ffmpeg("-copyts", "-i", source, "-map", "0", "-c", "copy", mkv)
    for path in (source, mkv):
        _, last = media.audio_bounds(
            path, audio_tracks(path)[1], Fraction("5.9"), Fraction("6.9")
        )
        # An indexed seek on a millisecond clock can start up to half a
        # tick off the original PCM grid. The mux must use that same grid.
        assert abs(last - Fraction("5.9")) <= Fraction(1, 2000)
        assert not media.clipped_audio_tracks(
            path, audio_tracks(path), last, 1
        )
        start = last - Fraction(1, 48000)
        tiny = media.clipped_audio_tracks(path, audio_tracks(path), start, 1)
        assert len(tiny) == 1
        dest = tmp_path / f"tail-{path.suffix[1:]}.mp4"
        media.finalize_audio(
            silent, path, dest, tiny, ["aac"], start, 1, trim=True
        )
        assert audio_tracks(dest)[0]["duration_ts"] == 1


def test_unknown_audio_duration_after_late_seek(tmp_path):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe are required")

    source = tmp_path / "long.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=64x32:r=30000/1001:d=65",
            "-f",
            "lavfi",
            "-i",
            "sine=r=48000:d=65",
            "-c:v",
            "ffv1",
            "-g",
            "12",
            "-c:a",
            "pcm_s16le",
            "-output_ts_offset",
            "4",
            source,
        ],
        check=True,
    )
    silent = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=64x32:r=30000/1001",
            "-frames:v",
            "9",
            "-c:v",
            "mpeg4",
            silent,
        ],
        check=True,
    )
    track = next(
        s for s in media.streams(source) if s["codec_type"] == "audio"
    )
    assert "duration_ts" not in track
    rate = Fraction(30000, 1001)
    # Preroll after seeking can exceed one second. Limit the absolute
    # sample timestamp in the probe, not duration from a negative first PTS.
    for case, start, count in (
        ("interior", Fraction("66.129"), 9),
        ("tail", Fraction("68.932"), 3),
    ):
        duration = count / rate
        tracks = media.clipped_audio_tracks(source, [track], start, duration)
        assert len(tracks) == 1
        output = tmp_path / f"{case}.mp4"
        media.finalize_audio(
            silent,
            source,
            output,
            tracks,
            ["aac"],
            start,
            duration,
            trim=True,
        )
        audio = next(
            s for s in media.streams(output) if s["codec_type"] == "audio"
        )
        length = audio["duration_ts"] * Fraction(audio["time_base"])
        expected = min(duration, 69 - start)
        assert abs(length - expected) <= Fraction(1, 1000)
