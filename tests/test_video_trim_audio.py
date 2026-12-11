# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Check audio track selection and sample timing for video excerpts."""

import json
import math
import shutil
import subprocess
from array import array
from fractions import Fraction

import pytest

from sneeze.tpn.video_upscale import media


def ffmpeg(*args):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *args],
        check=True,
        capture_output=True,
    ).stdout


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


def test_full_video_keeps_delayed_and_early_audio_in_sync(tmp_path):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe are required")
    source, silent = tmp_path / "source.mkv", tmp_path / "silent.mp4"
    ffmpeg(
        "-f", "lavfi", "-i", "color=s=64x48:r=25:d=2",
        "-c:v", "mpeg4", silent,
    )
    # The first track is MP4-compatible and inside the video span. The
    # other tracks cross opposite video boundaries and need AAC fallback.
    inputs = []
    rate = 48000
    tones = ((230, 1, 0.5), (350, 0.25, 1.5), (600, 1.25, 2))
    for freq, delay, length in tones:
        inputs += [
            "-itsoffset", str(delay), "-f", "lavfi", "-i",
            f"aevalsrc=0.2*sin(2*PI*({freq}*t+5*t*t)):s={rate}:d={length}",
        ]
    ffmpeg(
        "-itsoffset", "0.75", "-i", silent, *inputs,
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:a",
        "-c:v", "copy", "-c:a", "pcm_u8", "-c:a:0", "aac",
        "-output_ts_offset", "3", source,
    )
    video, *audio = media.streams(source)
    start = Fraction(video["start_pts"]) * Fraction(video["time_base"])
    duration = Fraction(2)

    def pcm(path, index, *, pad=False):
        filters = ["-af", "aresample=first_pts=0"] if pad else []
        return array("h", ffmpeg(
            "-i", path, "-map", f"0:{index}", *filters, "-f", "s16le", "-",
        ))

    def packets(path):
        result = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_packets", "-show_data_hash", "sha256", "-show_entries",
            "packet=pts_time,duration_time,data_hash", "-of", "json", path,
        ])
        return json.loads(result)["packets"]

    for mode in ("auto", "aac"):
        selected = media.clipped_audio_tracks(
            source, audio, start, duration, mode, trim=False
        )
        codecs = media.audio_plan(source, selected, mode)
        expected = ["copy", "aac", "aac"] if mode == "auto" else ["aac"] * 3
        assert codecs == expected
        dest = tmp_path / f"{mode}.mp4"
        media.finalize_audio(
            silent, source, dest, selected, codecs, start, duration
        )
        if mode == "auto":
            tick = Fraction(audio[0]["time_base"])
            before, after = packets(source), packets(dest)
            for a, b in zip(before, after, strict=True):
                assert a["data_hash"] == b["data_hash"]
                difference = Fraction(b["pts_time"]) - Fraction(a["pts_time"])
                assert abs(difference + start) <= tick
            # MP4 stores the presented end in its track header. ffprobe can
            # include the final AAC packet's padding in the stream duration.
            # FFmpeg writes a version-0 tkhd per stream on this short clip.
            headers = dest.read_bytes().split(b"tkhd", 3)
            copied = headers[2]
            assert copied[0] == 0 and int.from_bytes(copied[12:16]) == 2
            movie_end = Fraction(int.from_bytes(copied[20:24]), 1_000_000)
            last = before[-1]
            source_end = Fraction(last["pts_time"]) + Fraction(
                last["duration_time"]
            )
            assert abs(movie_end - (source_end - start)) <= tick
        for track in audio:
            # Compare decoded waveforms at their source-relative sample
            # positions, including silence before a delayed track starts.
            index = track["index"]
            actual = pcm(dest, index, pad=True)
            original = pcm(source, index)
            first = track["start_pts"] * Fraction(track["time_base"])
            offset = int((start - first) * rate)
            end = min(2 * rate, len(original) - offset)
            assert len(actual) >= end - 1024
            if codecs[index - 1] == "copy":
                # The Matroska packet clock rounds 1,024 samples to 21 ms.
                # Require exact decoded samples at source timestamp precision.
                left = 4096
                data = original[left:left + 8192]
                center = left - offset
                slack = math.ceil(Fraction(track["time_base"]) * rate)
                assert any(
                    actual[j:j + len(data)] == data
                    for j in range(center - slack, center + slack + 1)
                )
                continue
            errors = []
            for j in range(1024, end - 1024):
                k = j + offset
                if abs(k) <= 1024:  # Ignore AAC onset transients.
                    continue
                expected_sample = original[k] if k >= 0 else 0
                errors.append((actual[j] - expected_sample) ** 2)
            assert math.sqrt(sum(errors) / len(errors)) < 100


def test_auto_retains_early_wma_on_a_short_video(tmp_path):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe are required")
    source, silent, dest = [tmp_path / name for name in (
        "early.mkv", "silent.mp4", "rendered.mp4"
    )]
    ffmpeg("-f", "lavfi", "-i", "color=s=64x48:r=20:d=0.4", silent)
    ffmpeg(
        "-itsoffset", "0.5", "-i", silent, "-f", "lavfi", "-i",
        "sine=r=48000:d=1", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
        "-c:a", "wmav2", "-avoid_negative_ts", "disabled", source,
    )
    video, track = media.streams(source)
    frames, start = media.timestamps(source, video, Fraction(20))
    assert start == Fraction(1, 2) and frames == 8
    codecs = media.audio_plan(source, [track], "auto")
    assert codecs == ["aac"]
    media.finalize_audio(
        silent, source, dest, [track], codecs, start, Fraction(frames, 20)
    )
    audio = array("h", ffmpeg("-i", dest, "-map", "0:a", "-f", "s16le", "-"))
    assert len(audio) >= 19200
    assert min(max(abs(s) for s in audio[i:i + 480]) for i in range(
        1024, 18000, 480
    )) > 1000


def test_tracks_outside_the_picture_are_omitted(tmp_path):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe are required")
    source = tmp_path / "nonoverlapping.mkv"
    silent = tmp_path / "picture.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=s=64x48:r=20:d=0.4", silent)
    tones = []
    for delay in ("0", "3", "2.1"):
        tones += ["-itsoffset", delay, "-f", "lavfi", "-i",
                  "sine=d=0.2:r=48000"]
    ffmpeg(
        "-itsoffset", "2", "-i", silent, *tones,
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:a",
        "-c:v", "copy", "-c:a", "alac", source,
    )
    video, *audio = media.streams(source)
    frames, start = media.timestamps(source, video, Fraction(20))
    duration = Fraction(frames, 20)
    assert start == 2
    for mode in ("auto", "copy", "aac"):
        for trim in (False, True):
            selected = media.clipped_audio_tracks(
                source, audio, start, duration, mode=mode, trim=trim
            )
            assert [t["index"] for t in selected] == [3]
            codecs = media.audio_plan(source, selected, mode, trim=trim)
            out = tmp_path / f"{mode}-{trim}.mp4"
            media.finalize_audio(
                silent, source, out, selected, codecs, start, duration,
                trim=trim,
            )
            _, track = media.streams(out)
            if mode == "aac":
                assert track["codec_name"] == "aac"
            else:
                assert track["codec_name"] == "alac"
                assert Fraction(track["start_time"]) == Fraction(1, 10)
                assert ffmpeg(
                    "-i", out, "-map", "0:a", "-f", "s16le", "-"
                ) == ffmpeg("-i", source, "-map", "0:3", "-f", "s16le", "-")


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
