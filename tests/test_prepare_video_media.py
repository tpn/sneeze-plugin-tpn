# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Exercise the compatible MP4 conversion through Sneeze's CLI dispatcher."""

import shutil
import subprocess
from array import array
from fractions import Fraction

import pytest
from sneeze.command import CommandError
from sneeze.plugin import PluginSpec

from sneeze import cli as sneeze_cli
from sneeze.tpn.video_upscale import media

pytestmark = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")),
    reason="FFmpeg and ffprobe are required",
)


def ffmpeg(*args):
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *args],
        capture_output=True,
        check=True,
    ).stdout


@pytest.fixture
def prepare(monkeypatch):
    spec = PluginSpec("tpn-video", "sneeze.tpn.video_upscale", "test")
    monkeypatch.setattr(sneeze_cli, "discover_plugins", lambda: [spec])
    cli = sneeze_cli.CLI(
        program_name="sne",
        module_names=["sneeze"],
        introspect=True,
        auto_plugins=True,
    )
    command = cli._commands_by_name["prepare-video"]
    assert command is cli._commands_by_shortname["pv"]

    def run(source, dest, *args):
        command.run(["--encoder", "cpu", "-o", str(dest), *args, str(source)])

    return run


def verify_upscale_input(path):
    tracks = media.streams(path)
    video = media.video(tracks)
    media.validate_source(video, "nvdec")
    assert video["codec_name"] == "h264"
    assert video["field_order"] == "progressive"
    assert video["sample_aspect_ratio"] == "1:1"
    count, first = media.timestamps(
        path, video, Fraction(video["avg_frame_rate"])
    )
    assert first == 0
    return tracks, video, count


def test_clip_uses_source_interval_and_keeps_delayed_audio(tmp_path, prepare):
    source, dest = tmp_path / "clock.mov", tmp_path / "ready.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "nullsrc=s=224x150:r=4:d=2,geq=lum='25+12*N':cb=128:cr=128",
        "-itsoffset",
        "0.75",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=400:sample_rate=48000:duration=1.25",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=mono:d=2",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-qp",
        "0",
        "-c:a",
        "pcm_s16le",
        "-output_ts_offset",
        "3",
        source,
    )
    assert float(media.streams(source)[0]["start_time"]) == 3
    prepare(source, dest, "--start", "0:00.5", "--end", "0:01.5")
    tracks, video, count = verify_upscale_input(dest)
    assert [s["codec_name"] for s in tracks] == ["h264", "aac"]
    assert (video["width"], video["height"], count) == (224, 150, 4)
    luma = ffmpeg(
        "-i",
        dest,
        "-map",
        "0:v:0",
        "-vf",
        "extractplanes=y",
        "-f",
        "rawvideo",
        "-",
    )
    assert list(luma[:: 224 * 150]) == pytest.approx([49, 61, 73, 85], abs=2)
    samples = array(
        "h",
        ffmpeg(
            "-copyts",
            "-i",
            dest,
            "-map",
            "0:a:0",
            "-af",
            "aresample=48000:first_pts=0",
            "-ac",
            "1",
            "-f",
            "s16le",
            "-",
        ),
    )
    first_tone = next(i for i, sample in enumerate(samples) if sample > 512)
    assert first_tone / 48000 == pytest.approx(0.25, abs=0.005)


def test_rotated_anamorphic_vfr_is_ready_for_nvdec(tmp_path, prepare):
    original = tmp_path / "vfr.mp4"
    rotated, dest = tmp_path / "rotated.mp4", tmp_path / "ready.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x100:r=8:d=2",
        "-vf",
        "select='not(eq(n,2))',setsar=2/1",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        original,
    )
    ffmpeg(
        "-display_rotation",
        "90",
        "-i",
        original,
        "-c",
        "copy",
        rotated,
    )
    source_video = media.video(media.streams(rotated))
    assert media.display_geometry(source_video) == (100, 320)
    with pytest.raises(ValueError, match="variable or discontinuous"):
        media.timestamps(
            rotated, source_video, Fraction(source_video["avg_frame_rate"])
        )
    prepare(rotated, dest)
    tracks, video, count = verify_upscale_input(dest)
    assert [s["codec_type"] for s in tracks] == ["video"]
    assert (video["width"], video["height"]) == (192, 320)
    assert count / Fraction(video["avg_frame_rate"]) == pytest.approx(
        2, abs=1 / float(Fraction(video["avg_frame_rate"]))
    )


@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67"])
def test_hdr_is_tone_mapped_before_encoding(tmp_path, prepare, transfer):
    source, dest = tmp_path / "hdr.mkv", tmp_path / "ready.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "nullsrc=s=194x130:r=5:d=0.4,format=yuv444p10le,"
        "geq=lum='if(lt(X,W/2),400,600)':cb=512:cr=512,crop=193:129,"
        f"setparams=range=limited:color_primaries=bt2020:color_trc={transfer}"
        ":colorspace=bt2020nc",
        "-c:v",
        "ffv1",
        "-color_range",
        "tv",
        "-color_trc",
        transfer,
        "-color_primaries",
        "bt2020",
        "-colorspace",
        "bt2020nc",
        source,
    )
    source_video = media.video(media.streams(source))
    assert source_video["color_transfer"] == transfer
    assert source_video["color_primaries"] == "bt2020"
    prepare(source, dest)
    _, video, count = verify_upscale_input(dest)
    assert (video["width"], video["height"], count) == (194, 130, 2)
    plane = ffmpeg(
        "-i",
        dest,
        "-vf",
        "extractplanes=y",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-",
    )
    left, right = plane[32 * 194 + 32], plane[32 * 194 + 128]
    assert 16 <= left < right <= 235
    # Merely reducing bit depth and replacing color tags yields 100 and 150.
    assert max(abs(left - 100), abs(right - 150)) > 8


def test_whole_file_with_empty_first_audio_track(tmp_path, prepare):
    source, dest = tmp_path / "empty-audio.mkv", tmp_path / "ready.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=192x128:r=5:d=1",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=mono:d=1",
        "-af",
        "aselect=0",
        "-c:v",
        "ffv1",
        "-c:a",
        "pcm_s16le",
        source,
    )
    assert [s["codec_name"] for s in media.streams(source)] == [
        "ffv1",
        "pcm_s16le",
    ]
    assert ffmpeg("-i", source, "-map", "0:a:0", "-f", "s16le", "-") == b""
    prepare(source, dest)
    tracks, _, count = verify_upscale_input(dest)
    assert [s["codec_name"] for s in tracks] == ["h264"]
    assert count == 5


def test_failed_conversion_keeps_existing_output(tmp_path, prepare):
    source, dest = tmp_path / "audio.wav", tmp_path / "ready.mp4"
    ffmpeg("-f", "lavfi", "-i", "sine=duration=0.1", source)
    dest.write_bytes(b"existing output")
    with pytest.raises(CommandError, match="no video stream"):
        prepare(source, dest, "--force")
    assert dest.read_bytes() == b"existing output"
    assert set(tmp_path.iterdir()) == {source, dest}
