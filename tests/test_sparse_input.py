# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Test sparse media normalization with real CFR video samples."""

import shutil
import subprocess
from array import array
from contextlib import contextmanager
from fractions import Fraction

import pytest

from sneeze.tpn.video_upscale import media, sparse_input

requires_ffmpeg = pytest.mark.skipif(
    not all(shutil.which(t) for t in ("ffmpeg", "ffprobe")),
    reason="FFmpeg and ffprobe are required",
)


def ffmpeg(*args, samples=None):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", *args],
        input=samples,
        capture_output=True,
        check=True,
    ).stdout


@contextmanager
def prepare(source, count, clip=None):
    info = media.video(media.streams(source))
    rate = Fraction(info["avg_frame_rate"])
    with sparse_input.sparse_source(
        source,
        source.parent,
        info,
        media.display_geometry(info),
        rate,
        count,
        clip or {},
        media.needs_display_transform(info),
    ) as result:
        yield result


def test_native_source_bypasses_preparation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sparse_input.subprocess,
        "run",
        lambda *a, **k: pytest.fail("native video was transcoded"),
    )
    src = tmp_path / "native.mp4"
    info = dict(media.OUTPUT_FORMAT, width=640, height=480)
    with sparse_input.sparse_source(
        src,
        tmp_path,
        info,
        (640, 480),
        Fraction(24),
        12,
        {},
        False,
    ) as (path, w, h):
        assert (path, w, h) == (src, 640, 480)


@pytest.mark.parametrize(
    ("width", "height", "matrix", "primaries"),
    [
        (720, 480, "smpte170m", "smpte170m"),
        (720, 576, "bt601", "bt470bg"),
        (1920, 1080, "bt709", "bt709"),
    ],
)
def test_untagged_yuv_uses_sdr_convention(width, height, matrix, primaries):
    chain = ",".join(
        sparse_input.color_filters(
            dict(width=width, height=height, pix_fmt="yuv420p"),
            width,
            height,
        )
    )
    assert f"in_color_matrix={matrix}" in chain
    assert f"primariesin={primaries}" in chain
    assert "in_range=tv" in chain


@requires_ffmpeg
def test_full_range_601_and_10_bit_samples_to_limited_709(tmp_path):
    w, h = 64, 32
    # Four neutral/colored flat patches. Stored 10-bit YUV444 values
    # include full-range black and white and nonsaturated chroma.
    patches = [
        (0, 512, 512),
        (512, 512, 512),
        (1023, 512, 512),
        (512, 615, 360),
    ]
    samples = array(
        "H",
        [
            patches[x // 16][p]
            for p in range(3)
            for _ in range(h)
            for x in range(w)
        ],
    )
    source = tmp_path / "601.mkv"
    ffmpeg(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv444p10le",
        "-s",
        f"{w}x{h}",
        "-r",
        "24",
        "-i",
        "-",
        "-c:v",
        "ffv1",
        "-color_range",
        "pc",
        "-colorspace",
        "smpte170m",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        source,
        samples=samples.tobytes(),
    )
    with prepare(source, 1) as (normalized, nw, nh):
        info = media.video(media.streams(normalized))
        assert (nw, nh) == (w, h)
        assert all(info[k] == v for k, v in media.OUTPUT_FORMAT.items())
        raw = ffmpeg(
            "-i", normalized, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"
        )
    assert not normalized.exists()
    at = [raw[16 * w + n] for n in (8, 24, 40, 56)]
    assert at[:3] == pytest.approx([16, 126, 235], abs=1)
    # Derive the Rec.709 luma and chroma from Rec.601 nonlinear RGB.
    y, cb, cr = (512 / 1023, (615 - 512) / 1023, (360 - 512) / 1023)
    r, b = y + 1.402 * cr, y + 1.772 * cb
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    y709 = 0.2126 * r + 0.7152 * g + 0.0722 * b
    uv = 8 * (w // 2) + 28
    actual = [at[3], raw[w * h + uv], raw[w * h + w * h // 4 + uv]]
    assert actual == pytest.approx(
        [
            16 + 219 * y709,
            128 + 224 * (b - y709) / 1.8556,
            128 + 224 * (r - y709) / 1.5748,
        ],
        abs=2,
    )


@requires_ffmpeg
@pytest.mark.parametrize(
    "rate", [Fraction(30000, 1001), Fraction(300000000, 10010011)]
)
def test_odd_anamorphic_rotation_and_fractional_trim(tmp_path, rate):
    w, h = 65, 47
    original = tmp_path / "stored.mp4"
    source = tmp_path / "rotated.mp4"
    raw = bytearray()
    for n in range(9):
        raw.extend(
            30 + 40 * (x >= w // 2) + 80 * (y >= h // 2) + n * 3
            for y in range(h)
            for x in range(w)
        )
        raw.extend([128] * (w * h * 2))
    ffmpeg(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv444p",
        "-s",
        f"{w}x{h}",
        "-r",
        str(rate),
        "-i",
        "-",
        "-vf",
        "setsar=2",
        "-c:v",
        "libx264",
        "-enc_time_base:v",
        f"{rate.denominator}:{rate.numerator}",
        "-qp",
        "0",
        "-color_range",
        "tv",
        "-color_primaries",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        original,
        samples=bytes(raw),
    )
    ffmpeg(
        "-display_rotation",
        "90",
        "-i",
        original,
        "-map",
        "0:v",
        "-c",
        "copy",
        source,
    )
    info = media.video(media.streams(source))
    assert Fraction(info["avg_frame_rate"]) == rate
    assert media.display_geometry(info) == (47, 130)
    first, stop, ticks = media.clip_frames(source, info, rate, "0.09", "0.19")
    clip = dict(
        JOB_FIRST_FRAME=str(first),
        JOB_FIRST_PTS=str(ticks),
        JOB_TIME_BASE=info["time_base"],
    )
    assert (first, stop) == (3, 6)
    with prepare(source, stop - first, clip) as (normalized, nw, nh):
        info = media.video(media.streams(normalized))
        assert (nw, nh) == (48, 130)
        assert not media.needs_display_transform(info)
        assert Fraction(info["avg_frame_rate"]) == rate
        assert media.timestamps(normalized, info, rate) == (3, 0)
        raw = ffmpeg(
            "-i",
            normalized,
            "-vf",
            "extractplanes=y",
            "-c:v",
            "rawvideo",
            "-f",
            "rawvideo",
            "-",
        )
    for n in range(3):
        plane = raw[n * nw * nh :]
        corners = [plane[y * nw + x] for y in (20, 110) for x in (8, 40)]
        assert corners == pytest.approx(
            [
                70 + (n + 3) * 3,
                150 + (n + 3) * 3,
                30 + (n + 3) * 3,
                110 + (n + 3) * 3,
            ],
            abs=1,
        )


@requires_ffmpeg
def test_untagged_hd_samples_survive_sparse_anchors_and_trim(tmp_path):
    from sneeze.tpn.video_upscale.sparse import select_anchors

    source = tmp_path / "untagged.mp4"
    rate = Fraction(24)
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=1280x720:r=24",
        "-frames:v",
        "10",
        "-c:v",
        "libx264",
        "-qp",
        "0",
        "-threads",
        "2",
        source,
    )
    info = media.video(media.streams(source))
    assert info.get("color_space") in (None, "unknown")
    frame_bytes = 1280 * 720 * 3 // 2

    def yuv(path):
        return ffmpeg(
            "-threads",
            "2",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            "-",
        )

    expected = yuv(source)
    with prepare(source, 10) as (native, w, h):
        assert (native, w, h) == (source, 1280, 720)
        ids, segments = select_anchors(native, tmp_path, rate, 10)
        assert len(segments) == 1
        clip = segments[0][1]
        tags = media.video(media.streams(clip))
        assert all(tags[k] == v for k, v in media.OUTPUT_FORMAT.items())
        assert yuv(clip) == b"".join(
            expected[i * frame_bytes : (i + 1) * frame_bytes] for i in ids
        )

    offset = dict(
        JOB_FIRST_FRAME="2",
        JOB_TIME_BASE=info["time_base"],
        JOB_FIRST_PTS=str(
            media.presentation_timestamps(source, info, rate)[2]
        ),
    )
    with prepare(source, 4, offset) as (trimmed, w, h):
        assert yuv(trimmed) == expected[2 * frame_bytes : 6 * frame_bytes]


@requires_ffmpeg
def test_media_finalizes_normalized_sparse_clip_with_original_audio(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=65x47:r=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=570:sample_rate=48000",
        "-t",
        "1",
        "-output_ts_offset",
        "2",
        "-pix_fmt",
        "yuv444p",
        "-c:v",
        "ffv1",
        "-c:a",
        "pcm_s16le",
        source,
    )
    originals = media.streams(source)
    start = media.timestamps(source, media.video(originals), Fraction(24))[1]
    assert start == 2
    monkeypatch.setattr(media, "WORK", tmp_path)
    monkeypatch.setenv("VSR_CODEC", "lossless")
    monkeypatch.setenv("VSR_ENCODER", "cpu")
    monkeypatch.setenv("VSR_START", "0.083")
    monkeypatch.setenv("VSR_END", "0.25")
    real_run = subprocess.run

    def model(command, **kwargs):
        if len(command) < 3 or not str(command[2]).endswith("/sparse.py"):
            return real_run(command, **kwargs)
        work, output = command[-2:]
        env = kwargs["env"]
        assert work != source and "JOB_FIRST_FRAME" not in env
        assert (env["JOB_WIDTH"], env["JOB_HEIGHT"]) == ("66", "48")
        assert (env["JOB_TARGET_WIDTH"], env["JOB_TARGET_HEIGHT"]) == (
            "130",
            "94",
        )
        assert env["JOB_COUNT"] == "4"
        return real_run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                work,
                "-vf",
                "scale=130:94,setsar=1",
                "-c:v",
                "libx264",
                "-qp",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_primaries",
                "bt709",
                "-an",
                output,
            ],
            check=True,
        )

    # Keep video square-pixel; the working raster rounds odd axes to even.
    monkeypatch.setattr(subprocess, "run", model)
    actual_mux = media.finalize_audio

    def mux(
        silent, original, dest, audio, codecs, clip_start, duration, **opts
    ):
        assert original == source
        assert abs(clip_start - (start + Fraction(2, 24))) <= Fraction(
            1, 1000
        )
        assert duration == Fraction(4, 24) and codecs == ["aac"]
        actual_mux(
            silent,
            original,
            dest,
            audio,
            codecs,
            clip_start,
            duration,
            **opts,
        )

    monkeypatch.setattr(media, "finalize_audio", mux)
    media.main("sparse", source)
    assert (tmp_path / "verified.mp4").is_file()
    assert not list(tmp_path.glob("sparse-input-*"))


@requires_ffmpeg
def test_untagged_rgb_full_range_srgb_to_video_transfer(tmp_path):
    source = tmp_path / "rgb.mkv"
    width, height = 64, 32
    # zimg maps SDR display light from sRGB into the BT.1886 video display.
    samples = bytes(
        v
        for _ in range(height)
        for x in range(width)
        for v in [(0, 64, 128, 255)[x // 16]] * 3
    )
    ffmpeg(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "24",
        "-i",
        "-",
        "-pix_fmt",
        "bgr0",
        "-c:v",
        "ffv1",
        source,
        samples=samples,
    )
    with prepare(source, 1) as (normalized, _, _):
        raw = ffmpeg(
            "-i", normalized, "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"
        )

    def video_code(value):
        s = value / 255
        linear = s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4
        return 16 + 219 * linear ** (1 / 2.4)

    assert [raw[16 * width + x] for x in (8, 24, 40, 56)] == pytest.approx(
        [video_code(v) for v in (0, 64, 128, 255)],
        abs=1,
    )
