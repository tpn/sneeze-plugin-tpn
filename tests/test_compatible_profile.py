# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Exercise Afterglass display framing, frame timing and color conversion."""

import shutil
import subprocess
from fractions import Fraction

import pytest

from sneeze.tpn.video_upscale.compatible_profile import plan_profile


def info(**extra):
    video = dict(
        width=720,
        height=576,
        pix_fmt="yuv420p",
        field_order="progressive",
        avg_frame_rate="24000/1001",
    )
    return video | extra


def test_fit_display_then_pad():
    profile = plan_profile(
        info(sample_aspect_ratio="16:15", side_data_list=[{"rotation": -90}])
    )
    assert (profile.width, profile.height) == (576, 768)
    assert "scale=576:768:flags=lanczos" in profile.filters
    assert "setsar=1" in profile.filters
    profile = plan_profile(info(width=7199, height=4800))
    assert (profile.width, profile.height) == (4096, 2732)
    assert "scale=4096:2731:flags=lanczos" in profile.filters
    profile = plan_profile(info(width=71, height=61))
    assert (profile.width, profile.height) == (192, 128)
    assert "pad=192:128:floor((ow-iw)/2):floor((oh-ih)/2)" in profile.filters
    with pytest.raises(ValueError, match="quarter-turn"):
        plan_profile(info(side_data_list=[{"rotation": 35}]))


@pytest.mark.parametrize(
    ("avg", "nominal", "expected"),
    [
        ("24000/1001", "60", Fraction(24000, 1001)),
        ("0/0", "60000/1001", Fraction(60000, 1001)),
        ("120", "120", Fraction(60)),
        ("0/0", "0/0", Fraction(30)),
        ("1/2", "1/2", Fraction(30)),
    ],
)
def test_constant_rate(avg, nominal, expected):
    profile = plan_profile(info(avg_frame_rate=avg, r_frame_rate=nominal))
    assert profile.fps == expected
    assert f"fps={expected}:start_time=0:eof_action=pass" in profile.filters


def test_deinterlace_and_tag_assumptions():
    assert "bwdif=" not in plan_profile(info()).filters
    unknown = plan_profile(info(width=331, height=219, field_order="unknown"))
    assert "bwdif=mode=send_frame:deint=interlaced" in unknown.filters
    assert "min=bt709:tin=bt709:pin=bt709:rin=limited" in unknown.filters
    rgb = plan_profile(info(pix_fmt="0rgb", field_order="tt"))
    assert "bwdif=mode=send_frame:deint=all" in rgb.filters
    assert "min=gbr:tin=iec61966-2-1:pin=bt709:rin=full" in rgb.filters


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67"])
def test_hdr_pixels_are_tonemapped(transfer):
    # The same 10-bit gradient feeds both conversions. HDR metadata changes
    # the picture itself, not just the tags written into the H.264 headers.
    video = info(
        width=192,
        height=128,
        pix_fmt="yuv420p10le",
        avg_frame_rate="5",
        color_space="bt2020nc",
        color_primaries="bt2020",
    )

    def convert(trc):
        profile = plan_profile(video | {"color_transfer": trc})
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=192x128:r=5:d=0.4,format=yuv420p10le,"
            "geq=lum='64+800*X/W':cb=512:cr=512",
            "-vf",
            profile.filters,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-",
        ]
        return subprocess.check_output(command)

    sdr = convert("bt709")
    hdr = convert(transfer)
    assert len(hdr) == len(sdr) == 192 * 128 * 3 // 2
    assert len(set(hdr[:192])) > 8
    assert hdr[:192] != sdr[:192]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
@pytest.mark.parametrize(
    ("location", "expected_delta"),
    [
        ("left", 0),
        ("center", -3),
    ],
)
def test_left_sited_output_pixels(location, expected_delta):
    # Chroma rises 12 levels every two luma pixels. Moving center samples
    # half a luma pixel left must lower the interpolated Cb values by three.
    width, height = 192, 128
    plane = width * height
    cb = bytes(48 + 12 * min(x % 24, 24 - x % 24) for x in range(width // 2))
    frame = (
        bytes([128]) * plane
        + cb * (height // 2)
        + bytes([128]) * (plane // 4)
    )
    profile = plan_profile(
        info(
            width=width,
            height=height,
            avg_frame_rate="1",
            chroma_location=location,
        )
    )
    result = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-video_size",
            "192x128",
            "-framerate",
            "1",
            "-chroma_sample_location",
            location,
            "-i",
            "pipe:0",
            "-vf",
            profile.filters,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-",
        ],
        input=frame * 2,
    )
    # Stay clear of the interpolation kernel at each turn of the ramp.
    for x in range(4, 10):
        assert abs(result[plane + x] - cb[x] - expected_delta) <= 1
