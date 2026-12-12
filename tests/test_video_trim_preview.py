# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from sneeze.tpn.video_upscale.compare import FONT, encode
from sneeze.tpn.video_upscale.media import streams, timestamps, video


@pytest.mark.skipif(
    not (
        shutil.which("ffmpeg")
        and shutil.which("ffprobe")
        and Path(FONT).is_file()
    ),
    reason="requires the preview FFmpeg runtime and font",
)
@pytest.mark.parametrize(
    "rate", [Fraction(10), Fraction(300000000, 10010011)]
)
def test_trimmed_input_panel_matches_independently_cut_source(
    tmp_path, monkeypatch, rate
):
    def ffmpeg(*args):
        return subprocess.check_output(
            ["ffmpeg", "-nostdin", "-v", "error", *args]
        )

    # A late, non-keyframe start on a video whose first PTS is nonzero.
    source = tmp_path / "source.mp4"
    ref = tmp_path / "reference.mp4"
    lossless = [
        "-c:v",
        "libx264",
        "-qp",
        "0",
        "-threads",
        "1",
        "-enc_time_base:v",
        f"{rate.denominator}:{rate.numerator}",
    ]
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=128x80:rate={rate}",
        "-frames:v",
        "30",
        *lossless,
        "-output_ts_offset",
        "4",
        source,
    )
    ffmpeg(
        "-i",
        source,
        "-vf",
        "trim=start_frame=17:end_frame=23,setpts=PTS-STARTPTS",
        *lossless,
        ref,
    )
    (tmp_path / "1").symlink_to(ref)
    input_panel = tmp_path / "0"
    input_panel.symlink_to(source)
    monkeypatch.setenv("VSR_START", f"{16.5 / rate:.9f}")
    monkeypatch.setenv("VSR_END", f"{22.5 / rate:.9f}")
    trimmed = tmp_path / "trimmed.mp4"
    partial = tmp_path / "preview.mp4"
    encode(["turbo"], tmp_path, partial, verified=trimmed)
    assert not partial.exists()
    info = video(streams(trimmed))
    assert Fraction(info["avg_frame_rate"]) == rate
    assert timestamps(trimmed, info, rate) == (6, 0)

    monkeypatch.delenv("VSR_START")
    monkeypatch.delenv("VSR_END")
    input_panel.unlink()
    input_panel.symlink_to(ref)
    control = tmp_path / "control.mp4"
    encode(["turbo"], tmp_path, control)
    checksum = ["-map", "0:v:0", "-f", "hash", "-hash", "sha256", "-"]
    assert ffmpeg("-i", trimmed, *checksum) == ffmpeg(
        "-i", control, *checksum
    )
