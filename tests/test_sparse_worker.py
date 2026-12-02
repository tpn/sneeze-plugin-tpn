# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Protect sparse anchor sizing, scene resets, and trimmed input isolation."""

import os
import shutil
import subprocess
from fractions import Fraction

import pytest

from sneeze.tpn.video_upscale import media, sparse, sparse_propagate


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ((3840, 2160), (2560, 1440)),
        ((2160, 3840), (1440, 2560)),
        ((8000, 1000), (2560, 320)),
        ((100, 50), (100, 50)),
        ((2, 2), (2, 2)),
    ],
)
def test_anchor_canvas_respects_target(requested, expected):
    assert sparse.anchor_dimensions(*requested) == expected


@pytest.mark.parametrize(
    ("backend", "delivery", "codec", "qp"),
    [
        ("nvenc", "av1", "hevc", "20"),
        ("nvenc", "lossless", "lossless", "0"),
        ("cpu", "hevc", "lossless", "0"),
    ],
)
def test_anchor_input_is_independent_of_seek_and_delivery(
    monkeypatch, backend, delivery, codec, qp
):
    env = {
        "JOB_FIRST_FRAME": "99",
        "JOB_INPUT_CODEC": "av1",
        "JOB_FFMPEG_INPUT": "1",
        "VSR_CODEC": delivery,
        "VSR_QP": "47",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match="interrupted"):
        with sparse.anchor_environment(backend):
            assert not any(
                k in os.environ for k in env if k.startswith("JOB")
            )
            assert os.environ["VSR_CODEC"] == codec
            assert os.environ["VSR_QP"] == qp
            raise RuntimeError("interrupted")
    assert {k: os.environ[k] for k in env} == env


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((2560, 64), (256, 16)),
        ((64, 2560), (16, 256)),
        ((1280, 720), (320, 180)),
        ((2, 2), (16, 16)),
    ],
)
def test_flow_pyramid_supports_thin_rasters(size, expected):
    assert sparse_propagate.flow_dimensions(size) == expected


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")),
    reason="FFmpeg and ffprobe required",
)
def test_scene_cut_between_stride_frames_keeps_fractional_clock(tmp_path):
    rate = Fraction(24000, 1001)
    source = tmp_path / "source.mp4"
    y_values = [32] * 7 + [205] * 8 + [35] * 8
    raw = b"".join(bytes([v]) * 256 + bytes([128]) * 128 for v in y_values)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "16x16",
            "-r",
            str(rate),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-qp",
            "0",
            source,
        ],
        check=True,
        input=raw,
    )
    ids, shots = sparse.select_anchors(source, tmp_path, rate, len(y_values))
    assert ids == [0, 7, 8, 15, 16]
    assert [(first, length) for first, _, length in shots] == [
        (0, 1),
        (7, 2),
        (15, 2),
    ]
    for first, path, length in shots:
        info = media.video(media.streams(path))
        assert media.timestamps(path, info, rate) == (length, 0)
        decoded = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                path,
                "-pix_fmt",
                "yuv420p",
                "-f",
                "rawvideo",
                "-threads",
                "1",
                "-",
            ]
        )
        assert list(decoded[::384]) == [y_values[first]] * length
