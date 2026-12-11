# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Protect sparse anchor sizing, scene resets, and trimmed input isolation."""

import os
import shutil
import subprocess
import sys
from fractions import Fraction
from types import SimpleNamespace

import pytest

from sneeze.tpn.video_upscale import (
    encoder_geometry,
    media,
    sparse,
    sparse_propagate,
)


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
    ("backend", "delivery", "delivery_qp", "codec", "qp"),
    [
        ("nvenc", "hevc", "47", "hevc", "20"),
        ("nvenc", "hevc", "8", "hevc", "8"),
        ("nvenc", "hevc", "0", "lossless", "0"),
        ("nvenc", "av1", "1", "lossless", "0"),
        ("nvenc", "lossless", "0", "lossless", "0"),
        ("cpu", "hevc", "12", "lossless", "0"),
    ],
)
def test_anchor_input_is_independent_of_seek_and_delivery(
    monkeypatch, backend, delivery, delivery_qp, codec, qp
):
    env = {
        "JOB_FIRST_FRAME": "99",
        "JOB_INPUT_CODEC": "av1",
        "JOB_FFMPEG_INPUT": "1",
        "VSR_CODEC": delivery,
        "VSR_QP": delivery_qp,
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
    ("split_ok", "standard_ok", "requested", "expected"),
    [
        (True, False, "auto", ("nvenc", True)),
        (False, True, "nvenc", ("nvenc", False)),
        (False, False, "auto", ("cpu", False)),
        (False, False, "nvenc", None),
    ],
)
def test_sparse_probes_the_split_writer_before_selecting_a_backend(
    monkeypatch, split_ok, standard_ok, requested, expected
):
    target = (3840, 2160)
    rate = Fraction(24000, 1001)
    monkeypatch.setenv("VSR_CODEC", "hevc")
    monkeypatch.setenv("VSR_QP", "12")
    monkeypatch.setitem(
        sys.modules, "encode_rtx", SimpleNamespace(RTX_UUID="test-gpu")
    )
    monkeypatch.setattr(sparse_propagate.os, "access", lambda *args: True)
    calls = []

    def probe(cmd, *, env, stdin, check):
        calls.append(cmd[0])
        assert cmd[0] == "/sparse-ffmpeg"
        assert cmd[cmd.index("-split_encode_mode") + 1] == "2"
        assert cmd[cmd.index("-qp") + 1] == "12"
        assert cmd[cmd.index("-framerate") + 1] == str(rate)
        assert cmd[cmd.index("-video_size") + 1] == "3840x2160"
        assert env["CUDA_VISIBLE_DEVICES"] == "test-gpu"
        assert os.fstat(stdin.fileno()).st_size == 3840 * 2160 * 3 // 2
        if not split_ok:
            raise subprocess.CalledProcessError(1, cmd)

    def standard(encoder, *args):
        calls.append(encoder)
        return None if standard_ok or encoder == "cpu" else "unsupported"

    monkeypatch.setattr(sparse_propagate.subprocess, "run", probe)
    monkeypatch.setattr(encoder_geometry, "encoder_error", standard)
    if expected is None:
        with pytest.raises(ValueError, match="--encoder cpu"):
            sparse_propagate.select_writer("nvenc", requested, *target, rate)
    else:
        assert (
            sparse_propagate.select_writer("nvenc", requested, *target, rate)
            == expected
        )
    expected_calls = ["/sparse-ffmpeg"]
    if not split_ok:
        expected_calls.append("nvenc")
    if expected == ("cpu", False):
        expected_calls.append("cpu")
    assert calls == expected_calls


def test_encoder_exit_status_survives_broken_output_pipe():
    cmd = [sys.executable, "-c", "raise SystemExit(7)"]
    with pytest.raises(subprocess.CalledProcessError) as failure:
        with sparse_propagate.pipe(cmd, stdin=subprocess.PIPE) as proc:
            proc.wait()
            proc.stdin.write(b"0123456789" * 32768)
    assert failure.value.returncode == 7


def test_stdin_close_preserves_primary_render_exception():
    cmd = [sys.executable, "-c", "raise SystemExit(7)"]
    with pytest.raises(ValueError, match="input frame"):
        with sparse_propagate.pipe(cmd, stdin=subprocess.PIPE) as proc:
            proc.wait()
            proc.stdin.write(b"buffered frame")
            raise ValueError("invalid input frame")


def test_each_sparse_shot_requires_fresh_fa4_dispatches(
    tmp_path, monkeypatch
):
    for key, value in dict(
        JOB_WIDTH="16",
        JOB_HEIGHT="16",
        JOB_COUNT="2",
        JOB_RATE="24",
        VSR_ENCODER="cpu",
    ).items():
        monkeypatch.setenv(key, value)
    source = tmp_path / "input.mp4"
    shots = [(0, source, 1), (1, source, 1)]
    monkeypatch.setattr(sparse, "select_anchors", lambda *a: ([0, 1], shots))
    dispatches = {}

    def infer(request):
        if not dispatches:
            dispatches["first shot"] = 8
        return SimpleNamespace(frames=1)

    turbo = SimpleNamespace(
        INPUT_MULTIPLE=16,
        install_io=lambda *args, **kw: None,
        load_model=lambda *args: SimpleNamespace(infer=infer),
        InferenceRequest=SimpleNamespace,
        sparse_fa4=SimpleNamespace(dispatches=dispatches),
    )
    monkeypatch.setitem(sys.modules, "turbo", turbo)
    with pytest.raises(RuntimeError, match="frame 1.*0 FA4 sparse calls"):
        sparse.render(source, tmp_path / "result.mp4")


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
