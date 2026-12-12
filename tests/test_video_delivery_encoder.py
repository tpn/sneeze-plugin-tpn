# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Check compact source-rate MP4 output and playback during encoding."""

import json
import shutil
import subprocess
import time
from fractions import Fraction

import pytest


@pytest.mark.parametrize(
    "qp, qindex", [(1, 4), (20, 80), (61, 244), (62, 249), (63, 255)]
)
def test_av1_nvenc_uses_the_libaom_quantizer_scale(qp, qindex):
    from sneeze.tpn.video_upscale.delivery import encoder_options

    hw = encoder_options("nvenc", "av1", qp, "p6", 24)
    assert hw[hw.index("-qp") + 1] == str(qindex)
    sw = encoder_options("cpu", "av1", qp, "p6", 24)
    assert sw[sw.index("-qmax") + 1] == str(qp)


def require_media(backend):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    pytest.importorskip("cv2")
    if backend == "nvenc":
        adapter = pytest.importorskip("encode_rtx")
        if (
            not shutil.which("nvidia-smi")
            or subprocess.run(
                ["nvidia-smi", "-i", adapter.RTX_UUID], capture_output=True
            ).returncode
        ):
            pytest.skip("Requires the configured codec GPU")


def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-count_packets",
            "-select_streams",
            "v:0",
            "-of",
            "json",
            path,
        ]
    )
    return json.loads(raw)["streams"][0]


def decode(path, limit=1):
    return subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-frames:v",
            str(limit),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-threads:v",
            "1",
            "-",
        ],
        capture_output=True,
        timeout=10,
        check=True,
    ).stdout


@pytest.mark.parametrize(
    "rate", [Fraction(73411200, 2449487), Fraction(300000000, 10010011)]
)
def test_large_rational_rate_survives_hevc_encode_and_audio_remux(
    tmp_path, monkeypatch, rate
):
    require_media("cpu")
    from sneeze.tpn.video_upscale import media
    from sneeze.tpn.video_upscale.worker_io import FFmpegEncoder

    # The default clock rounds the first rate. Even an explicit clock
    # rounds the second if FFmpeg receives a floating-point expression.
    count = 45
    monkeypatch.setenv("VSR_CODEC", "hevc")
    silent = tmp_path / "video.mp4"
    writer = FFmpegEncoder(silent, "cpu", 32, 32, rate)
    try:
        for _ in range(count):
            writer.append_data(bytes(32 * 32 * 3))
    finally:
        writer.close()
    source = tmp_path / "audio.m4a"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", source],
        check=True,
    )
    dest = tmp_path / "output.mp4"
    tracks = media.streams(source)
    media.finalize_audio(
        silent, source, dest, tracks, ["copy"], 0, count / rate
    )
    result = media.streams(dest)
    assert [s["codec_name"] for s in result] == ["hevc", "aac"]
    info = media.video(result)
    assert Fraction(info["avg_frame_rate"]) == rate
    assert media.timestamps(dest, info, rate) == (count, 0)
    assert info["duration_ts"] * Fraction(info["time_base"]) == count / rate


@pytest.mark.parametrize("codec,tag", [("hevc", "hvc1"), ("av1", "av01")])
@pytest.mark.parametrize("backend", ["cpu", "nvenc"])
@pytest.mark.parametrize(
    ("live", "rate"),
    [
        (False, Fraction(24000, 1001)),
        (True, Fraction(24000, 1001)),
        (False, Fraction(300000000, 10010011)),
    ],
    ids=["complete", "live", "large-rate"],
)
def test_delivery_codec_and_live_prefix(
    tmp_path, monkeypatch, codec, tag, backend, live, rate
):
    require_media(backend)
    import numpy as np

    from sneeze.tpn.video_upscale import media
    from sneeze.tpn.video_upscale.worker_io import FFmpegEncoder

    width, height = 256, 160
    frame = np.random.default_rng(42).integers(
        0, 256, (height, width, 3), dtype=np.uint8
    )
    monkeypatch.setenv("VSR_CODEC", codec)
    monkeypatch.setenv("VSR_QP", "22")
    monkeypatch.setenv("VSR_PRESET", "p5")
    output = tmp_path / "result.mp4"
    writer = FFmpegEncoder(output, backend, width, height, rate, live=live)
    try:
        for index in range(33):
            writer.append_data(np.roll(frame, index, 1))
        if live:
            # The writer is still open and deliberately receives no further
            # frames until the independent reader plays the first fragment.
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    if len(decode(output, 4)) == 4 * frame.nbytes:
                        break
                except subprocess.CalledProcessError:
                    pass
                time.sleep(0.05)
            else:
                pytest.fail("Growing video could not yet be decoded")
        for index in range(33, 45):
            writer.append_data(np.roll(frame, index, 1))
    finally:
        writer.close()
    info = probe(output)
    assert info["codec_name"] == codec and info["codec_tag_string"] == tag
    assert int(info["nb_read_packets"]) == 45
    assert Fraction(info["avg_frame_rate"]) == rate and info["start_pts"] == 0
    assert media.timestamps(output, info, rate) == (45, 0)
    assert (info["width"], info["height"]) == (width, height)
    assert (info["pix_fmt"], info["color_space"]) == ("yuv420p", "bt709")


@pytest.mark.parametrize("codec", ["hevc", "av1"])
@pytest.mark.parametrize("size", [(2, 2), (2, 50), (50, 2)])
def test_small_cpu_delivery_raster(tmp_path, monkeypatch, codec, size):
    require_media("cpu")
    import numpy as np

    from sneeze.tpn.video_upscale.worker_io import open_encoder

    width, height = size
    output = tmp_path / "tiny.mp4"
    frame = np.full((height, width, 3), 128, np.uint8)
    monkeypatch.setenv("VSR_CODEC", codec)
    with open_encoder(output, "cpu", width, height, "24") as send:
        send(frame)
    info = probe(output)
    assert (info["width"], info["height"]) == size
    assert len(decode(output)) == frame.nbytes
