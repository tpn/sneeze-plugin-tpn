# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Exercise live playback against the lossless encoders used by Turbo."""

import os
import shutil
import subprocess
import time
from fractions import Fraction

import pytest


def test_live_finalizes_video_when_source_audio_is_dropped(
    tmp_path, monkeypatch
):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    from sneeze.tpn.video_upscale.media import finalize_audio, streams

    live = tmp_path / "live.mp4"
    final = tmp_path / "final.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=24",
            "-frames:v",
            "2",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-movflags",
            "+empty_moov+default_base_moof+frag_keyframe",
            str(live),
        ],
        check=True,
    )
    monkeypatch.setenv("VSR_LIVE", "1")
    finalize_audio(
        live,
        tmp_path / "source.mp4",
        final,
        [{"index": 1}],
        [],
        0,
        Fraction(2, 24),
    )
    (video,) = streams(final)
    assert video["codec_type"] == "video" and video["nb_frames"] == "2"


@pytest.mark.parametrize("encoder", ["cpu", "nvenc"])
def test_live_mp4_plays_while_encoder_is_open(tmp_path, encoder):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg required")
    if encoder == "nvenc":
        adapter = pytest.importorskip("encode_rtx")
        if (
            not shutil.which("nvidia-smi")
            or subprocess.run(
                ["nvidia-smi", "-i", adapter.RTX_UUID], capture_output=True
            ).returncode
        ):
            pytest.skip("Requires the configured codec GPU")
    from sneeze.tpn.video_upscale.worker_io import FFmpegEncoder, open_encoder

    rate = Fraction(24000, 1001)
    width, height = 256, 160
    frame = np.random.default_rng(42).integers(
        0, 256, (height, width, 3), dtype=np.uint8
    )
    frames = [np.roll(frame, i, axis=1) for i in range(65)]
    live = tmp_path / "output.mp4"
    live.touch()
    encoded = tmp_path / "video.mp4"
    os.link(live, encoded)
    writer = FFmpegEncoder(encoded, encoder, width, height, rate, live=True)
    ffmpeg = ["ffmpeg", "-nostdin", "-v", "error"]

    def decode(path, *, limit=None):
        cmd = [*ffmpeg, "-i", str(path)]
        if limit is not None:
            cmd += ["-frames:v", str(limit)]
        return subprocess.run(
            [*cmd, "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
            check=True,
            capture_output=True,
            timeout=10,
        ).stdout

    try:
        for frame in frames[:17]:
            writer.append_data(frame)
        # Let the encoder flush the initial fragment. No more frames arrive
        # while this independent reader opens and decodes the current prefix.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if prefix := decode(live):
                    break
            except subprocess.CalledProcessError:
                pass
            time.sleep(0.05)
        else:
            pytest.fail("Growing MP4 had no playable fragment")
        assert 0 < len(prefix) <= 17 * width * height * 3 // 2

        # Keep a reader on this inode as FFmpeg appends later fragments.
        cmd = [
            *ffmpeg,
            "-follow",
            "1",
            "-seekable",
            "0",
            "-analyzeduration",
            "0",
            "-probesize",
            "32",
            "-i",
            str(live),
            "-frames:v",
            "36",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as player:
            try:
                for frame in frames[17:]:
                    writer.append_data(frame)
                digest, _ = player.communicate(timeout=5)
                assert player.returncode == 0
            finally:
                if player.poll() is None:
                    player.kill()
    finally:
        writer.close()

    ordinary = tmp_path / "ordinary.mp4"
    with open_encoder(ordinary, encoder, width, height, str(rate)) as write:
        for frame in frames:
            write(frame)
    reference = decode(ordinary)
    assert decode(live) == reference
    assert reference.startswith(prefix)
    expected = subprocess.check_output(
        [
            *ffmpeg,
            "-i",
            ordinary,
            "-frames:v",
            "36",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ]
    )
    assert digest == expected
    capture = cv2.VideoCapture(str(live))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)
    finally:
        capture.release()
