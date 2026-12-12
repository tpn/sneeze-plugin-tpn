# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson

import shutil
import subprocess
import sys
from fractions import Fraction

import pytest

from sneeze.tpn.video_upscale import media


@pytest.mark.parametrize(
    ("model", "attributes", "reason"),
    [
        ("sparse", {}, "CPU input only"),
        ("ltx", {}, "CPU input only"),
        ("turbo", {"codec_name": "hevc"}, "got hevc"),
        ("seedvr2", {"color_space": "smpte170m"}, "color_space=bt709"),
        ("turbo", {"sample_aspect_ratio": "16:15"}, "pixel aspect"),
        ("turbo", {"side_data_list": [{"rotation": 90}]}, "orientation"),
        ("seedvr2", {"codec_name": "av1", "width": 255}, "even stored"),
        ("turbo", {"codec_name": "av1", "pix_fmt": "yuv444p"}, "4:2:0"),
    ],
)
def test_ineligible_source_skips_probe(
    monkeypatch, model, attributes, reason
):
    monkeypatch.setattr(media, "probe_nvdec", lambda *_: pytest.fail("probe"))
    info = dict(media.H264_NVDEC_FORMAT, width=256, height=144)
    info.update(attributes)
    # A prepared-looking filename alone cannot select hardware.
    source = "example-compatible.mp4"
    decoder, message = media.select_decoder(model, source, info, {})
    assert decoder == "cpu" and reason in message
    with pytest.raises(ValueError, match=reason):
        media.select_decoder(model, source, info, {"VSR_DECODER": "nvdec"})


def test_transformed_av1_uses_its_normalizing_hardware_reader(monkeypatch):
    calls = []
    monkeypatch.setattr(
        media, "probe_nvdec", lambda *args: calls.append(args)
    )
    info = dict(
        codec_name="av1",
        width=258,
        height=146,
        pix_fmt="yuv420p10le",
        side_data_list=[{"rotation": 90}],
        sample_aspect_ratio="16:17",
    )
    assert media.select_decoder("turbo", "clip.mp4", info, {}) == (
        "nvdec",
        None,
    )
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("model", "requested", "unavailable", "selected"),
    [
        ("turbo", "auto", False, "nvdec"),
        ("seedvr2", "auto", True, "cpu"),
        ("turbo", "nvdec", True, None),
        ("seedvr2", "cpu", False, "cpu"),
    ],
)
def test_trimmed_model_receives_resolved_decoder(
    tmp_path, monkeypatch, capsys, model, requested, unavailable, selected
):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("Requires FFmpeg and ffprobe")
    source = tmp_path / "exercise.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=256x144:rate=25",
            "-frames:v",
            "12",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-chroma_sample_location",
            "left",
            source,
        ],
        check=True,
    )
    monkeypatch.setenv("VSR_DECODER", requested)
    monkeypatch.setenv("VSR_ENCODER", "cpu")
    monkeypatch.setenv("VSR_CODEC", "lossless")
    monkeypatch.setenv("VSR_START", "0.10")
    monkeypatch.setenv("VSR_END", "0.25")

    def probe(path, env):
        assert requested != "cpu"
        assert path == source and env["JOB_INPUT_CODEC"] == "h264"
        assert env["JOB_FIRST_FRAME"] == "3" and env["JOB_COUNT"] == "4"
        first = int(env["JOB_FIRST_PTS"]) * Fraction(env["JOB_TIME_BASE"])
        assert first == Fraction(3, 25)
        return "codec GPU unavailable" if unavailable else None

    monkeypatch.setattr(media, "probe_nvdec", probe)
    run = subprocess.run

    class ModelStarted(Exception):
        pass

    def dispatch(cmd, **kwargs):
        if cmd[:2] != [sys.executable, "-u"]:
            return run(cmd, **kwargs)
        assert cmd[2].name == f"{model}.py"
        assert kwargs["env"]["VSR_DECODER"] == selected
        assert kwargs["env"]["JOB_FIRST_FRAME"] == "3"
        raise ModelStarted

    monkeypatch.setattr(media.subprocess, "run", dispatch)
    if selected is None:
        with pytest.raises(ValueError, match="nvdec.*codec GPU unavailable"):
            media.main(model, source)
        return
    with pytest.raises(ModelStarted):
        media.main(model, source)
    message = capsys.readouterr().out
    label = "RTX NVDEC" if selected == "nvdec" else "OpenCV CPU"
    assert f"({label} input)" in message
    assert ("codec GPU unavailable" in message) == unavailable
