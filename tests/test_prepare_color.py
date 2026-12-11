# SPDX-License-Identifier: Apache-2.0
"""Exercise the preparation helper with actual tagged FFmpeg inputs."""

import shutil
import subprocess
from pathlib import Path

import pytest

from sneeze.tpn.video_upscale import media, sparse_input


@pytest.fixture
def helper(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(Path(media.__file__).parent))
    monkeypatch.syspath_prepend(str(root / "tools/volt"))
    import prepare_worker

    return prepare_worker


@pytest.mark.skipif(
    not all(shutil.which(t) for t in ("ffprobe", "ffmpeg")),
    reason="FFmpeg and ffprobe are required",
)
@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67", "bt709"])
def test_prepare_bt2020_with_missing_primaries(
    transfer, helper, tmp_path, monkeypatch
):
    converted = []
    for name, primaries in (("tagged", ["-color_primaries", "bt2020"]),
                            ("unspecified", [])):
        source = tmp_path / f"{name}-input.mkv"
        result = tmp_path / f"{name}-output.mkv"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            "testsrc2=s=96x64:r=5:d=0.4", "-pix_fmt", "yuv420p10le",
            "-c:v", "ffv1", "-colorspace", "bt2020nc", "-color_trc",
            transfer, *primaries, source,
        ], check=True)
        monkeypatch.setattr(helper, "SOURCE", source)
        monkeypatch.setattr(helper, "RESULT", result)
        with pytest.raises(ValueError, match="Convert HDR"):
            media.validate_source(media.video(media.streams(source)), "cpu")
        with pytest.raises(ValueError, match="supply --tonemap"):
            helper.prepare(None, False)
        helper.prepare(None, True)
        converted.append(subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", result, "-f", "rawvideo", "-",
        ]))
    assert converted[0] == converted[1] and len(set(converted[0])) > 1
    monkeypatch.setattr(helper, "SOURCE", result)
    with pytest.raises(ValueError, match="omit --tonemap for SDR"):
        helper.prepare(None, True)


def test_report_unsupported_matrices(helper):
    info = dict(width=64, height=48, pix_fmt="yuv420p", color_space="ycgco")
    with pytest.raises(ValueError, match="color matrix 'ycgco'"):
        sparse_input.color_filters(info, 64, 48)
    info.update(color_space="bt2020c", color_transfer="smpte2084")
    with pytest.raises(ValueError, match="non-constant-luminance"):
        helper.hdr_filters(info, 64, 48, "yuv420p")
