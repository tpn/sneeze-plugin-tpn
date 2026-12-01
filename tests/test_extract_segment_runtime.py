# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson

import sys

import pytest

from sneeze.tpn.video_upscale.segment_runtime import SegmentRuntime


def test_native_runtime_separates_probe_progress_and_errors(
    monkeypatch, tmp_path
):
    monkeypatch.setattr("shutil.which", lambda tool: sys.executable)
    source = tmp_path / "example input,1.mov"
    source.touch()
    runtime = SegmentRuntime(source, tmp_path)
    assert runtime.source == str(source)
    assert runtime.output == str(tmp_path / "segment.mp4")

    write = [
        "-c",
        "import sys; print('diagnostic', file=sys.stderr); print('progress')",
    ]
    assert runtime.run("ffprobe", write) == "progress\n"

    lines = []
    runtime.run("ffmpeg", write, on_line=lines.append)
    assert lines == ["progress"]

    with pytest.raises(RuntimeError) as err:
        runtime.run(
            "ffprobe",
            ["-c", "import sys; sys.stderr.write('a'*9000+'bad'); exit(1)"],
        )
    assert str(err.value).endswith("bad")
    assert len(str(err.value)) < 4200
