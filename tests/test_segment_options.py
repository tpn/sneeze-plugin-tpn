# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Command discovery, timestamp resolution, and destination safety."""

import sys
from types import ModuleType

import pytest
from sneeze.plugin import PluginSpec

from sneeze import cli as sneeze_cli
from sneeze.tpn.video_upscale.segment_options import (
    segment_options,
    segment_times,
)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("1:17", "+60", ("77", "137", "60")),
        ("1:17", "2:17", ("77", "137", None)),
        (None, "+1:00", ("0", "60", "60")),
        ("2.5", None, ("2.5", None, None)),
        ("1:02:03.05", "+0:00:00.95", ("3723.05", "3724", "0.95")),
        ("59.995", "+.006", ("59.995", "60.001", "0.006")),
    ],
)
def test_resolve_times(start, end, expected):
    assert segment_times(start, end) == expected


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (None, None),
        ("+1", None),
        ("-1", "+1"),
        ("2", "+0.00"),
        ("2", "1.99"),
        (None, "+"),
        ("1:60", None),
        ("1", "+1:60"),
        ("1", "++1"),
    ],
)
def test_reject_invalid_times(start, end):
    with pytest.raises(ValueError):
        segment_times(start, end)


@pytest.mark.parametrize(
    ("flags", "end", "expected_codec", "duration", "suffix"),
    [
        ([], "+60", "h264", "60", "137s"),
        (["--keyframe"], "+1:00", "copy", "60", "plus60s-copy"),
        (["--codec", "copy"], "+60", "copy", "60", "plus60s-copy"),
        (["--codec", "copy"], "2:17", "copy", None, "137s-copy"),
        (
            ["--keyframe", "--codec", "copy"],
            "2:17",
            "copy",
            None,
            "137s-copy",
        ),
    ],
)
def test_command_registration_and_dispatch(
    tmp_path, monkeypatch, flags, end, expected_codec, duration, suffix
):
    source = tmp_path / "example clip.mov"
    source.touch()
    calls = []
    segment = ModuleType("sneeze.tpn.video_upscale.segment")

    def capture(*args, duration):
        calls.append((args, duration))

    segment.extract_segment = capture
    monkeypatch.setitem(sys.modules, segment.__name__, segment)
    spec = PluginSpec("tpn-video", "sneeze.tpn.video_upscale", "test")
    monkeypatch.setattr(sneeze_cli, "discover_plugins", lambda: [spec])
    cli = sneeze_cli.CLI(
        program_name="sne",
        module_names=["sneeze"],
        introspect=True,
        auto_plugins=True,
    )
    assert (
        cli._commands_by_shortname["uv"]
        is cli._commands_by_name["upscale-video"]
    )
    cmd = cli._commands_by_name["extract-segment"]
    assert cmd is cli._commands_by_shortname["es"]
    cmd.run([*flags, "--start", "1:17", str(source), "--end", end])
    ((args, offset),) = calls
    assert offset == duration
    assert args[:-1] == (
        source,
        source.with_name(f"example clip-segment-77s-{suffix}.mp4"),
        "77",
        "137",
        expected_codec,
        False,
    )


@pytest.mark.parametrize("codec", ["h264", "hevc"])
def test_keyframe_conflicts_with_encoding_codec(tmp_path, codec):
    source = tmp_path / "input.mp4"
    source.touch()
    with pytest.raises(
        ValueError, match=f"--keyframe conflicts with --codec {codec}"
    ):
        segment_options(
            [source], {"start": "1", "codec": codec, "keyframe": True}
        )


def test_overrides_and_output_protection(tmp_path):
    source = tmp_path / "input.mp4"
    source.touch()
    assert segment_options([source], {"start": "7", "codec": "copy"})[
        1
    ] == source.with_name("input-segment-7s-end-copy.mp4")
    target = tmp_path / "excerpt.MP4"
    target.touch()
    options = {"end": "1", "codec": "hevc", "output": str(target)}
    with pytest.raises(ValueError, match="exists"):
        segment_options([source], options)
    assert segment_options([source], options | {"force": True}) == (
        source,
        target,
        "0",
        "1",
        "hevc",
        True,
    )
    target.unlink()
    target.hardlink_to(source)
    with pytest.raises(ValueError, match="overwrite the input"):
        segment_options([source], options | {"force": True})
    target.unlink()
    target.symlink_to(source)
    with pytest.raises(ValueError, match="regular file"):
        segment_options([source], options | {"force": True})


def test_unsupported_output(tmp_path):
    source = tmp_path / "input.mp4"
    source.touch()
    with pytest.raises(ValueError, match="--codec"):
        segment_options([source], {"end": "1", "codec": "unknown"})
    with pytest.raises(ValueError, match="extension"):
        segment_options([source], {"end": "1", "output": "example.mkv"})
