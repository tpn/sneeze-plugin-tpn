# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Dispatch whole-file and trimmed preparation through the installed CLI."""

import pytest
from sneeze.plugin import PluginSpec

from sneeze import cli
from sneeze.tpn.video_upscale import compatible


@pytest.mark.parametrize(
    ("flags", "filename", "start", "end", "encoder"),
    [
        ([], "a-compatible.mp4", "0", None, "auto"),
        (
            ["--start", "1:17", "--end", "+60", "--encoder", "cpu"],
            "a-compatible-77s-137s.mp4",
            "77",
            "137",
            "cpu",
        ),
    ],
)
def test_prepare_dispatch(
    tmp_path, monkeypatch, flags, filename, start, end, encoder
):
    source = tmp_path / "a.mov"
    source.touch()
    calls = []
    monkeypatch.setattr(
        compatible, "convert_compatible", lambda *args: calls.append(args)
    )
    spec = PluginSpec("tpn-video", "sneeze.tpn.video_upscale", "test")
    monkeypatch.setattr(cli, "discover_plugins", lambda: [spec])
    registry = cli.CLI(
        program_name="sne",
        module_names=["sneeze"],
        introspect=True,
        auto_plugins=True,
    )
    command = registry._commands_by_name["prepare-video"]
    assert registry._commands_by_shortname["pv"] is command
    command.run([*flags, str(source)])
    assert calls[0][:-2] == (
        source,
        tmp_path / filename,
        start,
        end,
        encoder,
        False,
    )
