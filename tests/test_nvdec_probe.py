# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Exercise the NVDEC preflight watchdog without a GPU or model."""

import os
import subprocess
import sys

import pytest

from sneeze.tpn.video_upscale import nvdec_probe


@pytest.mark.parametrize("status", [124, 137, -9, "outer timeout"])
def test_nvdec_watchdog_reports_timeout(monkeypatch, status):
    def expire(args, *, timeout, **kwargs):
        assert 32 < timeout <= 35
        if status == "outer timeout":
            raise subprocess.TimeoutExpired(args, timeout)
        return subprocess.CompletedProcess(args, status)

    monkeypatch.setattr(nvdec_probe.subprocess, "run", expire)
    reason = nvdec_probe.probe_nvdec("input.mp4", {})
    assert reason == "NVDEC did not return a frame within 30 seconds"


def test_child_holding_stderr_cannot_block_probe(tmp_path, monkeypatch):
    # A child keeps the real diagnostic fd open until the test releases it.
    # This also exercises a noisy reader writing more than a pipe can hold.
    release = tmp_path / "release"
    exited = tmp_path / "exited"
    child = """
import pathlib, sys, time
for _ in range(100):
    if pathlib.Path(sys.argv[1]).exists():
        break
    time.sleep(0.05)
pathlib.Path(sys.argv[2]).touch()
"""
    supervisor = """
import os, subprocess, sys
subprocess.Popen([sys.executable, "-c", *sys.argv[1:]],
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
os.write(2, b"[driver] decoder failed " + b"x" * 1024 * 1024)
sys.exit(1)
"""
    run = subprocess.run

    def simulate(args, *, timeout, **kwargs):
        return run(
            [sys.executable, "-c", supervisor, child, release, exited],
            timeout=2,
            **kwargs,
        )

    monkeypatch.setattr(nvdec_probe.subprocess, "run", simulate)
    try:
        reason = nvdec_probe.probe_nvdec("input.mp4", os.environ.copy())
        assert reason.startswith("decoder failed ")
        assert len(reason) <= 1024
        assert not exited.exists()
    finally:
        release.touch()
