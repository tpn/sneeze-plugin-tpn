# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Run standalone FFmpeg tools on the host or in the pinned local image."""

import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def native_client(command, errors, env=None):
    with subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=errors,
        text=True,
        errors="replace",
        env=env,
    ) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()


class SegmentRuntime:
    """Bind one source and a private output directory across FFmpeg calls."""

    def __init__(self, source, work, *, filename="segment.mp4"):
        if Path(filename).name != filename or filename in (".", "..", ""):
            raise ValueError("Expected a filename in the staging directory")
        self._input = Path(source).resolve(strict=True)
        self._work = Path(work).resolve(strict=True)
        self._tools = {
            tool: shutil.which(tool) for tool in ("ffmpeg", "ffprobe")
        }
        self._native = all(self._tools.values())
        self.source = (
            str(self._input)
            if self._native
            else "/input/source" + self._input.suffix
        )
        self.output = str(
            (self._work if self._native else Path("/output")) / filename
        )

    def _client(self, tool, args, errors, nvenc):
        if tool not in self._tools:
            raise ValueError(f"Unknown media tool: {tool}")
        codec_gpu = None
        if nvenc and sys.platform.startswith("linux"):
            from .runner import CONFIG_PATH, INSTALLATION

            codec_gpu = INSTALLATION.get("codec_gpu")
            if codec_gpu is not None and (
                not isinstance(codec_gpu, str) or not codec_gpu.strip()
            ):
                raise ValueError(f"Set the codec GPU UUID in {CONFIG_PATH}")
        if self._native:
            env = (
                dict(os.environ, CUDA_VISIBLE_DEVICES=codec_gpu)
                if codec_gpu
                else None
            )
            return native_client([self._tools[tool], *args], errors, env)

        if not sys.platform.startswith("linux") or not shutil.which("docker"):
            raise RuntimeError("Install ffmpeg and ffprobe on PATH")
        # Only the hardware encoding calls need access to a GPU.
        from .runner import DOCKER, IMAGE, mount, worker_client

        name = f"sne-segment-{uuid.uuid4().hex}"
        gpu_args = []
        if nvenc:
            gpu_args = [
                "--gpus",
                f"device={codec_gpu}" if codec_gpu else "all",
                "-e",
                "NVIDIA_DRIVER_CAPABILITIES=compute,video,utility",
            ]
            if codec_gpu:
                gpu_args += ["-e", f"CUDA_VISIBLE_DEVICES={codec_gpu}"]
        command = [
            *DOCKER,
            "run",
            "--rm",
            "--pull=never",
            "--init",
            "--network=none",
            *gpu_args,
            "--name",
            name,
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            *mount(self._input, self.source),
            *mount(self._work, "/output", True),
            "--entrypoint",
            tool,
            IMAGE,
            *args,
        ]
        return worker_client(command, name, stderr=errors)

    def run(self, tool, args, *, on_line=None, nvenc=False):
        """Return stdout, or stream its lines to on_line for long encodes."""
        with tempfile.TemporaryFile() as errors:
            with self._client(tool, args, errors, nvenc) as proc:
                if on_line is None:
                    output = proc.stdout.read()
                else:
                    for line in proc.stdout:
                        on_line(line.rstrip("\r\n"))
                    output = ""
                status = proc.wait()
            if status:
                # FFmpeg can log many errors on damaged input.
                errors.seek(max(0, errors.tell() - 4096))
                detail = errors.read().decode(errors="replace").strip()
                raise RuntimeError(f"{tool} exited {status}: {detail}")
            return output
