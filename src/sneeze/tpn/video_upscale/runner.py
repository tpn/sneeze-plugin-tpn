# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Plan video upscaling jobs and run the pinned inference containers."""

import csv
import fcntl
import io
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import tomllib
import uuid
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from threading import current_thread, main_thread

from .sizing import parse_scale, parse_target_size
from .time_range import time_settings

WORKERS = Path(__file__).resolve().parent
IMAGE = (
    "vllm/vllm-openai@sha256:"
    "e3481489818d3e563cae517b84ab959cc8b69f85a9fbb771c189140131ffc65c"
)
LTX_IMAGE = (
    "lmsysorg/sglang@sha256:"
    "7f132b890eb6d55f6a8ded87f85e359434878d0fb7f6758582cf759ffb35b5d8"
)
LTX_PROMPT = (
    "Preserve the original scene, motion, colors and lighting. "
    "Refine natural details and textures."
)
CONFIG_PATH = (
    Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    / "sneeze/video-upscale.toml"
)


def read_installation(path):
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except FileNotFoundError:
        return {}


INSTALLATION = read_installation(CONFIG_PATH)
GB300 = INSTALLATION.get("gpu")
LOCK = INSTALLATION.get("lock", "/tmp/sneeze-video-upscale.lock")
DOCKER = ["sudo", "-n", "docker"]


@dataclass
class Job:
    model: str
    source: Path
    output: Path
    settings: dict
    preview: Path | None = None
    encoder_request: str = "auto"


def choice(options, key, default, allowed):
    value = options.get(key) or default
    if value not in allowed:
        names = ", ".join(allowed)
        raise ValueError(f"--{key.replace('_', '-')} must be one of {names}")
    return value


def number(options, key, default, low, high=None):
    value = options.get(key)
    if value is None:
        return default
    flag = "--" + key.replace("_", "-")
    try:
        value = int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{flag} expects an integer") from exc
    if value < low or (high is not None and value > high):
        bounds = f"{low}..{high}" if high is not None else f">= {low}"
        raise ValueError(f"{flag} must be {bounds}")
    return value


def settings(model, opts):
    uses_turbo = model in ("turbo", "sparse")
    result = {
        "encoder": choice(opts, "encoder", "auto", ("auto", "cpu", "nvenc")),
        "decoder": choice(opts, "decoder", "auto", ("auto", "cpu", "nvdec")),
        "audio": choice(
            opts, "audio", "auto", ("auto", "copy", "aac", "drop")
        ),
        "seed": number(
            opts,
            "seed",
            1 if uses_turbo else 42,
            0,
            2**32 - 1 - (1_000_000 if model == "seedvr2" else 0),
        ),
    }
    codec = choice(opts, "codec", "hevc", ("hevc", "av1", "lossless"))
    result["codec"] = codec
    if result["encoder"] == "auto":
        result["encoder"] = (
            "nvenc" if uses_turbo or codec != "lossless" else "cpu"
        )
    if codec == "lossless":
        if opts.get("qp") is not None or opts.get("preset") is not None:
            raise ValueError("--qp and --preset apply only to HEVC and AV1")
    else:
        low, high = (1, 63) if codec == "av1" else (0, 51)
        result["qp"] = number(opts, "qp", 20, low, high)
        if result["encoder"] == "nvenc":
            result["preset"] = choice(
                opts, "preset", "p6", tuple(f"p{n}" for n in range(1, 8))
            )
        elif opts.get("preset") is not None:
            raise ValueError("--preset requires --encoder auto or nvenc")
    if model in ("sparse", "ltx") and result["decoder"] == "auto":
        result["decoder"] = "cpu"
    shared_depth = number(opts, "lookahead", None, 0, 4)
    if model == "sparse" and result["decoder"] != "cpu":
        raise ValueError("Sparse Turbo requires --decoder auto or cpu")
    if model == "turbo":
        if opts.get("live"):
            result["live"] = "1"
        input_mode = choice(
            opts, "turbo_input", "prefetch", ("prefetch", "serial")
        )
        default_depth = 0 if input_mode == "serial" else 2
        depth = number(
            opts,
            "turbo_lookahead",
            default_depth if shared_depth is None else shared_depth,
            0,
            4,
        )
        mode = "prefetch" if depth else "serial"
        if opts.get("turbo_input") is not None and input_mode != mode:
            raise ValueError(
                f"Turbo lookahead {depth} requires --turbo-input {mode}. "
                "You can omit --turbo-input when setting the depth."
            )
        result.update(turbo_input=mode, turbo_lookahead=depth)
        result["turbo_decoder"] = choice(
            opts, "turbo_decoder", "fast", ("fast", "exact")
        )
        micro = number(opts, "turbo_microbatch", 2, 1, 4)
        if micro not in (1, 2, 4):
            raise ValueError("--turbo-microbatch accepts 1, 2 or 4")
        result["turbo_microbatch"] = micro
    elif model == "seedvr2":
        result["seed_lookahead"] = number(
            opts, "seed_lookahead", shared_depth or 0, 0, 4
        )
        batch = number(opts, "seed_batch", 17, 1)
        chunk = number(opts, "seed_chunk", 53, 1)
        overlap = number(opts, "seed_overlap", 4, 0)
        if (batch - 1) % 4:
            raise ValueError("--seed-batch must be 4n+1 (e.g. 9 or 17)")
        if overlap >= batch or overlap > chunk:
            raise ValueError(
                "Seed overlap must be below batch size and at most chunk size"
            )
        result.update(
            seed_batch=batch, seed_chunk=chunk, seed_overlap=overlap
        )
    elif model == "ltx":
        if result["decoder"] != "cpu":
            raise ValueError("LTX requires --decoder auto or cpu")
        prompt = opts.get("ltx_prompt")
        if prompt is not None and not prompt.strip():
            raise ValueError("--ltx-prompt requires nonempty text")
        strength = opts.get("ltx_strength")
        try:
            strength = float(strength) if strength is not None else 1.0
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "--ltx-strength expects a number from 0 to 1"
            ) from exc
        if not 0 <= strength <= 1:
            raise ValueError("--ltx-strength must be from 0 to 1")
        vae_tile = number(opts, "ltx_vae_tile", 2048, 512, 2048)
        if vae_tile not in (512, 1024, 1536, 2048):
            raise ValueError("--ltx-vae-tile accepts 512, 1024, 1536 or 2048")
        chunk = number(opts, "ltx_chunk", 241, 9, 241)
        if (chunk - 1) % 8:
            raise ValueError("--ltx-chunk must be 8n+1 (e.g. 17 or 241)")
        result.update(
            ltx_prompt=prompt or LTX_PROMPT,
            ltx_strength=strength,
            ltx_vae_tile=vae_tile,
            ltx_chunk=chunk,
        )
    return result


def codec_suffix(settings):
    codec = settings["codec"]
    if codec == "lossless":
        return "-lossless"
    qp, preset = settings["qp"], settings.get("preset", "p6")
    if codec == "hevc" and qp == 20 and preset == "p6":
        return ""
    suffix = f"-{codec}"
    if qp != 20:
        suffix += f"-qp{qp}"
    if preset != "p6":
        suffix += f"-{preset}"
    return suffix


def check_destination(path, force):
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"Output must have a .mp4 extension: {path}")
    if os.path.lexists(path):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Output must be a regular file: {path}")
        if not force:
            raise ValueError(
                f"Output exists: {path}. Choose another path or use --force."
            )


def requested_size(opts):
    """Return normalized worker settings and a filesystem-safe size label."""
    scale = opts.get("scale")
    target = opts.get("target_size")
    if scale is not None and target is not None:
        raise ValueError("Choose either --scale or --target-size")
    if target is not None:
        width, height = parse_target_size(target)
        label = f"{width or 'auto'}x{height or 'auto'}"
        return {"target_size": label}, label
    if scale is None:
        return {}, "2x"
    factor = parse_scale(scale)
    # Prefer a short decimal such as 1.5x. Keep the exact fraction in
    # the filename when rounding would collide with a different scale.
    label = f"{factor:g}"
    if Fraction(label) != factor:
        label = str(factor).replace("/", "over")
    return {"scale": str(factor)}, f"{label}x"


def plan(args, opts):
    if not args:
        raise ValueError(
            "Supply at least one input video. See sne upscale-video --help."
        )
    groups = {
        "both": ("turbo", "seedvr2"),
        "all": ("turbo", "seedvr2", "ltx"),
    }
    selected = choice(
        opts,
        "model",
        "turbo",
        (*groups["all"], "sparse", "sparse-turbo", *groups),
    )
    if selected == "sparse-turbo":
        selected = "sparse"
    models = groups.get(selected, (selected,))
    if opts.get("live") and "turbo" not in models:
        raise ValueError("--live requires Turbo (--model turbo, both or all)")
    size_settings, size_label = requested_size(opts)
    times = time_settings(opts.get("start_time"), opts.get("end_time"))
    time_suffix = ""
    if "start" in times:
        time_suffix += f"-from-{times['start']}"
    if "end" in times:
        time_suffix += f"-to-{times['end']}"
    if selected in ("ltx", "sparse") and opts.get("lookahead") is not None:
        raise ValueError("--lookahead applies only to Turbo and SeedVR2")
    specific = {
        "turbo": (
            "turbo_decoder",
            "turbo_microbatch",
            "turbo_input",
            "turbo_lookahead",
        ),
        "seedvr2": (
            "seed_batch",
            "seed_chunk",
            "seed_overlap",
            "seed_lookahead",
        ),
        "ltx": ("ltx_prompt", "ltx_strength", "ltx_vae_tile", "ltx_chunk"),
    }
    for model, keys in specific.items():
        for key in keys:
            if model not in models and opts.get(key) is not None:
                raise ValueError(
                    f"--{key.replace('_', '-')} requires {model} "
                    "among the selected models"
                )
    output = opts.get("output")
    directory = opts.get("output_dir")
    if output and (directory or len(args) * len(models) != 1):
        raise ValueError(
            "--output selects one result. Use --output-dir for a batch."
        )
    if directory:
        directory = Path(directory).expanduser().resolve()
        if directory.exists() and not directory.is_dir():
            raise ValueError(f"Output directory is a file: {directory}")
    sources = [Path(arg).expanduser().resolve() for arg in args]
    identities = set()
    for source in sources:
        if not source.is_file() or not os.access(source, os.R_OK):
            raise ValueError(f"Missing or unreadable input: {source}")
        stat = source.stat()
        identities.add((stat.st_dev, stat.st_ino))
    outputs = set()

    def reserve(dest):
        if dest.exists():
            st = dest.stat()
            if (st.st_dev, st.st_ino) in identities:
                raise ValueError(f"Output would overwrite an input: {dest}")
        if dest in outputs:
            raise ValueError(
                f"Two results would use {dest}. Choose distinct input stems."
            )
        check_destination(dest, opts.get("force"))
        outputs.add(dest)

    jobs = []
    for source in sources:
        for model in models:
            options = settings(model, opts) | size_settings | times
            suffix = time_suffix + codec_suffix(options)
            dest = (
                Path(output).expanduser()
                if output
                else (directory or source.parent)
                / f"{source.stem}-{model}-{size_label}{suffix}.mp4"
            )
            # Resolve the directory only so a final symlink is visible.
            dest = dest.parent.resolve() / dest.name
            reserve(dest)
            jobs.append(
                Job(
                    model,
                    source,
                    dest,
                    options,
                    encoder_request=opts.get("encoder") or "auto",
                )
            )
        if opts.get("compare"):
            size_suffix = "" if size_label == "2x" else f"-{size_label}"
            preview = dest.with_name(
                f"{source.stem}-{selected}{size_suffix}{suffix}-compare.mp4"
            )
            reserve(preview)
            jobs[-1].preview = preview
    return jobs


def mount(path, target, writable=False):
    fields = ["type=bind", f"src={path}", f"dst={target}"]
    if not writable:
        fields.append("readonly")
    buf = io.StringIO()
    csv.writer(buf).writerow(fields)
    return ["--mount", buf.getvalue().rstrip("\r\n")]


def container_command(job, stage, name):
    root = INSTALLATION.get("root")
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError(f"Set an absolute runtime root in {CONFIG_PATH}")
    if not isinstance(GB300, str) or not GB300.strip():
        raise ValueError(f"Set the inference GPU UUID in {CONFIG_PATH}")
    root = Path(root)
    paths = INSTALLATION.get("paths", {})
    if not isinstance(paths, dict):
        raise ValueError(f"Expected a [paths] table in {CONFIG_PATH}")

    def asset(key, default):
        value = paths.get(key, default)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Invalid [paths].{key} in {CONFIG_PATH}")
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"[paths].{key} must be relative to root")
        return root / path

    runtime = "turbo" if job.model == "sparse" else job.model
    allocator = INSTALLATION.get("pytorch_alloc_conf", {})
    if not isinstance(allocator, dict):
        raise ValueError(
            f"Expected a [pytorch_alloc_conf] table in {CONFIG_PATH}"
        )
    alloc_conf = allocator.get(runtime, "expandable_segments:True")
    if not isinstance(alloc_conf, str) or not alloc_conf.strip():
        raise ValueError(
            f"Invalid [pytorch_alloc_conf].{runtime} in {CONFIG_PATH}"
        )
    base = asset(runtime, runtime)
    ltx = job.model == "ltx"
    cache = base / "cache"
    if not cache.is_dir() or not (base / "models").is_dir():
        raise ValueError(f"Missing {job.model} model or cache at {base}")
    codec_dir = asset("codecs", "codecs")
    imports = [codec_dir, base, base / "fa4"]
    cwd = "/output"
    image = IMAGE
    if ltx:
        imports = [
            base,
            base / "comfy-runtime",
            base / "runtime",
            base / "comfy",
        ]
        if job.settings["encoder"] == "nvenc":
            imports.insert(0, codec_dir)
        cwd = str(base)
        image = LTX_IMAGE
    elif runtime == "turbo":
        src = asset("flashvsr", "flashvsr/source")
        imports.extend(
            [src.parent / "pinned-deps", src, src / "operators/flashvsr_attn"]
        )
    else:
        imports.extend([base / "deps", base / "source"])
        cwd = str(base / "source")
    codecs = job.settings
    # Auto probes the codec GPU inside the worker after inspecting the input.
    rtx = codecs["encoder"] == "nvenc" or codecs["decoder"] != "cpu"
    command = [
        *DOCKER,
        "run",
        "--rm",
        "--pull=never",
        "--init",
        "--name",
        name,
        "--network=none",
        "--shm-size=8g" if ltx else "--shm-size=4g",
        "--gpus",
        "all" if rtx else f"device={GB300}",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
    ]
    env = {
        "CUDA_VISIBLE_DEVICES": GB300,
        "VSR_ENCODER_REQUEST": job.encoder_request,
        "NVIDIA_DRIVER_CAPABILITIES": "compute,video,utility",
        "OMP_NUM_THREADS": "8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "IMAGEIO_FFMPEG_EXE": "/usr/bin/ffmpeg",
        "PYTORCH_ALLOC_CONF": alloc_conf,
        "HOME": cache,
        "TRITON_CACHE_DIR": cache / "triton",
        "PYTHONPATH": os.pathsep.join(map(str, imports)),
    }
    if "codec_gpu" in INSTALLATION:
        codec_gpu = INSTALLATION["codec_gpu"]
        if not isinstance(codec_gpu, str) or not codec_gpu.strip():
            raise ValueError(f"Set the codec GPU UUID in {CONFIG_PATH}")
        env["SNE_CODEC_GPU_UUID"] = codec_gpu
    if ltx:
        env.update(HF_HUB_OFFLINE="1", HF_HOME=cache / "huggingface")
    env.update({"VSR_" + k.upper(): v for k, v in job.settings.items()})
    for key, value in env.items():
        command.extend(["-e", f"{key}={value}"])
    source = "/input/source" + job.source.suffix.lower()
    if ltx:
        assets = asset("ltx_assets", "ltx-assets")
        command += mount(base, base) + mount(assets, assets)
        if rtx and codec_dir.is_dir() and codec_dir not in (base, assets):
            command += mount(codec_dir, codec_dir)
    else:
        command += mount(root, root)
    if job.model == "sparse" and "sparse_ffmpeg" in INSTALLATION:
        binary = INSTALLATION["sparse_ffmpeg"]
        if (
            not isinstance(binary, str)
            or not Path(binary).is_absolute()
            or not Path(binary).is_file()
            or not os.access(binary, os.X_OK)
        ):
            raise ValueError(
                "Set sparse_ffmpeg to an absolute executable file in "
                f"{CONFIG_PATH}"
            )
        command += mount(binary, "/sparse-ffmpeg")
    command += mount(cache, cache, True)
    command += mount(WORKERS, "/worker") + mount(job.source, source)
    command += mount(stage, "/output", True)
    return command + [
        "-w",
        cwd,
        "--entrypoint",
        "python3",
        image,
        "-u",
        "/worker/media.py",
        job.model,
        source,
    ]


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


@contextmanager
def guard_launch_or_cleanup():
    # Record the first signal while obtaining a child handle or removing
    # resources. Children keep their normal unblocked signal masks.
    if current_thread() is not main_thread():
        yield
        return
    pending = None

    def remember(signum, _frame):
        nonlocal pending
        if pending is None:
            pending = signum

    with ExitStack() as restore:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(signum, remember)
            restore.callback(signal.signal, signum, previous)
        yield
    if pending is not None:
        signal.raise_signal(pending)


def docker_control(arguments, timeout):
    # GNU timeout forwards TERM then KILL to its process group. It runs as
    # the caller; the only privileged executable is the configured Docker.
    command = ["timeout", "--kill-after=1", str(timeout), *DOCKER, *arguments]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            start_new_session=True,
            timeout=timeout + 3,
        )
    except subprocess.TimeoutExpired:
        result = None
    if result is None or result.returncode in (124, 137, -signal.SIGKILL):
        raise TimeoutError(
            f"Docker {arguments[0]} timed out after {timeout} seconds"
        )
    return result


def remove_container(container):
    for attempt in range(3):
        try:
            result = docker_control(["rm", "--force", container], 5)
            message = (
                result.stderr.strip()
                or f"Docker returned {result.returncode}"
            )
            if (
                result.returncode == 0
                or "no such container" in message.lower()
            ):
                return
        except TimeoutError as exc:
            message = str(exc)
        if attempt < 2:
            time.sleep(0.15)
    raise RuntimeError(
        f"Could not remove Docker container {container}: {message}"
    )


def create_container(arguments, name):
    # If the daemon created a container but its response was lost, the label
    # distinguishes this invocation even from a name collision.
    owner = f"sneeze.upscale.owner={uuid.uuid4().hex}"
    try:
        result = docker_control(["create", "--label", owner, *arguments], 30)
        if result.returncode:
            raise RuntimeError(
                result.stderr.strip()
                or f"Docker returned {result.returncode}"
            )
        container = result.stdout.strip()
        if not re.fullmatch("[a-f0-9]{64}", container):
            raise RuntimeError("Docker did not return a container ID")
        return container
    except (OSError, RuntimeError) as exc:
        try:
            found = docker_control(
                [
                    "ps",
                    "--all",
                    "--quiet",
                    "--no-trunc",
                    "--filter",
                    f"name=^/{name}$",
                    "--filter",
                    f"label={owner}",
                ],
                5,
            )
            if found.returncode:
                raise RuntimeError(
                    found.stderr.strip()
                    or f"Docker returned {found.returncode}"
                )
            for container in found.stdout.split():
                remove_container(container)
        except (OSError, RuntimeError) as cleanup:
            raise RuntimeError(
                f"Could not create {name}: {exc}. "
                f"Could not confirm cleanup: {cleanup}"
            ) from cleanup
        raise RuntimeError(f"Could not create {name}: {exc}") from exc


def reap_client(proc):
    if proc.poll() is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            # Removing the container also releases a privileged attach
            # client even when the caller cannot signal it directly.
            pass
        try:
            proc.wait(timeout=2)
            return
        except subprocess.TimeoutExpired:
            pass
    raise RuntimeError(f"Could not reap worker client process {proc.pid}")


@contextmanager
def worker_client(command, name, *, stderr=subprocess.STDOUT):
    container = None
    proc = None
    try:
        if command[: len(DOCKER) + 1] == [*DOCKER, "run"]:
            # Create cannot launch a worker. Obtain its identity before
            # starting it, even when Ctrl-C lands during daemon creation.
            with guard_launch_or_cleanup():
                args = command[len(DOCKER) + 1 :]
                container = create_container(args, name)
            command = [*DOCKER, "start", "--attach", container]
        with guard_launch_or_cleanup():
            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=stderr,
                text=True,
                errors="replace",
                bufsize=1,
                start_new_session=True,
            )
        yield proc
    except BaseException:
        with guard_launch_or_cleanup():
            try:
                if container is not None:
                    remove_container(container)
            finally:
                if proc is not None:
                    reap_client(proc)
        raise
    finally:
        if proc is not None:
            proc.stdout.close()


def monitor(command, name, report, verbose):
    tail = deque(maxlen=20)
    start = time.monotonic()
    frames = expected = 0
    last_count = None
    with worker_client(command, name) as proc:
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("VSR_PROGRESS "):
                _, completed, expected = line.split()
                frames, expected = int(completed), int(expected)
                if frames == last_count:
                    continue
                last_count = frames
                elapsed = time.monotonic() - start
                speed = frames / elapsed
                eta = (
                    duration((expected - frames) / speed)
                    if speed
                    else "pending"
                )
                percent = 100 * frames // expected
                report(
                    f"{frames}/{expected} frames ({percent}%)"
                    f"  {speed:.2f} fps  elapsed {duration(elapsed)}"
                    f"  ETA {eta}"
                )
            else:
                tail.append(line)
                if (
                    verbose
                    or line.startswith(
                        (
                            "Input ",
                            "Verified ",
                            "Loading ",
                            "Preparing ",
                            "Sparse Turbo",
                            "Finalizing ",
                            "Audio stream copy failed",
                        )
                    )
                    or "Chunk " in line
                    or " Phase " in line
                ):
                    report(line)
        status = proc.wait()
        if status:
            raise RuntimeError(
                f"Video worker exited {status}:\n" + "\n".join(tail)
            )
        if not frames or frames != expected:
            raise RuntimeError(
                f"Incomplete video worker progress ({frames}/{expected})"
            )
    return frames


@contextmanager
def cleanup_on_termination():
    if current_thread() is not main_thread():
        yield
        return

    interrupted = False

    def terminate(signum, _frame):
        nonlocal interrupted
        if interrupted:
            return
        interrupted = True
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    previous_term = signal.signal(signal.SIGTERM, terminate)
    try:
        previous_int = signal.signal(signal.SIGINT, terminate)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous_int)
    finally:
        signal.signal(signal.SIGTERM, previous_term)


@contextmanager
def gpu_lock(report):
    with open(LOCK, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            report("Waiting for the current GB300 upscale job to finish…")
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def same_entry(path, expected):
    try:
        return os.path.samestat(path.lstat(), expected)
    except FileNotFoundError:
        return False


@contextmanager
def staged_output(destination, force, live_report=None):
    check_destination(destination, force)
    directory = destination.parent
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        stage = Path(tempfile.mkdtemp(prefix=".sne-upscale-", dir=directory))
        cleanup.callback(shutil.rmtree, stage)
        candidate = stage / "verified.mp4"
        try:
            with publish_output(candidate, destination, force, live_report):
                yield candidate
        except Exception as exc:
            # Both workers promote verified.mp4 only after their checks pass.
            # This survives a lost exit status or a host progress error.
            saved = [
                f"{label}: {stage / filename}"
                for filename, label in (
                    ("verified.mp4", "Verified output MP4"),
                    ("unverified.mp4", "Unverified output MP4"),
                    ("rendered.mp4", "Video-only render"),
                )
                if (stage / filename).is_file()
            ]
            if saved:
                # Keep the bind mount's files in place, even on a full disk.
                cleanup.pop_all()
                detail = "\n".join(saved)
                raise RuntimeError(
                    f"{exc}\nPreserved files for recovery:\n{detail}"
                ) from exc
            raise


@contextmanager
def publish_output(candidate, destination, force, live_report):
    if live_report is None:
        yield
        if force:
            os.replace(candidate, destination)
        else:
            os.link(candidate, destination)
        return

    with ExitStack() as resources:
        # Give the encoder and the player two names for the same inode.
        # A player which already has it open can read the last fragment
        # even after the verified file with audio takes its place.
        growing = candidate.with_name("live.mp4")
        growing.touch(mode=0o600, exist_ok=False)
        live_stat = growing.stat()
        public = destination
        expected = live_stat
        if force and os.path.lexists(destination):
            # Keep the old inode alive so that unlinking and recreating the
            # destination during the render cannot recycle its identity.
            original = os.open(destination, os.O_PATH | os.O_NOFOLLOW)
            resources.callback(os.close, original)
            expected = os.fstat(original)
            if not stat.S_ISREG(expected.st_mode):
                raise ValueError(
                    f"Output must be a regular file: {destination}"
                )
            public = destination.with_name(
                f"{destination.stem}.live-{uuid.uuid4().hex}.mp4"
            )
        try:
            os.link(growing, public)
            live_report(f"Live playback after the first fragment: {public}")
            yield
            if not same_entry(destination, expected):
                raise ValueError(
                    f"Output changed during render: {destination}"
                )
            os.replace(candidate, destination)
        finally:
            if same_entry(public, live_stat):
                public.unlink()


def describe(job, index, count):
    config = "  ".join(
        f"{k.replace('_', '-')}={v}" for k, v in job.settings.items()
    )
    if "scale" not in job.settings and "target_size" not in job.settings:
        config += "  scale=2"
    title = f"[{index}/{count}] {job.model}  {job.source} → {job.output}"
    return f"{title}\n  {config}"


def execute(args, opts, stdout, stderr):
    jobs = plan(args, opts)
    if opts.get("quiet") and opts.get("verbose"):
        raise ValueError("Choose either --quiet or --verbose")

    tty_progress = stderr.isatty() and not opts.get("verbose")
    active_line = False

    def report(line):
        nonlocal active_line
        if opts.get("quiet"):
            return
        if tty_progress and " frames (" in line and "  ETA " in line:
            # On a terminal replace the previous count; keep 100% visible.
            complete = "(100%)" in line
            active_line = not complete
            print(
                "\r\x1b[K" + line,
                end="\n" if complete else "\r",
                file=stderr,
                flush=True,
            )
        else:
            prefix = "\r\x1b[K" if active_line else ""
            print(prefix + line, file=stderr, flush=True)
            active_line = False

    if opts.get("dry_run"):
        for index, job in enumerate(jobs, 1):
            print(describe(job, index, len(jobs)), file=stdout)
            if job.preview:
                print(f"  Side-by-side → {job.preview}", file=stdout)
        return

    force = opts.get("force")
    for _, group in groupby(enumerate(jobs, 1), lambda item: item[1].source):
        renders = []
        with cleanup_on_termination(), gpu_lock(report):
            for index, job in group:
                report(describe(job, index, len(jobs)))
                start = time.monotonic()
                live_report = report if "live" in job.settings else None
                with staged_output(
                    job.output, force, live_report
                ) as candidate:
                    name = f"sne-video-{uuid.uuid4().hex}"
                    command = container_command(job, candidate.parent, name)
                    report("Starting the container and checking the input…")
                    frames = monitor(
                        command, name, report, opts.get("verbose")
                    )
                elapsed = time.monotonic() - start
                report(
                    f"Finished in {elapsed:.1f}s · "
                    f"{frames / elapsed:.2f} end-to-end fps"
                )
                print(job.output, file=stdout, flush=True)
                renders.append((job.model, job.output))
                if job.preview:
                    from .compare import render_preview

                    with staged_output(job.preview, force) as candidate:
                        time_options = {
                            k: job.settings[k]
                            for k in ("start", "end")
                            if k in job.settings
                        }
                        render_preview(
                            job.source,
                            renders,
                            candidate,
                            report,
                            **time_options,
                        )
                    print(job.preview, file=stdout, flush=True)
