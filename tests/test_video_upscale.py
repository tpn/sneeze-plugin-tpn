# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

from sneeze.tpn.video_upscale import runner


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "example input.mov"
    path.touch()
    return path


def test_defaults_and_model_order(source, tmp_path):
    other = tmp_path / "second.mp4"
    other.touch()
    (default,) = runner.plan([source], {})
    assert default.model == "turbo"
    assert default.output == source.with_name("example input-turbo-2x.mp4")
    output_dir = tmp_path / "4K"
    jobs = runner.plan(
        [source, other], {"model": "both", "output_dir": output_dir}
    )
    assert [(j.source, j.model, j.output) for j in jobs] == [
        (path, model, output_dir / f"{path.stem}-{model}-2x.mp4")
        for path in [source, other]
        for model in ["turbo", "seedvr2"]
    ]
    assert (
        default.settings
        == jobs[0].settings
        == {
            "encoder": "nvenc",
            "codec": "hevc",
            "qp": 20,
            "preset": "p6",
            "decoder": "auto",
            "seed": 1,
            "audio": "auto",
            "turbo_input": "prefetch",
            "turbo_lookahead": 2,
            "turbo_decoder": "fast",
            "turbo_microbatch": 2,
        }
    )
    assert jobs[1].settings == {
        "encoder": "nvenc",
        "codec": "hevc",
        "qp": 20,
        "preset": "p6",
        "decoder": "auto",
        "seed": 42,
        "audio": "auto",
        "seed_lookahead": 0,
        "seed_batch": 17,
        "seed_chunk": 53,
        "seed_overlap": 4,
    }


@pytest.mark.parametrize("name", ["sparse", "sparse-turbo"])
def test_sparse_model_uses_one_canonical_output_and_preview(source, name):
    from sneeze.tpn.video_upscale.compare import LABELS

    (job,) = runner.plan([source], {"model": name, "compare": True})
    assert job.model == "sparse" and LABELS[job.model] == "Sparse Turbo"
    assert job.output == source.with_name("example input-sparse-2x.mp4")
    assert job.preview == source.with_name("example input-sparse-compare.mp4")
    assert job.settings == {
        "encoder": "nvenc",
        "codec": "hevc",
        "qp": 20,
        "preset": "p6",
        "decoder": "cpu",
        "audio": "auto",
        "seed": 1,
    }


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("decoder", "nvdec"),
        ("live", True),
        ("lookahead", 0),
        ("turbo_decoder", "fast"),
    ],
)
def test_sparse_rejects_unused_controls(source, flag, value):
    with pytest.raises(ValueError, match="--" + flag.replace("_", "-")):
        runner.plan([source], {"model": "sparse-turbo", flag: value})


def test_sparse_worker_reuses_turbo_assets_and_optional_ffmpeg(
    source, tmp_path, monkeypatch
):
    base = tmp_path / "turbo-runtime"
    (base / "cache").mkdir(parents=True)
    (base / "models").mkdir()
    installation = {"root": str(tmp_path), "paths": {"turbo": base.name}}
    monkeypatch.setattr(runner, "INSTALLATION", installation)
    monkeypatch.setattr(runner, "GB300", "example-device")
    (job,) = runner.plan(
        [source],
        {
            "model": "sparse",
            "encoder": "cpu",
            "codec": "av1",
            "qp": 32,
            "seed": 0,
            "audio": "drop",
            "target_size": "autox1080",
        },
    )
    cmd = runner.container_command(job, tmp_path, "sparse-test")
    assert cmd[-3:] == ["/worker/media.py", "sparse", "/input/source.mov"]
    assert cmd[cmd.index("--gpus") + 1] == "device=example-device"
    assert "PYTORCH_ALLOC_CONF=expandable_segments:True" in cmd
    assert not any(arg.startswith("SNE_CODEC_GPU_UUID=") for arg in cmd)
    assert runner.mount(base / "cache", base / "cache", True)[1] in cmd
    lib = next(arg for arg in cmd if arg.startswith("PYTHONPATH="))
    assert str(base) in lib.split("=")[1].split(":")
    assert str(tmp_path / "flashvsr/source") in lib.split("=")[1].split(":")
    assert {
        "VSR_ENCODER=cpu",
        "VSR_CODEC=av1",
        "VSR_QP=32",
        "VSR_SEED=0",
        "VSR_AUDIO=drop",
        "VSR_TARGET_SIZE=autox1080",
    } <= set(cmd)
    assert all("/sparse-ffmpeg" not in arg for arg in cmd)

    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.touch()
    installation["sparse_ffmpeg"] = str(ffmpeg)
    with pytest.raises(ValueError, match="sparse_ffmpeg"):
        runner.container_command(job, tmp_path, "sparse-test")
    ffmpeg.chmod(0o700)
    cmd = runner.container_command(job, tmp_path, "sparse-test")
    assert runner.mount(ffmpeg, "/sparse-ffmpeg")[1] in cmd
    (dense,) = runner.plan([source], {})
    dense_cmd = runner.container_command(dense, tmp_path, "dense-test")
    assert runner.mount(ffmpeg, "/sparse-ffmpeg")[1] not in dense_cmd


@pytest.mark.parametrize("model", ["sparse", "turbo", "seedvr2", "ltx"])
def test_configured_codec_gpu_and_runtime_allocator(
    source, tmp_path, monkeypatch, model
):
    runtime = "turbo" if model == "sparse" else model
    base = tmp_path / runtime
    (base / "models").mkdir(parents=True)
    (base / "cache").mkdir()
    monkeypatch.setattr(runner, "GB300", "inference-uuid")
    installation = {
        "root": str(tmp_path),
        "codec_gpu": "encoder-uuid",
        "pytorch_alloc_conf": {runtime: "expandable_segments:False"},
    }
    monkeypatch.setattr(runner, "INSTALLATION", installation)
    (job,) = runner.plan([source], {"model": model})
    cmd = runner.container_command(job, tmp_path, "configured-worker")
    assert "CUDA_VISIBLE_DEVICES=inference-uuid" in cmd
    assert "SNE_CODEC_GPU_UUID=encoder-uuid" in cmd
    assert "PYTORCH_ALLOC_CONF=expandable_segments:False" in cmd


@pytest.mark.parametrize("model", ["turbo", "seedvr2"])
@pytest.mark.parametrize("decoder", ["auto", "cpu", "nvdec"])
def test_decoder_gpu_is_available_with_cpu_encoding(
    tmp_path, source, monkeypatch, model, decoder
):
    (tmp_path / model / "models").mkdir(parents=True)
    (tmp_path / model / "cache").mkdir()
    monkeypatch.setattr(
        runner, "INSTALLATION", {"root": str(tmp_path), "codec_gpu": "rtx"}
    )
    monkeypatch.setattr(runner, "GB300", "inference")
    (job,) = runner.plan(
        [source], {"model": model, "encoder": "cpu", "decoder": decoder}
    )
    cmd = runner.container_command(job, tmp_path, "worker")
    gpus = "device=inference" if decoder == "cpu" else "all"
    assert cmd[cmd.index("--gpus") + 1] == gpus
    assert f"VSR_DECODER={decoder}" in cmd
    assert "VSR_ENCODER=cpu" in cmd
    assert "CUDA_VISIBLE_DEVICES=inference" in cmd
    assert "SNE_CODEC_GPU_UUID=rtx" in cmd


def test_overrides_resolved_for_each_model(source):
    shared = {
        "encoder": "cpu",
        "decoder": "nvdec",
        "seed": 0,
        "audio": "drop",
    }
    turbo = {
        "turbo_decoder": "exact",
        "turbo_microbatch": 1,
        "turbo_input": "serial",
    }
    seed = {"seed_batch": 9, "seed_chunk": 33, "seed_overlap": 0}
    jobs = runner.plan([source], {"model": "both", **shared, **turbo, **seed})
    delivery = {"codec": "hevc", "qp": 20}
    assert jobs[0].settings == shared | delivery | turbo | {
        "turbo_lookahead": 0
    }
    assert jobs[1].settings == shared | delivery | seed | {
        "seed_lookahead": 0
    }


def test_all_includes_ltx_with_its_measured_defaults(source):
    turbo, seed, ltx = runner.plan(
        [source], {"model": "all", "compare": True}
    )
    assert (turbo.model, seed.model, ltx.model) == ("turbo", "seedvr2", "ltx")
    assert turbo.preview is None and seed.preview is None
    assert ltx.preview == source.with_name("example input-all-compare.mp4")
    assert ltx.output == source.with_name("example input-ltx-2x.mp4")
    assert ltx.settings == {
        "audio": "auto",
        "encoder": "nvenc",
        "codec": "hevc",
        "qp": 20,
        "preset": "p6",
        "decoder": "cpu",
        "seed": 42,
        "ltx_prompt": runner.LTX_PROMPT,
        "ltx_strength": 1.0,
        "ltx_vae_tile": 2048,
        "ltx_chunk": 241,
    }


@pytest.mark.parametrize(
    ("options", "suffix"),
    [
        ({"codec": "hevc", "qp": "20", "preset": "p6"}, ""),
        ({"codec": "av1"}, "-av1"),
        ({"qp": "0"}, "-hevc-qp0"),
        ({"codec": "hevc", "qp": "51"}, "-hevc-qp51"),
        ({"codec": "av1", "qp": "1"}, "-av1-qp1"),
        ({"codec": "av1", "qp": "63", "preset": "p3"}, "-av1-qp63-p3"),
        ({"codec": "lossless"}, "-lossless"),
    ],
)
def test_delivery_output_names_and_settings(source, options, suffix):
    jobs = runner.plan(
        [source], {"model": "all", "compare": True, "live": True, **options}
    )
    for job in jobs:
        assert job.output.name == f"{source.stem}-{job.model}-2x{suffix}.mp4"
        assert job.settings["codec"] == options.get("codec", "hevc")
        if job.settings["codec"] == "lossless":
            assert "qp" not in job.settings and "preset" not in job.settings
            expected = "nvenc" if job.model == "turbo" else "cpu"
            assert job.settings["encoder"] == expected
        else:
            assert job.settings["qp"] == int(options.get("qp", 20))
            assert job.settings["preset"] == options.get("preset", "p6")
    assert jobs[-1].preview.name == f"{source.stem}-all{suffix}-compare.mp4"


@pytest.mark.parametrize(
    ("options", "flag"),
    [
        ({"codec": "vvc"}, "--codec"),
        ({"qp": -1}, "--qp"),
        ({"qp": 52}, "--qp"),
        ({"codec": "av1", "qp": 0}, "--qp must be 1..63"),
        ({"codec": "av1", "qp": 64}, "--qp must be 1..63"),
        ({"preset": "p0"}, "--preset"),
        ({"encoder": "cpu", "preset": "p7"}, "--preset"),
        ({"codec": "lossless", "qp": 20}, "--qp"),
        ({"codec": "lossless", "preset": "p6"}, "--preset"),
    ],
)
def test_delivery_flag_errors(source, options, flag):
    with pytest.raises(ValueError, match=flag):
        runner.plan([source], options)


def test_render_needs_a_configured_runtime(source, tmp_path, monkeypatch):
    installation = runner.read_installation(tmp_path / "absent.toml")
    monkeypatch.setattr(runner, "INSTALLATION", installation)
    (job,) = runner.plan([source], {})
    with pytest.raises(ValueError, match="absolute runtime root"):
        runner.container_command(job, tmp_path, "test-worker")


def test_ltx_overrides_reach_its_offline_container(
    source, tmp_path, monkeypatch
):
    base = tmp_path / "model-runtime"
    (base / "cache").mkdir(parents=True)
    assets = tmp_path / "model-weights"
    (assets / "models").mkdir(parents=True)
    (base / "models").symlink_to(assets / "models")
    codecs = tmp_path / "codec-adapters"
    codecs.mkdir()
    config = tmp_path / "video-upscale.toml"
    config.write_text(
        f'root = "{tmp_path.as_posix()}"\n'
        'gpu = "example-device"\n'
        '[paths]\nltx = "model-runtime"\nltx_assets = "model-weights"\n'
        'codecs = "codec-adapters"\n'
    )
    installation = runner.read_installation(config)
    monkeypatch.setattr(runner, "INSTALLATION", installation)
    monkeypatch.setattr(runner, "GB300", installation["gpu"])
    opts = {
        "ltx_prompt": 'A reflection in "water".',
        "ltx_strength": "0.25",
        "ltx_vae_tile": 1024,
        "ltx_chunk": 17,
        "seed": 0,
    }
    (ltx,) = runner.plan([source], {"model": "ltx", **opts})
    cmd = runner.container_command(ltx, tmp_path, "ltx-test")
    assert cmd[-5:] == [
        runner.LTX_IMAGE,
        "-u",
        "/worker/media.py",
        "ltx",
        "/input/source.mov",
    ]
    assert cmd[cmd.index("--gpus") + 1] == "all"
    assert f"CUDA_VISIBLE_DEVICES={runner.GB300}" in cmd
    assert f"PYTHONPATH={codecs}:" in " ".join(cmd)
    assert cmd[cmd.index("-w") + 1] == str(base)
    for path in (assets, base, codecs):
        assert runner.mount(path, path)[1] in cmd
    assert "HF_HUB_OFFLINE=1" in cmd and "--network=none" in cmd
    for key, value in opts.items():
        assert f"VSR_{key.upper()}={value}" in cmd
    (ltx_cpu,) = runner.plan([source], {"model": "ltx", "encoder": "cpu"})
    cpu_cmd = runner.container_command(ltx_cpu, tmp_path, "ltx-cpu-test")
    assert cpu_cmd[cpu_cmd.index("--gpus") + 1] == f"device={runner.GB300}"
    assert runner.mount(codecs, codecs)[1] not in cpu_cmd


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("decoder", "nvdec"),
        ("lookahead", 0),
        ("ltx_strength", "nan"),
        ("ltx_strength", "inf"),
        ("ltx_strength", "-0.1"),
        ("ltx_strength", "bad"),
        ("ltx_strength", "1.01"),
        ("ltx_vae_tile", 600),
        ("ltx_chunk", 8),
        ("ltx_chunk", 242),
        ("ltx_chunk", 16),
        ("ltx_prompt", "  "),
    ],
)
def test_ltx_invalid_settings_report_the_option(source, key, value):
    with pytest.raises(ValueError, match="--" + key.replace("_", "-")):
        runner.plan([source], {"model": "ltx", key: value})


@pytest.mark.parametrize(
    ("model", "key", "value"),
    [
        ("turbo", "seed_batch", 17),
        ("turbo", "seed_chunk", 53),
        ("turbo", "seed_overlap", 0),
        ("seedvr2", "turbo_input", "prefetch"),
        ("seedvr2", "turbo_lookahead", 2),
        ("turbo", "seed_lookahead", 3),
        ("seedvr2", "turbo_decoder", "fast"),
        ("seedvr2", "turbo_microbatch", 2),
        ("seedvr2", "ltx_prompt", "water"),
        ("both", "ltx_strength", "0.5"),
        ("turbo", "ltx_chunk", 17),
        ("ltx", "seed_chunk", 17),
    ],
)
def test_unused_model_option_is_an_error(source, model, key, value):
    with pytest.raises(ValueError, match="--" + key.replace("_", "-")):
        runner.plan([source], {"model": model, key: value})


def test_duplicate_outputs_even_with_force(source, tmp_path):
    other = tmp_path / "other" / source.name
    other.parent.mkdir()
    other.touch()
    with pytest.raises(ValueError, match="Two results"):
        runner.plan(
            [source, other], {"output_dir": tmp_path / "out", "force": True}
        )


def test_input_is_protected_even_with_force_and_hard_links(tmp_path):
    source = tmp_path / "camera.mp4"
    source.write_bytes(b"input")
    alias = tmp_path / "another-name.mp4"
    alias.hardlink_to(source)
    for path in (source, alias):
        with pytest.raises(ValueError, match="overwrite an input"):
            runner.plan([source], {"output": path, "force": True})
    assert source.read_bytes() == b"input"


def test_dry_run_has_no_worker_or_filesystem_side_effects(
    source, tmp_path, monkeypatch, capsys
):
    def unexpected_worker(*args):
        pytest.fail("Dry run tried to start a worker")

    lock = tmp_path / "gpu.lock"
    dest = tmp_path / "missing" / "result.mp4"
    monkeypatch.setattr(runner, "container_command", unexpected_worker)
    monkeypatch.setattr(runner, "LOCK", lock)
    runner.execute(
        [source], {"output": dest, "dry_run": True}, sys.stdout, sys.stderr
    )
    out, err = capsys.readouterr()
    assert str(dest) in out and "encoder=nvenc" in out
    assert not err
    assert not dest.parent.exists()
    assert not lock.exists()


@pytest.mark.parametrize("fail", [False, True])
def test_execute_progress_and_atomic_replacement(
    source, tmp_path, monkeypatch, capsys, fail
):
    dest = tmp_path / "result.mp4"
    dest.write_bytes(b"original")
    monkeypatch.setattr(runner, "LOCK", tmp_path / "gpu.lock")

    def worker(job, stage, name):
        script = (
            "from pathlib import Path\n"
            "import sys\n"
            "Path(sys.argv[1]).write_bytes(b'candidate')\n"
            "print('VSR_PROGRESS 2 4', flush=True)\n"
        )
        if fail:
            script += "print('encoder failed')\nsys.exit(7)\n"
        else:
            script += "print('VSR_PROGRESS 4 4', flush=True)\n"
        return [
            sys.executable,
            "-c",
            script,
            str(Path(stage) / ("video.mp4" if fail else "verified.mp4")),
        ]

    monkeypatch.setattr(runner, "container_command", worker)
    opts = {"output": dest, "force": True}
    if fail:
        with pytest.raises(RuntimeError, match="encoder failed"):
            runner.execute([source], opts, sys.stdout, sys.stderr)
    else:
        runner.execute([source], opts, sys.stdout, sys.stderr)
    out, err = capsys.readouterr()
    assert "2/4 frames (50%)" in err
    assert "fps" in err and "ETA" in err
    if fail:
        assert not out
        assert dest.read_bytes() == b"original"
    else:
        assert "4/4 frames (100%)" in err
        assert out.strip() == str(dest)
        assert dest.read_bytes() == b"candidate"
    assert not list(tmp_path.glob(".sne-upscale-*"))


def test_sparse_stage_messages_are_visible_before_frame_progress():
    script = (
        "print('Preparing square-pixel input')\n"
        "print('Sparse Turbo: enhancing anchor frames')\n"
        "print('VSR_PROGRESS 2 2')"
    )
    messages = []
    count = runner.monitor(
        [sys.executable, "-c", script], "sparse", messages.append, False
    )
    assert count == 2
    assert messages[:2] == [
        "Preparing square-pixel input",
        "Sparse Turbo: enhancing anchor frames",
    ]
    assert "2/2 frames (100%)" in messages[-1]


def test_progress_reaches_100_percent_only_on_the_last_frame():
    script = "for n in (30573, 30588): print(f'VSR_PROGRESS {n} 30588')"
    messages = []
    runner.monitor(
        [sys.executable, "-c", script], "turbo", messages.append, False
    )
    assert "30573/30588 frames (99%)" in messages[0]
    assert "30588/30588 frames (100%)" in messages[1]


def test_comparison_reserved_before_rendering(source, tmp_path):
    out = tmp_path / "renders"
    options = {"model": "both", "compare": True, "output_dir": out}
    first, second = runner.plan([source], options)
    assert first.preview is None
    assert second.preview == out / "example input-both-compare.mp4"
    out.mkdir()
    second.preview.touch()
    with pytest.raises(ValueError, match="Output exists"):
        runner.plan([source], options)
    collision = source.with_name("example input-turbo-compare.mp4")
    with pytest.raises(ValueError, match="Two results"):
        runner.plan([source], {"compare": True, "output": collision})


@pytest.mark.parametrize("fail", [False, True])
def test_preview_force_replaces_only_after_verification(
    source, tmp_path, monkeypatch, capsys, fail
):
    def worker(job, stage, name):
        script = (
            "from pathlib import Path\n"
            "import sys\n"
            "Path(sys.argv[1]).write_bytes(b'render')\n"
            "print('VSR_PROGRESS 1 1')"
        )
        return [sys.executable, "-c", script, str(stage / "verified.mp4")]

    monitor = runner.monitor

    def fake_preview(command, name, report, verbose):
        if not name.startswith("sne-preview-"):
            return monitor(command, name, report, verbose)
        assert all(job.output.is_file() for job in jobs)
        (stage,) = tmp_path.glob(".sne-upscale-*")
        assert runner.mount(stage, "/output", True)[1] in command
        preview = stage / "preview.mp4"
        preview.write_bytes(b"comparison")
        if fail:
            raise RuntimeError("Preview failed")
        preview.replace(stage / "verified.mp4")

    monkeypatch.setattr(runner, "LOCK", tmp_path / "gpu.lock")
    monkeypatch.setattr(runner, "container_command", worker)
    monkeypatch.setattr(runner, "monitor", fake_preview)
    opts = {"model": "both", "compare": True, "force": True, "quiet": True}
    jobs = runner.plan([source], opts)
    jobs[-1].preview.write_bytes(b"original")
    expected = [str(job.output) for job in jobs]
    if fail:
        with pytest.raises(RuntimeError, match="Preview failed"):
            runner.execute([source], opts, sys.stdout, sys.stderr)
        assert jobs[-1].preview.read_bytes() == b"original"
    else:
        runner.execute([source], opts, sys.stdout, sys.stderr)
        assert jobs[-1].preview.read_bytes() == b"comparison"
        expected.append(str(jobs[-1].preview))
    out, err = capsys.readouterr()
    assert out.splitlines() == expected
    assert not err
    assert not list(tmp_path.glob(".sne-upscale-*"))


@pytest.mark.parametrize("depth", range(5))
def test_shared_lookahead_selects_each_worker(source, depth):
    turbo, seed = runner.plan([source], {"model": "both", "lookahead": depth})
    assert turbo.settings["turbo_input"] == (
        "prefetch" if depth else "serial"
    )
    assert (
        turbo.settings["turbo_lookahead"]
        == seed.settings["seed_lookahead"]
        == depth
    )
    assert seed.settings["seed_overlap"] == 4


def test_specific_lookahead_overrides_shared_depth(source):
    first, second = runner.plan(
        [source],
        {
            "model": "both",
            "lookahead": 3,
            "turbo_lookahead": 0,
            "seed_lookahead": 2,
        },
    )
    assert first.settings["turbo_input"] == "serial"
    assert first.settings["turbo_lookahead"] == 0
    assert second.settings["seed_lookahead"] == 2


@pytest.mark.parametrize(
    "settings",
    [
        {"model": "turbo", "lookahead": -1},
        {"model": "both", "lookahead": 5},
        {"model": "turbo", "turbo_lookahead": "two"},
        {"model": "seedvr2", "seed_lookahead": 5},
        {"turbo_input": "serial", "lookahead": 2},
        {"turbo_input": "prefetch", "turbo_lookahead": 0},
    ],
)
def test_invalid_lookahead_rejected(source, settings):
    with pytest.raises(ValueError, match="lookahead"):
        runner.plan([source], settings)
