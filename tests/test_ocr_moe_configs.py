# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Cover the explicit GB300 OCR command and its measured MoE table."""

import hashlib
import json
import os
import tomllib
from importlib import metadata, resources
from io import StringIO
from pathlib import Path

import pytest
from sneeze.cli import CLI, CommandLine
from sneeze.command import CommandError
from sneeze.config import Config
from sneeze.plugin import PluginSpec

from sneeze.tpn.commands import OcrPdfPages, _option_value
from sneeze.tpn.gb300_ocr.commands import Gb300OcrPdfPages

FOLDER = "VLLM_TUNED_CONFIG_FOLDER"
FILENAME = "E=64,N=896,device_name=NVIDIA_GB300.json"
MEASURED_SHA256 = (
    "586d1f24da2e355714a0b7009b098cb8aeeb6a103eb90c689070cc63348f086d"
)


@pytest.fixture
def runtime(monkeypatch):
    versions = {
        "vllm": "0.21.1rc1.dev438+g4ff865c38",
        "triton": "3.6.0",
        "torch": "2.11.0+cu130",
    }

    def version(name):
        if name not in versions:
            raise metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.delenv(FOLDER, raising=False)
    monkeypatch.setattr(metadata, "version", version)
    return versions


@pytest.fixture
def invoke(tmp_path):
    def run(*args):
        commandline = CommandLine("sne", Gb300OcrPdfPages, Config)
        commandline.run(["--source-dir", str(tmp_path), *args])

    return run


def test_only_explicit_command_uses_packaged_table(runtime, monkeypatch):
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with project.open("rb") as stream:
        config = tomllib.load(stream)
    entry_points = config["project"]["entry-points"]
    namespace = "sneeze.tpn.gb300_ocr"
    assert namespace in entry_points["sneeze.plugins"].values()
    assert all(
        namespace not in target
        for target in entry_points.get("vllm.general_plugins", {}).values()
    )
    table = Path("ocr_moe_configs_data") / FILENAME
    patterns = config["tool"]["setuptools"]["package-data"]["sneeze.tpn"]
    assert any(table.match(pattern) for pattern in patterns)

    plugins = [
        PluginSpec(name, package, "entry-point")
        for name, package in entry_points["sneeze.plugins"].items()
        if package in ("sneeze.tpn", namespace)
    ]
    monkeypatch.setattr("sneeze.cli.discover_plugins", lambda: plugins)
    cli = CLI(
        program_name="sne",
        module_names=["sneeze"],
        introspect=True,
        auto_plugins=True,
    )
    commands = cli._commands_by_name
    assert commands["gb300-ocr-pdf-pages"].command_class is Gb300OcrPdfPages
    assert commands["ocr-pdf-pages"].command_class is OcrPdfPages
    observed = []
    monkeypatch.setattr(
        OcrPdfPages, "run", lambda self: observed.append(os.getenv(FOLDER))
    )
    commands["ocr-pdf-pages"].run(["--source-dir", str(project.parent)])
    assert observed == [None]
    assert FOLDER not in os.environ


@pytest.mark.parametrize(
    "backend", [[], ["--moe-backend", "auto"], ["--moe-backend", "triton"]]
)
def test_raw_invocation_forwards_options_with_bundled_table(
    runtime, invoke, monkeypatch, backend
):
    observed = []

    def base_run(command):
        observed.append(
            (
                Path(os.environ[FOLDER]),
                _option_value(command, "moe_backend"),
                command._batch_size,
                command.prompt_mode,
            )
        )

    monkeypatch.setattr(OcrPdfPages, "run", base_run)
    invoke("--batch-size", "7", "--prompt-mode", "full", *backend)
    package = Path(str(resources.files("sneeze.tpn"))).resolve()
    expected = package / "ocr_moe_configs_data"
    assert observed == [(expected, "triton", 7, "full")]
    assert FOLDER not in os.environ
    data = (expected / FILENAME).read_bytes()
    assert hashlib.sha256(data).hexdigest() == MEASURED_SHA256
    table = json.loads(data)
    assert table.pop("triton_version") == "3.6.0"
    assert sorted(map(int, table)) == [1, 16, 32, 64, 1024, 4096, 16384]


@pytest.mark.parametrize("override", ["", "/custom/moe/configs"])
def test_operator_override_is_preserved(
    runtime, invoke, monkeypatch, override
):
    monkeypatch.setenv(FOLDER, override)
    runtime.clear()
    observed = []
    monkeypatch.setattr(
        OcrPdfPages, "run", lambda self: observed.append(os.environ[FOLDER])
    )
    invoke()
    assert observed == [override]
    assert os.environ[FOLDER] == override


@pytest.mark.parametrize("failure", [False, True])
def test_parent_result_and_environment_restoration(
    runtime, monkeypatch, failure
):
    result = object()

    def base_run(command):
        assert FOLDER in os.environ
        if failure:
            raise RuntimeError("parent failed")
        return result

    monkeypatch.setattr(OcrPdfPages, "run", base_run)
    command = Gb300OcrPdfPages(None, StringIO(), None)
    if failure:
        with pytest.raises(RuntimeError, match="parent failed"):
            command.run()
    else:
        assert command.run() is result
    assert FOLDER not in os.environ


@pytest.mark.parametrize(
    ("package", "version"),
    [
        ("vllm", "0.21.1rc1.dev438+g000000000"),
        ("triton", "3.6.1"),
        ("torch", "2.11.0+cu129"),
        ("vllm", None),
        ("triton", None),
        ("torch", None),
    ],
)
def test_unmeasured_runtime_is_rejected(
    runtime, invoke, monkeypatch, package, version
):
    if version is None:
        del runtime[package]
    else:
        runtime[package] = version
    monkeypatch.setattr(OcrPdfPages, "run", lambda self: pytest.fail())
    with pytest.raises(CommandError, match=package):
        invoke()
    assert FOLDER not in os.environ


@pytest.mark.parametrize(
    "args",
    [
        ["--model", "deepseek-ai/other-model"],
        ["--model-revision", "main"],
        ["--tensor-parallel-size", "2"],
        ["--moe-backend", "cutlass"],
        ["--pipeli", "local-mineru25"],
        ["--execution-pro", "auto"],
        ["--memory-tie", "max"],
        ["--allow-provisional-pro"],
        ["--explain-pro"],
    ],
)
def test_incompatible_raw_or_structured_options_cannot_delegate(
    runtime, invoke, monkeypatch, args
):
    monkeypatch.setattr(OcrPdfPages, "run", lambda self: pytest.fail())
    with pytest.raises(CommandError):
        invoke(*args)
    assert FOLDER not in os.environ
