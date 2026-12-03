# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Drive a synthetic host through the nested CLI in separate OS processes."""

import json
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


@pytest.fixture
def host(tmp_path, monkeypatch):
    # Optional wheel acceptance path exercises Sneeze's plugin discovery too.
    installed = os.environ.get("SNE_LLM_TEST_CLI")
    command = (
        [installed, "llm"]
        if installed
        else [
            sys.executable,
            "-c",
            "import sys;from sneeze.tpn.llm.cli import "
            "main;main(sys.argv[1:])",
        ]
    )
    weights = tmp_path / "weights"
    for name in ("alpha", "beta"):
        path = weights / name
        path.mkdir(parents=True)
        (path / "weights.gguf").write_bytes(name.encode())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    site = {
        "version": 1,
        "roots": [str(weights)],
        "state_dir": str(tmp_path / "machine-state"),
        "slots": {
            "cpu": {"default": "alpha-cpu", "settings": {"context": 64}}
        },
        "settings": {
            "port": port,
            "served_alias": "shared",
            "context": 16,
            "credential": {"env": "LLM_TEST_SERVER_KEY"},
            "readiness_timeout": 8,
        },
        "models": {
            name: {"path": str(weights / name)} for name in ("alpha", "beta")
        },
        "profiles": {
            name + "-cpu": {
                "model": name,
                "adapter": "fixture",
                "engine": "http",
                "settings": {"context": 256},
            }
            for name in ("alpha", "beta")
        },
        "adapters": {
            "fixture": {
                "type": "external",
                "credential_env": "LLM_TEST_SERVER_KEY",
                "argv": [
                    sys.executable,
                    str(
                        Path(__file__).parent
                        / "fixtures"
                        / "llm_test_server.py"
                    ),
                    "{port}",
                    "{served_alias}",
                    "{model_path}",
                    str(tmp_path / "launches.jsonl"),
                    "{context}",
                ],
            }
        },
    }
    config = tmp_path / "host.json"
    config.write_text(json.dumps(site))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "cli-state"))
    monkeypatch.setenv("SNE_LLM_HOST_CONFIG", str(config))
    monkeypatch.setenv("LLM_TEST_SERVER_KEY", "disposable-server-key")

    def run(*args, error=None):
        leaf = 2 if args[0] in {"default", "snapshot"} else 1
        proc = subprocess.run(
            [*command, *args[:leaf], "--json", *args[leaf:]],
            text=True,
            capture_output=True,
            timeout=30,
        )
        if error:
            assert proc.returncode != 0, proc.stdout
            result = json.loads(proc.stderr.strip().splitlines()[-1])
            assert result["error"]["code"] == error, proc.stderr
        else:
            assert proc.returncode == 0, proc.stderr
            result = json.loads(proc.stdout)
        assert result["version"] == 1
        return result

    yield run, tmp_path
    run("stop")


def test_start_switch_and_argv(host):
    run, path = host
    engine = path / "engine.json"
    engine.write_text(json.dumps(["--repeat", "one", "--pair", '{"a": 1}']))
    runtime = path / "runtime.json"
    runtime.write_text('["-u"]')
    options = [
        "--context",
        "512",
        "--engine-argv-file",
        str(engine),
        "--runtime-argv-file",
        str(runtime),
        "--",
        "--repeat",
        "two words",
        "-3",
    ]
    result = run("start", *options)
    pid = result["state"]["identity"]["pid"]
    assert result["ready"]
    assert result["state"]["sources"]["context"] == "cli"
    assert run("start", *options)["changed"] is False
    launches = (path / "launches.jsonl").read_text().splitlines()
    assert len(launches) == 1
    assert json.loads(launches[0])["args"] == [
        "512",
        "--repeat",
        "one",
        "--pair",
        '{"a": 1}',
        "--repeat",
        "two words",
        "-3",
    ]
    run("start", "beta", error="slot_conflict")
    run(
        "switch",
        "beta",
        "--snapshot",
        "require",
        error="unsupported_snapshot",
    )
    run(
        "switch",
        "beta",
        "--context",
        "1024",
        "--",
        "--max-model-len",
        "24",
        error="option_conflict",
    )
    assert run("status")["active"]["identity"]["pid"] == pid
    assert run("switch", "beta")["state"]["model_id"] == "beta"
    assert run("status")["default"] == "alpha-cpu"
    assert run("switch", "default")["state"]["model_id"] == "alpha"
    assert run("default", "set", "beta")["default"] == "beta-cpu"
    assert run("status")["active"]["model_id"] == "alpha"
    assert run("default", "get")["default"] == "beta-cpu"
    assert run("switch", "default")["state"]["model_id"] == "beta"
    assert run("default", "set", "alpha")["default"] == "alpha-cpu"
    assert run("stop")["changed"]


def test_race_and_failure(host):
    run, path = host
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: run("switch", "alpha"), range(2)))
    assert sum(r["changed"] for r in results) == 1
    assert (
        results[0]["state"]["identity"]["pid"]
        == results[1]["state"]["identity"]["pid"]
    )
    (path / "weights" / "beta" / "weights.gguf").unlink()
    run("switch", "beta", error="incomplete_weights")
    assert run("status")["active"]["model_id"] == "alpha"
    run("switch", "alpha", "--", "--break-launch", error="launch_failed")
    assert run("status")["active"] is None
    assert "logs" in run("logs")
    # A deferred launch has its own validation path and receipt.
    run("start", "--no-wait")
    assert run("wait")["ready"]
    assert run("status")["active"]["validated"]


def test_import_cannot_change_site_network_or_program(host):
    run, path = host
    for field in (
        {"runtime_argv": ["-c"]},
        {"settings": {"endpoint": "http://elsewhere/v1"}},
        {"settings": {"credential": {"file": "/private"}}},
    ):
        spec = {
            "version": 1,
            "profiles": {
                "imported": {
                    "model": "alpha",
                    "engine": "http",
                    "adapter": "fixture",
                    **field,
                },
            },
        }
        file = path / "spec.json"
        file.write_text(json.dumps(spec))
        run("register", "--file", str(file), error="invalid_profile")


def test_failed_auth_and_orphan_cleanup(host):
    run, path = host
    run(
        "start",
        "--readiness-timeout",
        "0.5",
        "--",
        "--deny-auth",
        error="readiness_timeout",
    )
    assert run("status")["active"] is None
    run("start", "--", "--orphan-launch", error="launch_failed")
    pid = int((path / "launches.child").read_text())
    stat = Path(f"/proc/{pid}/stat")
    assert (
        not stat.exists()
        or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    )


def test_endpoint_conflict_and_precedence(host):
    run, path = host
    plan = run("show", "alpha")["effective"]
    assert (
        plan["sources"]["context"] == "profile"
        and plan["values"]["context"] == 256
    )
    assert plan["sources"]["credential"] == "host"
    assert "--help" in run("show", "alpha", "--native-help")["native_help"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", plan["values"]["port"]))
        sock.listen()
        run("start", error="endpoint_conflict")
        assert not (path / "launches.jsonl").exists()


def test_file_credential_override(host):
    run, path = host
    keyfile = path / "keyfile"
    keyfile.write_text("different-for-this-launch\n")
    result = run("start", "--credential-file", str(keyfile))
    assert result["ready"]
    assert result["state"]["credential"] == {"file": str(keyfile)}
    assert "different-for-this-launch" not in json.dumps(result)


def test_slots_are_independent(host):
    run, path = host
    config = path / "host.json"
    data = json.loads(config.read_text())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        second_port = sock.getsockname()[1]
    data["default_slot"] = "cpu"
    data["slots"]["second"] = {
        "default": "beta-cpu",
        "settings": {"port": second_port},
    }
    config.write_text(json.dumps(data))
    first = run("start")["state"]["identity"]["pid"]
    try:
        second = run("start", "--slot", "second")["state"]["identity"]["pid"]
        assert first != second
        assert (
            run("slots", "--slot", "second")["result"][0]["slot"] == "second"
        )
        assert run("stop")["changed"]
        assert run("status", "--slot", "second")["ready"]
    finally:
        run("stop", "--slot", "second")


def test_site_package_supports_relative_imports(host):
    run, path = host
    config = path / "host.json"
    data = json.loads(config.read_text())
    package = path / "custom server"
    package.mkdir()
    implementation = package / "__init__.py"
    implementation.write_text(
        "from .service import Adapter\n"
        "def create_adapter(config, *, name, state_dir):\n"
        "    return Adapter(config['adapters'][name], state_dir)\n"
    )
    (package / "service.py").write_text(
        "from sneeze.tpn.llm.adapters import ExternalAdapter\n"
        "from pathlib import Path\n"
        "import sys\n"
        "assert str(Path(__file__).parent) not in sys.path\n"
        "class Adapter(ExternalAdapter):\n"
        "    def native_help(self, plan):\n"
        "        from .helptext import HELP\n"
        "        return HELP\n"
    )
    (package / "helptext.py").write_text('HELP = "site server help"\n')
    data["adapters"]["fixture"].update(
        type="company-backend", implementation=str(implementation)
    )
    config.write_text(json.dumps(data))
    assert run("show", "alpha", "--native-help")["native_help"] == (
        "site server help"
    )
    assert run("start")["ready"]
    assert run("status")["active"]["model_id"] == "alpha"
    assert run("stop")["changed"]


def test_bad_site_implementations_are_structured_errors(host):
    run, path = host
    config = path / "host.json"
    original = config.read_text()
    data = json.loads(original)
    implementation = path / "custom.py"
    try:
        for body in (
            "syntax := error",
            "# no factory",
            "def create_adapter(*args, **kwargs): return object()",
            "def create_adapter(*args, **kwargs):\n"
            "    raise ValueError('private diagnostic')",
        ):
            implementation.write_text(body)
            data["adapters"]["fixture"]["implementation"] = str(
                implementation
            )
            config.write_text(json.dumps(data))
            error = run("start", error="invalid_adapter")
            assert "private diagnostic" not in json.dumps(error)
        for location in ("relative.py", str(path / "absent.py")):
            data["adapters"]["fixture"]["implementation"] = location
            config.write_text(json.dumps(data))
            run("start", error="invalid_adapter")
    finally:
        config.write_text(original)
    assert not (path / "launches.jsonl").exists()


def test_registry_cannot_select_adapter_implementation(host):
    run, path = host
    marker = path / "executed"
    injected = path / "injected.py"
    injected.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    )
    profile = {"model": "alpha", "engine": "http", "adapter": "fixture"}
    for definitions, code in (
        (
            {"adapters": {"fixture": {"implementation": str(injected)}}},
            "bad_spec",
        ),
        (
            {"models": {"injected": {"implementation": str(injected)}}},
            "bad_spec",
        ),
        (
            {
                "profiles": {
                    "injected": {**profile, "implementation": str(injected)}
                }
            },
            "invalid_profile",
        ),
        (
            {"profiles": {"injected": {**profile, "adapter": str(injected)}}},
            "untrusted_adapter",
        ),
    ):
        spec = path / "import.json"
        spec.write_text(json.dumps({"version": 1, **definitions}))
        run("register", "--file", str(spec), error=code)
    assert not marker.exists()
    assert run("show", "alpha")["effective"]["adapter"] == "fixture"


def test_single_file_adapter_and_endpoint_defaults(host):
    run, path = host
    config = path / "host.json"
    data = json.loads(config.read_text())
    implementation = path / "local adapter.py"
    implementation.write_text(
        "from sneeze.tpn.llm.adapters import ExternalAdapter\n"
        "def create_adapter(config, *, name, state_dir):\n"
        "    return ExternalAdapter(config['adapters'][name], state_dir)\n"
    )
    # An explicit implementation takes precedence over a built-in type.
    data["adapters"]["fixture"]["implementation"] = str(implementation)
    port = data["settings"].pop("port")
    data["settings"].pop("served_alias")
    data["settings"]["endpoint"] = f"http://127.0.0.1:{port}/v1"
    config.write_text(json.dumps(data))
    plan = run("show", "alpha")["effective"]
    assert plan["values"]["port"] == port
    assert plan["sources"]["port"] == "host endpoint"
    assert plan["served_alias"] == "alpha"
    assert run("start")["ready"]
    assert run("stop")["changed"]
