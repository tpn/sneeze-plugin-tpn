# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise an installed plugin on a second host with a standalone server."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

SNE = os.environ.get("SNE_LLM_TEST_EXECUTABLE")
pytestmark = pytest.mark.skipif(
    not SNE, reason="Set SNE_LLM_TEST_EXECUTABLE to the wheel-installed sne"
)

SERVER = """
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
alias, port = sys.argv[1:3]
Path(os.environ["PROBE_ARGV"]).write_text(json.dumps(sys.argv[3:]))
class Handler(BaseHTTPRequestHandler):
    def respond(self, data, media="application/json"):
        if self.headers.get("Authorization") != "Bearer probe-key":
            self.send_error(401)
            return
        self.send_response(200)
        self.send_header("Content-Type",media)
        self.end_headers()
        self.wfile.write(data.encode())
    def do_GET(self):
        self.respond(json.dumps({"data":[{"id":alias}]}))
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("stream"):
            self.respond('data: {"delta": 1}\\n\\ndata: [DONE]\\n\\n',
                         'text/event-stream')
        else:
            self.respond(json.dumps(body))
HTTPServer(("127.0.0.1",int(port)), Handler).serve_forever()
"""
CLIENT = """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
if "PI_CODING_AGENT_DIR" in os.environ:
    path = Path(os.environ["PI_CODING_AGENT_DIR"]) / "models.json"
else:
    path = Path(os.environ["OPENCODE_CONFIG"])
print(json.dumps([str(path),json.loads(path.read_text()),sys.argv[1:]]))
"""


def test_wheel_session_settings_and_passthrough(tmp_path):
    with socket.socket() as socket_:
        socket_.bind(("127.0.0.1", 0))
        port = socket_.getsockname()[1]
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "example.gguf").write_bytes(b"fixture")
    native_client = tmp_path / "client"
    native_client.write_text(CLIENT)
    native_client.chmod(0o755)
    server = tmp_path / "server.py"
    server.write_text(SERVER)
    args_file = tmp_path / "options.json"
    args_file.write_text(json.dumps(["--sample", "-0.3"]))
    actual = tmp_path / "received.json"
    path = tmp_path / "host.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "state_dir": "separate-state",
                "slots": {"laptop": {"default": "alpha"}},
                "adapters": {
                    "probe": {
                        "type": "external",
                        "argv": [
                            sys.executable,
                            str(server),
                            "{served_alias}",
                            "{port}",
                        ],
                        "native_help_argv": [sys.executable, "--version"],
                        "env": {"PROBE_ARGV": str(actual)},
                    }
                },
                "settings": {
                    "port": port,
                    "credential": {"env": "TEST_MODEL_KEY"},
                },
                "models": {"alpha": {"path": str(weights)}},
                "profiles": {
                    "cpu": {
                        "model": "alpha",
                        "engine": "example",
                        "adapter": "probe",
                        "settings": {
                            "served_alias": "local-test",
                            "context": 8192,
                        },
                    }
                },
                "client_executables": dict.fromkeys(
                    ("pi", "opencode"), str(native_client)
                ),
            }
        )
    )
    env = dict(
        os.environ,
        TEST_MODEL_KEY="probe-key",
        SNE_LLM_HOST_CONFIG=str(path),
        XDG_STATE_HOME=str(tmp_path / "xdg"),
    )

    def invoke(*argv, data=None):
        result = subprocess.run(
            [SNE, "llm", *argv],
            env=env,
            cwd=tmp_path,
            input=data,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    schema = json.loads(invoke("schema", "--json"))
    assert schema["version"] == 1
    for command, definition in schema["commands"].items():
        help_text = invoke(*command.split(), "--help")
        for opt in definition["arguments"]:
            assert opt["help"]
            if opt["flags"]:
                assert opt["flags"][0] in help_text
    native = ["--tag", "two words", "--tag", '{"x": [1, 2]}', "-17"]
    try:
        invoke("start", "--engine-argv-file", str(args_file), "--", *native)
        assert json.loads(actual.read_text()) == ["--sample", "-0.3", *native]
        assert "Python" in invoke("show", "alpha", "--native-help")
        body = {
            "messages": [{"role": "user", "content": "hello"}],
            "metadata": {"custom": [1, 2]},
        }
        reply = json.loads(
            invoke(
                "request",
                "--body-file",
                "-",
                "--top-k",
                "-1",
                data=json.dumps(body),
            )
        )
        assert reply["response"] == {
            **body,
            "top_k": -1,
            "model": "local-test",
        }
        events = invoke(
            "request", "--body-file", "-", "--stream", data=json.dumps(body)
        )
        assert [json.loads(i) for i in events.splitlines()] == [
            {"version": 1, "chunk": {"delta": 1}},
            {"version": 1, "done": True},
        ]
        for name in ("pi", "opencode"):
            path, config, tokens = json.loads(
                invoke(
                    "client",
                    name,
                    "--max-tokens",
                    "512",
                    "--temperature",
                    "0.3",
                    "--thinking",
                    "off",
                    "--",
                    *native,
                )
            )
            assert not Path(path).exists()
            assert tokens == native
            if name == "pi":
                provider = config["providers"]["local"]
                assert provider["apiKey"] == "${SNE_LLM_SESSION_KEY}"
                model = provider["models"][0]
                assert (model["contextWindow"], model["maxTokens"]) == (
                    8192,
                    512,
                )
                assert model["samplingParams"]["temperature"] == 0.3
            else:
                provider = config["provider"]["local"]
                assert (
                    provider["options"]["apiKey"]
                    == "{env:SNE_LLM_SESSION_KEY}"
                )
                model = provider["models"]["local-test"]
                assert model["limit"] == {"context": 8192, "output": 512}
                assert model["options"]["temperature"] == 0.3
            assert "probe-key" not in json.dumps(config)
        # Only the provider template is required for a pi session.
        template = tmp_path / "pi-models.json"
        template.write_text(
            json.dumps(
                {
                    "providers": {
                        "example": {"models": [{"label": "template"}]}
                    }
                }
            )
        )
        host_file = tmp_path / "host.json"
        site = json.loads(host_file.read_text())
        site["models"]["alpha"]["clients"] = {"pi": template.name}
        host_file.write_text(json.dumps(site))
        _, config, _ = json.loads(invoke("client", "pi"))
        assert (
            config["providers"]["local"]["models"][0]["label"] == "template"
        )
    finally:
        invoke("stop")
    assert json.loads(invoke("status"))["active"] is None


def test_diagnostics_preserve_references_and_redact_payloads():
    from sneeze.tpn.llm.errors import redact

    argv = [
        "--api-key",
        "opaque1",
        "VLLM_API_KEY=opaque2",
        '{"Authorization":"Bearer opaque3"}',
        "--token=opaque4",
        '{"not_a_secret_value":"a b"}',
    ]
    result = redact({"native": argv, "credential": {"env": "MY_API_KEY"}})
    assert "opaque" not in json.dumps(result)
    assert result["credential"]["env"] == "MY_API_KEY"
    assert result["native"][-1] == argv[-1]
