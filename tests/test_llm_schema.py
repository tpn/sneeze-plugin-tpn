# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Exercise portable and host-provided adapter documentation."""

import json
from textwrap import dedent

import pytest

from sneeze.tpn.llm import cli


def test_unconfigured_schema(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SNE_LLM_HOST_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cli.main(["schema", "--json"])
    result = json.loads(capsys.readouterr().out)
    assert set(result["adapters"]) == {"external"}
    assert result["configuration"]["adapters.*.implementation"]

    with pytest.raises(SystemExit):
        cli.main(
            ["schema", "--json", "--host-config", str(tmp_path / "typo")]
        )
    assert json.loads(capsys.readouterr().err)["error"]["code"] == (
        "missing_host_config"
    )


def test_host_schema_reads_only_declared_adapter_docs(tmp_path, capsys):
    hook = tmp_path / "batch_adapter.py"
    hook.write_text(
        dedent('''\
        from sneeze.tpn.llm.adapters import ExternalAdapter

        CONFIG_FIELDS = {
            "queue": "Queue for serving jobs.",
            "adapters.*.priority": "Job scheduling priority.",
        }

        class BatchAdapter(ExternalAdapter):
            def start(self, plan):
                """Submit a serving job to the configured queue."""
                raise AssertionError("schema invoked a lifecycle operation")

        def create_adapter(config, *, name, state_dir):
            return BatchAdapter(config["adapters"][name], state_dir)
    ''')
    )
    config = tmp_path / "host.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "adapters": {
                    "jobs": {
                        "implementation": str(hook),
                        "queue": "private-queue-value",
                    }
                },
            }
        )
    )
    cli.main(["schema", "--host-config", str(config), "--json"])
    output = capsys.readouterr().out
    result = json.loads(output)
    assert set(result["adapters"]) == {"external", "jobs"}
    assert result["adapters"]["jobs"]["start"] == (
        "Submit a serving job to the configured queue."
    )
    assert result["configuration"]["adapters.jobs.queue"] == (
        "Queue for serving jobs."
    )
    assert result["configuration"]["adapters.jobs.priority"] == (
        "Job scheduling priority."
    )
    assert str(hook) not in output and "private-queue-value" not in output
