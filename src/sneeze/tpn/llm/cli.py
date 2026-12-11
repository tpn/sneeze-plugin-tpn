# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Parse plugin-owned commands and export the same definitions as a schema."""

import argparse
import inspect
import json
import os
import subprocess
import sys

from .errors import LlmError, redact

HOST_HELP = (
    "Read site-maintained JSON from FILE. Overrides SNE_LLM_HOST_CONFIG "
    "and the default in the Sneeze config directory."
)
JSON_HELP = "Write a versioned JSON result, or JSONL for a streamed request."
COMMANDS = {
    "list": "List checkpoints, local files and launch evidence.",
    "show": "Show checkpoint evidence, launch settings and their sources.",
    "resolve": "Resolve a model, profile, alias, revision or unique prefix.",
    "slots": "Inspect serving slots, saved defaults and live owners.",
    "profiles": "List curated and registered serving profiles.",
    "schema": "Describe commands, options, config fields and local adapters.",
    "discover": "Inspect local weights or a Hub revision manifest.",
    "register": "Add models and profiles from a JSON registration file.",
    "update": "Update registered definitions from a file.",
    "export": "Emit model and profile definitions for site configuration.",
    "unregister": "Remove registry definitions while retaining model files.",
    "fetch": "Download the pinned manifest and resume interrupted transfers.",
    "verify": "Check local weights against their manifest and shard index.",
    "adopt": "Mark an existing download as managed so purge can reclaim it.",
    "purge": "Preview reclaimable bytes and paths. Use --apply to delete.",
    "start": "Start the selected or saved default profile in a free slot.",
    "switch": "Check the new profile, then replace the slot owner.",
    "stop": "Stop the owning workload and release its serving slot.",
    "status": "Check service identity and authenticated endpoint readiness.",
    "wait": "Wait for the active workload to pass authenticated readiness.",
    "logs": "Read recent log lines from the slot's workload.",
    "doctor": "Inspect configuration and launch prerequisites.",
    "default get": "Read the slot's saved default selector.",
    "default set": "Save the slot default for subsequent starts.",
    "snapshot status": "Inspect the generation and restore compatibility.",
    "snapshot capture": "Capture a new generation in an idle slot.",
    "snapshot restore": "Start from a compatible saved generation.",
    "client pi": "Run pi against the active endpoint.",
    "client opencode": "Run OpenCode against the active endpoint.",
    "request": "Send an authenticated OpenAI-compatible chat completion.",
}

NATIVE_COMMANDS = {
    "show",
    "start",
    "switch",
    "doctor",
    "snapshot restore",
    "client pi",
    "client opencode",
}
EXAMPLES = {
    "list": "list --available --json",
    "show": "show MODEL --native-help",
    "profiles": "profiles MODEL --engine vllm",
    "discover": "discover --hub OWNER/REPO --revision REV --emit-spec",
    "register": "register --file -",
    "fetch": "fetch MODEL --dry-run",
    "start": "start --slot gpu",
    "switch": "switch default --dry-run",
    "snapshot restore": "snapshot restore MODEL",
    "request": "request --body-file - --stream < request.json",
    "client pi": "client pi -- --help",
    "client opencode": "client opencode -- run 'What is 2 + 2?'",
}

LAUNCH = {
    "context": (int, "Maximum context length in tokens."),
    "concurrency": (int, "Maximum simultaneous sequences."),
    "gpu": (str, "Select the accelerator by the adapter's device ID."),
    "memory_utilization": (float, "Engine GPU memory fraction in (0, 1]."),
    "cpu_offload": (float, "Weight offload to CPU memory in GiB."),
    "kv_dtype": (str, "KV cache data type supported by the engine."),
    "speculation": (
        str,
        "Engine speculative decoding configuration (JSON where applicable).",
    ),
    "listener": (str, "Server bind address."),
    "port": (int, "TCP listener port, 1 through 65535."),
    "served_alias": (str, "OpenAI API model name advertised by the server."),
    "loader": (str, "Weight loader name supported by the selected engine."),
    "snapshot": (
        str,
        "auto tries restore, require needs a match, off loads weights.",
    ),
    "readiness_timeout": (
        float,
        "Deadline for authenticated readiness in seconds.",
    ),
    "runtime_argv_file": (
        str,
        "JSON array of ordered container or process runtime arguments.",
    ),
    "engine_argv_file": (
        str,
        "JSON array of engine arguments inserted before the -- tail.",
    ),
    "credential_file": (
        str,
        "Read the endpoint credential from a file. Sneeze records raw argv.",
    ),
    "credential_env": (
        str,
        "Environment variable containing the endpoint credential.",
    ),
}
SAMPLING = {
    "temperature": (float, "Sampling temperature."),
    "top_p": (float, "Nucleus sampling probability."),
    "top_k": (
        int,
        "Sampling candidate count. Disabled values vary by engine.",
    ),
    "min_p": (float, "Minimum relative sampling probability."),
    "seed": (int, "Sampling random seed."),
    "presence_penalty": (float, "Penalty for tokens already present."),
    "frequency_penalty": (float, "Penalty proportional to token frequency."),
    "repetition_penalty": (float, "Engine-specific repeated-token penalty."),
    "max_tokens": (int, "Maximum generated tokens per response."),
    "thinking": (
        str,
        "Override the session thinking level, e.g. off or xhigh.",
    ),
}


class Parser(argparse.ArgumentParser):
    """Route parse errors through the CLI's structured error handler."""

    def error(self, message):
        raise LlmError("invalid_arguments", message)


def _add(parser, name, help_text, **kw):
    parser.add_argument("--" + name.replace("_", "-"), help=help_text, **kw)


def _leaf(p, command):
    _add(p, "host_config", HOST_HELP)
    _add(p, "json", JSON_HELP, action="store_true")
    optional = command in {
        "profiles",
        "export",
        "start",
        "doctor",
        "snapshot status",
        "snapshot capture",
        "snapshot restore",
    }
    required = command in {
        "show",
        "resolve",
        "unregister",
        "fetch",
        "verify",
        "adopt",
        "purge",
        "switch",
        "default set",
    }
    if optional or required:
        kw = {"nargs": "?"} if optional else {}
        p.add_argument(
            "selector",
            help="Model, profile, or default for the saved slot default.",
            **kw,
        )
    if command in {
        "list",
        "profiles",
        "show",
        "resolve",
        "start",
        "switch",
        "doctor",
        "snapshot restore",
        "snapshot status",
    }:
        _add(p, "engine", "Select or filter by serving engine.")
    if command in {
        "show",
        "resolve",
        "start",
        "switch",
        "doctor",
        "default set",
        "snapshot restore",
        "snapshot status",
        "snapshot capture",
    }:
        _add(p, "profile", "Choose the named serving profile for this model.")
    if command.split()[0] in {
        "slots",
        "resolve",
        "show",
        "start",
        "switch",
        "status",
        "wait",
        "stop",
        "doctor",
        "logs",
        "default",
        "snapshot",
        "client",
        "request",
    }:
        _add(
            p,
            "slot",
            "Serving slot. Defaults to the configured primary slot.",
        )
    if command in {
        "show",
        "start",
        "switch",
        "doctor",
        "snapshot restore",
        "snapshot status",
    }:
        for name, (typ, desc) in LAUNCH.items():
            kw = (
                {"choices": ("auto", "require", "off")}
                if name == "snapshot"
                else {}
            )
            _add(
                p,
                name,
                desc + " Overrides the selected profile when supported.",
                type=typ,
                **kw,
            )
    if command == "wait":
        _add(
            p, "readiness_timeout", LAUNCH["readiness_timeout"][1], type=float
        )
    if command in {
        "fetch",
        "adopt",
        "purge",
        "unregister",
        "start",
        "switch",
        "stop",
        "default set",
        "snapshot capture",
        "snapshot restore",
    }:
        _add(
            p,
            "dry_run",
            "Show the plan and its sources without changing state.",
            action="store_true",
        )
    if command in {"start", "switch", "snapshot restore"}:
        _add(
            p,
            "no_wait",
            "Return after launching. Use wait to confirm readiness.",
            action="store_true",
        )
    if command == "show":
        _add(
            p,
            "native_help",
            "Ask the installed backend for its native command-line options.",
            action="store_true",
        )
    if command == "logs":
        _add(
            p,
            "lines",
            "Maximum recent log lines (default 100).",
            type=int,
            default=100,
        )
    if command == "list":
        for name, desc in [
            ("available", "Require complete local weights."),
            ("tested", "Require a successful launch record."),
        ]:
            _add(p, name, desc, action="store_true")
        _add(p, "family", "Filter by model family.")
        _add(
            p,
            "role",
            "Filter primary checkpoints or auxiliary drafts.",
            choices=("primary", "draft"),
        )
    if command == "discover":
        _add(
            p,
            "hub",
            "Inspect OWNER/REPO on the Hub and pin the requested revision.",
        )
        _add(p, "revision", "Branch, tag or full Hub commit (default main).")
        _add(
            p,
            "emit_spec",
            "Write a versioned document for register --file -.",
            action="store_true",
        )
    if command in {"discover", "adopt"}:
        _add(
            p,
            "path",
            "Weights directory. Discovery defaults to configured roots.",
        )
    if command in {"register", "update"}:
        _add(
            p,
            "file",
            "JSON definitions to read. Use - for stdin.",
            required=True,
        )
    if command == "purge":
        _add(
            p,
            "apply",
            "Delete eligible managed files after checking live references.",
            action="store_true",
        )
    if command.startswith("client ") or command == "request":
        for name, (typ, desc) in SAMPLING.items():
            _add(p, name, desc, type=typ)
    if command == "request":
        group = p.add_mutually_exclusive_group(required=True)
        group.add_argument(
            "--body-file",
            help="Complete chat request JSON, from FILE or - for stdin.",
        )
        group.add_argument(
            "--prompt", help="User message (visible in the Sneeze run log)."
        )
        _add(
            p,
            "tools_file",
            "JSON array of OpenAI tool definitions from FILE.",
        )
        _add(p, "tool_choice", "Tool choice string or JSON object.")
        _add(
            p,
            "stream",
            "Emit JSONL chunks, including tool and reasoning deltas.",
            action="store_true",
            default=None,
        )
        _add(
            p,
            "timeout",
            "HTTP socket timeout in seconds (default 300).",
            type=float,
            default=300,
        )


def parsers():
    root = Parser(
        prog="sne llm",
        description="Manage this host's checkpoints and serving slots.",
        allow_abbrev=False,
    )
    subs = root.add_subparsers(dest="command", required=True)
    groups = {}
    leaves = {}
    for command, desc in COMMANDS.items():
        name = command
        parent = subs
        if " " in command:
            group, name = command.split()
            if group not in groups:
                groups[group] = subs.add_parser(group).add_subparsers(
                    dest="operation", required=True
                )
            parent = groups[group]
        p = parent.add_parser(
            name, help=desc, description=desc, allow_abbrev=False
        )
        notes = []
        if command in NATIVE_COMMANDS:
            notes.append(
                "Pass ordered native arguments after -- (repeats and spaces "
                "are preserved)."
            )
        if command in EXAMPLES:
            notes.append("Example: sne llm " + EXAMPLES[command])
        if command in {
            "request",
            "start",
            "switch",
            "client pi",
            "client opencode",
        }:
            notes.append(
                "Sneeze logs raw argv. Use credential references and "
                "--body-file for private request content."
            )
        p.epilog = " ".join(notes)
        _leaf(p, command)
        p.set_defaults(action=command)
        leaves[command] = p
    return root, leaves


def _site_schema(host_config, operation_names):
    """Inspect trusted hook documentation for this host."""
    from .adapters import load_adapter_module
    from .lifecycle import adapter_for
    from .store import Store

    try:
        store = Store(host_config)
    except LlmError as exc:
        # With no selected config, advertise the portable interface. An
        # explicit configuration should report a typo or missing file.
        if (
            exc.code == "missing_host_config"
            and not host_config
            and not os.environ.get("SNE_LLM_HOST_CONFIG")
        ):
            return {}, {}
        raise
    fields, operations = {}, {}
    for name, definition in store.config["adapters"].items():
        module = load_adapter_module(definition)
        if module is None:
            continue
        docs = getattr(module, "CONFIG_FIELDS", {})
        if not isinstance(docs, dict) or not all(
            isinstance(key, str) and key and isinstance(doc, str) and doc
            for key, doc in docs.items()
        ):
            raise LlmError(
                "invalid_adapter",
                "Expected CONFIG_FIELDS to map fields to help strings",
                adapter=name,
            )
        for key, doc in docs.items():
            field = key.removeprefix("adapters.*.")
            fields[f"adapters.{name}.{field}"] = doc
        adapter = adapter_for(store, name)
        operations[name] = {
            op: inspect.getdoc(getattr(adapter, op)) for op in operation_names
        }
    return fields, operations


def schema(leaves, host_config=None):
    """Describe the command parsers and configured serving adapters."""
    from . import lifecycle
    from .store import CONFIG_FIELDS

    commands = {}
    for name, parser in leaves.items():
        options = []
        for arg in parser._actions:
            if arg.dest == "help":
                continue
            options.append(
                {
                    "name": arg.dest,
                    "flags": arg.option_strings,
                    "help": arg.help,
                    "required": arg.required and arg.nargs != "?",
                    "type": getattr(arg.type, "__name__", None)
                    or (
                        "boolean"
                        if isinstance(arg, argparse._StoreTrueAction)
                        else "string"
                    ),
                    "default": arg.default,
                    "choices": arg.choices,
                }
            )
        commands[name] = {
            "help": parser.description,
            "usage_notes": parser.epilog,
            "arguments": options,
            "native_argv": name in NATIVE_COMMANDS,
            "exclusive_groups": [
                {
                    "required": group.required,
                    "arguments": [arg.dest for arg in group._group_actions],
                }
                for group in parser._mutually_exclusive_groups
            ],
        }
    site_fields, site_operations = _site_schema(
        host_config, lifecycle.OPERATION_HELP
    )
    fields = {
        **CONFIG_FIELDS,
        "profiles.*.clients": "Site-owned pi/models.json and OpenCode config "
        "templates by name. Profile templates override model templates.",
        "models.*.clients": "Fallback site-owned client templates.",
        "client_executables": "Site-owned pi and opencode executable "
        "names or paths. Each defaults to its name on PATH.",
        **{
            "settings." + key: desc
            for key, (_, desc) in LAUNCH.items()
            if key in lifecycle.SETTING_TYPES
        },
        **lifecycle.LIFECYCLE_FIELDS,
        **site_fields,
    }
    return {
        "commands": commands,
        "configuration": fields,
        "adapters": {"external": lifecycle.OPERATION_HELP, **site_operations},
    }


def _execute(command, args):
    from . import lifecycle
    from .store import Store

    store = Store(args.host_config)
    if command in {"show", "resolve"} and args.selector == "default":
        args.selector = lifecycle.run("default get", args, store)["default"]
    if command == "show":
        from . import catalog

        mid, matched_profile = store.match(args.selector)
        result = catalog.detail(store, mid)
        launch_requested = any(
            (
                matched_profile,
                args.profile,
                args.engine,
                args.slot,
                args.native_help,
                args.native_argv,
                any(getattr(args, k, None) is not None for k in LAUNCH),
            )
        )
        try:
            plan = lifecycle.effective_plan(store, args)
        except LlmError as exc:
            needs_slot = exc.code == "unknown_slot" and not store.config.get(
                "default_slot"
            )
            if not launch_requested and (
                exc.code in {"ambiguous_profile", "missing_profile"}
                or needs_slot
            ):
                return result
            raise
        result["effective"] = plan
        if args.native_help:
            result["native_help"] = lifecycle.native_help(store, plan)
        return result
    if command == "request" or command.startswith("client "):
        from . import clients

        plan = lifecycle.active_plan(store, args.slot)
        if command == "request":
            return clients.request(plan, args, store)
        clients.client(command.split()[1], plan, args, store)
        return None
    if command.split()[0] in {
        "slots",
        "start",
        "switch",
        "stop",
        "status",
        "wait",
        "logs",
        "doctor",
        "default",
        "snapshot",
    }:
        return lifecycle.run(command, args, store)
    from . import catalog

    return catalog.run(command, args, store)


def main(argv, host_config=None, json_output=False):
    """Dispatch exactly one subcommand with an untouched native argv tail."""
    root, leaves = parsers()
    argv = list(argv)
    if not argv or argv == ["help"]:
        root.print_help()
        return
    native = []
    if "--" in argv:
        cut = argv.index("--")
        native, argv = argv[cut + 1 :], argv[:cut]
    json_output = json_output or "--json" in argv
    try:
        args = root.parse_args(argv)
        command = args.action
        args.native_argv = native
        args.host_config = args.host_config or host_config
        args.json = json_output
        if native and command not in NATIVE_COMMANDS:
            raise LlmError(
                "invalid_arguments",
                "This command does not accept native arguments after --.",
            )
        result = (
            schema(leaves, args.host_config)
            if command == "schema"
            else _execute(command, args)
        )
        if result is None:
            return
        if command not in {"request", "schema"} and not getattr(
            args, "emit_spec", False
        ):
            result = redact(result)
        if isinstance(result, dict):
            result = {"version": 1, **result}
        else:
            result = {"version": 1, "result": result}
        if not json_output and result.get("native_help"):
            print(result["native_help"])
        else:
            print(
                json.dumps(
                    result,
                    indent=None if json_output else 2,
                    ensure_ascii=False,
                )
            )
    except (LlmError, ValueError, OSError, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.SubprocessError):
            # Cmd reprs may contain native arguments and credentials.
            exc = LlmError(
                "adapter_failed", "Backend operation failed or timed out."
            )
        error = {
            "code": getattr(
                exc,
                "code",
                "invalid_data" if isinstance(exc, ValueError) else "io_error",
            ),
            "message": str(exc),
            **getattr(exc, "details", {}),
        }
        error = redact(error)
        if json_output:
            print(json.dumps({"version": 1, "error": error}), file=sys.stderr)
        else:
            print(f"sne llm: {error['message']}", file=sys.stderr)
            for key, value in error.items():
                if key not in {"code", "message"}:
                    print(f"  {key} = {json.dumps(value)}", file=sys.stderr)
        raise SystemExit(2) from None
