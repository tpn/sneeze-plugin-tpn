# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Session-local client setup and OpenAI-compatible HTTP transport."""

import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from .cli import SAMPLING
from .errors import LlmError
from .lifecycle import credential_value, open_endpoint


def _load(path):
    with Path(path).expanduser().open() as stream:
        return json.load(stream)


def _input(path):
    return json.load(sys.stdin) if path == "-" else _load(path)


def _sampling(args):
    return {
        key: getattr(args, key)
        for key in SAMPLING
        if key not in {"max_tokens", "thinking"}
        and getattr(args, key) is not None
    }


def _template(store, plan, client):
    # Client templates can configure executable plugins, so only the site's
    # definitions may select them.
    model = store.config.get("models", {}).get(plan["model_id"], {})
    profile = store.config.get("profiles", {}).get(plan["profile_id"], {})
    paths = {**model.get("clients", {}), **profile.get("clients", {})}
    return store.local_path(paths[client]) if client in paths else None


def _thinking(level, variants):
    if variants:
        if level not in variants:
            raise LlmError(
                "unsupported_thinking",
                f"Unsupported thinking level {level}",
                choices=sorted(variants),
            )
        return variants[level]["chat_template_kwargs"]
    values = {"enable_thinking": level != "off"}
    if level != "off":
        values["reasoning_effort"] = level
    return values


def request(plan, args, store):
    """Post chat JSON and stream completion events as JSONL."""
    body = (
        _input(args.body_file)
        if args.body_file
        else {"messages": [{"role": "user", "content": args.prompt}]}
    )
    if not isinstance(body, dict):
        raise LlmError(
            "invalid_body", "Expected a JSON object for the chat request."
        )
    body.setdefault("model", plan["served_alias"])
    body.update(_sampling(args))
    if args.max_tokens is not None:
        body["max_tokens"] = args.max_tokens
    if args.thinking:
        options = body.setdefault("chat_template_kwargs", {})
        if not isinstance(options, dict):
            raise LlmError(
                "invalid_body",
                "Expected chat_template_kwargs to be an object.",
            )
        template = _template(store, plan, "opencode")
        variants = {}
        if template:
            _, _, model = _opencode_model(template)
            variants = model.get("variants", {})
        if args.thinking == "off":
            options.pop("reasoning_effort", None)
        options.update(_thinking(args.thinking, variants))
    if args.tools_file:
        body["tools"] = _input(args.tools_file)
    if args.tool_choice:
        body["tool_choice"] = (
            json.loads(args.tool_choice)
            if args.tool_choice.startswith("{")
            else args.tool_choice
        )
    if args.stream:
        body["stream"] = True
    headers = {"Content-Type": "application/json"}
    token = credential_value(plan.get("credential"))
    if token:
        headers["Authorization"] = "Bearer " + token
    url = plan["endpoint"].rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers
    )
    try:
        with open_endpoint(req, timeout=args.timeout) as response:
            if not body.get("stream"):
                return {"response": json.load(response)}
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    print(
                        json.dumps({"version": 1, "done": True}), flush=True
                    )
                    return None
                if data:
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise LlmError(
                            "stream_error",
                            "The endpoint reported a generation error.",
                        )
                    print(
                        json.dumps({"version": 1, "chunk": chunk}), flush=True
                    )
            raise LlmError(
                "stream_interrupted",
                "The connection closed before the terminal event.",
            )
    except urllib.error.HTTPError as exc:
        # Servers may echo request bodies and credentials in error responses.
        raise LlmError(
            "request_failed", f"Chat completion returned HTTP {exc.code}."
        ) from None


def _pi(folder, state, template, plan, args):
    settings = {"defaultProjectTrust": "ask"}
    if template:
        providers = _load(template)["providers"]
        provider = next(iter(providers.values()))
        model = provider["models"][0]
        settings_file = Path(template).with_name("settings.json")
        if settings_file.is_file():
            settings = _load(settings_file)
    else:
        model = {
            "input": ["text"],
            "reasoning": True,
            "maxTokens": 8192,
            "cost": dict.fromkeys(
                ("input", "output", "cacheRead", "cacheWrite"), 0
            ),
            "compat": {
                "maxTokensField": "max_tokens",
                "supportsStore": False,
                "supportsDeveloperRole": False,
                "supportsReasoningEffort": False,
                "thinkingFormat": "chat-template",
                "chatTemplateKwargs": {
                    "thinking": {"$var": "thinking.enabled"}
                },
                "requiresReasoningContentOnAssistantMessages": False,
            },
        }
        provider = {"api": "openai-completions"}
    alias = plan["served_alias"]
    model.update(id=alias, name=alias)
    if plan["values"].get("context"):
        model["contextWindow"] = plan["values"]["context"]
    if args.max_tokens is not None:
        model["maxTokens"] = args.max_tokens
    model.setdefault("samplingParams", {}).update(_sampling(args))
    provider.update(
        baseUrl=plan["endpoint"],
        apiKey="${SNE_LLM_SESSION_KEY}",
        models=[model],
    )
    settings.update(defaultProvider="local", defaultModel=alias)
    if args.thinking:
        settings["defaultThinkingLevel"] = args.thinking
    (folder / "models.json").write_text(
        json.dumps({"providers": {"local": provider}})
    )
    (folder / "settings.json").write_text(json.dumps(settings))
    return {
        "PI_CODING_AGENT_DIR": str(folder),
        "PI_CODING_AGENT_SESSION_DIR": str(state / "sessions"),
        "PI_OFFLINE": "1",
    }


def _opencode_model(template):
    config = _load(template)
    provider = next(iter(config["provider"].values()))
    model = next(iter(provider["models"].values()))
    return config, provider, model


def _opencode(folder, state, template, plan, args):
    if template:
        config, provider, model = _opencode_model(template)
    else:
        config = {"autoupdate": False, "share": "disabled"}
        provider = {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Local server",
        }
        model = {
            "limit": {"context": 65536, "output": 8192},
            "reasoning": True,
            "reasoning_options": [],
            "interleaved": {"field": "reasoning_content"},
        }
    alias = plan["served_alias"]
    model["name"] = alias
    limits = model.setdefault("limit", {})
    if plan["values"].get("context"):
        limits["context"] = plan["values"]["context"]
    if args.max_tokens is not None:
        limits["output"] = args.max_tokens
    options = model.setdefault("options", {})
    options.update(_sampling(args))
    if args.thinking:
        options["chat_template_kwargs"] = _thinking(
            args.thinking, model.get("variants", {})
        )
    provider.setdefault("options", {}).update(
        baseURL=plan["endpoint"], apiKey="{env:SNE_LLM_SESSION_KEY}"
    )
    provider["models"] = {alias: model}
    config.update(
        model="local/" + alias,
        small_model="local/" + alias,
        enabled_providers=["local"],
        provider={"local": provider},
    )
    path = folder / "opencode.json"
    path.write_text(json.dumps(config))
    return {
        "OPENCODE_CONFIG": str(path),
        "OPENCODE_CONFIG_DIR": str(folder),
        "XDG_CONFIG_HOME": str(folder / "config"),
        "XDG_DATA_HOME": str(state / "data"),
        "XDG_STATE_HOME": str(state / "state"),
        "XDG_CACHE_HOME": str(state / "cache"),
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
    }


def client(name, plan, args, store):
    """Run the client with a temporary config and persistent session data."""
    template = _template(store, plan, name)
    binary = store.config.get("client_executables", {}).get(name, name)
    if os.sep in binary:
        binary = str(store.local_path(binary))
    state = store.root / "clients" / name
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    token = credential_value(plan.get("credential"))
    with tempfile.TemporaryDirectory(prefix="sne-llm-" + name + "-") as temp:
        folder = Path(temp)
        setup = _pi if name == "pi" else _opencode
        env = dict(os.environ, **setup(folder, state, template, plan, args))
        env["SNE_LLM_SESSION_KEY"] = token or "local"
        status = subprocess.run(
            [binary, *args.native_argv], env=env, check=False
        ).returncode
    if status:
        raise SystemExit(status if status > 0 else 128 - status)
