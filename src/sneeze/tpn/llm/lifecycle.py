# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Resolve effective launches and serialize changes to each named serving
slot."""

import hashlib
import ipaddress
import json
import math
import socket
import time
import urllib.error
import urllib.request
from argparse import Namespace
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from urllib.parse import urlsplit

from .adapters import ExternalAdapter, credential_value, load_adapter_module
from .errors import LlmError
from .store import atomic_json, checked_id, file_lock

SETTING_TYPES = {
    "context": int,
    "concurrency": int,
    "gpu": str,
    "memory_utilization": float,
    "cpu_offload": float,
    "kv_dtype": str,
    "speculation": str,
    "listener": str,
    "port": int,
    "served_alias": str,
    "loader": str,
    "snapshot": str,
    "readiness_timeout": float,
}

LIFECYCLE_FIELDS = {
    "settings": (
        "Host-wide launch defaults. Slot, profile and explicit CLI "
        "settings override them in that order."
    ),
    "settings.endpoint": (
        "Optional OpenAI API base URL including /v1. Defaults to HTTP "
        "on the effective listener and port; wildcard binds use "
        "loopback."
    ),
    "settings.port": (
        "TCP port for the server. Defaults to the configured endpoint's port "
        "or 8080 when no endpoint is supplied."
    ),
    "settings.served_alias": (
        "Model name advertised by the API. Defaults to the stable model ID."
    ),
    "settings.credential": (
        "Optional bearer credential reference. Supply exactly one of "
        "file (path) or env (variable name). Used for authenticated "
        "readiness, requests and clients."
    ),
    "slots.*.settings": (
        "Launch defaults for one hardware slot. Takes precedence over "
        "site settings."
    ),
    "slots.*.adapters": (
        "Trusted adapters to inspect for untracked workloads in this "
        "slot. Defaults to all site adapters."
    ),
    "slots.*.snapshot_dependencies": (
        "Stable model IDs required by this slot's saved generations. "
        "Purge protects these weights."
    ),
    "profiles.*.settings": (
        "Profile-specific values for the typed launch options. Override "
        "host and slot defaults. Field names use underscores."
    ),
    "profiles.*.engine": (
        "Engine name used by --engine to select a compatible profile."
    ),
    "profiles.*.slots": (
        "Optional eligible slot IDs. Omit to allow all configured slots."
    ),
    "profiles.*.engine_argv": (
        "Ordered native arguments for this profile. Additional file and "
        "CLI arguments follow, in that order."
    ),
    "profiles.*.runtime_argv": (
        "Ordered launcher arguments. Arguments from --runtime-argv-file "
        "follow these defaults."
    ),
    "adapters.*.type": (
        "Use external for a site-selected executable. With implementation "
        "set, the site chooses its own adapter type label."
    ),
    "adapters.*.implementation": (
        "Optional absolute path to a site-maintained Python file or package "
        "__init__.py exporting create_adapter(config, *, name, state_dir). "
        "config is the host config, name its adapter ID, and state_dir a "
        "Path for this host's state. Packages can import relative helpers. "
        "Only the host adapters table selects executable code."
    ),
    "adapters.*.argv": (
        "External executable and argument array. Arguments interpolate "
        "effective setting names, {model_id}, {profile_id}, "
        "{model_path}, {slot} and {endpoint}. Runtime arguments follow "
        "the executable, native arguments follow templates. No shell is "
        "used."
    ),
    "adapters.*.native_help_argv": (
        "Optional trusted command array for native documentation. "
        "Defaults to the external executable with --help."
    ),
    "adapters.*.credential_env": (
        "When set, inject the resolved bearer credential into this "
        "environment variable on the external server."
    ),
    "adapters.*.env": (
        "Additional string environment values inherited by the external "
        "server. Credential references can name existing environment "
        "variables."
    ),
}

OPERATION_HELP = {
    name: getattr(ExternalAdapter, name).__doc__
    for name in (
        "capabilities",
        "preflight",
        "start",
        "observe",
        "stop",
        "logs",
        "native_help",
        "snapshot",
    )
}


def validate_registered_profile(profile):
    """Accept declarative tuning, reserving executable and network policy for
    the site."""
    safe_fields = {
        "model",
        "engine",
        "adapter",
        "settings",
        "aliases",
        "slots",
        "description",
    }
    extra = profile.keys() - safe_fields
    if extra:
        raise LlmError(
            "invalid_profile",
            "Registered profile contains site-only or unknown fields",
            fields=sorted(extra),
        )
    for key in ("model", "engine", "adapter"):
        if not isinstance(profile.get(key), str) or not profile[key]:
            raise LlmError(
                "invalid_profile", f"Registered profile requires {key}"
            )
    for key in ("aliases", "slots"):
        if key in profile:
            _argv(profile[key], key)
    safe_settings = {
        "context",
        "concurrency",
        "memory_utilization",
        "cpu_offload",
        "kv_dtype",
        "served_alias",
        "snapshot",
        "readiness_timeout",
    }
    settings = profile.get("settings", {})
    if not isinstance(settings, dict):
        raise LlmError(
            "invalid_profile", "Profile settings must be an object"
        )
    forbidden = settings.keys() - safe_settings
    if forbidden:
        raise LlmError(
            "invalid_profile",
            "Set protected serving options in the host configuration",
            fields=sorted(forbidden),
        )
    _validate_settings({"snapshot": "auto", **settings})


class _LocalEndpointRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not replay endpoint credentials onto a different host or port.
        return None


def open_endpoint(request, timeout):
    """Contact the configured endpoint directly, without following
    redirects."""
    return urllib.request.build_opener(_LocalEndpointRedirects()).open(
        request, timeout=timeout
    )


# Native flags which also have a portable spelling. Check both --x=v and --x
# v.
NATIVE_FLAGS = {
    "--max-model-len": "context",
    "--context-length": "context",
    "--max-seq-len": "context",
    "--max-num-seqs": "concurrency",
    "--max-running-requests": "concurrency",
    "--max-batch-size": "concurrency",
    "--gpu-memory-utilization": "memory_utilization",
    "--mem-fraction-static": "memory_utilization",
    "--cpu-offload-gb": "cpu_offload",
    "--kv-cache-dtype": "kv_dtype",
    "--speculative-config": "speculation",
    "--host": "listener",
    "--port": "port",
    "--served-model-name": "served_alias",
    "--load-format": "loader",
}


def _slot(store, requested=None):
    slots = store.config.get("slots", {})
    slot = requested or store.config.get("default_slot")
    if not slot and len(slots) == 1:
        slot = next(iter(slots))
    if slot not in slots:
        raise LlmError(
            "unknown_slot",
            "Choose a configured serving slot",
            slots=sorted(slots),
        )
    return checked_id(slot)


def _argv(obj, field):
    if not isinstance(obj, list) or not all(
        isinstance(v, str) and "\x00" not in v for v in obj
    ):
        raise LlmError(
            "invalid_argv", f"{field} must be an array of argument strings"
        )
    return obj


def _argv_file(path):
    if not path:
        return []
    try:
        value = json.loads(Path(path).expanduser().read_text())
    except (OSError, ValueError) as exc:
        raise LlmError(
            "invalid_argv", "Cannot read JSON argv file", file=path
        ) from exc
    return _argv(value, path)


def _validate_settings(values):
    for key, kind in SETTING_TYPES.items():
        if key not in values:
            continue
        value = values[key]
        if key == "speculation" and isinstance(value, dict):
            continue
        if (
            kind in {int, float} and isinstance(value, bool)
        ) or not isinstance(value, (int, float) if kind is float else kind):
            raise LlmError("invalid_option", f"Invalid type for {key}")
        if kind is float and not math.isfinite(value):
            raise LlmError("invalid_option", f"{key} must be finite")
    for name in ("context", "concurrency", "readiness_timeout"):
        if values.get(name, 1) <= 0:
            raise LlmError("invalid_option", f"{name} must be positive")
    if "port" in values and not 1 <= values["port"] <= 65535:
        raise LlmError("invalid_option", "port must be between 1 and 65535")
    if not 0 < values.get("memory_utilization", 1) <= 1:
        raise LlmError(
            "invalid_option", "memory_utilization must be in (0, 1]"
        )
    if values.get("cpu_offload", 0) < 0:
        raise LlmError("invalid_option", "cpu_offload must be nonnegative")
    if values["snapshot"] not in ("off", "auto", "require"):
        raise LlmError(
            "invalid_option", "snapshot must be off, auto or require"
        )


def _endpoint(values, sources):
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(
        values["listener"], values["listener"]
    )
    try:
        if ipaddress.ip_address(host).version == 6:
            host = f"[{host}]"
    except ValueError:
        pass
    url = values.get("endpoint") or f"http://{host}:{values['port']}/v1"
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise LlmError(
            "invalid_endpoint",
            "Use an HTTP(S) endpoint without embedded credentials or "
            "query parameters",
        )
    if values.get("endpoint"):
        order = ("built-in", "host", "slot", "profile", "cli", "native")
        endpoint_rank = order.index(sources["endpoint"])
        override_host = order.index(sources["listener"]) > endpoint_rank
        port_source = sources["port"].removesuffix(" endpoint")
        override_port = order.index(port_source) > endpoint_rank
        if not (override_host or override_port):
            return url.rstrip("/")
        target = host if override_host else parsed.hostname
        if ":" in target and not target.startswith("["):
            target = f"[{target}]"
        port = values["port"] if override_port else parsed.port
        url = parsed._replace(
            netloc=target if port is None else f"{target}:{port}"
        ).geturl()
    return url.rstrip("/")


def effective_plan(store, args):
    """Resolve a profile, layering built-ins, host, slot, profile and CLI
    values."""
    slot = _slot(store, getattr(args, "slot", None))
    selector = getattr(args, "selector", None)
    if not selector or selector == "default":
        selector = store.default(slot)
    model_id, profile_id = store.resolve(
        selector,
        getattr(args, "profile", None),
        getattr(args, "engine", None),
    )
    if not profile_id:
        raise LlmError(
            "missing_profile",
            "Model has no launch profile",
            model_id=model_id,
        )
    model, profile = store.models[model_id], store.profiles[profile_id]
    if profile_id not in store.config["profiles"]:
        validate_registered_profile(profile)
    allowed_slots = profile.get("slots")
    if allowed_slots is not None and slot not in allowed_slots:
        raise LlmError(
            "invalid_slot",
            "Profile does not support this slot",
            slots=allowed_slots,
        )
    values = {
        "listener": "127.0.0.1",
        "port": 8080,
        "served_alias": model_id,
        "snapshot": "auto",
        "readiness_timeout": 600,
    }
    sources = dict.fromkeys(values, "built-in")
    for source, settings in (
        ("host", store.config.get("settings", {})),
        ("slot", store.config["slots"][slot].get("settings", {})),
        (
            "profile",
            {**profile.get("settings", {}), "engine": profile["engine"]},
        ),
        (
            "cli",
            {
                k: getattr(args, k)
                for k in SETTING_TYPES
                if getattr(args, k, None) is not None
            },
        ),
    ):
        values.update(settings)
        sources.update(dict.fromkeys(settings, source))
    if getattr(args, "engine", None):
        sources["engine"] = "cli"
    supplied = [
        key
        for key in ("file", "env")
        if getattr(args, f"credential_{key}", None)
    ]
    if len(supplied) > 1:
        raise LlmError("option_conflict", "Choose one credential reference")
    if supplied:
        key = supplied[0]
        values["credential"] = {key: getattr(args, f"credential_{key}")}
        sources["credential"] = "cli"
    ref = values.get("credential")
    if isinstance(ref, dict) and ref.get("file"):
        path = Path(ref["file"]).expanduser()
        if not path.is_absolute():
            path = (
                Path.cwd() / path
                if sources["credential"] == "cli"
                else store.local_path(path)
            )
        values["credential"] = {"file": str(path)}
    profile_runtime = _argv(profile.get("runtime_argv", []), "runtime_argv")
    file_runtime = _argv_file(getattr(args, "runtime_argv_file", None))
    profile_native = _argv(profile.get("engine_argv", []), "engine_argv")
    file_native = _argv_file(getattr(args, "engine_argv_file", None))
    tail = _argv(getattr(args, "native_argv", []) or [], "native_argv")
    native_cli = file_native + tail
    native = profile_native + native_cli
    native_values = {}
    for index, token in enumerate(native):
        name, sep, raw = token.partition("=")
        if key := NATIVE_FLAGS.get(name):
            if not sep:
                if index + 1 >= len(native):
                    raise LlmError(
                        "invalid_argv", f"Native {name} requires a value"
                    )
                raw = native[index + 1]
            try:
                typed = SETTING_TYPES[key](raw)
            except ValueError as exc:
                raise LlmError(
                    "invalid_argv", f"Invalid native {name} value"
                ) from exc
            origin = "profile" if index < len(profile_native) else "native"
            native_values[key] = (typed, origin, name)
    for key, (typed, origin, name) in native_values.items():
        if sources.get(key) == "cli" and values[key] != typed:
            raise LlmError(
                "option_conflict",
                f"Native {name} conflicts with --{key.replace('_', '-')}",
            )
        if sources.get(key) != "cli":
            values[key], sources[key] = typed, origin
    if values.get("endpoint") and sources["port"] == "built-in":
        parsed = urlsplit(values["endpoint"])
        values["port"] = (
            parsed.port
            if parsed.port is not None
            else (443 if parsed.scheme == "https" else 80)
        )
        sources["port"] = sources["endpoint"] + " endpoint"
    _validate_settings(values)
    return {
        "slot": slot,
        "model_id": model_id,
        "profile_id": profile_id,
        "model": model,
        "profile": profile,
        "values": values,
        "sources": sources,
        "adapter": profile["adapter"],
        "runtime_argv": profile_runtime + file_runtime,
        "native_argv": profile_native + native_cli,
        "argv_sources": {
            "runtime_argv": ["profile"] * len(profile_runtime)
            + ["file"] * len(file_runtime),
            "native_argv": ["profile"] * len(profile_native)
            + ["file"] * len(file_native)
            + ["cli"] * len(tail),
        },
        "endpoint": _endpoint(values, sources),
        "served_alias": values["served_alias"],
        "credential": values.get("credential"),
    }


def adapter_for(store, name):
    """Construct the adapter selected in the trusted host config."""
    definition = store.config.get("adapters", {}).get(name)
    if not isinstance(definition, dict):
        raise LlmError(
            "untrusted_adapter",
            "Adapter is not declared in host configuration",
            adapter=name,
        )
    module = load_adapter_module(definition)
    if module is not None:
        try:
            adapter = module.create_adapter(
                store.config, name=name, state_dir=store.root
            )
        except LlmError:
            raise
        except (Exception, SystemExit) as exc:
            raise LlmError(
                "invalid_adapter",
                "The configured adapter factory failed",
                adapter=name,
                reason=type(exc).__name__,
            ) from exc
        missing = [
            op
            for op in OPERATION_HELP
            if not callable(getattr(adapter, op, None))
        ]
        if missing:
            raise LlmError(
                "invalid_adapter",
                "Adapter is missing required operations",
                adapter=name,
                operations=missing,
            )
        return adapter
    kind = definition.get("type", name)
    if kind == "external":
        return ExternalAdapter(definition, store.root)
    raise LlmError(
        "unsupported_adapter", "Unknown serving adapter type", adapter=kind
    )


def capabilities(store, profile_id):
    """Report the typed controls implemented for a registered profile."""
    profile = store.profiles[profile_id]
    return adapter_for(store, profile["adapter"]).capabilities(
        profile_id, profile
    )


def native_help(store, plan):
    """Ask this host's installed backend for its native invocation options."""
    return adapter_for(store, plan["adapter"]).native_help(plan)


def _state(store, slot, *, previous=False):
    path = store.slot_state(slot)
    if previous:
        path = path.with_suffix(".last.json")
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text())
        if state["version"] != 1 or not isinstance(state["identity"], dict):
            raise ValueError
        return state
    except (ValueError, TypeError, KeyError) as exc:
        raise LlmError(
            "invalid_state",
            "Cannot decode the slot ownership record",
            path=str(path),
        ) from exc


def _save(store, slot, state):
    path = store.slot_state(slot)
    if state is None:
        path.unlink(missing_ok=True)
        return
    atomic_json(path, state)


def _slot_lock(store, slot):
    return file_lock(store.slot_state(slot).with_suffix(".lock"))


def _same_owner(saved, observed):
    if not observed:
        return False
    keys = ("pid", "start_ticks", "boot_id", "job")
    if not saved.get("pid"):
        keys = ("unit", "container_id")
    return all(observed.get(k) == v for k, v in saved.items() if k in keys)


def _observe(store, slot):
    """Return a live ownership record, including pre-existing managed
    services."""
    saved = _state(store, slot)
    if saved:
        adapter = adapter_for(store, saved["adapter"])
        identity = adapter.observe(slot, saved["identity"])
        if _same_owner(saved["identity"], identity) and all(
            identity.get(k, saved.get(k)) == saved.get(k)
            for k in ("model_id", "profile_id")
        ):
            return {**saved, "identity": identity}
    names = store.config["slots"][slot].get(
        "adapters", list(store.config.get("adapters", {}))
    )
    discovered = []
    for name in names:
        identity = adapter_for(store, name).observe(slot, None)
        if identity:
            discovered.append(
                {
                    "version": 1,
                    "adapter": name,
                    "slot": slot,
                    "identity": identity,
                    "model_id": identity.get("model_id"),
                    "profile_id": identity.get("profile_id"),
                    "fingerprint": None,
                }
            )
    if len(discovered) > 1:
        raise LlmError(
            "slot_conflict",
            "Several adapters report active workloads",
            slot=slot,
        )
    return discovered[0] if discovered else None


@contextmanager
def protect_weights(store):
    """Lock slots in sorted order while inspecting active and Snapshot-
    dependent weights."""
    with ExitStack() as locks:
        for slot in sorted(store.config["slots"]):
            locks.enter_context(_slot_lock(store, _slot(store, slot)))
        protected = set()
        for slot, definition in store.config["slots"].items():
            state = _observe(store, slot)
            if state:
                if not state.get("model_id"):
                    raise LlmError(
                        "unknown_workload",
                        "Slot contains an unidentified workload",
                        slot=slot,
                    )
                protected.add(state["model_id"])
            protected.update(definition.get("snapshot_dependencies", []))
        yield protected


def active_inventory(store):
    """Inspect current slot owners without contacting the model's API."""
    return {
        slot: _observe(store, _slot(store, slot))
        for slot in store.config["slots"]
    }


def _active_plan(store, slot, state):
    if not state:
        raise LlmError(
            "idle_slot", "No running workload in this slot", slot=slot
        )
    if not state["profile_id"]:
        raise LlmError(
            "unknown_workload",
            "Active workload does not match a configured profile",
            slot=slot,
        )
    plan = effective_plan(
        store, Namespace(slot=slot, selector=state["profile_id"])
    )
    for key in (
        "values",
        "endpoint",
        "credential",
        "served_alias",
        "sources",
    ):
        if key in state:
            plan[key] = state[key]
    for key in ("endpoint", "served_alias"):
        if key in state["identity"]:
            plan[key] = state["identity"][key]
    return plan


def active_plan(store, slot=None):
    """Resolve live endpoint, identity and credential reference for this
    client session."""
    slot = _slot(store, slot)
    with _slot_lock(store, slot):
        state = _observe(store, slot)
        if state and (
            state["identity"].get("pending")
            or state["identity"].get("exited")
        ):
            raise LlmError(
                "not_ready",
                "Workload is not ready for a client session",
                slot=slot,
            )
        return _active_plan(store, slot, state)


def _fingerprint(store, plan):
    # Readiness timeout is a caller deadline, not part of the launched
    # process.
    spec = {
        key: plan[key]
        for key in (
            "profile_id",
            "model_id",
            "profile",
            "adapter",
            "native_argv",
            "runtime_argv",
            "slot",
        )
    }
    spec["values"] = {
        k: v for k, v in plan["values"].items() if k != "readiness_timeout"
    }
    spec["adapter_definition"] = store.config["adapters"][plan["adapter"]]
    spec["path"] = plan["model"].get("path")
    spec["revision"] = plan["model"].get("revision")
    return hashlib.sha256(
        json.dumps(spec, sort_keys=True).encode()
    ).hexdigest()


def _ready(plan, timeout=2):
    key = credential_value(plan["credential"])
    headers = {"Authorization": "Bearer " + key} if key else {}
    request = urllib.request.Request(
        plan["endpoint"] + "/models", headers=headers
    )
    try:
        with open_endpoint(request, timeout=timeout) as response:
            result = json.load(response)
        return any(
            m.get("id") == plan["served_alias"]
            for m in result.get("data", [])
        )
    except (OSError, ValueError, AttributeError):
        return False


def _wait(store, plan, state, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise LlmError(
            "invalid_option", "Readiness timeout must be finite and positive"
        )
    deadline = time.monotonic() + timeout
    adapter = adapter_for(store, state["adapter"])
    while (remaining := deadline - time.monotonic()) > 0:
        identity = adapter.observe(plan["slot"], state["identity"])
        if not _same_owner(state["identity"], identity) or identity.get(
            "exited"
        ):
            raise LlmError(
                "launch_failed",
                "Server exited before authenticated readiness",
                slot=plan["slot"],
            )
        state["identity"] = identity
        if not identity.get("pending") and _ready(plan, min(2, remaining)):
            return identity
        time.sleep(max(0, min(0.3, deadline - time.monotonic())))
    raise LlmError(
        "readiness_timeout",
        "Timed out waiting for the authenticated model",
        slot=plan["slot"],
        timeout=timeout,
    )


def _preflight(store, plan):
    from .acquisition import inspect_weights

    model = plan["model"]
    if not model.get("path"):
        raise LlmError(
            "missing_weights",
            "Fetch or adopt model weights before launch",
            model_id=plan["model_id"],
        )
    evidence = inspect_weights(
        Path(model["path"]).expanduser(), model.get("manifest", {})
    )
    if not evidence["complete"]:
        raise LlmError(
            "incomplete_weights",
            "Model weights are incomplete",
            model_id=plan["model_id"],
            evidence=evidence,
        )
    credential_value(plan["credential"])
    return adapter_for(store, plan["adapter"]).preflight(plan)


def _stop(store, slot, state):
    if state:
        adapter = adapter_for(store, state["adapter"])
        adapter.stop(slot, state["identity"])
        if adapter.observe(slot, state["identity"]):
            raise LlmError(
                "stop_failed",
                "Previous workload still owns the slot",
                slot=slot,
            )
        # Keep the final log locator after releasing live ownership.
        atomic_json(store.slot_state(slot).with_suffix(".last.json"), state)
    _save(store, slot, None)


def _check_listener(plan, state):
    """Catch an unrelated local listener before the replacement tears down a
    slot."""
    host = plan["values"]["listener"]
    if host == "localhost":
        host = "127.0.0.1"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return
    if not address.is_loopback and not address.is_unspecified:
        return
    port = plan["values"]["port"]
    if state:
        old_url = state.get("endpoint") or state["identity"].get("endpoint")
        if old_url and urlsplit(old_url).port == port:
            return
    target = "::1" if address.version == 6 else "127.0.0.1"
    with socket.socket(
        socket.AF_INET6 if address.version == 6 else socket.AF_INET
    ) as sock:
        sock.settimeout(0.25)
        if sock.connect_ex((target, port)) == 0:
            raise LlmError(
                "endpoint_conflict",
                "Another workload already listens on the requested port",
                port=port,
            )


def _start(store, command, args, slot, state):
    plan = effective_plan(store, args)
    adapter = adapter_for(store, plan["adapter"])
    preflight = _preflight(store, plan)
    _check_listener(plan, state)
    if getattr(args, "dry_run", False):
        return {"plan": plan, "preflight": preflight, "active": state}
    signature = _fingerprint(store, plan)
    identical = state and state.get("fingerprint") == signature
    if state and state["identity"].get("canonical"):
        if state["profile_id"] == plan["profile_id"]:
            canonical = effective_plan(
                store, Namespace(slot=slot, selector=state["profile_id"])
            )
            identical = _fingerprint(store, canonical) == signature
    if state and state["identity"].get("exited"):
        identical = False
    if state and not identical:
        if command == "start":
            raise LlmError(
                "slot_conflict",
                "Slot already has a different workload. Use switch.",
                active=state,
            )
        _stop(store, slot, state)
        _check_listener(plan, None)
    if not identical:
        identity = adapter.start(plan)
        state = {
            key: plan[key]
            for key in (
                "slot",
                "model_id",
                "profile_id",
                "adapter",
                "endpoint",
                "served_alias",
                "credential",
                "values",
                "sources",
            )
        }
        state.update(
            version=1,
            identity=identity,
            fingerprint=signature,
            validated=False,
        )
        try:
            _save(store, slot, state)
        except BaseException:
            adapter.stop(slot, identity)
            raise
    if getattr(args, "no_wait", False):
        return {"state": state, "changed": not identical}
    try:
        state["identity"] = _wait(
            store, plan, state, plan["values"]["readiness_timeout"]
        )
    except BaseException as exc:
        if not identical or (
            state.get("validated") is False
            and isinstance(exc, LlmError)
            and exc.code in {"readiness_timeout", "launch_failed"}
        ):
            _stop(store, slot, state)
        raise
    if not state.get("validated"):
        store.record_launch(plan["model_id"], plan["profile_id"])
        state["validated"] = True
        _save(store, slot, state)
    return {"state": state, "changed": not identical, "ready": True}


def run(command, args, store):
    """Handle lifecycle and default commands under the selected slot's process
    lock."""
    if command == "slots":
        requested = getattr(args, "slot", None)
        slots = (
            {_slot(store, requested): _observe(store, requested)}
            if requested
            else active_inventory(store)
        )
        return [
            {"slot": s, "default": store.default(s), "active": owner}
            for s, owner in slots.items()
        ]
    slot = _slot(store, getattr(args, "slot", None))
    reads = {"status", "logs", "doctor", "default get", "snapshot status"}
    with nullcontext() if command in reads else _slot_lock(store, slot):
        if command == "default get":
            return {"slot": slot, "default": store.default(slot)}
        if command == "default set":
            plan = effective_plan(store, args)
            if not getattr(args, "dry_run", False):
                store.set_default(slot, plan["profile_id"])
            return {"slot": slot, "default": plan["profile_id"]}
        if command == "doctor":
            plan = effective_plan(store, args)
            return {"plan": plan, "preflight": _preflight(store, plan)}
        state = _observe(store, slot)
        if command == "wait" and not state:
            pending = _state(store, slot)
            if pending and pending.get("validated") is False:
                _stop(store, slot, pending)
                raise LlmError(
                    "launch_failed",
                    "The deferred server exited before readiness",
                    slot=slot,
                )
        if command in ("start", "switch", "snapshot restore"):
            if command == "snapshot restore":
                if getattr(args, "snapshot", None) not in (None, "require"):
                    raise LlmError(
                        "option_conflict",
                        "Snapshot restore requires the require policy",
                    )
                args.snapshot = "require"
            return _start(store, command, args, slot, state)
        if command == "stop":
            if not getattr(args, "dry_run", False):
                _stop(store, slot, state)
            return {
                "slot": slot,
                "previous": state,
                "changed": bool(state)
                and not getattr(args, "dry_run", False),
            }
        if command == "status":
            ready = bool(
                state
                and not state["identity"].get("pending")
                and not state["identity"].get("exited")
                and state["profile_id"]
                and _ready(_active_plan(store, slot, state))
            )
            return {
                "slot": slot,
                "active": state,
                "ready": ready,
                "default": store.default(slot),
            }
        if command in {"snapshot status", "snapshot capture"} and getattr(
            args, "selector", None
        ):
            plan = effective_plan(store, args)
        elif command in {"snapshot status", "snapshot capture"} and not state:
            plan = effective_plan(store, args)
        elif command == "logs":
            current = (
                state
                or _state(store, slot)
                or _state(store, slot, previous=True)
            )
            if not current:
                raise LlmError(
                    "idle_slot", "No current workload log", slot=slot
                )
            if args.lines < 1:
                raise LlmError(
                    "invalid_option", "Line count must be positive"
                )
            adapter = adapter_for(store, current["adapter"])
            try:
                secret = credential_value(current.get("credential"))
            except LlmError as exc:
                if exc.code != "missing_credential":
                    raise
                # The log can contain the bare credential without a label.
                # Keep it on disk when exact redaction is no longer possible.
                log_file = current["identity"].get("log")
                if not log_file:
                    raise
                return {
                    "slot": slot,
                    "log_file": log_file,
                    "logs": "Inspect the private log file locally, or "
                    "restore the credential reference for redacted output.",
                }
            logs = adapter.logs(slot, current["identity"], args.lines)
            if secret:
                logs = logs.replace(secret, "[redacted]")
            return {"slot": slot, "logs": logs}
        else:
            plan = _active_plan(store, slot, state)
        if command == "wait":
            timeout = getattr(args, "readiness_timeout", None)
            try:
                identity = _wait(
                    store,
                    plan,
                    state,
                    timeout
                    if timeout is not None
                    else plan["values"]["readiness_timeout"],
                )
            except LlmError as exc:
                if state.get("validated") is False and exc.code in {
                    "readiness_timeout",
                    "launch_failed",
                }:
                    _stop(store, slot, state)
                raise
            if not state.get("validated"):
                store.record_launch(plan["model_id"], plan["profile_id"])
                if state.get("fingerprint"):
                    state.update(validated=True, identity=identity)
                    _save(store, slot, state)
            return {"slot": slot, "ready": True, "identity": identity}
        if command in {"snapshot status", "snapshot capture"}:
            adapter = adapter_for(store, plan["adapter"])
            if getattr(args, "dry_run", False):
                return {"plan": plan, "active": state}
            identity = (
                state["identity"]
                if state and state["profile_id"] == plan["profile_id"]
                else None
            )
            return adapter.snapshot(command.split()[1], plan, identity)
        raise LlmError(
            "unknown_command",
            "Unsupported lifecycle operation",
            command=command,
        )
