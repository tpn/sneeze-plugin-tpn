# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Inventory, registration and acquisition commands for the local host."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import acquisition
from .errors import LlmError
from .store import file_lock


def _profile_row(store, pid):
    from .lifecycle import capabilities

    profile = store.profiles[pid]
    launch = store.registry["launches"].get(pid)
    return {
        **profile,
        "id": pid,
        "capabilities": capabilities(store, pid),
        "source": "host" if pid in store.config["profiles"] else "registry",
        "successful_launch": launch,
        "validation": "tested"
        if launch
        else profile.get("validation", "untested"),
    }


def detail(store, mid, active=None):
    """Report checkpoint evidence independently of a shared API alias."""
    if active is None:
        from .lifecycle import active_inventory

        active = active_inventory(store)
    model = store.models[mid]
    report = (
        acquisition.inspect_weights(
            Path(model["path"]), model.get("manifest")
        )
        if model.get("path")
        else {
            "complete": False,
            "downloaded": False,
            "partial": False,
            "missing": [],
            "issues": ["no local path"],
            "disk_bytes": 0,
            "logical_bytes": 0,
            "file_count": 0,
        }
    )
    profiles = [
        _profile_row(store, pid)
        for pid, row in store.profiles.items()
        if row["model"] == mid
    ]
    return {
        **{k: v for k, v in model.items() if k != "manifest"},
        "id": mid,
        "role": model.get("role", "primary"),
        "family": model.get("family", "unknown"),
        "quantization": model.get("quantization", "unknown"),
        "format": model.get("format", "unknown"),
        "revision": model.get("revision"),
        "registered": True,
        "source": "host" if mid in store.config["models"] else "registry",
        "manifest_entries": len(model.get("manifest", {})),
        **report,
        "profiles": profiles,
        "managed": store.registry["downloads"]
        .get(mid, {})
        .get("managed", False),
        "tested": any(p["successful_launch"] for p in profiles),
        "active_slots": [
            slot
            for slot, state in active.items()
            if state and state.get("model_id") == mid
        ],
    }


def _suggest(store, model):
    """Find recipes with matching architecture, format and quantization."""

    def signatures(row):
        pairs = {(row.get("family"), row.get("quantization"))}
        if row.get("path"):
            try:
                metadata = json.loads(
                    (Path(row["path"]) / "config.json").read_text()
                )
                quant = metadata.get("quantization_config") or {}
                pairs.add(
                    (metadata.get("model_type"), quant.get("quant_method"))
                )
            except (OSError, ValueError, AttributeError, TypeError):
                pass
        return {
            (family.casefold(), (quant or "unknown").casefold())
            for family, quant in pairs
            if family and family != "unknown"
        }

    signatures_requested = signatures(model)
    matches = {
        mid
        for mid, known in store.models.items()
        if model.get("format") == known.get("format")
        and signatures_requested & signatures(known)
    }
    return [
        pid for pid, row in store.profiles.items() if row["model"] in matches
    ]


def _load_spec(filename):
    try:
        text = (
            sys.stdin.read()
            if filename == "-"
            else Path(filename).expanduser().read_text()
        )
        spec = json.loads(text)
    except ValueError as exc:
        raise LlmError("bad_spec", "Expected registration JSON") from exc
    if not isinstance(spec, dict) or spec.get("version") != 1:
        raise LlmError(
            "bad_spec", "Registration document must have version 1"
        )
    if set(spec) - {"version", "models", "profiles"}:
        raise LlmError(
            "bad_spec", "Only models and profiles may be registered"
        )
    for key in ("models", "profiles"):
        rows = spec.setdefault(key, {})
        if not isinstance(rows, dict) or any(
            not isinstance(row, dict) or not name.strip()
            for name, row in rows.items()
        ):
            raise LlmError("bad_spec", f"{key} must map IDs to objects")
    if not (spec["models"] or spec["profiles"]):
        raise LlmError("bad_spec", "No definitions to register")
    return spec


def _validate_model(store, mid, model):
    allowed = {
        "path",
        "aliases",
        "family",
        "format",
        "quantization",
        "role",
        "repo",
        "revision",
        "manifest",
        "default_profile",
        "description",
        "snapshot_dependencies",
    }
    if extra := set(model) - allowed:
        raise LlmError(
            "bad_spec",
            f"Unknown model fields for {mid}",
            fields=sorted(extra),
        )
    for key in ("aliases", "snapshot_dependencies"):
        values = model.get(key, [])
        if not isinstance(values, list) or not all(
            isinstance(x, str) and x for x in values
        ):
            raise LlmError("bad_spec", f"{key} must contain strings")
    for key in allowed - {"manifest", "aliases", "snapshot_dependencies"}:
        if key in model and not isinstance(model[key], str):
            raise LlmError("bad_spec", f"{key} must be a string")
    if model.get("role", "primary") not in {"primary", "draft"}:
        raise LlmError("bad_spec", "Expected a primary or draft model role")
    if model.get("repo"):
        acquisition.cache_path(
            store, model["repo"], model.get("revision", "")
        )
    elif not model.get("path"):
        raise LlmError(
            "bad_spec", f"{mid} must specify a path or a pinned repo"
        )
    acquisition.manifest_ok(model.get("manifest", {}))


def _register(store, spec, *, update):
    from .lifecycle import validate_registered_profile

    for mid, model in spec["models"].items():
        _validate_model(store, mid, model)
    for pid, row in spec["profiles"].items():
        validate_registered_profile(row)
        if row.get("adapter") not in store.config["adapters"]:
            raise LlmError(
                "untrusted_adapter",
                f"{pid} requires an adapter from the host config",
            )
    with store.transaction() as reg:
        changed_models, changed_profiles = set(), set()
        for group in ("models", "profiles"):
            for name, row in spec[group].items():
                if name in store.config[group]:
                    raise LlmError(
                        "site_definition",
                        f"{name} belongs to the host config",
                    )
                if update and name not in reg[group]:
                    raise LlmError(
                        "unregistered", f"Register new {name} before updating"
                    )
                if (
                    not update
                    and name in reg[group]
                    and reg[group][name] != row
                ):
                    raise LlmError(
                        "already_registered", f"Use update to change {name}"
                    )
                if row != reg[group].get(name):
                    (
                        changed_models
                        if group == "models"
                        else changed_profiles
                    ).add(name)
                    if group == "models":
                        old = reg[group].get(name, {})
                        old_path = store.model_path(old)
                        if store.model_path(row) != old_path or any(
                            old.get(k) != row.get(k)
                            for k in ("repo", "revision")
                        ):
                            reg["downloads"].pop(name, None)
                        elif old.get("manifest") != row.get("manifest"):
                            download = reg["downloads"].get(name, {})
                            download.pop("manifest", None)
                reg[group][name] = row
        models = reg["models"] | store.config["models"]
        profiles = reg["profiles"] | store.config["profiles"]
        for pid, row in profiles.items():
            if row.get("model") not in models:
                raise LlmError(
                    "bad_spec",
                    f"Profile {pid} references an unknown checkpoint",
                )
            if pid in changed_profiles or row["model"] in changed_models:
                reg["launches"].pop(pid, None)
        for mid, model in models.items():
            pid = model.get("default_profile")
            if pid and profiles.get(pid, {}).get("model") != mid:
                raise LlmError(
                    "bad_spec", f"Invalid default profile for {mid}"
                )
    return {
        "registered": sorted(spec["models"]),
        "profiles": sorted(spec["profiles"]),
        "suggested_profiles": {
            mid: _suggest(store, model)
            for mid, model in spec["models"].items()
        },
    }


def _unregister(store, mid, active, dry_run):
    """Remove operator definitions, preserving weight files."""
    if mid in store.config["models"]:
        raise LlmError(
            "site_definition", "Curated models belong to the host config"
        )
    if mid in active:
        raise LlmError(
            "in_use", "Stop the active workload before unregistering"
        )
    for slot in store.config["slots"]:
        default = store.default(slot)
        if not default:
            continue
        try:
            referenced = store.match(default)[0] == mid
        except LlmError as exc:
            if exc.code == "unknown_selector":
                continue
            if exc.code != "ambiguous_selector":
                raise
            referenced = any(
                match["model"] == mid for match in exc.details["matches"]
            )
        if referenced:
            raise LlmError(
                "saved_default",
                f"Choose a different default for {slot} first",
            )
    profiles = sorted(
        pid for pid, row in store.profiles.items() if row["model"] == mid
    )
    if any(pid in store.config["profiles"] for pid in profiles):
        raise LlmError(
            "site_definition", "A curated profile references this model"
        )
    if not dry_run:
        with store.transaction() as reg:
            reg["models"].pop(mid)
            for pid in profiles:
                reg["profiles"].pop(pid, None)
                reg["launches"].pop(pid, None)
            reg["downloads"].pop(mid, None)
    return {
        "model": mid,
        "profiles": profiles,
        "files_retained": True,
        "dry_run": dry_run,
    }


def _model_command(command, args, store):
    mid, _ = store.match(args.selector)
    model = store.models[mid]
    if command == "fetch":
        return acquisition.fetch(store, mid, model, args.dry_run)
    if command == "verify":
        result = acquisition.verify(store, model)
        if not result["complete"]:
            raise LlmError(
                "incomplete_weights",
                "Checkpoint verification failed",
                model=mid,
                verification=result,
            )
        return {"model": mid, "verification": result}
    if command == "adopt":
        return acquisition.adopt(store, mid, model, args.path, args.dry_run)
    from .lifecycle import protect_weights

    with protect_weights(store) as active:
        if command == "purge":
            if args.apply and args.dry_run:
                raise LlmError("conflict", "--apply and --dry-run conflict")
            return acquisition.purge(
                store, mid, model, active, apply=args.apply
            )
        return _unregister(store, mid, active, args.dry_run)


def run(command, args, store):
    """Dispatch catalog commands with coherent registry and slot mutations."""
    if command in {"register", "update"}:
        spec = _load_spec(args.file)
        with file_lock(store.root / "acquisition.lock"):
            return _register(store, spec, update=command == "update")
    if command in {"fetch", "verify", "adopt", "purge", "unregister"}:
        with file_lock(store.root / "acquisition.lock"):
            return _model_command(command, args, store)
    if command == "resolve":
        mid, pid = store.resolve(args.selector, args.profile, args.engine)
        return {"model": mid, "profile": pid}
    if command == "discover":
        if args.hub and args.path or args.revision and not args.hub:
            raise LlmError(
                "conflict",
                "Use --revision with --hub and choose one discovery source",
            )
        models = (
            dict([acquisition.hub_spec(store, args.hub, args.revision)])
            if args.hub
            else acquisition.discover_local(store, args.path)
        )
        spec = {"version": 1, "models": models, "profiles": {}}
        if args.emit_spec:
            return spec
        return {
            **spec,
            "suggested_profiles": {
                mid: _suggest(store, m) for mid, m in models.items()
            },
        }
    if command in {"export", "profiles"}:
        mid = store.match(args.selector)[0] if args.selector else None
        definitions = store.registry["models"] | store.config["models"]
        models = {
            k: v for k, v in definitions.items() if not mid or k == mid
        }
        profiles = {
            p: v for p, v in store.profiles.items() if v["model"] in models
        }
        if command == "export":
            return {"version": 1, "models": models, "profiles": profiles}
        return {
            "profiles": [
                _profile_row(store, p)
                for p, row in profiles.items()
                if not args.engine or row.get("engine") == args.engine
            ]
        }
    if command == "list":
        from .lifecycle import active_inventory

        active = active_inventory(store)
        rows = [detail(store, mid, active) for mid in store.models]
        return {
            "models": [
                row
                for row in rows
                if (not args.available or row["complete"])
                and (
                    not args.family
                    or row["family"].casefold() == args.family.casefold()
                )
                and (not args.role or row["role"] == args.role)
                and (not args.tested or row["tested"])
                and (
                    not args.engine
                    or any(
                        p.get("engine") == args.engine
                        for p in row["profiles"]
                    )
                )
            ]
        }
    raise LlmError("unknown_command", f"Unknown catalog operation {command}")
