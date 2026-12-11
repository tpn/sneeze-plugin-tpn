# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Site definitions, operator registrations and local workload identities."""

from __future__ import annotations

import fcntl
import json
import os
import re
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from sneeze.xdg import xdg_config_dir, xdg_state_dir

from .errors import LlmError

CONFIG_FIELDS = {
    "version": "Host/spec schema version, currently 1.",
    "state_dir": (
        "Directory for locks, registry and runtime identities; defaults to "
        "the Sneeze XDG state directory under llm."
    ),
    "registry": (
        "Operator registry JSON; defaults to registry.json under state_dir. "
        "Writes use a separate lock and atomic replacement."
    ),
    "roots": (
        "Local weight trees searched by discover. Adopted directories must "
        "be descendants of these paths or the Hub cache."
    ),
    "hub_cache": (
        "Hugging Face Hub cache directory. Defaults to HF_HUB_CACHE, then "
        "HF_HOME/hub or ~/.cache/huggingface/hub."
    ),
    "hub_endpoint": (
        "Hub API origin for metadata and pinned downloads. Defaults to "
        "HF_ENDPOINT or Hugging Face."
    ),
    "default_slot": "Slot used when --slot is omitted on multi-slot hosts.",
    "slots": (
        "Named independent hardware allocations, each with a site default "
        "model or profile."
    ),
    "slots.*.default": (
        "Fallback selector when the registry has no saved default for this "
        "slot."
    ),
    "adapters": (
        "Site-trusted launch integrations. Registered profiles reference "
        "these by ID."
    ),
    "models": (
        "Stable checkpoint IDs mapped to weight definitions. Definitions "
        "cannot overwrite site-maintained IDs."
    ),
    "models.*.aliases": (
        "Additional model selectors. Collisions produce an ambiguity error."
    ),
    "models.*.family": (
        "Architecture family used in inventory filters and recipe "
        "suggestions."
    ),
    "models.*.quantization": (
        "Weight quantization, for example FP8 or NVFP4. Unknown until "
        "inspected."
    ),
    "models.*.format": (
        "On-disk weight format, for example safetensors or gguf."
    ),
    "models.*.role": (
        "Primary serving checkpoint (primary) or auxiliary model (draft). "
        "Defaults to primary."
    ),
    "models.*.path": (
        "Local checkpoint directory. Relative site paths resolve beside "
        "host.json; Hub registration derives a pinned cache path."
    ),
    "models.*.repo": "Hugging Face model repository, e.g. owner/repo.",
    "models.*.revision": (
        "Pinned full Hub commit SHA, obtained by discover --hub --revision."
    ),
    "models.*.manifest": (
        "Expected filenames mapped to byte size and optional SHA-256 or Hub "
        "blob hash. Explicit verify checks supplied digests."
    ),
    "models.*.description": "Operator description of this checkpoint.",
    "models.*.manifest_file": (
        "Optional site JSON for an exact transfer set, resolved relative to "
        "host.json. Verify and fetch use its files before cached Hub trees. "
        "Include version 1, matching repo and revision, scope, and a files "
        "object using the inline manifest format."
    ),
    "models.*.manifest.*.size": "Expected file length in bytes.",
    "models.*.manifest.*.sha256": "Optional LFS or content SHA-256 digest.",
    "models.*.manifest.*.blob_id": (
        "Hub blob digest. A 40-character Git object ID includes "
        "the blob header. LFS sha256 takes precedence."
    ),
    "models.*.default_profile": (
        "Serving profile selected by a model ID or alias. With no default, "
        "multiple profiles require --profile."
    ),
    "models.*.snapshot_dependencies": (
        "Generation paths that depend on these weights. Existing paths "
        "prevent purge."
    ),
    "profiles": (
        "Stable recipe IDs mapped to a model, trusted adapter, engine and "
        "launch settings."
    ),
    "profiles.*.model": "Stable ID of the checkpoint served by this recipe.",
    "profiles.*.aliases": (
        "Optional selectors specific to this serving recipe."
    ),
    "profiles.*.adapter": "Identifier in the site's trusted adapters table.",
}


def utc_now():
    """Return a timezone-qualified evidence timestamp."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_json(path):
    """Read a JSON object; identify malformed files without dumping them."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise LlmError(
            "invalid_file", f"Cannot read JSON from {path}"
        ) from exc
    if not isinstance(data, dict):
        raise LlmError("invalid_file", f"Expected a JSON object in {path}")
    return data


@contextmanager
def file_lock(path):
    """Lock across CLI processes until context or process exit."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def atomic_json(path, data):
    """Publish a durable private JSON document with one atomic replacement."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
        directory_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def checked_id(value):
    """Require a single filename-safe identifier for a slot or lock."""
    if not isinstance(value, str) or not re.fullmatch(
        r"[\w][\w.-]*", value, flags=re.ASCII
    ):
        raise LlmError("invalid_id", "Expected a single alphanumeric ID")
    return value


class Store:
    """Load site policy and lazily read the separately locked registry."""

    def __init__(self, host_config=None):
        self.path = (
            Path(
                host_config
                or os.environ.get("SNE_LLM_HOST_CONFIG")
                or xdg_config_dir("sneeze") / "llm" / "host.json"
            )
            .expanduser()
            .resolve()
        )
        if not self.path.is_file():
            raise LlmError(
                "missing_host_config",
                f"Host config missing at {self.path}. "
                "Use --host-config or SNE_LLM_HOST_CONFIG.",
            )
        self.config = read_json(self.path)
        if self.config.get("version") != 1:
            raise LlmError("invalid_config", "Expected host config version 1")
        for key in ("models", "profiles", "adapters", "slots"):
            values = self.config.setdefault(key, {})
            if not isinstance(values, dict) or any(
                not isinstance(value, dict) for value in values.values()
            ):
                raise LlmError(
                    "invalid_config", f"{key} must map IDs to objects"
                )
        self.root = self.local_path(
            self.config.get("state_dir", xdg_state_dir("sneeze") / "llm")
        )
        self.registry_path = self.local_path(
            self.config.get("registry", self.root / "registry.json")
        )
        hub_home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface"))
        self.hub_cache = self.local_path(
            self.config.get(
                "hub_cache", os.environ.get("HF_HUB_CACHE", hub_home / "hub")
            )
        )

    def local_path(self, value):
        """Resolve a host path relative to its config file, expanding ~."""
        return (self.path.parent / Path(value).expanduser()).resolve()

    def model_path(self, definition):
        """Resolve a declared directory or the model's pinned Hub snapshot."""
        from .acquisition import cache_path

        if definition.get("path"):
            return self.local_path(definition["path"])
        if definition.get("repo") and definition.get("revision"):
            return cache_path(
                self, definition["repo"], definition["revision"]
            ).resolve()
        return None

    @property
    def registry(self):
        """Read the latest registry snapshot."""
        data = (
            read_json(self.registry_path)
            if self.registry_path.exists()
            else {}
        )
        if data and data.get("version") != 1:
            raise LlmError("invalid_registry", "Expected registry version 1")
        data["version"] = 1
        for key in (
            "models",
            "profiles",
            "defaults",
            "launches",
            "downloads",
        ):
            data.setdefault(key, {})
        return data

    @contextmanager
    def transaction(self):
        """Lock read/modify/write as a unit. Exceptions discard mutations."""
        lock = self.registry_path.with_name(self.registry_path.name + ".lock")
        with file_lock(lock):
            data = self.registry
            yield data
            atomic_json(self.registry_path, data)

    @property
    def models(self):
        """Merge site and registered checkpoints with downloaded locations."""
        reg = self.registry
        result = {}
        for mid, definition in (
            reg["models"] | self.config["models"]
        ).items():
            model = definition.copy()
            download = reg["downloads"].get(mid, {})
            path = self.model_path(definition)
            if (
                mid in self.config["models"]
                and path
                and download.get("path") != str(path)
            ):
                download = {}
            if download.get("manifest"):
                model.setdefault("manifest", download["manifest"])
            if download.get("path"):
                path = self.local_path(download["path"])
            if path:
                model["path"] = str(path)
            result[mid] = model
        return result

    @property
    def profiles(self):
        """Merge registered recipes with authoritative site definitions."""
        return self.registry["profiles"] | self.config["profiles"]

    def slot_state(self, slot):
        """Path to this slot's workload receipt, distinct from its default."""
        return self.root / "slots" / (checked_id(slot) + ".json")

    def default(self, slot):
        """Return the saved selector, falling back to host slot policy."""
        if slot not in self.config["slots"]:
            raise LlmError("unknown_slot", f"Unknown slot {slot}")
        return self.registry["defaults"].get(
            slot, self.config["slots"][slot].get("default")
        )

    def set_default(self, slot, selector):
        """Persist a valid slot selector independently of active service."""
        self.default(slot)
        self.resolve(selector)
        with self.transaction() as reg:
            reg["defaults"][slot] = selector

    def record_launch(self, model, profile):
        """Record a successful readiness observation for one model/recipe."""
        with self.transaction() as reg:
            reg["launches"][profile] = {"model": model, "time": utc_now()}

    def match(self, selector):
        """Resolve a selector to a model and an optional explicit recipe."""
        if not isinstance(selector, str) or not selector.strip():
            raise LlmError(
                "missing_selector", "Select a checkpoint or profile"
            )
        models, profiles = self.models, self.profiles
        needle = selector.casefold()
        exact_ids, exact, prefixes = set(), set(), set()
        for mid, model in models.items():
            names = [mid, *model.get("aliases", [])]
            repo, revision = model.get("repo"), model.get("revision")
            if repo:
                names.append(repo)
            if revision:
                names.extend((revision, f"{mid}@{revision}"))
                if repo:
                    names.append(f"{repo}@{revision}")
            self._match_names(
                needle, names, (mid, None), exact_ids, exact, prefixes
            )
        for pid, profile in profiles.items():
            self._match_names(
                needle,
                [pid, *profile.get("aliases", [])],
                (profile["model"], pid),
                exact_ids,
                exact,
                prefixes,
            )
        matches = exact_ids or exact or prefixes
        if not matches:
            raise LlmError(
                "unknown_selector", f"No checkpoint matches {selector}"
            )
        if len(matches) > 1:
            raise LlmError(
                "ambiguous_selector",
                f"Multiple matches for {selector}",
                matches=[
                    {
                        "model": mid,
                        "profiles": [pid]
                        if pid
                        else sorted(
                            p
                            for p, row in profiles.items()
                            if row["model"] == mid
                        ),
                    }
                    for mid, pid in sorted(
                        matches, key=lambda m: (m[0], m[1] or "")
                    )
                ],
            )
        return next(iter(matches))

    @staticmethod
    def _match_names(needle, names, hit, ids, exact, prefixes):
        for i, name in enumerate(names):
            name = name.casefold()
            if name == needle:
                (ids if i == 0 else exact).add(hit)
            if name.startswith(needle):
                prefixes.add(hit)

    def resolve(self, selector, profile=None, engine=None):
        """Select the model's requested, explicit, default or only recipe."""
        mid, matched = self.match(selector)
        profiles = {
            p for p, row in self.profiles.items() if row["model"] == mid
        }
        if profile and matched and profile != matched:
            raise LlmError(
                "profile_conflict", "Selector conflicts with --profile"
            )
        pid = profile or matched or self.models[mid].get("default_profile")
        if pid and pid not in profiles:
            raise LlmError("profile_conflict", f"{pid} does not serve {mid}")
        if engine:
            profiles = {
                key
                for key in profiles
                if self.profiles[key].get("engine") == engine
            }
            if not profiles or ((profile or matched) and pid not in profiles):
                raise LlmError(
                    "engine_conflict",
                    f"No matching profile for {engine}",
                    model=mid,
                    profiles=sorted(profiles),
                )
            if pid not in profiles:
                pid = None
        if not pid and len(profiles) > 1:
            raise LlmError(
                "ambiguous_profile",
                f"Select a serving profile for {mid}",
                model=mid,
                profiles=sorted(profiles),
            )
        return mid, pid or next(iter(profiles), None)
