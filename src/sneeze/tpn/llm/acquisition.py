# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Inspect local shards, pin Hub manifests and manage owned weight files."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

from .errors import LlmError
from .store import read_json, utc_now

WEIGHTS = {".safetensors", ".gguf", ".bin", ".pt", ".pth"}


def relative_name(name):
    """Validate a normalized Hub filename or index entry beneath its root."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise LlmError(
            "bad_manifest", "Expected a relative checkpoint filename"
        )
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or str(path) != name
        or name == "."
    ):
        raise LlmError("bad_manifest", f"Invalid relative filename {name}")
    return name


def manifest_ok(manifest):
    """Require nonnegative byte sizes and valid optional content digests."""
    if not isinstance(manifest, dict):
        raise LlmError(
            "bad_manifest", "Expected a filename-to-metadata object"
        )
    for name, entry in manifest.items():
        relative_name(name)
        if (
            not isinstance(entry, dict)
            or type(entry.get("size")) is not int
            or entry["size"] < 0
        ):
            raise LlmError("bad_manifest", f"Invalid byte size for {name}")
        for key, pattern in (
            ("sha256", "[0-9a-f]{64}"),
            ("blob_id", "[0-9a-f]{40}|[0-9a-f]{64}"),
        ):
            if key in entry and not re.fullmatch(pattern, str(entry[key])):
                raise LlmError("bad_manifest", f"Invalid {key} for {name}")


def _files(path):
    """Walk data files, skipping metadata caches and directory links."""
    if not path.is_dir():
        return
    for folder, dirs, names in os.walk(path):
        dirs[:] = sorted(
            x
            for x in dirs
            if x not in {".git", ".cache"}
            and not (Path(folder) / x).is_symlink()
        )
        for name in sorted(names):
            yield Path(folder) / name


def _digest(path, entry):
    expected = entry.get("sha256") or entry.get("blob_id")
    if not expected:
        return True
    if len(expected) == 40:
        digest = hashlib.sha1(
            f"blob {entry['size']}\0".encode(), usedforsecurity=False
        )
    else:
        digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(4 << 20):
            digest.update(chunk)
    return digest.hexdigest() == expected


def inspect_weights(path, manifest=None, *, digests=False):
    """Check expected sizes and indexed shards, optionally reading every hash.

    disk_bytes counts allocated file blocks once per inode. logical_bytes
    counts regular file lengths once per filename, including linked blobs.
    """
    path = Path(path)
    manifest = manifest or {}
    manifest_ok(manifest)
    missing, issues, seen = set(), [], set()
    files = {}
    physical = logical = 0
    for item in _files(path):
        name = str(item.relative_to(path))
        try:
            info = item.stat()
        except FileNotFoundError:
            missing.add(name)
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        files[name] = info.st_size
        identity = (info.st_dev, info.st_ino)
        if identity not in seen:
            physical += info.st_blocks * 512
            seen.add(identity)
        logical += info.st_size
    for name, entry in manifest.items():
        if name not in files:
            missing.add(name)
        elif files[name] != entry["size"]:
            issues.append(f"size mismatch: {name}")
        elif digests and not _digest(path / name, entry):
            issues.append(f"digest mismatch: {name}")
    weights = {name for name in files if Path(name).suffix.lower() in WEIGHTS}
    if not weights:
        issues.append("no local weight files")
    if (
        not any(name.lower().endswith(".gguf") for name in weights)
        and "config.json" not in files
    ):
        missing.add("config.json")
    if "config.json" in files:
        try:
            if not isinstance(
                json.loads((path / "config.json").read_text()), dict
            ):
                issues.append("invalid config.json")
        except (OSError, ValueError):
            issues.append("invalid config.json")
    for name in sorted(files):
        if name.endswith((".safetensors.index.json", ".bin.index.json")):
            try:
                indexed = json.loads((path / name).read_text())["weight_map"]
                if not isinstance(indexed, dict) or not indexed:
                    raise ValueError("empty index")
                for shard in set(indexed.values()):
                    relative = str(Path(name).parent / relative_name(shard))
                    if relative not in files:
                        missing.add(relative)
            except (OSError, ValueError, TypeError, KeyError, LlmError):
                issues.append(f"invalid shard index: {name}")
    # Unindexed standard shards still advertise the complete sequence size.
    groups = set()
    for name in weights:
        if files[name] == 0:
            issues.append(f"empty weight file: {name}")
        match = re.fullmatch(r"(.*-)(\d+)-of-(\d+)(\.[\w.]+)", name)
        if match:
            groups.add((match[1], len(match[2]), match[3], match[4]))
    for prefix, width, count, suffix in groups:
        if not 0 < int(count) <= 100000:
            issues.append(f"invalid shard count: {prefix}{count}")
            continue
        missing.update(
            name
            for i in range(1, int(count) + 1)
            if (name := f"{prefix}{i:0{width}d}-of-{count}{suffix}")
            not in files
        )
    return {
        "complete": not missing and not issues,
        "downloaded": bool(weights),
        "partial": bool(files) and bool(missing or issues),
        "missing": sorted(missing),
        "issues": issues,
        "file_count": len(files),
        "disk_bytes": physical,
        "logical_bytes": logical,
    }


def _hub():
    try:
        import huggingface_hub
    except ImportError as exc:
        raise LlmError(
            "missing_dependency", "Install huggingface_hub for Hub operations"
        ) from exc
    return huggingface_hub


def _http_details(exc):
    # Hugging Face/HTTP clients may include auth-bearing URLs in messages.
    response = getattr(exc, "response", None)
    if response is None:
        return {}
    details = {"http_status": response.status_code}
    retry_after = response.headers.get("retry-after", "")
    if retry_after.isdigit():
        details["retry_after_seconds"] = int(retry_after)
    return details


def cache_path(store, repo, revision):
    """Build a cache snapshot path only from a valid pinned Hub identifier."""
    if not re.fullmatch(r"[\w.-]+(/[\w.-]+)?", repo) or any(
        ".." in part or "--" in part or part.startswith((".", "-"))
        for part in repo.split("/")
    ):
        raise LlmError("bad_repo", "Expected a Hugging Face repository ID")
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise LlmError(
            "bad_revision", "Hub downloads require a pinned commit SHA"
        )
    return (
        store.hub_cache
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / revision
    )


def hub_spec(store, repo, revision=None):
    """Pin a revision and fetch its file sizes and content hashes."""
    hub = _hub()
    try:
        info = hub.HfApi(
            endpoint=store.config.get("hub_endpoint")
        ).model_info(
            repo, revision=revision or "main", files_metadata=True, timeout=30
        )
    except Exception as exc:
        raise LlmError(
            "hub_metadata_failed",
            f"Cannot inspect {repo} at {revision or 'main'}",
            **_http_details(exc),
        ) from exc
    manifest = {}
    for item in info.siblings:
        entry = {"size": item.size}
        if item.lfs:
            entry["sha256"] = item.lfs.sha256
        elif item.blob_id:
            entry["blob_id"] = item.blob_id
        manifest[item.rfilename] = entry
    manifest_ok(manifest)
    path = cache_path(store, repo, info.sha)
    mid = f"{repo}@{info.sha}"
    config = info.config or {}
    quant = config.get("quantization_config") or {}
    return mid, {
        "repo": repo,
        "revision": info.sha,
        "path": str(path),
        "aliases": [repo],
        "family": config.get("model_type", "unknown"),
        "quantization": quant.get("quant_method", "unknown"),
        "manifest": manifest,
        "format": _format(manifest),
    }


def _tree_manifest(tree):
    """Read Hub cache metadata, preferring LFS payload over pointer digest."""
    entries = read_json(tree).get("files")
    if not isinstance(entries, dict) or not all(
        isinstance(row, dict) for row in entries.values()
    ):
        raise LlmError("bad_manifest", f"Invalid cache tree at {tree}")
    return {
        name: {
            ("sha256" if key == "lfs_sha256" else key): value
            for key, value in row.items()
            if key in {"size", "sha256", "blob_id", "lfs_sha256"}
        }
        for name, row in entries.items()
    }


def expected_files(store, model):
    """Read declared transfer metadata or the pinned Hub file list."""
    repo, rev = model.get("repo"), model.get("revision")
    if model.get("manifest_file"):
        path = store.local_path(model["manifest_file"])
        doc = read_json(path)
        if (
            doc.get("version") != 1
            or doc.get("repo") != repo
            or doc.get("revision") != rev
            or not doc.get("scope")
        ):
            raise LlmError("bad_manifest", "Site manifest identity mismatch")
        files, source, scope = doc.get("files"), str(path), doc["scope"]
    elif model.get("manifest"):
        files, source, scope = model["manifest"], "registered", "definition"
    elif repo:
        pinned = cache_path(store, repo, rev or "")
        tree = pinned.parent.parent / "trees" / f"{rev}.json"
        if tree.is_file():
            files, source = _tree_manifest(tree), str(tree)
        else:
            _, info = hub_spec(store, repo, rev)
            if info["revision"] != rev:
                raise LlmError("bad_manifest", "Hub returned a different SHA")
            files, source = info["manifest"], "hub"
        scope = "pinned_repository"
    else:
        return {}, {"source": None, "scope": "local_files_and_shard_indexes"}
    manifest_ok(files)
    if not files:
        raise LlmError("bad_manifest", "Empty verification manifest")
    return files, {"source": source, "scope": scope}


def verify(store, model):
    """Check declared hashes and report the scope of integrity checks."""
    if not model.get("path"):
        raise LlmError("missing_path", "No local weights path is registered")
    files, coverage = expected_files(store, model)
    report = inspect_weights(Path(model["path"]), files, digests=True)
    coverage["expected_files"] = len(files)
    coverage["digest_files"] = sum(
        bool(row.get("sha256") or row.get("blob_id"))
        for row in files.values()
    )
    report["coverage"] = coverage
    return report


def _format(names):
    for suffix in (".safetensors", ".gguf", ".bin", ".pt", ".pth"):
        if any(name.lower().endswith(suffix) for name in names):
            return suffix[1:]
    return "unknown"


def local_spec(path):
    """Read a local registration from data files."""
    path = path.resolve()
    try:
        config = json.loads((path / "config.json").read_text())
    except (OSError, ValueError):
        config = {}
    config = config if isinstance(config, dict) else {}
    quant = config.get("quantization_config") or {}
    quant = quant if isinstance(quant, dict) else {}
    result = {
        "path": str(path),
        "family": config.get("model_type", "unknown"),
        "quantization": quant.get("quant_method", "unknown"),
        "format": _format([file.name for file in _files(path)]),
    }
    if path.parent.name == "snapshots" and path.parent.parent.name.startswith(
        "models--"
    ):
        repo = path.parent.parent.name[8:].replace("--", "/")
        result.update(repo=repo, revision=path.name, aliases=[repo])
        tree = path.parent.parent / "trees" / f"{path.name}.json"
        if tree.is_file():
            result["manifest"] = _tree_manifest(tree)
        return f"{repo}@{path.name}", result
    return path.name, result


def discover_local(store, requested=None):
    """Find complete and partial models beneath the requested roots."""
    roots = (
        [Path(requested).expanduser().resolve()]
        if requested
        else [store.local_path(p) for p in store.config.get("roots", [])]
    )
    found = {}
    seen = set()
    for root in roots:
        if not root.is_dir():
            if requested:
                raise LlmError(
                    "missing_directory", f"No such directory: {root}"
                )
            continue
        pending = [root]
        while pending:
            path = pending.pop().resolve()
            if path in seen:
                continue
            seen.add(path)
            files = list(path.iterdir())
            if (
                (path / "config.json").is_file()
                or path.parent.name == "snapshots"
                or any(
                    f.is_file() and f.suffix.lower() in WEIGHTS for f in files
                )
            ):
                mid, entry = local_spec(path)
                if mid in found:
                    # Distinguish identically named directories.
                    mid += (
                        "-"
                        + hashlib.sha256(str(path).encode()).hexdigest()[:10]
                    )
                found[mid] = entry
                continue
            pending.extend(
                f
                for f in files
                if f.is_dir()
                and not f.name.startswith(".")
                and f.name not in {"blobs", "refs", "trees"}
                and (not f.is_symlink() or path == root)
            )
    return found


def _fingerprint(stat_result):
    return [
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
    ]


def _paths_record(path, filenames):
    """Record directory and file identities at the time of adoption."""
    info = path.stat()
    files = {}
    for name in filenames:
        entry = path / relative_name(name)
        if entry.is_file() or entry.is_symlink():
            meta = entry.lstat()
            files[name] = _fingerprint(meta)
    return {
        "path": str(path),
        "directory": [info.st_dev, info.st_ino],
        "files": files,
        "managed": True,
        "recorded_at": utc_now(),
    }


def fetch(store, mid, model, dry_run=False):
    """Acquire a pinned snapshot, reuse Hub blobs and journal partial work."""
    if not model.get("repo"):
        raise LlmError("no_repo", "fetch requires a pinned Hub repository")
    repo, rev = model["repo"], model.get("revision") or ""
    pinned = cache_path(store, repo, rev)
    path = store.local_path(model.get("path") or pinned)
    local_dir = path if path != pinned else None
    if local_dir:
        _allowed(store, path)
        if path.is_relative_to(store.hub_cache):
            raise LlmError(
                "revision_conflict",
                "The cache path differs from the pinned Hub snapshot",
            )
    manifest, _ = expected_files(store, model)
    additional, pending = 0, []
    counted = set()
    for name, row in manifest.items():
        dest = path / name
        # The Hub cache stores LFS by SHA-256, small files by Git blob ID.
        blob = row.get("sha256") or row.get("blob_id")
        file_ok = dest.is_file() and dest.stat().st_size == row["size"]
        if file_ok:
            continue
        pending.append(name)
        if local_dir:
            additional += row["size"]
            continue
        if blob and blob in counted:
            continue
        counted.add(blob or name)
        cached = path.parent.parent / "blobs" / (blob or "missing")
        if not cached.is_file() or cached.stat().st_size != row["size"]:
            partial = cached.with_name(cached.name + ".incomplete")
            used = partial.stat().st_size if partial.is_file() else 0
            additional += max(0, row["size"] - used)
    result = {
        "model": mid,
        "path": str(path),
        "revision": rev,
        "additional_bytes": additional,
        "pending": pending,
    }
    if dry_run:
        return result
    previous = store.registry["downloads"].get(mid, {})
    exists = path.exists()
    if not exists or previous.get("path") != str(path):
        previous = {}
    managed = not exists or previous.get("managed", False)
    path.mkdir(parents=True, exist_ok=True)
    if managed:
        directory = path.stat()
        if previous and previous.get("directory") != [
            directory.st_dev,
            directory.st_ino,
        ]:
            raise LlmError(
                "changed_ownership", "The managed directory was replaced"
            )
        for name in pending:
            try:
                current = _fingerprint((path / name).lstat())
            except FileNotFoundError:
                continue
            if previous.get("files", {}).get(name) != current:
                raise LlmError(
                    "changed_ownership",
                    f"Cannot replace an unowned file: {name}",
                )

    if managed:
        record = _paths_record(path, ())
        record["files"] = previous.get("files", {})
    else:
        record = {"path": str(path), "managed": False}
    record["manifest"] = manifest
    with store.transaction() as reg:
        reg["downloads"][mid] = record
    hub = _hub()
    try:
        for i, name in enumerate(pending, 1):
            print(
                f"fetch {i}/{len(pending)} {name}",
                file=sys.stderr,
                flush=True,
            )
            actual = hub.hf_hub_download(
                repo,
                name,
                revision=rev,
                cache_dir=store.hub_cache,
                local_dir=local_dir,
                endpoint=store.config.get("hub_endpoint"),
                force_download=(path / name).is_file(),
            )
            if Path(actual).absolute() != (path / name).absolute():
                raise LlmError(
                    "unexpected_cache",
                    "Hub returned a different snapshot path",
                )
            if managed:
                # Commit this file before starting the next transfer.
                fingerprint = _fingerprint((path / name).lstat())
                with store.transaction() as reg:
                    reg["downloads"][mid]["files"][name] = fingerprint
    except LlmError:
        raise
    except Exception as exc:
        raise LlmError(
            "download_interrupted",
            f"Retry fetch to resume {mid}",
            **_http_details(exc),
        ) from exc
    checked = inspect_weights(path, manifest)
    if not checked["complete"]:
        raise LlmError(
            "incomplete_weights",
            "Downloaded checkpoint failed verification",
            verification=checked,
        )
    return dict(result, verification=checked, managed=managed)


def _allowed(store, path):
    roots = [store.hub_cache] + [
        store.local_path(p) for p in store.config.get("roots", [])
    ]
    if not any(root != path and path.is_relative_to(root) for root in roots):
        raise LlmError(
            "unmanaged_path",
            "Choose a checkpoint below a configured weight root",
        )
    if path.is_relative_to(store.hub_cache) and not (
        path.parent.name == "snapshots"
        and path.parent.parent.parent == store.hub_cache
        and path.parent.parent.name.startswith("models--")
    ):
        raise LlmError(
            "unmanaged_path", "Only individual Hub snapshots can be adopted"
        )


def adopt(store, mid, model, requested=None, dry_run=False):
    """Record explicit ownership of the current checkpoint files."""
    raw_path = requested or model.get("path")
    if not raw_path:
        raise LlmError(
            "missing_path", "Supply --path for an existing checkpoint"
        )
    path = Path(raw_path).expanduser().resolve()
    site_path = store.model_path(store.config["models"].get(mid, {}))
    if site_path and path != site_path:
        raise LlmError(
            "site_definition", f"{mid} is configured to use {site_path}"
        )
    _allowed(store, path)
    checked = inspect_weights(path, model.get("manifest"))
    if not checked["complete"]:
        raise LlmError(
            "incomplete_weights",
            "Adopt requires complete local weights",
            verification=checked,
        )
    record = _paths_record(
        path, (str(f.relative_to(path)) for f in _files(path))
    )
    if not dry_run:
        with store.transaction() as reg:
            reg["downloads"][mid] = record
    return {
        "model": mid,
        "path": str(path),
        "files": sorted(record["files"]),
        "managed": not dry_run,
        "dry_run": dry_run,
    }


def _retained_targets(directories, excluded):
    """Find files targeted through cache links outside this delete set."""
    targets = set()
    for root in directories:
        for link in _files(root):
            if link.is_symlink() and link not in excluded:
                targets.add(link.resolve())
    return targets


def purge(store, mid, model, active, *, apply=False):
    """Reclaim only verified owned entries and unshared per-repo Hub blobs.

    Files with surviving hard links contribute zero reclaimable bytes.
    The Hub's separately managed global blob pool stays owned by the Hub.
    """
    record = store.registry["downloads"].get(mid, {})
    if not record.get("managed") or record.get("path") != model.get("path"):
        raise LlmError(
            "not_owned", "Use adopt before purging an existing download"
        )
    path = store.local_path(record["path"])
    _allowed(store, path)
    if mid in active:
        raise LlmError(
            "in_use", "An active workload or Snapshot depends on this model"
        )
    for dep in model.get("snapshot_dependencies", []):
        if store.local_path(dep).exists():
            raise LlmError(
                "snapshot_dependency",
                f"Snapshot generation depends on these weights: {dep}",
            )
    roots = []
    for other, row in store.models.items():
        if other == mid or not row.get("path"):
            continue
        root = store.local_path(row["path"])
        if (
            root == path
            or root.is_relative_to(path)
            or path.is_relative_to(root)
        ):
            raise LlmError(
                "shared_directory",
                f"{other} shares this checkpoint directory",
            )
        roots.append(root)
    owned, blobs, directories = set(), set(), set()
    if path.exists():
        info = path.stat()
        if [info.st_dev, info.st_ino] != record["directory"]:
            raise LlmError(
                "changed_ownership",
                "The adopted checkpoint directory was replaced",
            )
        for name, fingerprint in record["files"].items():
            file = path / relative_name(name)
            if not file.parent.resolve().is_relative_to(path):
                raise LlmError(
                    "changed_ownership", f"Path escapes checkpoint: {name}"
                )
            directories.update(
                p for p in file.parents if p.is_relative_to(path)
            )
            try:
                meta = file.lstat()
            except FileNotFoundError:
                continue  # Already removed by an interrupted purge.
            if _fingerprint(meta) != fingerprint:
                raise LlmError(
                    "changed_ownership", f"Re-adopt modified file: {name}"
                )
            owned.add(file)
            if file.is_symlink() and path.parent.name == "snapshots":
                target = file.resolve()
                if (
                    target.parent == path.parent.parent / "blobs"
                    and target.is_file()
                ):
                    blobs.add(target)
    if path.parent.name == "snapshots":
        roots.append(path.parent)
        blob_dir = path.parent.parent / "blobs"
        for name, fingerprint in record.get(
            "pending_blob_deletes", {}
        ).items():
            blob = blob_dir / relative_name(name)
            if (
                blob.resolve().parent == blob_dir
                and blob.is_file()
                and _fingerprint(blob.lstat()) == fingerprint
            ):
                blobs.add(blob)
    retained = _retained_targets(roots, owned)
    if any(target in owned for target in retained):
        raise LlmError(
            "shared_file",
            "Another checkpoint links to these files",
        )
    deletions = owned | (blobs - retained)
    stats = {file: file.lstat() for file in deletions}
    counts = Counter((s.st_dev, s.st_ino) for s in stats.values())
    sizes = {
        (s.st_dev, s.st_ino): s.st_blocks * 512
        for s in stats.values()
        if counts[(s.st_dev, s.st_ino)] == s.st_nlink
    }
    result = {
        "model": mid,
        "path": str(path),
        "paths": sorted(map(str, deletions)),
        "reclaimable_bytes": sum(sizes.values()),
        "applied": apply,
    }
    if apply:
        # Links carry the identity of their backing blobs. Preserve it until
        # completion so a crash between unlink(link) and unlink(blob) can
        # resume after rechecking both identity and live references.
        if blobs - retained:
            journal = {
                blob.name: _fingerprint(stats[blob])
                for blob in blobs - retained
            }
            with store.transaction() as reg:
                reg["downloads"][mid]["pending_blob_deletes"] = journal
        for file in sorted(owned):
            file.unlink()
        for blob in sorted(blobs - retained):
            blob.unlink()
        if path.exists():
            for directory in sorted(
                directories | {path}, key=lambda p: -len(p.parts)
            ):
                try:
                    directory.rmdir()
                except OSError as exc:
                    if exc.errno not in (errno.ENOTEMPTY, errno.ENOENT):
                        raise
        with store.transaction() as reg:
            if path.is_dir() and model.get("repo"):
                # Hub local_dir metadata or user files can keep the directory
                # alive. Retain its identity without claiming any contents.
                reg["downloads"][mid] = {
                    "path": str(path),
                    "managed": True,
                    "directory": record["directory"],
                    "files": {},
                }
            else:
                reg["downloads"].pop(mid, None)
    return result
