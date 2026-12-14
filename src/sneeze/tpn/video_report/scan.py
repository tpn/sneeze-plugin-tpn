"""Separate metadata-only discovery, one consent decision and bounded work."""

import json
import os
import stat
import subprocess
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from . import cloud, media
from .catalog import encode, now
from .progress import Progress

PHOTOS = "photos://system"
RECIPE = 1
_ERRORS = (OSError, ValueError, RuntimeError, subprocess.SubprocessError)


def identity(path):
    return os.path.normcase(str(path))


def inside_library(path):
    return any(
        p.suffix.lower() == ".photoslibrary" for p in (path, *path.parents)
    )


def parent_identity(folder):
    """A readable empty mountpoint may not be the original directory."""
    if folder.resolve(strict=True) != folder or inside_library(folder):
        raise ValueError("Source directory changed or is inside Photos")
    info = folder.stat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("Expected a source directory")
    if info.st_ino:
        return [str(info.st_dev), str(info.st_ino)]
    return None


def confirmed_missing(row):
    """Require a complete listing of the same parent on the same volume."""
    expected = row.get("parentIdentity")
    if not expected:
        return False
    path = Path(row["path"])
    try:
        if parent_identity(path.parent) != expected:
            return False
        try:
            path.lstat()
        except FileNotFoundError:
            with os.scandir(path.parent) as listing:
                absent = all(
                    os.path.normcase(item.name) != os.path.normcase(path.name)
                    and cloud.logical_path(Path(item.path)) != path
                    for item in listing
                )
            return absent and parent_identity(path.parent) == expected
    except _ERRORS:
        pass
    return False


def _infer_root_types(roots, root_types, refs):
    """Recover older scan scopes only from prior catalog membership."""
    unknown = set(roots).difference(root_types)
    if not unknown:
        return
    if PHOTOS in unknown:
        root_types[PHOTOS] = "photos"
        unknown.remove(PHOTOS)
    for key, ref in refs.items():
        for root in unknown.intersection(json.loads(ref["sources"])):
            path = Path(root)
            if key == identity(cloud.logical_path(path)):
                # A direct match takes precedence over any descendants.
                root_types[root] = "file"
            elif Path(key).is_relative_to(path):
                root_types.setdefault(root, "directory")


def discover(
    roots, output, probe_all, issues, known=(), root_types=None, progress=None
):
    found = {}
    parents = {}
    excluded = {output, output.with_suffix(".sqlite3")}

    def add(path, root):
        if progress:
            progress.files += 1
        logical = cloud.logical_path(path)
        explicit = str(path) == root
        ext = logical.suffix.lower()
        key = identity(logical)
        if logical in excluded or (
            not explicit
            and not probe_all
            and key not in known
            and ext
            and ext not in media.VIDEO_EXTENSIONS
        ):
            return
        if key in found:
            found[key]["members"].add(root)
            found[key]["explicit"] |= explicit
            return
        try:
            if path.parent not in parents:
                parents[path.parent] = parent_identity(path.parent)
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                return
            provider, status = cloud.describe(path, info)
            row = dict(
                name=logical.name,
                path=str(logical),
                uri=logical.as_uri(),
                size=info.st_size if logical == path else None,
                mtimeNs=str(info.st_mtime_ns),
                modified=media.timestamp(info.st_mtime),
                signature=media.signature(info),
                parentIdentity=parents[path.parent],
                cloud=provider,
                status=status,
                filesystem=cloud.filesystem_metadata(path, info),
                source=root,
            )
            if hasattr(info, "st_birthtime"):
                row["fileCreated"] = media.timestamp(info.st_birthtime)
            found[key] = dict(row=row, members={root}, explicit=explicit)
            if progress:
                progress.candidates = len(found)
        except _ERRORS as exc:
            issues.append(f"{path}: {exc}")

    def skip(folder):
        return (
            folder.suffix.lower() == ".photoslibrary"
            or folder.is_symlink()
            or folder.is_junction()
        )

    for root in roots:
        if root == PHOTOS:
            from . import photos

            if progress:
                progress.stage = "Apple Photos"
            for row in photos.discover():
                found[PHOTOS + "/" + row["photoId"]] = dict(
                    row=row,
                    members={root},
                    explicit=True,
                )
                if progress:
                    progress.files += 1
                    progress.candidates = len(found)
            if progress:
                progress.stage = "Discovering"
            continue
        path = Path(root)
        try:
            if skip(path) or inside_library(path):
                raise ValueError("Skipped a link or Photos library package")
            if path.parent.resolve(strict=True) != path.parent:
                raise ValueError("Source ancestry changed since registration")
            mode = path.lstat().st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise ValueError("Not a directory or regular file")
            kind = "file" if stat.S_ISREG(mode) else "directory"
            if root_types is not None and root_types.get(root) != kind:
                raise ValueError(
                    "Source type changed or unknown. Use --amend with "
                    "this path to authorize it."
                )
            if kind == "file":
                add(path, root)
            else:
                for folder, dirs, files in path.walk(
                    on_error=lambda e: issues.append(str(e))
                ):
                    if progress:
                        progress.folders += 1
                    try:
                        parents[folder] = parent_identity(folder)
                    except _ERRORS as exc:
                        issues.append(f"{folder}: {exc}")
                        dirs.clear()
                        continue
                    dirs[:] = sorted(d for d in dirs if not skip(folder / d))
                    for name in sorted(files):
                        add(folder / name, root)
        except _ERRORS as exc:
            issues.append(f"{root}: {exc}")
    return found


def approve(rows, policy, out):
    if not rows or policy == "skip":
        return False
    sizes = []
    for row in rows:
        if row.get("photoId"):
            from .photos import download_sizes

            sizes.extend(download_sizes(row))
        else:
            sizes.append(row.get("size"))
    known = sum(size or 0 for size in sizes)
    unknown = sizes.count(None)
    print(
        f"{len(rows)} cloud item(s), {len(sizes)} version(s). "
        f"Known size {known:,} bytes, {unknown} unknown.",
        file=out,
        flush=True,
    )
    if policy == "download":
        return True
    if not sys.stdin or not sys.stdin.isatty():
        print("No terminal. Skipping cloud downloads.", file=out)
        return False
    try:
        return input("Download for this scan? [y/N] ").strip().lower() in (
            "y",
            "yes",
        )
    except EOFError:
        return False


def inspect(row, tools, allowed, gate, previous=None):
    cloud.check_cancelled()
    if row.get("photoId"):
        from . import photos

        if allowed:
            with gate:
                cloud.check_cancelled()
                return photos.inspect(row, tools, True, previous=previous)
        return photos.inspect(row, tools, False, previous=previous)
    path = Path(row["path"])
    if parent_identity(path.parent) != row.get("parentIdentity"):
        raise ValueError("Source directory changed during scan")
    if allowed:
        with gate:
            cloud.check_cancelled()
            # Revalidate exactly the directory entry shown at consent.
            candidate = path
            if row.get("size") is None and sys.platform == "darwin":
                candidate = path.with_name("." + path.name + ".icloud")
            before = candidate.lstat()
            if (
                not stat.S_ISREG(before.st_mode)
                or candidate.resolve(strict=True) != candidate
                or media.signature(before) != row["signature"]
            ):
                raise ValueError("Cloud item changed. Refresh to retry.")
            cloud.check_cancelled()
            cloud.hydrate(path)
    cloud.check_cancelled()
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Source changed type while scanning")
    provider, state = cloud.describe(path, info)
    if state != "local":
        raise ValueError("Cloud item is no longer local. Refresh to retry.")
    if (
        row.get("size") is not None
        and media.signature(info) != row["signature"]
    ):
        raise ValueError("Source changed during scan. Refresh to retry.")
    result = media.inspect_video(path, tools, info, previous=previous)
    if result:
        return dict(
            row | result,
            cloud=provider or row["cloud"],
            mtimeNs=str(info.st_mtime_ns),
            status="local",
        )


def scan(cat, roots, s, out, *, force=False, root_types=None):
    cloud.protect()
    tools = media.Tools.find(s)
    recipe = [RECIPE, tools.ffprobe, tools.ffmpeg, tools.exiftool]
    refs = cat.index()
    prior = (
        dict(
            cat.db.execute(
                "SELECT identity,revision FROM entries WHERE generation=?",
                (cat.active,),
            )
        )
        if force
        else {}
    )
    issues = []
    if root_types is not None:
        _infer_root_types(roots, root_types, refs)
    with Progress(out) as discovery:
        found = discover(
            roots,
            cat.output,
            s.probe_all,
            issues,
            known=refs,
            root_types=root_types,
            progress=discovery,
        )
    covered = set(roots)
    counts = dict(processed=0, reused=0, skipped=0, missing=0, failed=0)
    if not discovery.terminal:
        print(f"Discovered {len(found)} candidate(s)", file=out, flush=True)

    for key, ref in refs.items():
        if key in found or not covered.intersection(
            json.loads(ref["sources"])
        ):
            continue
        if key.startswith(PHOTOS):
            cat.remove(key)
            continue
        old = cat.load(ref)
        missing = confirmed_missing(old)
        state = "missing" if missing else "unavailable"
        counts["missing" if missing else "failed"] += 1
        if old["status"] != state:
            cat.put(key, dict(old, status=state), json.loads(ref["sources"]))

    todo = {}
    for key, candidate in found.items():
        row = candidate["row"]
        ref = refs.get(key)
        if ref:
            old = cat.load(ref)
            candidate["members"].update(json.loads(ref["sources"]))
            if (not force or ref["revision"] != prior.get(key)) and (
                old.get("recipe") == recipe
                and old.get("signature") == row.get("signature")
                and old.get("parentIdentity") == row.get("parentIdentity")
                and old.get("md5")
                and old.get("frames")
                and not old.get("incomplete")
            ):
                updated = old | row
                # Discovery only describes the asset, not its edited timeline.
                if row.get("photoId"):
                    updated = dict(
                        old, cloud=row.get("cloud"), status=row["status"]
                    )
                if updated != old or ref["sources"] != encode(
                    sorted(candidate["members"])
                ):
                    cat.put(key, updated, candidate["members"])
                counts["reused"] += 1
                continue
        todo[key] = candidate

    online = [
        c["row"] for c in todo.values() if c["row"]["status"] == "online"
    ]
    consent = approve(online, s.cloud, out)
    gate = threading.Lock()
    cancelled = threading.Event()
    pending = {}

    def store_result(key, result=None, error=None, skipped=False):
        candidate = todo[key]
        row = candidate["row"]
        ref = refs.get(key)
        if skipped or error:
            cached = cat.load(ref)
            if (
                row.get("photoId")
                and cached.get("signature") != row["signature"]
            ):
                # A changed edit may have removed a previously cached scene.
                cached = {}
            result = cached | row
            # Cached previews are helpful, but an old digest cannot attest
            # to the bytes of a skipped or failed revision.
            result.pop("md5", None)
            if cached:
                result["stale"] = True
            result["incomplete"] = True
            if error:
                result["status"] = "error"
                result["notes"] = [str(error)]
                if not row.get("photoId"):
                    issues.append(f"{row['name']}: {error}")
            counts["skipped" if skipped else "failed"] += 1
        else:
            result["recipe"] = recipe
            result["lastSeen"] = now()
            counts["processed"] += 1
        if ref:
            result["id"] = ref["id"]
        cat.put(key, result, candidate["members"])

    def drain():
        # Return to Python regularly so Ctrl+C is seen even on runtimes
        # where indefinite waits on Windows do not handle SIGINT.
        while True:
            ready = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            if ready.done:
                break
        for task in ready.done:
            key = pending.pop(task)
            item = todo[key]
            try:
                result = task.result()
                if result is None:
                    if key in refs or item["explicit"]:
                        raise ValueError("No video stream found")
                    continue
            except _ERRORS as exc:
                suffix = Path(item["row"]["name"]).suffix.lower()
                if (
                    key in refs
                    or item["explicit"]
                    or suffix in media.VIDEO_EXTENSIONS
                ):
                    store_result(key, error=exc)
            else:
                store_result(key, result)
            finally:
                progress.advance()

    with (
        Progress(out, len(todo)) as progress,
        ThreadPoolExecutor(
            max_workers=s.jobs,
            initializer=cloud.init_worker,
            initargs=(cancelled,),
        ) as pool,
    ):
        try:
            for key, candidate in todo.items():
                row = candidate["row"]
                online = row["status"] == "online"
                if online and not consent:
                    if row.get("photoId"):
                        from .photos import has_local_version

                    if not row.get("photoId") or not has_local_version(row):
                        store_result(key, skipped=True)
                        progress.advance()
                        continue
                previous = None
                if key in refs and not force:
                    previous = cat.load(refs.get(key))
                    if previous.get("recipe") != recipe or previous.get(
                        "parentIdentity"
                    ) != row.get("parentIdentity"):
                        previous = None
                task = pool.submit(
                    inspect, row, tools, online and consent, gate, previous
                )
                pending[task] = key
                if len(pending) >= s.jobs * 2:
                    drain()
            while pending:
                drain()
        finally:
            cancelled.set()
            for task in pending:
                task.cancel()
    cat.annotate()
    print(", ".join(f"{v} {k}" for k, v in counts.items()), file=out)
    return issues
