"""Separate metadata-only discovery, one consent decision and bounded work."""

import json
import multiprocessing
import os
import signal
import stat
import subprocess
import sys
import threading
from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from itertools import batched
from pathlib import Path

from . import cloud, media
from .catalog import encode, now
from .progress import Progress

PHOTOS = "photos://system"
RECIPE = 1
_ERRORS = (OSError, ValueError, RuntimeError, subprocess.SubprocessError)


def identity(path):
    return os.path.normcase(str(path))


def finder_sidecar(path):
    """AppleDouble metadata, including iCloud's placeholder spelling."""
    return cloud.logical_path(path).name.startswith("._")


def hide_sidecars(cat):
    """Keep old payloads even when a genuine movie has a Finder-like name."""
    keys = [
        key
        for (key,) in cat.db.execute(
            "SELECT identity FROM entries WHERE generation=? "
            "AND status != 'ignored' AND instr(identity, '._') > 0",
            (cat.pending,),
        )
        if not key.startswith(PHOTOS + "/")
        and Path(key).name.startswith("._")
    ]
    if keys:
        with cat.db:
            cat.db.executemany(
                "UPDATE entries SET status='ignored' "
                "WHERE generation=? AND identity=?",
                ((cat.pending, key) for key in keys),
            )
    return bool(keys)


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


def infer_root_types(cat, roots, root_types):
    """Recover older scan scopes only from prior catalog membership."""
    unknown = set(roots).difference(root_types)
    if not unknown:
        return
    if PHOTOS in unknown:
        root_types[PHOTOS] = "photos"
        unknown.remove(PHOTOS)
    # Hidden rows still establish a legacy root's original scope.
    for key, sources in cat.db.execute(
        "SELECT identity,sources FROM entries WHERE generation=?",
        (cat.pending,),
    ):
        for root in unknown.intersection(json.loads(sources)):
            path = Path(root)
            if key in (identity(path), identity(cloud.logical_path(path))):
                # A direct match takes precedence over any descendants.
                root_types[root] = "file"
            elif path in Path(key).parents:
                root_types.setdefault(root, "directory")


def _skip(folder):
    return (
        folder.suffix.lower() == ".photoslibrary"
        or folder.is_symlink()
        or folder.is_junction()
    )


def _list_folder(folder):
    """List once without following directory links or junctions."""
    dirs, files, issues = [], [], []
    try:
        parent_identity(folder)
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        child = folder / entry.name
                        if not _skip(child):
                            dirs.append(child)
                    elif not entry.is_symlink() and not finder_sidecar(
                        folder / entry.name
                    ):
                        files.append(entry.name)
                except _ERRORS as exc:
                    issues.append(f"{entry.path}: {exc}")
    except _ERRORS as exc:
        return [], [], [f"{folder}: {exc}"]
    return sorted(dirs), sorted(files), issues


def _metadata(folder, names):
    """Metadata only. Content reads wait for the single consent decision."""
    rows, issues = [], []
    try:
        parent = parent_identity(folder)
    except _ERRORS as exc:
        return [], [f"{folder}: {exc}"]
    for name in names:
        path = folder / name
        try:
            logical = cloud.logical_path(path)
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            provider, status = cloud.describe(path, info)
            row = dict(
                name=logical.name,
                path=str(logical),
                uri=logical.as_uri(),
                size=info.st_size if logical == path else None,
                mtimeNs=str(info.st_mtime_ns),
                modified=media.timestamp(info.st_mtime),
                signature=media.signature(info),
                parentIdentity=parent,
                cloud=provider,
                status=status,
                filesystem=cloud.filesystem_metadata(path, info),
            )
            if hasattr(info, "st_birthtime"):
                row["fileCreated"] = media.timestamp(info.st_birthtime)
            rows.append(row)
        except _ERRORS as exc:
            issues.append(f"{path}: {exc}")
    return rows, issues


def _init_discovery_worker():
    # The parent handles Ctrl+C and clears the terminal display. Workers
    # can receive the same interrupt while blocked on their input queue.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cloud.protect()


def _walk(path, jobs, select, accept, issues, progress):
    """Keep a bounded set of listings and metadata batches in flight."""
    queue = deque([(path, None)])
    pending = {}
    # Spawn avoids inheriting the SQLite writer, progress thread or native
    # Photos state. Workers never prompt, print, open SQLite or read content.
    pool = None

    def collect(folder, names, result):
        issues.extend(result[-1])
        if names is not None:
            if progress:
                progress.files += len(names)
            for row in result[0]:
                accept(row)
            return
        children, files, _ = result
        if progress:
            progress.folders += 1
        queue.extend((child, None) for child in children)
        selected = [name for name in files if select(folder / name)]
        if progress:
            progress.files += len(files) - len(selected)
        # Split a single large flat directory across processes too.
        for batch in reversed(list(batched(selected, 64))):
            queue.appendleft((folder, batch))

    try:
        while queue or pending:
            # Avoid worker startup for a small folder or a single chain.
            if pool is None and jobs > 1 and len(queue) > 1:
                pool = ProcessPoolExecutor(
                    max_workers=jobs,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_discovery_worker,
                )
            if queue and len(pending) < 2 * jobs:
                folder, names = queue.popleft()
                fn, args = (
                    (_list_folder, (folder,))
                    if names is None
                    else (_metadata, (folder, names))
                )
                if pool is None:
                    collect(folder, names, fn(*args))
                else:
                    pending[pool.submit(fn, *args)] = (folder, names)
                continue
            ready = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            for task in ready.done:
                collect(*pending.pop(task), task.result())
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)


def discover(
    roots,
    output,
    probe_all,
    issues,
    known=(),
    root_types=None,
    progress=None,
    discovery_jobs=1,
):
    found = {}
    excluded = {output, output.with_suffix(".sqlite3")}

    def select(path):
        logical = cloud.logical_path(path)
        ext = logical.suffix.lower()
        return logical not in excluded and (
            probe_all
            or not ext
            or ext in media.VIDEO_EXTENSIONS
            or identity(logical) in known
        )

    def accept(row):
        key = identity(row["path"])
        explicit = cloud.logical_path(Path(root)) == Path(row["path"])
        if key in found:
            item = found[key]
            item["members"].add(root)
            item["explicit"] |= explicit
            # Legacy iCloud stubs have no size and share the real file's
            # identity. Prefer the actual entry regardless of batch order.
            if item["row"]["size"] is None and row["size"] is not None:
                item["row"] = dict(row, source=item["row"]["source"])
            return
        row["source"] = root
        found[key] = dict(row=row, members={root}, explicit=explicit)
        if progress:
            progress.candidates = len(found)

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
            if _skip(path) or inside_library(path):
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
                if finder_sidecar(path):
                    continue
                if progress:
                    progress.files += 1
                if cloud.logical_path(path) not in excluded:
                    rows, errors = _metadata(path.parent, [path.name])
                    issues.extend(errors)
                    for row in rows:
                        accept(row)
        except _ERRORS as exc:
            issues.append(f"{root}: {exc}")
            continue
        if kind == "directory":
            # The listing and metadata functions report individual path
            # errors. Pool failures must not publish an incomplete scan.
            try:
                _walk(path, discovery_jobs, select, accept, issues, progress)
            except (OSError, BrokenProcessPool) as exc:
                raise RuntimeError(
                    "Discovery failed. Retry with --resume and "
                    f"--discovery-jobs 1. {exc}"
                ) from exc
    return dict(sorted(found.items()))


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


def inspect(row, tools, allowed, previous=None):
    cloud.check_cancelled()
    if row.get("photoId"):
        from . import photos

        return photos.inspect(row, tools, allowed, previous=previous)
    path = Path(row["path"])
    if allowed:
        with cloud.work_slot(download=True):
            if parent_identity(path.parent) != row.get("parentIdentity"):
                raise ValueError("Source directory changed during scan")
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
    with cloud.work_slot():
        return _inspect_local(row, path, tools, previous)


def _inspect_local(row, path, tools, previous):
    if parent_identity(path.parent) != row.get("parentIdentity"):
        raise ValueError("Source directory changed during scan")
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
    hide_sidecars(cat)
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
        infer_root_types(cat, roots, root_types)
    with Progress(out) as discovery:
        found = discover(
            roots,
            cat.output,
            s.probe_all,
            issues,
            known=refs,
            root_types=root_types,
            progress=discovery,
            discovery_jobs=s.discovery_jobs,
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
    # A worker releases its transfer slot before it waits to process media.
    # Local-only scans keep their existing worker count.
    downloads = min(s.download_jobs, len(online)) if consent else 0
    workers = s.jobs + downloads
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

    def work_order():
        if not downloads or len(online) == len(todo):
            yield from todo
            return
        # Start local work alongside transfers even if every online file
        # sorts first. When either queue empties, use the full pool.
        local, remote = deque(), deque()
        for key, item in todo.items():
            if item["row"]["status"] == "online":
                remote.append(key)
            else:
                local.append(key)
        while remote and local:
            busy = sum(
                todo[key]["row"]["status"] == "online"
                for key in pending.values()
            )
            yield (remote if busy < downloads else local).popleft()
        yield from remote
        yield from local

    with (
        Progress(out, len(todo)) as progress,
        ThreadPoolExecutor(
            max_workers=workers,
            initializer=cloud.init_worker,
            initargs=(
                cancelled,
                threading.BoundedSemaphore(s.download_jobs),
                threading.BoundedSemaphore(s.jobs),
            ),
        ) as pool,
    ):
        try:
            for key in work_order():
                row = todo[key]["row"]
                needs_download = row["status"] == "online"
                if needs_download and not consent:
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
                    inspect, row, tools, needs_download and consent, previous
                )
                pending[task] = key
                if len(pending) >= workers:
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
