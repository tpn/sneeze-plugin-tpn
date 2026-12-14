"""Sneeze lifecycle and standalone report publishing."""

import hashlib
import os
import sys
import tempfile
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from datetime import datetime
from itertools import batched
from pathlib import Path
from uuid import uuid4

from . import catalog, cloud, daemon, registry, server
from .catalog import encode
from .scan import (
    PHOTOS,
    confirmed_missing,
    finder_sidecar,
    hide_sidecars,
    infer_root_types,
    inside_library,
    scan,
)
from .settings import settings

ASSETS = Path(__file__).parent
MARKER = '<script type="application/json" id="video-report">'
CHUNK = '<script type="application/json" class="video-rows">'
CONTROLS = ("serve", "status", "stop", "restart")
ACTIONS = (
    "amend",
    "refresh",
    "resume",
    "render",
    "prune_missing",
    "publish",
    "unpublish",
    "forget",
    *CONTROLS,
)


def _json(data):
    return encode(data).replace("<", "\\u003c")


def parts(header, rows):
    def asset(name):
        return (ASSETS / name).read_text(encoding="utf-8")

    page = (
        asset("report.html")
        .replace("/* style */", asset("report.css"))
        .replace("/* theme */", asset("theme.js"))
        .replace("/* code */", asset("report.js"))
    )
    before, marker, after = page.partition("<!-- catalog -->")
    if not marker:
        raise ValueError("Missing catalog placeholder in template")
    yield before
    yield MARKER + _json(dict(header, rows=[])) + "</script>"
    for chunk in batched(rows, 100):
        yield CHUNK + _json(chunk) + "</script>"
    yield after


def render(data):
    return "".join(parts(data, data["rows"]))


def save_report(cat, header, rows):
    output = cat.output
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as fp:
        temp = Path(fp.name)
        try:
            for part in parts(header, rows):
                block = part.encode("utf-8")
                fp.write(block)
                digest.update(block)
            fp.flush()
            os.fsync(fp.fileno())
            fp.close()
            if cat.active is None:
                cat.prepare_first_output(digest.hexdigest())
            temp.replace(output)
            if cat.active is None:
                cat.finish_first_output()
        finally:
            fp.close()
            temp.unlink(missing_ok=True)
    return digest.hexdigest()


def _publish_hint(output, first):
    target = f'-o "{output or "REPORT.html"}"'
    step = "--restart" if first == "restart" else f"--resume {target}"
    return (
        "Keep the same --config, host, port and TLS options on both "
        f"commands. Run sne video-report {step}, "
        f"then sne video-report --publish {target}."
    )


def choose_action(options, inputs):
    selected = [name for name in ACTIONS if options.get(name)]
    if len(selected) > 1:
        if len(selected) == 2 and "publish" in selected:
            for first in ("resume", "restart"):
                if first in selected:
                    raise ValueError(
                        "Choose one primary action. "
                        + _publish_hint(options.get("output"), first)
                    )
        raise ValueError("Choose one primary action")
    action = selected[0] if selected else ("create" if inputs else "list")
    if action in ("create", "amend"):
        if not inputs:
            raise ValueError("Supply one or more paths or --photos")
    elif inputs:
        flag = "--" + action.replace("_", "-")
        raise ValueError(
            f"{flag} does not take input paths or --photos. "
            'For a new scan, run sne video-report "PATH" '
            "(sharing starts automatically). For a private scan use "
            '--no-serve. To add files, use --amend -o REPORT.html "PATH".'
        )
    if action != "create" and action not in (*CONTROLS, "list"):
        if not options.get("output"):
            raise ValueError("Select a report with -o PATH.html")
    if action in (*CONTROLS, "list") and options.get("output"):
        raise ValueError("Select a report action or supply inputs")
    if options.get("force") and action != "refresh":
        raise ValueError("--force requires --refresh")
    if options.get("no_serve") and action in (*CONTROLS, "publish"):
        raise ValueError("Conflicting server options")
    return action


def _roots(args, photos, err):
    """Only explicitly supplied sources authorize a change of scope."""
    roots = {}
    skipped = 0
    for arg in args:
        path = Path(arg).expanduser().absolute()
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Provide the actual source path: {path}")
        if inside_library(path):
            raise ValueError("Use --photos instead of library internals")
        if path.is_dir():
            kind = "directory"
            path = path.resolve(strict=True)
        elif path.is_file():
            if finder_sidecar(path):
                skipped += 1
                continue
            kind = "file"
            # Resolve the ancestry without opening a cloud-only leaf.
            path = path.parent.resolve(strict=True) / path.name
        else:
            raise ValueError(f"Source is unavailable: {path}")
        if inside_library(path):
            raise ValueError("Use --photos instead of library internals")
        roots[str(path)] = kind
    if photos:
        if sys.platform != "darwin":
            raise ValueError("--photos requires macOS")
        roots[PHOTOS] = "photos"
    if skipped and not roots:
        raise ValueError(
            "Only Finder metadata files were supplied. "
            "Provide a movie or folder instead."
        )
    if skipped:
        print(f"Skipped {skipped} Finder metadata file(s).", file=err)
    return roots


def _prune(cat, out):
    missing = [
        row
        for row in cat.rows(cat.active)
        if row["status"] == "missing"
        and row.get("path")
        and confirmed_missing(row)
    ]
    if not missing:
        print("No confirmed missing files.", file=out)
        return False
    if not sys.stdin or not sys.stdin.isatty():
        raise ValueError("Pruning requires interactive confirmation")
    if input(f"Prune {len(missing)} missing entries? [y/N] ").lower() not in (
        "yes",
        "y",
    ):
        return False
    cat.begin({"action": "prune_missing"})
    hide_sidecars(cat)
    for row in missing:
        if confirmed_missing(row):
            cat.remove(os.path.normcase(row["path"]))
    cat.annotate()
    return True


def _generate(
    cat, action, inputs, s, options, out, err, shared, *, was_registered, lock
):
    previous = cat.header()
    old_roots = previous.get("roots", [])
    roots = list(inputs)
    root_types = previous.get("rootTypes", {}) | inputs
    issues = previous.get("issues", [])
    # A first scan records its intent before discovery asks for permission
    # so it can be resumed if the user declines.
    if action != "create" and (PHOTOS in old_roots or PHOTOS in roots):
        from . import photos

        photos.require_access(prompt=PHOTOS in roots)
    if action == "prune_missing":
        if not _prune(cat, out):
            return None
    elif action in ("render", "publish"):
        retrying = cat.pending is not None
        if action == "publish":
            if not previous or (
                cat.pending is not None and not cat.can_retry_publish()
            ):
                raise ValueError(
                    "Unfinished scan or prune. "
                    + _publish_hint(cat.output, "resume")
                )
            # Validate the listener before creating a checkpoint. Keep the
            # same lock through the catalog and registry commits.
            try:
                lock.enter_context(daemon.publication(s))
            except RuntimeError as exc:
                if "--restart" not in str(exc):
                    raise
                hint = _publish_hint(cat.output, "restart")
                raise RuntimeError(f"{exc} {hint}") from exc
            if cat.pending is None:
                cat.begin({"action": "publish"})
            else:
                print("Retrying interrupted publication.", file=out)
        else:
            if not previous:
                raise ValueError("No completed scan. Use --resume.")
            cat.begin([])
        # A prior attempt may have hidden sidecars without finishing
        # the duplicate and move annotations.
        if hide_sidecars(cat) or retrying:
            cat.annotate()
    else:
        if action == "refresh":
            roots = old_roots
        intent = dict(
            roots=roots,
            rootTypes=root_types,
            probe_all=s.probe_all,
            private=not shared,
            force=bool(options.get("force")),
        )
        saved = cat.begin(intent, resume=action == "resume")
        if isinstance(saved, list):
            saved = dict(intent, roots=saved)
        elif saved in ({"action": "prune_missing"}, {"action": "publish"}):
            # Resume preserves the current sharing decision. Only an
            # explicit --publish may turn a private report into a shared one.
            saved = intent
        roots = saved["roots"]
        root_types = saved.get("rootTypes", root_types)
        shared = shared and not saved["private"]
        s = replace(s, probe_all=saved["probe_all"])
        if roots:
            issues = scan(
                cat,
                roots,
                s,
                out,
                force=saved["force"],
                root_types=root_types,
            )
        else:
            hide_sidecars(cat)
            cat.annotate()
    roots = list(dict.fromkeys(old_roots + roots))
    infer_root_types(cat, roots, root_types)
    for root in list(roots):
        if root_types.get(root) == "file" and finder_sidecar(Path(root)):
            roots.remove(root)
            del root_types[root]
    rows = cat.rows(cat.pending)
    if PHOTOS in roots:
        # Permission can change during the scan. Keep the checkpoint intact
        # on denial. Only an authorized result can confirm removals.
        allowed = catalog.allowed(list(rows), strict=True)
        permitted = {r["id"] for r in allowed}
        for key, ref in cat.index().items():
            if ref["id"] not in permitted:
                cat.remove(key)
        rows = iter(allowed)
    count = cat.db.execute(
        "SELECT count(*) FROM entries WHERE generation=? "
        "AND status != 'ignored'",
        (cat.pending,),
    ).fetchone()[0]
    header = dict(
        id=cat.id,
        title=cat.output.stem,
        roots=roots,
        rootTypes=root_types,
        count=count,
        generated=catalog.now(),
        issues=issues,
        serverUrl=server.origin(s) if shared else None,
    )
    # A running viewer can serve a new catalog immediately. Check its
    # settings before replacing either snapshot, even with --no-serve on
    # an already shared report. Do not hold the lock during a scan.
    late_guard = shared and action != "publish"
    with daemon.publication(s) if late_guard else nullcontext():
        hashes = {"": catalog.fingerprint(header)} if shared else None
        if shared:
            rows = catalog.record_hashes(rows, hashes)
        digest = save_report(cat, header, rows)
        cat.publish(header, digest)
        # A withdrawal during the scan wins unless explicitly publishing.
        publish = None if shared and action != "publish" else shared
        item = registry.register(
            cat.output,
            header,
            publish=publish,
            digest=digest,
            hashes=hashes,
            require_existing=was_registered,
        )
    for warning in issues:
        print(f"Warning: {warning}", file=err)
    print(f"{count} video(s). Wrote {cat.output}", file=out, flush=True)
    return item


def execute(args, options, out, err):
    action = choose_action(options, bool(args or options.get("photos")))
    if action in ("unpublish", "forget"):
        # Revocation must work during a long scan, after a drive goes
        # offline and even if the viewer's TLS configuration is broken.
        output = Path(options["output"]).expanduser()
        if action == "forget":
            registry.forget(output)
            print("Removed the registration. Files are unchanged.", file=out)
        else:
            registry.withdraw(output)
            print("Local only. Report is unpublished.", file=out)
        return
    if action in ("status", "stop"):
        # Stopping an existing listener must survive a broken config.
        server.control(action, None, out)
        return
    if action == "list":
        for item in registry.reports():
            state = "shared" if item["published"] else "private"
            print(f"{item['title']} ({state}) {item['output']}", file=out)
        server.control("status", None, out)
        return

    s = settings(options)
    if action in ("serve", "restart"):
        server.control(action, s, out)
        return

    cloud.protect()
    roots = _roots(args, options.get("photos"), err)
    name = options.get("output")
    if not name:
        prefix = "Photos" if list(roots) == [PHOTOS] else "Videos"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = (
            Path(s.reports_dir) / f"{prefix}-{stamp}-{uuid4().hex[:8]}.html"
        )
    output = Path(name).expanduser().absolute()
    if (
        output.suffix.lower() not in (".html", ".htm")
        or output.is_symlink()
        or output.is_junction()
    ):
        raise ValueError("Use a regular .html or .htm output path")
    output = output.parent.resolve() / output.name
    if inside_library(output):
        raise ValueError("Choose an output outside the Photos library")
    if str(output) in roots:
        raise ValueError("Input and output must differ")
    with catalog.writer(output, create=action == "create") as cat:
        if action == "resume" and cat.active is None:
            cat.check_first_output()
        registered = None
        if action != "create":
            # A newly created catalog can replace a deleted pair whose
            # registration still owns the filename. Only its first scan
            # may resume across this mismatch, never a copied registered ID.
            first = (
                action == "resume"
                and cat.html_name is not None
                and (cat.active, cat.pending) in ((None, 1), (1, None))
            )
            registered = registry.check(
                output, cat.id, allow_replacement=first
            )
            if registered and registered["id"] != cat.id:
                registered = None
                if cat.active is not None:
                    # SQLite committed before registration. Recover the
                    # verified snapshot privately, without inheriting the
                    # previous catalog's sharing decision.
                    if not cat.matches_snapshot():
                        raise ValueError("Cannot verify replacement HTML")
                    action = "render"
                    print(
                        "Recovering saved report privately. "
                        "Use --publish to share it.",
                        file=err,
                    )
        shared = action == "publish" or (
            registered["published"] and cat.matches_publication(registered)
            if registered
            else cat.active is None and not options.get("no_serve")
        )
        if cat.active and not cat.matches_snapshot():
            if not (registered or cat.html_name) and output.exists():
                raise ValueError("Cannot verify the catalog's HTML filename")
            print("Rebuilding missing or changed HTML from SQLite.", file=err)
        print(f"Catalog: {catalog.database(output)}", file=out, flush=True)
        retry = "--publish" if action == "publish" else "--resume"
        print(
            f'If interrupted: sne video-report {retry} -o "{output}"',
            file=out,
            flush=True,
        )
        with ExitStack() as lock:
            item = _generate(
                cat,
                action,
                roots,
                s,
                options,
                out,
                err,
                shared,
                was_registered=registered is not None,
                lock=lock,
            )
        if item is None:
            return
    if not item["published"]:
        print("Local only. Report is unpublished.", file=out)
    elif not options.get("no_serve"):
        try:
            url = server.control("serve", s, out)
        except (ValueError, RuntimeError, OSError) as exc:
            raise ValueError(
                f"Report saved. Server failed: {exc}. "
                "Retry with sne video-report --serve."
            ) from exc
        print(f"Report: {url}/reports/{item['id']}/", file=out)
