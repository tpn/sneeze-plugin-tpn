"""Sneeze lifecycle and standalone report publishing."""

import hashlib
import os
import sys
import tempfile
from dataclasses import replace
from datetime import datetime
from itertools import batched
from pathlib import Path
from uuid import uuid4

from . import catalog, cloud, registry, server
from .catalog import encode
from .scan import PHOTOS, confirmed_missing, scan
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


def save_report(output, header, rows):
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
            temp.replace(output)
        finally:
            fp.close()
            temp.unlink(missing_ok=True)
    return digest.hexdigest()


def choose_action(options, inputs):
    selected = [name for name in ACTIONS if options.get(name)]
    if len(selected) > 1:
        raise ValueError("Choose one primary action")
    action = selected[0] if selected else ("create" if inputs else "list")
    if action in ("create", "amend"):
        if not inputs:
            raise ValueError("Supply one or more paths or --photos")
    elif inputs:
        raise ValueError("Inputs require a new scan or --amend")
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


def _roots(args, photos):
    roots = []
    for arg in args:
        path = Path(os.path.abspath(Path(arg).expanduser()))
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Provide the actual source path: {path}")
        if not (path.is_file() or path.is_dir()):
            raise ValueError(f"Source is unavailable: {path}")
        if any(
            p.suffix.lower() == ".photoslibrary"
            for p in (path, *path.parents)
        ):
            raise ValueError("Use --photos instead of library internals")
        roots.append(str(path))
    if photos:
        if sys.platform != "darwin":
            raise ValueError("--photos requires macOS")
        roots.append(PHOTOS)
    return list(dict.fromkeys(roots))


def _prune(cat, out):
    missing = [
        row
        for row in cat.rows(cat.active)
        if row["status"] == "missing"
        and row.get("path")
        and confirmed_missing(Path(row["path"]))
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
    cat.begin([])
    for row in missing:
        if confirmed_missing(Path(row["path"])):
            cat.remove(os.path.normcase(row["path"]))
    cat.annotate()
    return True


def _generate(cat, action, roots, s, options, out, err, shared):
    previous = cat.header()
    old_roots = previous.get("roots", [])
    issues = previous.get("issues", [])
    if action == "prune_missing":
        if not _prune(cat, out):
            return None
    elif action in ("render", "publish"):
        if not previous:
            raise ValueError("No completed scan. Use --resume.")
        cat.begin([])
    else:
        if action == "refresh":
            roots = old_roots
        intent = dict(
            roots=roots,
            probe_all=s.probe_all,
            private=not shared,
            force=bool(options.get("force")),
        )
        saved = cat.begin(intent, resume=action == "resume")
        if isinstance(saved, list):
            saved = dict(intent, roots=saved)
        roots = saved["roots"]
        shared = shared and not saved["private"]
        s = replace(s, probe_all=saved["probe_all"])
        if roots:
            issues = scan(cat, roots, s, out, force=saved["force"])
        else:
            cat.annotate()
    roots = list(dict.fromkeys(old_roots + roots))
    rows = cat.rows(cat.pending)
    if PHOTOS in roots:
        allowed = catalog.allowed(list(rows))
        permitted = {r["id"] for r in allowed}
        for key, ref in cat.index().items():
            if ref["id"] not in permitted:
                cat.remove(key)
        rows = iter(allowed)
    count = cat.db.execute(
        "SELECT count(*) FROM entries WHERE generation=?", (cat.pending,)
    ).fetchone()[0]
    header = dict(
        id=cat.id,
        title=cat.output.stem,
        roots=roots,
        count=count,
        generated=catalog.now(),
        issues=issues,
        serverUrl=server.origin(s) if shared else None,
    )
    digest = save_report(cat.output, header, rows)
    cat.publish(header, digest)
    for warning in issues:
        print(f"Warning: {warning}", file=err)
    print(f"{count} video(s). Wrote {cat.output}", file=out, flush=True)
    return header, shared


def execute(args, options, out, err):
    s = settings(options)
    action = choose_action(options, bool(args or options.get("photos")))
    if action in CONTROLS:
        server.control(action, s, out)
        return
    if action == "list":
        for item in registry.reports():
            state = "shared" if item["published"] else "private"
            print(f"{item['title']} ({state}) {item['output']}", file=out)
        server.control("status", s, out)
        return

    cloud.protect()
    roots = _roots(args, options.get("photos"))
    name = options.get("output")
    if not name:
        prefix = "Photos" if roots == [PHOTOS] else "Videos"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = (
            Path(s.reports_dir) / f"{prefix}-{stamp}-{uuid4().hex[:8]}.html"
        )
    output = Path(name).expanduser().absolute()
    if output.suffix.lower() not in (".html", ".htm") or output.is_symlink():
        raise ValueError("Use a regular .html or .htm output path")
    if str(output) in roots:
        raise ValueError("Input and output must differ")
    with catalog.writer(output, create=action == "create") as cat:
        if action == "unpublish":
            header = cat.header()
            if not header:
                raise ValueError("No completed report")
            shared = False
        else:
            shared = action == "publish" or (
                registry.locate(cat.id) is not None
                if cat.active
                else not options.get("no_serve")
            )
            if cat.active and not cat.matches_snapshot():
                print(
                    "Rebuilding missing or changed HTML from SQLite.",
                    file=err,
                )
            print(
                f"Catalog: {catalog.database(output)}", file=out, flush=True
            )
            print(
                f'If interrupted: sne video-report --resume -o "{output}"',
                file=out,
                flush=True,
            )
            generated = _generate(
                cat, action, roots, s, options, out, err, shared
            )
            if generated is None:
                return
            header, shared = generated
        item = registry.register(output, header, publish=shared)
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
        print(f"Report: {url}/reports/{header['id']}/", file=out)
