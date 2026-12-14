"""Local list of published catalogs. Only the CLI can change publication."""

import os
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from sneeze import config

ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


@contextmanager
def _db():
    folder = Path(config.SNEEZE_DATA_DIR) / "video-report"
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = folder / "index.sqlite3"
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular registry file") from None
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.create_function("path_key", 1, os.path.normcase)
        db.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id TEXT PRIMARY KEY, title TEXT NOT NULL,
                output TEXT UNIQUE NOT NULL, generated TEXT NOT NULL,
                count INTEGER NOT NULL, published INTEGER NOT NULL,
                digest TEXT
            )
        """)
        # Upgrade indexes written before snapshot pinning. Recheck after
        # taking the write lock in case another reader upgraded first.
        has_digest = (
            "SELECT 1 FROM pragma_table_info('reports') WHERE name='digest'"
        )
        if not db.execute(has_digest).fetchone():
            db.execute("BEGIN IMMEDIATE")
            if not db.execute(has_digest).fetchone():
                db.execute("ALTER TABLE reports ADD COLUMN digest TEXT")
            db.commit()
        db.execute("""
            CREATE TABLE IF NOT EXISTS published_hashes (
                report TEXT REFERENCES reports(id) ON DELETE CASCADE,
                entry TEXT NOT NULL, sha256 BLOB NOT NULL,
                PRIMARY KEY(report,entry)
            ) WITHOUT ROWID
        """)
        yield db


def _record(row):
    return dict(row) | {"published": bool(row["published"])}


def _by_output(db, output):
    return db.execute(
        "SELECT * FROM reports WHERE path_key(output) = ?",
        (os.path.normcase(os.path.abspath(output)),),
    ).fetchone()


def _by_id(db, output, report_id):
    if not ID.fullmatch(report_id):
        raise ValueError("Invalid report identifier")
    old = db.execute(
        "SELECT * FROM reports WHERE id = ?", (report_id,)
    ).fetchone()
    if old and os.path.normcase(old["output"]) != os.path.normcase(output):
        raise ValueError(
            "This report ID belongs to another catalog. "
            "If you moved both files, use --forget -o OLD.html first."
        )
    return old


def check(output: Path, report_id: str, *, allow_replacement=False):
    """Check ID ownership and return the registration at this output."""
    with _db() as db:
        db.execute("BEGIN")
        _by_id(db, os.path.abspath(output), report_id)
        current = _by_output(db, output)
        if current and current["id"] != report_id and not allow_replacement:
            raise ValueError("This output belongs to another catalog")
        return _record(current) if current else None


def withdraw(output: Path):
    """Block new requests even if the catalog is missing or busy."""
    return _revoke(output, forget=False)


def forget(output: Path):
    """Release the path and ID without opening or modifying either file."""
    _revoke(output, forget=True)


def _revoke(output, *, forget):
    output = Path(output).absolute()
    needs_parent = ".." in output.parts
    with _db() as db:
        db.execute("BEGIN IMMEDIATE")
        # A registered directory might now be offline or point at another
        # report. Prefer its stored path unless '..' requires physical
        # resolution before any lexical normalization.
        row = None if needs_parent else _by_output(db, output)
        if row is None:
            try:
                parent = output.parent.resolve(strict=needs_parent)
            except OSError as exc:
                raise ValueError(
                    "Use the registered output path without '..' "
                    "while offline"
                ) from exc
            row = _by_output(db, parent / output.name)
        if not row:
            raise ValueError("No registered report at this output path")
        if forget:
            db.execute("DELETE FROM reports WHERE id=?", (row["id"],))
        else:
            db.execute(
                "UPDATE reports SET published=0 WHERE id=?", (row["id"],)
            )
        return dict(row, published=False)


def register(
    output: Path,
    meta: dict,
    publish: bool | None = None,
    *,
    digest=None,
    hashes=None,
    require_existing=False,
):
    """Republishing an update must not undo an earlier unpublish."""
    output = os.path.abspath(output)
    with _db() as db:
        db.execute("BEGIN IMMEDIATE")
        old = _by_id(db, output, meta["id"])
        if require_existing and not old:
            # --forget during a scan wins over the scan's stale decision.
            return dict(meta, output=output, published=False)
        if publish is None:
            publish = old is None or bool(old["published"])
        # A new catalog reusing a removed report's filename gets a new ID.
        # Do not leave the old URL pointing at its replacement.
        db.execute(
            "DELETE FROM reports WHERE path_key(output) = ?",
            (os.path.normcase(output),),
        )
        db.execute(
            "INSERT INTO reports VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                meta["id"],
                meta["title"],
                output,
                meta["generated"],
                meta["count"],
                int(publish),
                digest,
            ),
        )
        if publish and hashes:
            db.executemany(
                "INSERT INTO published_hashes VALUES (?,?,?)",
                ((meta["id"], key, value) for key, value in hashes.items()),
            )
        return dict(meta, output=output, published=publish)


def reports():
    with _db() as db:
        return [
            _record(r)
            for r in db.execute(
                "SELECT * FROM reports ORDER BY generated DESC, id"
            )
        ]


def publication(report_id, entry=None):
    """Check publication afresh, including on each new range request."""
    with _db() as db:
        db.execute("BEGIN")
        row = db.execute(
            "SELECT output,generated,digest FROM reports "
            "WHERE published AND id = ?",
            (report_id,),
        ).fetchone()
        if not row:
            return None
        query = "SELECT entry,sha256 FROM published_hashes WHERE report=?"
        args = [report_id]
        if entry is not None:
            query += " AND entry IN ('',?)"
            args.append(entry)
        return dict(row, hashes=dict(db.execute(query, args)))


def locate(report_id):
    row = publication(report_id)
    return Path(row["output"]) if row else None
