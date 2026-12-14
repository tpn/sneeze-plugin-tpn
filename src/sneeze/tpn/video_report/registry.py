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
        db.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id TEXT PRIMARY KEY, title TEXT NOT NULL,
                output TEXT UNIQUE NOT NULL, generated TEXT NOT NULL,
                count INTEGER NOT NULL, published INTEGER NOT NULL
            )
        """)
        yield db


def _record(row):
    return dict(row) | {"published": bool(row["published"])}


def register(output: Path, meta: dict, publish: bool | None = None):
    """Republishing an update must not undo an earlier unpublish."""
    if not ID.fullmatch(meta["id"]):
        raise ValueError("Invalid report identifier")
    output = os.path.abspath(output)
    with _db() as db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute(
            "SELECT * FROM reports WHERE id = ?", (meta["id"],)
        ).fetchone()
        if old and os.path.normcase(old["output"]) != os.path.normcase(
            output
        ):
            raise ValueError("This report ID belongs to another catalog")
        if publish is None:
            publish = old is None or bool(old["published"])
        # A new catalog reusing a removed report's filename gets a new ID.
        # Do not leave the old URL pointing at its replacement.
        db.execute(
            "DELETE FROM reports WHERE output = ? OR id = ?",
            (output, meta["id"]),
        )
        db.execute(
            "INSERT INTO reports VALUES (?, ?, ?, ?, ?, ?)",
            (
                meta["id"],
                meta["title"],
                output,
                meta["generated"],
                meta["count"],
                int(publish),
            ),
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


def locate(report_id):
    """Check publication afresh, including on each new range request."""
    with _db() as db:
        row = db.execute(
            "SELECT output FROM reports WHERE published AND id = ?",
            (report_id,),
        ).fetchone()
        return Path(row["output"]) if row else None
