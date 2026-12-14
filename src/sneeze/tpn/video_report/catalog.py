"""Transactional report generations, per-file checkpoints and read views."""

import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from sneeze.config import SNEEZE_RUN_DIR

SCHEMA = """
CREATE TABLE report(
    id TEXT PRIMARY KEY, active INTEGER, pending INTEGER, html_name TEXT
);
CREATE TABLE scans(
    generation INTEGER PRIMARY KEY, sources TEXT, header TEXT, digest TEXT,
    started TEXT, finished TEXT
);
CREATE TABLE payloads(
    revision TEXT PRIMARY KEY, data TEXT NOT NULL
);
CREATE TABLE entries(
    generation INTEGER, identity TEXT, id TEXT, revision TEXT,
    sources TEXT, status TEXT, size INTEGER, md5 TEXT, signature TEXT,
    PRIMARY KEY(generation,identity), UNIQUE(generation,id)
);
CREATE INDEX duplicates ON entries(generation,size,md5);
PRAGMA user_version=1;
"""


def now():
    return datetime.now(UTC).isoformat()


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(encode(value).encode("utf-8")).digest()


def record_hashes(rows, hashes):
    """Bind the private server index to the actual rows rendered."""
    for row in rows:
        hashes[row["id"]] = fingerprint(row)
        yield row


def database(output):
    return output.with_suffix(".sqlite3")


def _sqlite_uri(path, mode):
    # SQLite rejects a UNC server as a URI authority. Use an empty
    # authority and keep both leading slashes in the path component.
    if path.as_posix().startswith("//"):
        return "file://" + quote(path.as_posix()) + "?mode=" + mode
    return path.as_uri() + "?mode=" + mode


def _connect(output, readonly=False):
    path = database(output).absolute()
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a local SQLite catalog at {path}")
    mode = "ro" if readonly else "rw"
    db = sqlite3.connect(_sqlite_uri(path, mode), uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA trusted_schema=OFF")
    if db.execute("PRAGMA user_version").fetchone()[0] != 1:
        db.close()
        raise ValueError("Unknown catalog schema. Back up before migrating.")
    return db


@contextmanager
def writer(output, create=False):
    """Use a process-held lock across media work without blocking readers."""
    lock_dir = Path(SNEEZE_RUN_DIR) / "video-report" / "writers"
    lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = os.path.normcase(os.path.realpath(database(output)))
    if sys.platform == "darwin":
        name = name.casefold()
    key = hashlib.sha256(os.fsencode(name)).hexdigest()
    with (lock_dir / key).open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another scan is updating this catalog") from exc
        if create:
            output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if output.exists() or database(output).exists():
                raise ValueError("Output exists. Use --amend or a new name.")
            path = database(output)
            os.close(os.open(path, os.O_CREAT | os.O_EXCL, 0o600))
            with closing(sqlite3.connect(path)) as fresh:
                fresh.executescript(SCHEMA)
                fresh.execute(
                    "INSERT INTO report(id,html_name) VALUES (?,?)",
                    (uuid4().hex, output.name),
                )
                fresh.commit()
        with closing(_connect(output)) as db:
            yield Catalog(db, output)


class Catalog:
    def __init__(self, db, output):
        self.db = db
        self.output = output
        record = db.execute("SELECT * FROM report").fetchone()
        if record is None:
            raise ValueError(
                "Incomplete catalog. Report identity is missing."
            )
        report = dict(record)
        self.id = report["id"]
        self.active = report["active"]
        self.pending = report["pending"]
        # Both .html and .htm select the same SQLite path. Bind new
        # catalogs to one filename, including before the first publication.
        # Earlier v1 catalogs can still be identified by their registry.
        self.html_name = report.get("html_name")
        target = os.path.normcase(Path(output).name)
        if self.html_name and os.path.normcase(self.html_name) != target:
            raise ValueError("Catalog belongs to another HTML file")

    def header(self, generation=None):
        gen = self.active if generation is None else generation
        row = self.db.execute(
            "SELECT header FROM scans WHERE generation=?", (gen,)
        ).fetchone()
        return json.loads(row[0]) if row and row[0] else {}

    def digest(self, generation=None):
        gen = self.active if generation is None else generation
        row = self.db.execute(
            "SELECT digest FROM scans WHERE generation=?", (gen,)
        ).fetchone()
        return row[0] if row else None

    def matches_publication(self, record):
        """An unrelated registry may have updated the same catalog."""
        if self.active is None:
            return False
        if record["digest"]:
            return self.digest() == record["digest"]
        # Older indexes have only the full UTC generation timestamp.
        data = self.header()
        return data.get("generated") == record["generated"] and bool(
            data.get("serverUrl", True)
        )

    def _snapshot_digest(self):
        with self.output.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def matches_snapshot(self, generation=None):
        saved = self.digest(generation)
        return bool(
            saved
            and self.output.is_file()
            and saved == self._snapshot_digest()
        )

    def check_first_output(self):
        """Return the digest actually verified on disk, or None if absent."""
        if not self.output.is_symlink() and not self.output.is_junction():
            if not self.output.exists():
                return None
            staged = self.digest(self.pending)
            if staged and self.output.is_file():
                actual = self._snapshot_digest()
                previous = self.header(self.pending).get("previousDigest")
                if actual in (staged, previous):
                    return actual
        raise ValueError(
            "Output exists and does not match the unfinished scan. "
            "Move that file before using --resume."
        )

    def prepare_first_output(self, digest):
        # The pending scan has no published header yet. Use it to preserve
        # the verified file across a crash on either side of the rename.
        # On repeated retries never carry forward an uninstalled candidate.
        previous = self.check_first_output()
        backup = encode({"previousDigest": previous}) if previous else None
        with self.db:
            self.db.execute(
                "UPDATE scans SET digest=?,header=? WHERE generation=?",
                (digest, backup, self.pending),
            )

    def finish_first_output(self):
        """After replacement, only the newly installed HTML can resume."""
        with self.db:
            self.db.execute(
                "UPDATE scans SET header=NULL WHERE generation=? "
                "AND header IS NOT NULL",
                (self.pending,),
            )

    def _pending_sources(self):
        if self.pending is None:
            raise ValueError("No unfinished scan for this report")
        return json.loads(
            self.db.execute(
                "SELECT sources FROM scans WHERE generation=?",
                (self.pending,),
            ).fetchone()[0]
        )

    def can_retry_publish(self):
        """Only a publication or an unchanged legacy copy is retryable."""
        if self.active is None or self.pending is None:
            return False
        saved = self._pending_sources()
        if saved == {"action": "publish"}:
            return True
        if saved != []:
            return False
        # Older versions used [] for render, publish and prune. Each
        # identity occurs once per generation, so an unchanged copy has
        # exactly two of every entry, including ignored entries.
        changed = self.db.execute(
            "SELECT 1 FROM entries WHERE generation IN (?,?) "
            "GROUP BY identity,id,revision,sources,status,size,md5,signature "
            "HAVING count(*) != 2 LIMIT 1",
            (self.active, self.pending),
        ).fetchone()
        return changed is None

    def begin(self, sources, resume=False):
        if resume:
            return self._pending_sources()
        if self.pending is not None:
            raise ValueError("Unfinished scan. Use --resume to continue.")
        with self.db:
            self.pending = self.db.execute(
                "INSERT INTO scans(sources,started) VALUES (?,?)",
                (encode(sources), now()),
            ).lastrowid
            self.db.execute("UPDATE report SET pending=?", (self.pending,))
            self.db.execute(
                "INSERT INTO entries SELECT ?,identity,id,revision,sources,"
                "status,size,md5,signature FROM entries WHERE generation=?",
                (self.pending, self.active),
            )
        return sources

    def index(self):
        return {
            r["identity"]: dict(r)
            for r in self.db.execute(
                "SELECT * FROM entries WHERE generation=? "
                "AND status != 'ignored'",
                (self.pending,),
            )
        }

    def load(self, ref):
        if not ref:
            return {}
        return json.loads(
            self.db.execute(
                "SELECT data FROM payloads WHERE revision=?",
                (ref["revision"],),
            ).fetchone()[0]
        )

    def put(self, identity, row, sources):
        row.setdefault("id", uuid4().hex)
        row["revision"] = uuid4().hex
        with self.db:
            self.db.execute(
                "INSERT INTO payloads VALUES (?,?)",
                (row["revision"], encode(row)),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    self.pending,
                    identity,
                    row["id"],
                    row["revision"],
                    encode(sorted(sources)),
                    row["status"],
                    row.get("originalSize") or row.get("size"),
                    row.get("md5"),
                    encode(row.get("signature")),
                ),
            )

    def remove(self, identity):
        with self.db:
            self.db.execute(
                "DELETE FROM entries WHERE identity=? AND generation=?",
                (identity, self.pending),
            )

    def annotate(self):
        """Flag content matches without merging or substituting originals."""
        refs = self.index()
        matches = {}
        for ref in refs.values():
            if ref["md5"]:
                key = (ref["size"], ref["md5"])
                matches.setdefault(key, []).append(ref)
        groups = {
            key: (
                [r for r in group if r["status"] == "local"],
                [r for r in group if r["status"] == "missing"],
            )
            for key, group in matches.items()
        }
        for key, ref in refs.items():
            live, missing = groups.get((ref["size"], ref["md5"]), ([], []))
            row = self.load(ref)
            duplicate = len(live) > 1 and row["status"] == "local"
            moved = None
            if len(live) == len(missing) == 1 and live[0] == ref:
                moved = self.load(missing[0]).get("path")
            if (bool(row.get("duplicate")), row.get("moved")) != (
                duplicate,
                moved,
            ):
                row.update(duplicate=duplicate, moved=moved)
                self.put(key, row, json.loads(ref["sources"]))

    def rows(self, generation):
        return _rows(self.db, generation)

    def publish(self, header, digest):
        with self.db:
            self.db.execute(
                "UPDATE scans SET header=?,digest=?,finished=? "
                "WHERE generation=?",
                (encode(header), digest, now(), self.pending),
            )
            self.db.execute("UPDATE report SET active=pending,pending=NULL")
            self.active = self.pending
            self.pending = None
            self.db.execute(
                "DELETE FROM entries WHERE generation<>?", (self.active,)
            )
            self.db.execute(
                "DELETE FROM payloads WHERE revision NOT IN "
                "(SELECT revision FROM entries)"
            )


def _rows(db, generation):
    for row in db.execute(
        "SELECT data FROM entries JOIN payloads USING(revision) "
        "WHERE generation=? AND status != 'ignored' ORDER BY identity",
        (generation,),
    ):
        yield json.loads(row[0])


def allowed(rows, *, strict=False):
    photos = {r["photoId"]: r["signature"] for r in rows if r.get("photoId")}
    if not photos:
        return rows
    from .photos import authorized

    permitted = authorized(list(photos), photos, strict)
    return [
        r for r in rows if not r.get("photoId") or r["photoId"] in permitted
    ]


def _active(db, output, report_id, publication):
    # Pin the read transaction across both authorization and payload reads.
    db.execute("BEGIN")
    cat = Catalog(db, output)
    if cat.active is None or report_id and cat.id != report_id:
        return None
    if publication is not None:
        if not cat.matches_publication(publication):
            return None
        if publication["hashes"].get("") != fingerprint(cat.header()):
            return None
    return cat


def published(output, report_id=None, publication=None):
    with closing(_connect(Path(output), readonly=True)) as db:
        cat = _active(db, output, report_id, publication)
        if not cat:
            return None
        data = cat.header()
        rows = list(cat.rows(cat.active))
        if publication is not None:
            hashes = publication["hashes"]
            if len(rows) != len(hashes) - 1 or len(
                {r["id"] for r in rows}
            ) != len(rows):
                return None
            if any(hashes.get(r["id"]) != fingerprint(r) for r in rows):
                return None
    data["rows"] = allowed(rows)
    data["count"] = len(data["rows"])
    return data


def lookup(output, entry_id, report_id=None, publication=None):
    with closing(_connect(Path(output), readonly=True)) as db:
        cat = _active(db, output, report_id, publication)
        if not cat:
            return None
        item = db.execute(
            "SELECT data FROM entries JOIN payloads USING(revision) "
            "WHERE entries.id=? AND generation=? AND status != 'ignored'",
            (entry_id, cat.active),
        ).fetchone()
    if item:
        row = json.loads(item[0])
        if publication is not None and (
            row["id"] != entry_id
            or publication["hashes"].get(entry_id) != fingerprint(row)
        ):
            return None
        return next(iter(allowed([row])), None)
    return None
