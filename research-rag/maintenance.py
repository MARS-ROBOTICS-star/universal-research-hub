"""Index maintenance. Rebuild from authoritative chunks, never edit FTS internals."""

import contextlib
import fcntl
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from tokenizer import tokenize_for_fts

FTS_DDL = "CREATE VIRTUAL TABLE chunks_fts USING fts5(tokens, tokenize='unicode61')"


@contextlib.contextmanager
def locked(path, timeout=30, *, shared=False):
    how = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    with open(path, "r" if shared else "a") as lock:
        end = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(lock, how | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    raise TimeoutError("busy")
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def _reader(path, *, snapshot=False):
    uri = path.as_uri() + "?mode=ro" + ("&immutable=1" if snapshot else "")
    db = sqlite3.connect(uri, uri=True, timeout=15)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        # WAL shared-memory access is deferred until the first real schema read.
        db.execute("SELECT count(*) FROM sqlite_master").fetchone()
        return db
    except Exception:
        db.close()
        raise


def _checkpoint_state(path):
    for suffix in ("-wal", "-journal"):
        try:
            if Path(str(path) + suffix).stat().st_size:
                return None
        except FileNotFoundError:
            pass
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def readonly(path):
    path = Path(path).resolve()
    try:
        return _reader(path)
    except sqlite3.OperationalError as exc:
        code = getattr(exc, "sqlite_errorcode", 0) & 255
        if (
            code not in (sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_READONLY)
            or not path.is_file()
            or os.access(path.parent, os.W_OK)
        ):
            raise
        before = _checkpoint_state(path)
        if before is None:
            raise
        # Restricted mounts may prevent SQLite from opening WAL sidecars. Never
        # use immutable on a live index. POSIX keeps the private copy open after unlink.
        with tempfile.TemporaryDirectory(prefix="research-read-") as temp:
            copy = Path(temp) / "snapshot.sqlite"
            shutil.copyfile(path, copy)
            if before != _checkpoint_state(path) or copy.stat().st_size != before[2]:
                raise
            return _reader(copy, snapshot=True)


def legacy(db):
    row = db.execute("SELECT sql FROM sqlite_master WHERE name='chunks_fts'").fetchone()
    return not row or "content=" in row[0].lower().replace(" ", "")


def tokens(title, section, body):
    return " ".join(tokenize_for_fts(f"{title} {section} {body}"))


def inspect_db(store, queries=()):
    with readonly(store.db_path) as c:
        counts = {
            t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("documents", "chunks", "embedding_cache")
        }
        stats = dict(counts, legacy_fts=legacy(c), errors=[], checked=len(queries))
        try:
            if c.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
                stats["errors"].append("quick_check")
            stats["indexed"] = c.execute("SELECT count(*) FROM chunks_fts").fetchone()[0]
            if (
                stats["indexed"] != counts["chunks"]
                or c.execute(
                    "SELECT chunk_id FROM chunks EXCEPT SELECT rowid FROM chunks_fts LIMIT 1"
                ).fetchone()
            ):
                stats["errors"].append("id_mismatch")
            for i, q in enumerate(queries):
                try:
                    c.execute(
                        "SELECT rowid,bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY s LIMIT 240",
                        ('"' + q.replace('"', '""') + '"',),
                    ).fetchall()
                except sqlite3.DatabaseError:
                    stats["errors"].append(f"bm25:{i}")
        except sqlite3.DatabaseError:
            stats["errors"].append("index_unavailable")
        stats["ok"] = not stats["errors"] and not stats["legacy_fts"]
        return stats


def repair(store, backup=True):
    if not store.db_path.is_file():
        raise FileNotFoundError("missing topic")
    with locked(store.root / ".maintenance.lock", 120):
        snapshot = None
        with sqlite3.connect(store.db_path, timeout=30) as db:
            db.execute("BEGIN IMMEDIATE")
            if backup:
                snapshot = store.root / f"index.before-fts-{time.time_ns()}.sqlite"
                with readonly(store.db_path) as src, sqlite3.connect(snapshot) as dest:
                    src.backup(dest)
            db.execute("DROP TABLE IF EXISTS chunks_fts")
            db.execute(FTS_DDL)
            rows = db.execute("""SELECT chunk_id,title,section,content FROM chunks JOIN documents USING(doc_id)
                                 ORDER BY chunk_id""")
            db.executemany(
                "INSERT INTO chunks_fts(rowid,tokens) VALUES(?,?)",
                ((i, tokens(t, s, b)) for i, t, s, b in rows),
            )
            db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")
            n = db.execute("SELECT count(*) FROM chunks_fts").fetchone()[0]
            if n != db.execute("SELECT count(*) FROM chunks").fetchone()[0]:
                raise RuntimeError("incomplete index")
            db.commit()
        return {"ok": True, "chunks": n, "backup": str(snapshot) if snapshot else None}
