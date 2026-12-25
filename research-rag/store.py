"""Per-topic SQLite FTS5 + float16 numpy dense vector store, hybrid RRF retriever, and entropy/novelty engine."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import uuid
import maintenance as mt
import run_state as runs
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from config import (
    BM25_TOP_K,
    BM25_WEIGHT,
    DEFAULT_CONVERGE_MEAN_NOVELTY,
    DEFAULT_CONVERGE_PLATEAU_DELTA,
    DEFAULT_CONVERGE_REL_DROP,
    DEFAULT_NOVELTY_HIGH_THRESHOLD,
    DEFAULT_REDUNDANT_SIM_THRESHOLD,
    DENSE_TOP_K,
    DENSE_WEIGHT,
    EMBED_API_BASE,
    EMBED_API_KEY,
    EMBED_BATCH_SIZE,
    EMBED_DIM,
    EMBED_MAX_CHARS,
    EMBED_MODEL,
    EMBED_PROVIDER,
    EMBED_WORKERS,
    EXACT_IDENT_BOOST,
    OLLAMA_BASE_URL,
    RRF_K,
    TIER_ORDER,
    TIER_TIEBREAK_BOOST,
    VAULT_ROOT,
    normalize_modality,
    normalize_role,
    normalize_tier,
)
from parsers import (
    chunk_markdown_text,
    extract_citation_hints,
    extract_pdf_to_markdown_and_chunks,
    sha256_text,
)
from tokenizer import build_fts_query, extract_identifiers

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL DEFAULT '',
    tier TEXT NOT NULL DEFAULT 'B',
    source_role TEXT NOT NULL DEFAULT 'branch',
    is_exemplar INTEGER NOT NULL DEFAULT 0,
    subtopic TEXT NOT NULL DEFAULT 'general',
    modality TEXT NOT NULL DEFAULT 'article',
    wave INTEGER NOT NULL DEFAULT 0,
    author TEXT NOT NULL DEFAULT '',
    raw_path TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL,
    char_len INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    citation_hints_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL,
    chunk_idx INTEGER NOT NULL,
    tier TEXT NOT NULL,
    subtopic TEXT NOT NULL,
    modality TEXT NOT NULL,
    wave INTEGER NOT NULL,
    section TEXT NOT NULL,
    content TEXT NOT NULL,
    char_len INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_subtopic ON chunks(subtopic);
CREATE INDEX IF NOT EXISTS idx_chunks_tier ON chunks(tier);
CREATE INDEX IF NOT EXISTS idx_chunks_wave ON chunks(wave);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(content_hash);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    tokens,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS embedding_cache (
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY (content_hash, model)
);
"""


def slugify_topic(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", (name or "").strip()).strip("_")
    return s or "default_topic"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def _embed_http_proxy() -> str | None:
    """Pick an HTTP(S) proxy explicitly and ignore ALL_PROXY=socks:// (httpx lacks socks support here)."""
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = (os.environ.get(key) or "").strip()
        if val.lower().startswith(("http://", "https://")):
            return val
    return None


def _embed_openai_batch(
    texts: list[str], timeout: float = 12.0, max_retries: int = 2
) -> list[np.ndarray]:
    if not texts:
        return []
    if not EMBED_API_KEY:
        raise RuntimeError("EMBED_API_KEY not configured")
    url = f"{EMBED_API_BASE.rstrip('/')}/embeddings"
    headers = {
        "Authorization": f"Bearer {EMBED_API_KEY}",
        "Content-Type": "application/json",
    }
    clipped = [t[:EMBED_MAX_CHARS] for t in texts]
    payload = {"model": EMBED_MODEL, "input": clipped}
    last_err: Exception | None = None
    with httpx.Client(timeout=timeout, proxy=_embed_http_proxy(), trust_env=False) as client:
        for attempt in range(max_retries):
            try:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait = min(20.0, 1.5 * (2**attempt))
                    last_err = RuntimeError(f"HTTP {resp.status_code}")
                    time.sleep(wait)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                items = resp.json().get("data") or []
                if len(items) != len(texts):
                    raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(items)}")
                items.sort(key=lambda x: x.get("index", 0))
                if [it.get("index") for it in items] != list(range(len(items))):
                    raise RuntimeError("Invalid embedding indices")
                out = []
                for it in items:
                    arr = np.asarray(it["embedding"], dtype=np.float32)
                    if arr.shape != (EMBED_DIM,) or not np.all(np.isfinite(arr)) or not np.any(arr):
                        raise RuntimeError("Non-finite embedding value")
                    out.append(l2_normalize(arr))
                return out
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = RuntimeError(type(exc).__name__)
                time.sleep(min(15.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Cloud embedding failed: {last_err}")


def _embed_ollama_batch(texts: list[str], timeout: float = 12.0) -> list[np.ndarray]:
    clipped = [t[:EMBED_MAX_CHARS] for t in texts]
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        resp = client.post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/embed",
            json={"model": EMBED_MODEL, "input": clipped},
        )
        resp.raise_for_status()
        embs = resp.json().get("embeddings") or []
    if len(embs) != len(texts):
        raise RuntimeError(f"Ollama returned {len(embs)} embeddings for {len(texts)} inputs")
    return [l2_normalize(np.asarray(v, dtype=np.float32)) for v in embs]


def embed_texts(texts: list[str]) -> tuple[list[np.ndarray], str | None]:
    """Embed texts concurrently; returns (vectors, error_msg_if_degraded)."""
    if not texts:
        return [], None
    if EMBED_PROVIDER == "none":
        return [], "EMBED_PROVIDER=none"
    batches = [texts[i : i + EMBED_BATCH_SIZE] for i in range(0, len(texts), EMBED_BATCH_SIZE)]
    fn = _embed_openai_batch if EMBED_PROVIDER == "openai" else _embed_ollama_batch
    try:
        if len(batches) == 1 or EMBED_WORKERS <= 1:
            results = [fn(b) for b in batches]
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(EMBED_WORKERS, len(batches))
            ) as ex:
                results = list(ex.map(fn, batches))
        flat: list[np.ndarray] = []
        for r in results:
            flat.extend(r)
        return flat, None
    except Exception as exc:
        return [], type(exc).__name__


def _migrate_schema_if_needed(conn: sqlite3.Connection) -> None:
    """Safely add v4.2 columns (source_role, is_exemplar) to legacy topic DBs (idempotent under concurrency)."""
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
    for col, ddl in (
        ("source_role", "ALTER TABLE documents ADD COLUMN source_role TEXT NOT NULL DEFAULT 'branch'"),
        ("is_exemplar", "ALTER TABLE documents ADD COLUMN is_exemplar INTEGER NOT NULL DEFAULT 0"),
    ):
        if col not in cols:
            try:
                conn.execute(ddl)
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc).lower():
                    raise
    conn.commit()


def _role_columns(fields):
    role = "source_role" if "source_role" in fields else "'unknown' AS source_role"
    flag = "is_exemplar" if "is_exemplar" in fields else "0 AS is_exemplar"
    return f"{role}, {flag}"


class TopicStore:
    """Manages a single research topic's raw corpus, hybrid RAG index, and frontier state."""

    def __init__(self, topic: str, vault_root: Path = VAULT_ROOT) -> None:
        self.slug = slugify_topic(topic)
        self.root = vault_root / self.slug
        self.raw_dir = self.root / "raw"
        self.drafts_dir = self.root / "drafts"
        self.db_path = self.root / "index.sqlite"
        self.vectors_path = self.root / "vectors.f16.npy"
        self.chunk_ids_path = self.root / "chunk_ids.npy"
        self.frontier_path = self.root / "frontier.json"

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.drafts_dir.mkdir(parents=True, exist_ok=True)

    def reader(self):
        return mt.readonly(self.db_path)

    def connect(self) -> sqlite3.Connection:
        self.ensure_dirs()
        conn = sqlite3.connect(str(self.db_path), timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(SCHEMA_SQL + runs.DDL)
        _migrate_schema_if_needed(conn)
        return conn

    def init_topic(self, goal: str = "", subtopics: list[str] | None = None) -> dict[str, Any]:
        with self.connect() as conn:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('topic', ?)", (self.slug,))
            if goal:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('goal', ?)", (goal,))
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES('created_at', ?)",
                (utc_now_iso(),),
            )
            conn.commit()
        if not self.frontier_path.exists():
            frontier = {
                "topic": self.slug,
                "goal": goal,
                "created_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
                "roots": [],
                "subtopics": subtopics or [],
                "primary_checks": [],
                "glossary": [],
                "open_questions": [],
                "citation_queue": [],
                "waves": [],
            }
            mt.atomic(self.frontier_path, json.dumps(frontier, ensure_ascii=False, indent=2))
        return {
            "ok": True,
            "topic": self.slug,
            "root": str(self.root),
            "frontier": str(self.frontier_path),
            "embed_model": EMBED_MODEL
            if (EMBED_PROVIDER == "ollama" or (EMBED_PROVIDER == "openai" and EMBED_API_KEY))
            else "fts-only",
        }

    def load_frontier(self) -> dict[str, Any]:
        if not self.frontier_path.exists():
            return {"topic": self.slug, "subtopics": [], "waves": []}
        try:
            return json.loads(self.frontier_path.read_text(encoding="utf-8"))
        except Exception:
            return {"topic": self.slug, "subtopics": [], "citation_queue": [], "waves": []}

    def save_frontier(self, data: dict[str, Any]) -> None:
        self.ensure_dirs()
        data["topic"] = self.slug
        data["updated_at"] = utc_now_iso()
        mt.atomic(self.frontier_path, json.dumps(data, ensure_ascii=False, indent=2))

    def publish(self):
        with mt.locked(self.root / ".vectors.lock"):
            with self.reader() as db:
                db.execute("BEGIN")
                rev = db.execute("SELECT value FROM meta WHERE key='revision'").fetchone()
                rows = db.execute(
                    """SELECT c.chunk_id,e.vec FROM chunks c JOIN embedding_cache e
                   ON c.content_hash=e.content_hash WHERE model=? AND dim=? AND length(e.vec)=?
                   ORDER BY c.chunk_id""",
                    (EMBED_MODEL, EMBED_DIM, 2 * EMBED_DIM),
                ).fetchall()
            if not rows:
                return 0
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            vs = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(-1, EMBED_DIM)
            gen = uuid.uuid4().hex
            manifest = self.root / "vectors.json"
            # Mark interrupted publication unusable, even when the two generations have equal sizes.
            mt.atomic(manifest, '{"pending":true}')
            for path, data in ((self.vectors_path, vs), (self.chunk_ids_path, ids)):
                tmp = self.root / f".{gen}.{path.name}"
                np.save(tmp, data)
                tmp.replace(path)
            mt.atomic(
                manifest,
                json.dumps(
                    dict(
                        model=EMBED_MODEL,
                        dim=EMBED_DIM,
                        revision=rev[0] if rev else "",
                        count=len(ids),
                        generation=gen,
                    )
                ),
            )
            return len(ids)

    def backfill(self, run_id="", wave=None, max_batches=None, deadline=None, doc_ids=None):
        with self.reader() as db:
            sql = """SELECT DISTINCT c.content_hash,c.content FROM chunks c """
            params = []
            if run_id:
                sql += "JOIN run_documents r ON r.doc_id=c.doc_id AND r.run_id=? AND r.reused=0 "
                params.append(run_id)
                if wave is not None:
                    sql += "AND r.wave=? "
                    params.append(wave)
                state = runs.read(db, run_id)
                deadline = min(deadline or state["deadline"], state["deadline"])
                if state["stop"] or (wave is not None and state["wave"] != wave):
                    raise ValueError("closed run")
                available = max(0, state["used"]["batches"] - state.get("batches_attempted", 0))
                max_batches = min(max_batches if max_batches is not None else available, available)
            sql += """LEFT JOIN embedding_cache e ON c.content_hash=e.content_hash AND e.model=?
                    AND e.dim=? AND length(e.vec)=? WHERE e.vec IS NULL"""
            params.extend([EMBED_MODEL, EMBED_DIM, EMBED_DIM * 2])
            if doc_ids is not None:
                sql += " AND c.doc_id IN (SELECT value FROM json_each(?))"
                params.append(json.dumps(doc_ids))
            rows = db.execute(sql, params).fetchall()
        added = 0
        error = None
        if EMBED_PROVIDER == "none" or (EMBED_PROVIDER == "openai" and not EMBED_API_KEY):
            error = "offline" if rows else None
            max_batches = 0
        batches = [rows[i : i + EMBED_BATCH_SIZE] for i in range(0, len(rows), EMBED_BATCH_SIZE)][
            :max_batches
        ]
        # Batch failures never discard successful work. No network I/O holds a write transaction.
        for i in range(0, len(batches), max(1, EMBED_WORKERS)):
            if deadline and time.time() >= deadline:
                error = "deadline"
                break
            group = batches[i : i + max(1, EMBED_WORKERS)]
            if run_id:
                with self.connect() as db:
                    db.execute("BEGIN IMMEDIATE")
                    current = runs.read(db, run_id)
                    runs.guard(current, current["wave"] if wave is None else wave)
                    used = current.get("batches_attempted", 0)
                    if used + len(group) > current["used"]["batches"]:
                        break
                    current["batches_attempted"] = used + len(group)
                    runs.save(db, current)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(group)) as pool:
                replies = pool.map(lambda b: embed_texts([r[1] for r in b]), group)
                for batch, (vecs, err) in zip(group, replies):
                    if (
                        err
                        or len(vecs) != len(batch)
                        or any(
                            v.shape != (EMBED_DIM,) or not np.isfinite(v).all() or not np.any(v)
                            for v in vecs
                        )
                    ):
                        error = "embedding_unavailable"
                        continue
                    with self.connect() as db:
                        db.executemany(
                            "INSERT OR REPLACE INTO embedding_cache VALUES(?,?,?,?)",
                            [
                                (
                                    r[0],
                                    EMBED_MODEL,
                                    EMBED_DIM,
                                    l2_normalize(v).astype(np.float16).tobytes(),
                                )
                                for r, v in zip(batch, vecs)
                            ],
                        )
                        db.execute(
                            "INSERT OR REPLACE INTO meta VALUES('revision',?)", (uuid.uuid4().hex,)
                        )
                    added += len(batch)
            if error:
                break
        n = self.publish()
        return dict(
            ok=True,
            newly_embedded=added,
            total_vectors=n,
            pending=len(rows) - added,
            embed_mode="fts-only" if not n else ("partial" if len(rows) > added else "dense+fts"),
            degraded=error,
        )

    def ingest_document(
        self,
        *,
        title: str,
        url: str = "",
        tier: str = "B",
        source_role: str = "branch",
        is_exemplar: bool = False,
        subtopic: str = "general",
        modality: str = "article",
        wave: int = 0,
        author: str = "",
        file_path: str | Path | None = None,
        text: str | None = None,
        source_key: str = "",
        skip_embed: bool = False,
        max_pdf_pages: int = 300,
        run_id: str = "",
        defer_embed: bool = False,
        extraction: dict | None = None,
    ) -> dict[str, Any]:
        """Parse, store raw copy, chunk, FTS-index, and vector-index one source document."""
        self.ensure_dirs()
        norm_tier = normalize_tier(tier)
        norm_role = normalize_role(source_role)
        exemplar_int = 1 if is_exemplar else 0
        norm_mod = normalize_modality(modality)
        norm_sub = (subtopic or "general").strip() or "general"
        pdf_stats: dict[str, Any] = {}

        if file_path is not None:
            src_p = Path(file_path).expanduser().resolve()
            if not src_p.is_file():
                return {"ok": False, "error": f"file not found: {src_p}"}
            if src_p.suffix.lower() == ".pdf":
                full_text, records, pdf_stats = extract_pdf_to_markdown_and_chunks(
                    src_p, max_pages=max_pdf_pages
                )
                if norm_mod == "article":
                    norm_mod = "report_pdf"
            else:
                full_text = src_p.read_text(encoding="utf-8", errors="replace")
                records = chunk_markdown_text(full_text, modality=norm_mod)
            key = source_key or url or str(src_p)
        elif text is not None:
            full_text = text
            records = chunk_markdown_text(full_text, modality=norm_mod)
            key = source_key or url or f"inline://{sha256_text(title + full_text)[:16]}"
        else:
            return {"ok": False, "error": "either file_path or text is required"}

        if not records:
            return {"ok": False, "error": "no extractable text chunks", "title": title, "url": url}

        if extraction:
            pdf_stats.update(extraction)
        if re.search(
            r"(?im)^\s*(?:set-cookie|cookie|authorization|[A-Za-z_]*api_key)\s*[:=]|\bsk-[A-Za-z0-9_-]{16,}",
            full_text,
        ):
            return {"ok": False, "error": "sensitive_content"}
        doc_hash = sha256_text(full_text)
        hints = extract_citation_hints(full_text)

        # Tokenization may be expensive, so do it before taking the writer lock.
        token_rows = [mt.tokens(title, r.section, r.content) for r in records]
        safe_name = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", title)[:64].strip("_") or "doc"
        raw_file = self.raw_dir / f"w{wave}_{norm_tier}_{safe_name}_{doc_hash[:8]}.md"
        header = (
            f"---\n"
            f"title: {json.dumps(title, ensure_ascii=False)}\n"
            f"url: {json.dumps(url, ensure_ascii=False)}\n"
            f"tier: {norm_tier}\n"
            f"role: {norm_role}\n"
            f"exemplar: {bool(is_exemplar)}\n"
            f"subtopic: {norm_sub}\n"
            f"modality: {norm_mod}\n"
            f"wave: {wave}\n"
            f"author: {json.dumps(author, ensure_ascii=False)}\n"
            f"---\n\n"
        )
        raw_file = raw_file.with_name(f"{raw_file.stem}_{sha256_text(key + header)[:10]}.md")

        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if mt.legacy(conn):
                return {"ok": False, "error": "repair_fts_required"}
            if run_id:
                import math

                s, item = runs.charge(
                    conn,
                    run_id,
                    wave,
                    url,
                    len(full_text),
                    len(records),
                    0 if skip_embed else math.ceil(len(records) / EMBED_BATCH_SIZE),
                    norm_role,
                    norm_sub,
                )
            old = conn.execute("SELECT * FROM documents WHERE source_key=?", (key,)).fetchone()
            unchanged = old is not None and old["sha256"] == doc_hash
            if old:
                old_id = int(old["doc_id"])
                if unchanged and run_id:
                    runs.attach(conn, s, item, old_id, True)
                    s["used"]["docs"] -= 1
                    s["used"]["chars"] -= len(full_text)
                    s["used"]["chunks"] -= len(records)
                    if not skip_embed:
                        s["used"]["batches"] -= math.ceil(len(records) / EMBED_BATCH_SIZE)
                    runs.save(conn, s)
                    return dict(
                        ok=True,
                        status="unchanged",
                        doc_id=old_id,
                        raw_path=old["raw_path"],
                        chunks=old["chunk_count"],
                    )
                old_chars = int(old["char_len"] or 0)
                if not unchanged and old_chars >= 4000 and len(full_text) < int(old_chars * 0.55):
                    # Preserve richer pre-ingested documents (e.g. full thread with replies) instead of
                    # letting a shorter stub overwrite them.
                    if run_id:
                        runs.attach(conn, s, item, old_id, True)
                        s["used"]["docs"] -= 1
                        s["used"]["chars"] -= len(full_text)
                        s["used"]["chunks"] -= len(records)
                        if not skip_embed:
                            s["used"]["batches"] -= math.ceil(len(records) / EMBED_BATCH_SIZE)
                        runs.save(conn, s)
                    conn.commit()
                    return dict(
                        ok=True,
                        status="kept_richer_existing",
                        doc_id=old_id,
                        raw_path=old["raw_path"],
                        chunks=old["chunk_count"],
                        kept_chars=old_chars,
                        rejected_chars=len(full_text),
                    )
                if unchanged:
                    exemplar_int = max(exemplar_int, old["is_exemplar"])
                    wave = old["wave"]
                    header = header.replace(
                        f"exemplar: {bool(is_exemplar)}", f"exemplar: {bool(exemplar_int)}"
                    )
                    header = re.sub(r"(?m)^wave: .*", f"wave: {wave}", header)
                    raw_file = (
                        self.raw_dir
                        / f"w{wave}_{norm_tier}_{safe_name}_{doc_hash[:8]}_{sha256_text(key + header)[:10]}.md"
                    )
                if (
                    not unchanged
                    and conn.execute("SELECT 1 FROM run_documents WHERE doc_id=?", (old_id,)).fetchone()
                ):
                    # Keep old citations addressable when the same URL changes.
                    conn.execute(
                        "UPDATE documents SET source_key=? WHERE doc_id=?",
                        ("revision:" + uuid.uuid4().hex, old_id),
                    )
                    old = None
                elif unchanged and old["modality"] == norm_mod and old["chunk_count"] == len(records):
                    conn.execute(
                        """UPDATE documents SET title=?,url=?,tier=?,source_role=?,is_exemplar=?,
                        subtopic=?,modality=?,author=?,raw_path=?,updated_at=? WHERE doc_id=?""",
                        (
                            title,
                            url,
                            norm_tier,
                            norm_role,
                            exemplar_int,
                            norm_sub,
                            norm_mod,
                            author,
                            str(raw_file),
                            utc_now_iso(),
                            old_id,
                        ),
                    )
                    conn.execute(
                        "UPDATE chunks SET tier=?,subtopic=?,modality=? WHERE doc_id=?",
                        (norm_tier, norm_sub, norm_mod, old_id),
                    )
                    for r in conn.execute(
                        "SELECT chunk_id,section,content FROM chunks WHERE doc_id=?", (old_id,)
                    ):
                        conn.execute(
                            "UPDATE chunks_fts SET tokens=? WHERE rowid=?",
                            (mt.tokens(title, r[1], r[2]), r[0]),
                        )
                    mt.atomic(raw_file, header + full_text)
                    conn.commit()
                    result = dict(
                        ok=True,
                        status="unchanged",
                        doc_id=old_id,
                        title=title,
                        tier=norm_tier,
                        role=norm_role,
                        exemplar=bool(exemplar_int),
                        subtopic=norm_sub,
                        modality=norm_mod,
                        wave=wave,
                        chunks=len(records),
                        raw_path=str(raw_file),
                    )
                    if not skip_embed and not defer_embed:
                        result.update(self.backfill(doc_ids=[old_id]))
                    return result
                if old:
                    if conn.execute("SELECT 1 FROM run_documents WHERE doc_id=?", (old_id,)).fetchone():
                        return {"ok": False, "error": "referenced_revision"}
                    conn.execute(
                        "DELETE FROM chunks_fts WHERE rowid IN (SELECT chunk_id FROM chunks WHERE doc_id=?)",
                        (old_id,),
                    )
                    conn.execute("DELETE FROM documents WHERE doc_id=?", (old_id,))
            mt.atomic(raw_file, header + full_text)
            cur = conn.execute(
                """
                INSERT INTO documents(
                    source_key, title, url, tier, source_role, is_exemplar, subtopic, modality, wave, author,
                    raw_path, sha256, char_len, chunk_count, citation_hints_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    title,
                    url,
                    norm_tier,
                    norm_role,
                    exemplar_int,
                    norm_sub,
                    norm_mod,
                    wave,
                    author,
                    str(raw_file),
                    doc_hash,
                    len(full_text),
                    len(records),
                    json.dumps(hints, ensure_ascii=False),
                    utc_now_iso(),
                ),
            )
            doc_id = int(cur.lastrowid)

            for idx, rec in enumerate(records):
                c_cur = conn.execute(
                    """
                    INSERT INTO chunks(
                        doc_id, chunk_idx, tier, subtopic, modality, wave,
                        section, content, char_len, content_hash, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        idx,
                        norm_tier,
                        norm_sub,
                        norm_mod,
                        wave,
                        rec.section,
                        rec.content,
                        len(rec.content),
                        rec.content_hash,
                        json.dumps(rec.metadata, ensure_ascii=False),
                    ),
                )
                cid = int(c_cur.lastrowid)
                toks = token_rows[idx]
                conn.execute("INSERT INTO chunks_fts(rowid, tokens) VALUES(?, ?)", (cid, toks))

            if run_id:
                runs.attach(conn, s, item, doc_id, False)
            conn.execute("INSERT OR REPLACE INTO meta VALUES('revision',?)", (uuid.uuid4().hex,))
            if pdf_stats:
                conn.execute(
                    "INSERT OR REPLACE INTO meta VALUES(?,?)",
                    (f"extraction:{doc_id}", json.dumps(pdf_stats)),
                )
            conn.commit()
        stats = dict(
            newly_embedded=0,
            total_vectors=None,
            embed_mode="fts-only" if skip_embed else "embedding_pending",
        )
        if not skip_embed and not (defer_embed or run_id):
            stats.update(self.backfill(doc_ids=[doc_id]))
        return {
            "ok": True,
            "status": "ingested",
            "doc_id": doc_id,
            "title": title,
            "url": url,
            "tier": norm_tier,
            "role": norm_role,
            "exemplar": bool(is_exemplar),
            "subtopic": norm_sub,
            "modality": norm_mod,
            "wave": wave,
            "chars": len(full_text),
            "chunks": len(records),
            **stats,
            "raw_path": str(raw_file),
            "pdf_stats": pdf_stats or None,
            "citation_hints": {k: v for k, v in hints.items() if v},
        }

    def _load_vectors(self):
        if not self.vectors_path.is_file() or not self.chunk_ids_path.is_file():
            return None, None
        try:
            with self.reader() as db:
                manifest = self.root / "vectors.json"
                m = None
                rev = db.execute("SELECT value FROM meta WHERE key='revision'").fetchone()
                if manifest.is_file():
                    m = json.loads(manifest.read_text())
                    if (m.get("model"), m.get("dim"), m.get("revision")) != (
                        EMBED_MODEL,
                        EMBED_DIM,
                        rev[0] if rev else "",
                    ):
                        return None, None
                elif (
                    rev or db.execute("SELECT DISTINCT model,dim FROM embedding_cache").fetchall() == []
                ):
                    return None, None
                vec = np.load(self.vectors_path, mmap_mode="r", allow_pickle=False)
                ids = np.load(self.chunk_ids_path, mmap_mode="r", allow_pickle=False)
                if not len(ids) or vec.shape != (len(ids), EMBED_DIM) or ids.ndim != 1:
                    return None, None
                if not manifest.is_file():
                    actual = [
                        r[0]
                        for r in db.execute(
                            """SELECT c.chunk_id FROM chunks c JOIN embedding_cache e
                        USING(content_hash) WHERE e.model=? AND e.dim=? ORDER BY c.chunk_id""",
                            (EMBED_MODEL, EMBED_DIM),
                        )
                    ]
                    if not np.array_equal(ids, actual):
                        return None, None
                if manifest.is_file() and json.loads(manifest.read_text()) != m:
                    return None, None
                return vec, ids
        except (OSError, ValueError, TimeoutError, sqlite3.Error):
            return None, None

    def search(
        self,
        query: str,
        *,
        top_k: int = 12,
        subtopic: str = "",
        min_tier: str = "",
        modality: str = "",
        wave: int | None = None,
        max_chars_per_chunk: int = 1200,
        run_id: str = "",
        role: str = "",
        per_doc: int = 2,
        offline: bool = False,
    ) -> dict[str, Any]:
        """Hybrid Dense + FTS5 BM25 RRF retrieval with authority/subtopic/modality filters."""
        with self.reader() as conn:
            # Determine eligible chunk IDs under filters
            where = []
            params = []
            join = " JOIN documents d ON d.doc_id=c.doc_id "
            fields = {r[1] for r in conn.execute("PRAGMA table_info(documents)")}
            role_col = "d.source_role" if "source_role" in fields else "'unknown'"
            sub_col = "c.subtopic"
            wave_col = "c.wave"
            if run_id:
                join += " JOIN run_documents rd ON rd.doc_id=c.doc_id "
                where.append("rd.run_id=?")
                params.append(run_id)
                role_col = "rd.role"
                sub_col = "rd.subtopic"
                wave_col = "rd.wave"
            if role:
                where.append(f"{role_col}=?")
                params.append(role)
            if subtopic:
                where.append(f"{sub_col} = ?")
                params.append(subtopic.strip())
            if min_tier:
                mt = normalize_tier(min_tier)
                allowed = [t for t, v in TIER_ORDER.items() if v >= TIER_ORDER[mt]]
                where.append(f"c.tier IN ({','.join('?' for _ in allowed)})")
                params.extend(allowed)
            if modality:
                where.append("c.modality = ?")
                params.append(normalize_modality(modality))
            if wave is not None:
                where.append(f"{wave_col} = ?")
                params.append(int(wave))

            filter_sql = (" WHERE " + " AND ".join(where)) if where else ""
            eligible_rows = conn.execute(
                f"SELECT c.chunk_id FROM chunks c{join}{filter_sql}", params
            ).fetchall()
            eligible_set = {int(r["chunk_id"]) for r in eligible_rows}
            if not eligible_set:
                return {"ok": True, "query": query, "mode": "empty", "count": 0, "results": []}

            rrf_scores: dict[int, float] = {}
            dense_used = False
            embed_err: str | None = None

            # 1. Dense search
            vecs, cids = (None, None) if offline else self._load_vectors()
            if vecs is not None and cids is not None:
                q_vecs, embed_err = embed_texts([query])
                if q_vecs and not embed_err and q_vecs[0].shape[0] == vecs.shape[1]:
                    dense_used = True
                    sims = np.concatenate(
                        [
                            vecs[i : i + 2048].astype(np.float32) @ q_vecs[0]
                            for i in range(0, len(cids), 2048)
                        ]
                    )
                    # Mask non-eligible chunks
                    if eligible_set:
                        mask = np.array([int(cid) in eligible_set for cid in cids], dtype=bool)
                        sims = np.where(mask, sims, -2.0)
                    k = min(DENSE_TOP_K, len(cids))
                    top_idx = np.argpartition(-sims, k - 1)[:k]
                    top_idx = top_idx[np.argsort(-sims[top_idx])]
                    rank = 1
                    for idx in top_idx:
                        if sims[idx] <= -1.5:
                            continue
                        cid = int(cids[idx])
                        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + DENSE_WEIGHT / (RRF_K + rank)
                        rank += 1

            # 2. FTS5 BM25 search
            fts_error = None
            fts_q = build_fts_query(query)
            if fts_q:
                try:
                    extra = " AND " + " AND ".join(where) if where else ""
                    bm25_rows = conn.execute(
                        f"""SELECT c.chunk_id,bm25(chunks_fts) AS score
                        FROM chunks_fts JOIN chunks c ON c.chunk_id=chunks_fts.rowid {join}
                        WHERE chunks_fts MATCH ? {extra} ORDER BY score LIMIT ?""",
                        [fts_q, *params, BM25_TOP_K],
                    ).fetchall()
                    for rank, r in enumerate(bm25_rows, 1):
                        cid = int(r[0])
                        rrf_scores[cid] = rrf_scores.get(cid, 0) + BM25_WEIGHT / (RRF_K + rank)
                except sqlite3.DatabaseError:
                    fts_error = "repair_fts_required"
                    if not dense_used:
                        return dict(
                            ok=False,
                            query=query,
                            mode="unavailable",
                            error=fts_error,
                            count=0,
                            results=[],
                        )
            if not rrf_scores:
                return {
                    "ok": True,
                    "query": query,
                    "mode": "dense+fts" if dense_used else "fts-only",
                    "count": 0,
                    "results": [],
                }

            cand_ids = list(rrf_scores.keys())
            qmarks = ",".join("?" for _ in cand_ids)
            rows = conn.execute(
                f"""
                SELECT c.chunk_id,c.doc_id,c.chunk_idx,c.tier,{sub_col} AS subtopic,c.modality,
                       {wave_col} AS wave,c.section,c.content,c.metadata_json,{role_col} AS role,
                       d.title,d.url,d.author,d.raw_path FROM chunks c {join}
                       WHERE c.chunk_id IN ({qmarks}) {"AND rd.run_id=?" if run_id else ""}
                """,
                cand_ids + ([run_id] if run_id else []),
            ).fetchall()

            idents = extract_identifiers(query)
            scored = []
            for r in rows:
                cid = int(r["chunk_id"])
                score = rrf_scores[cid]
                low_text = r["content"].lower()
                if idents:
                    hits = sum(1 for tok in idents if tok in low_text)
                    score += min(hits, 4) * EXACT_IDENT_BOOST
                score += TIER_ORDER.get(r["tier"], 1) * TIER_TIEBREAK_BOOST
                scored.append((score, r))

            scored.sort(key=lambda x: -x[0])
            out = []
            used = {}
            for score, r in scored:
                if len(out) >= top_k:
                    break
                if per_doc > 0 and used.get(r["doc_id"], 0) >= per_doc:
                    continue
                used[r["doc_id"]] = used.get(r["doc_id"], 0) + 1
                content = r["content"]
                if max_chars_per_chunk > 0 and len(content) > max_chars_per_chunk:
                    content = content[:max_chars_per_chunk] + "..."
                out.append(
                    {
                        "chunk_id": int(r["chunk_id"]),
                        "doc_id": int(r["doc_id"]),
                        "chunk_idx": int(r["chunk_idx"]),
                        "score": round(score, 6),
                        "role": r["role"],
                        "tier": r["tier"],
                        "subtopic": r["subtopic"],
                        "modality": r["modality"],
                        "wave": int(r["wave"]),
                        "title": r["title"],
                        "url": r["url"],
                        "author": r["author"],
                        "section": r["section"],
                        "metadata": json.loads(r["metadata_json"] or "{}"),
                        "content": content,
                    }
                )

        return {
            "ok": True,
            "query": query,
            "mode": ("dense-only" if fts_error else "dense+fts") if dense_used else "fts-only",
            "degraded": fts_error or embed_err,
            "count": len(out),
            "results": out,
        }

    def get_context(self, chunk_id: int, window: int = 2) -> dict[str, Any]:
        """Return target chunk plus +-window adjacent chunks from the same document."""
        with self.reader() as conn:
            anchor = conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.chunk_idx, d.title, d.url, d.tier, d.subtopic, d.modality, d.raw_path
                FROM chunks c
                JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.chunk_id = ?
                """,
                (chunk_id,),
            ).fetchone()
            if not anchor:
                return {"ok": False, "error": f"chunk_id {chunk_id} not found"}
            lo = max(0, int(anchor["chunk_idx"]) - window)
            hi = int(anchor["chunk_idx"]) + window
            neighbors = conn.execute(
                """
                SELECT chunk_id, chunk_idx, section, content, metadata_json
                FROM chunks
                WHERE doc_id = ? AND chunk_idx BETWEEN ? AND ?
                ORDER BY chunk_idx ASC
                """,
                (anchor["doc_id"], lo, hi),
            ).fetchall()

        return {
            "ok": True,
            "anchor_chunk_id": int(anchor["chunk_id"]),
            "doc_id": int(anchor["doc_id"]),
            "title": anchor["title"],
            "url": anchor["url"],
            "tier": anchor["tier"],
            "subtopic": anchor["subtopic"],
            "modality": anchor["modality"],
            "raw_path": anchor["raw_path"],
            "chunks": [
                {
                    "chunk_id": int(n["chunk_id"]),
                    "chunk_idx": int(n["chunk_idx"]),
                    "is_anchor": int(n["chunk_id"]) == chunk_id,
                    "section": n["section"],
                    "metadata": json.loads(n["metadata_json"] or "{}"),
                    "content": n["content"],
                }
                for n in neighbors
            ],
        }

    def list_exemplars(self) -> list[dict[str, Any]]:
        """Return all documents marked as writing exemplars in this topic."""
        with self.reader() as conn:
            fields = {r[1] for r in conn.execute("PRAGMA table_info(documents)")}
            if "is_exemplar" not in fields:
                return []
            rows = conn.execute(
                f"""
                SELECT doc_id, title, url, tier, {_role_columns(fields)}, subtopic, modality, author, raw_path, char_len
                FROM documents
                WHERE is_exemplar = 1
                ORDER BY doc_id DESC
                """
            ).fetchall()
        return [
            {
                "doc_id": int(r["doc_id"]),
                "title": r["title"],
                "url": r["url"],
                "tier": r["tier"],
                "role": r["source_role"],
                "subtopic": r["subtopic"],
                "modality": r["modality"],
                "author": r["author"],
                "raw_path": r["raw_path"],
                "char_len": int(r["char_len"]),
            }
            for r in rows
        ]

    def get_document_by_id(self, doc_id: int) -> dict[str, Any] | None:
        with self.reader() as conn:
            fields = {r[1] for r in conn.execute("PRAGMA table_info(documents)")}
            r = conn.execute(
                f"SELECT doc_id, title, url, tier, {_role_columns(fields)}, subtopic, modality, author, raw_path, char_len FROM documents WHERE doc_id = ?",
                (int(doc_id),),
            ).fetchone()
        return dict(r) if r else None

    def compute_wave_novelty(
        self,
        wave: int,
        *,
        high_threshold: float = DEFAULT_NOVELTY_HIGH_THRESHOLD,
        redundant_sim: float = DEFAULT_REDUNDANT_SIM_THRESHOLD,
        top_n: int = 10,
        run_id: str = "",
    ) -> dict[str, Any]:
        """Quantify marginal information gain (semantic novelty) of Wave k vs Waves < k."""
        with self.reader() as conn:
            if run_id:
                state = runs.read(conn, run_id)
                base = """SELECT c.chunk_id,c.doc_id,r.subtopic,c.tier,c.modality,c.section,c.content,d.title,d.url
                       FROM chunks c JOIN documents d USING(doc_id) JOIN run_documents r ON r.doc_id=c.doc_id
                       WHERE r.run_id=? AND r.wave """
                params = (run_id, wave)
            else:
                base = """SELECT c.chunk_id,c.doc_id,c.subtopic,c.tier,c.modality,c.section,c.content,d.title,d.url
                       FROM chunks c JOIN documents d USING(doc_id) WHERE c.wave """
                params = (wave,)
            wave_rows = conn.execute(base + "=? ORDER BY c.chunk_id", params).fetchall()
            prev_rows = conn.execute(base + "<? ORDER BY c.chunk_id", params).fetchall()

        if not wave_rows:
            return {"ok": False, "error": f"No chunks found for wave {wave}"}

        wave_map = {int(r["chunk_id"]): r for r in wave_rows}
        if not prev_rows:
            # Baseline wave (Wave 0): all information is novel by definition
            per_sub: dict[str, int] = {}
            for r in wave_rows:
                per_sub[r["subtopic"]] = per_sub.get(r["subtopic"], 0) + 1
            return {
                "ok": True,
                "wave": wave,
                "baseline_wave": True,
                "mode": "baseline",
                "new_chunks": len(wave_rows),
                "prev_chunks": 0,
                "mean_novelty": 1.0,
                "median_novelty": 1.0,
                "high_novelty_ratio": 1.0,
                "redundant_ratio": 0.0,
                "per_subtopic_counts": per_sub,
                "converged_hint": False,
                "reason": "Baseline wave (Wave 0) builds the initial map; continue to Wave 1.",
                "top_novel_chunks": [
                    {
                        "chunk_id": int(r["chunk_id"]),
                        "novelty": 1.0,
                        "tier": r["tier"],
                        "subtopic": r["subtopic"],
                        "title": r["title"],
                        "url": r["url"],
                        "snippet": r["content"][:280],
                    }
                    for r in wave_rows[:top_n]
                ],
            }

        vecs, cids = self._load_vectors()
        novelty_scores: dict[int, float] = {}
        max_sims: dict[int, float] = {}
        mode = "dense-cosine"

        if vecs is not None and cids is not None:
            id_to_idx = {int(cid): i for i, cid in enumerate(cids)}
            new_indices = [id_to_idx[cid] for cid in wave_map if cid in id_to_idx]
            new_cids = [cid for cid in wave_map if cid in id_to_idx]
            prev_indices = [
                id_to_idx[int(r["chunk_id"])] for r in prev_rows if int(r["chunk_id"]) in id_to_idx
            ]

            if new_indices and prev_indices:
                max_sim_arr = np.full(len(new_indices), -1.0, dtype=np.float32)
                for start in range(0, len(new_indices), 256):
                    if run_id and time.time() >= state["deadline"]:
                        return dict(ok=False, mode="deadline")
                    mat = vecs[new_indices[start : start + 256]].astype(np.float32)
                    res = max_sim_arr[start : start + len(mat)]
                    for j in range(0, len(prev_indices), 1024):
                        ref = vecs[prev_indices[j : j + 1024]].astype(np.float32)
                        np.maximum(res, (mat @ ref.T).max(axis=1), out=res)
                for cid, ms in zip(new_cids, max_sim_arr):
                    ms_f = float(np.clip(ms, -1.0, 1.0))
                    max_sims[cid] = ms_f
                    novelty_scores[cid] = max(0.0, 1.0 - ms_f)

        coverage = len(novelty_scores) / len(wave_rows)
        prior_coverage = (
            len(prev_indices) / len(prev_rows) if vecs is not None and cids is not None else 0.0
        )
        if not novelty_scores:
            # Exact overlap is a bounded offline indicator, never apply cosine thresholds to it.
            mode = "offline-exact-overlap"
            seen = {r["content"] for r in prev_rows}
            for cid, r in wave_map.items():
                max_sims[cid] = float(r["content"] in seen)
                novelty_scores[cid] = 1.0 - max_sims[cid]
        reliable = min(coverage, prior_coverage) >= 0.95 and mode == "dense-cosine"
        arr = np.array(list(novelty_scores.values()), dtype=np.float32)
        sim_arr = np.array(list(max_sims.values()), dtype=np.float32)
        cells = {}
        for cid, value in novelty_scores.items():
            r = wave_map[cid]
            cells.setdefault(r["subtopic"], {}).setdefault(r["doc_id"], []).append(value)

        def average(fn):
            return float(
                np.mean([np.mean([fn(np.asarray(v)) for v in docs.values()]) for docs in cells.values()])
            )

        mean_nov = average(np.mean)
        med_nov = float(np.median(arr))
        high_ratio = average(lambda a: np.mean(a >= high_threshold))
        redundant_ratio = float((sim_arr >= redundant_sim).mean())

        # Per-subtopic breakdown
        sub_buckets: dict[str, list[float]] = {}
        for cid, nov in novelty_scores.items():
            st = wave_map[cid]["subtopic"]
            sub_buckets.setdefault(st, []).append(nov)
        per_sub_novelty = {
            st: {
                "chunks": len(vals),
                "mean_novelty": round(float(np.mean(vals)), 4),
                "high_novelty_ratio": round(float(np.mean([v >= high_threshold for v in vals])), 4),
            }
            for st, vals in sorted(sub_buckets.items())
        }

        ranked = sorted(novelty_scores.items(), key=lambda x: -x[1])[:top_n]
        top_chunks = []
        for cid, nov in ranked:
            r = wave_map[cid]
            top_chunks.append(
                {
                    "chunk_id": cid,
                    "novelty": round(nov, 4),
                    "max_sim_to_prev": round(max_sims[cid], 4),
                    "tier": r["tier"],
                    "subtopic": r["subtopic"],
                    "modality": r["modality"],
                    "title": r["title"],
                    "url": r["url"],
                    "section": r["section"],
                    "snippet": r["content"][:320],
                }
            )

        # Read prior wave novelty curve from frontier.json for relative decay & plateau detection
        frontier = state if run_id else self.load_frontier()
        prior = {
            w["wave"]: float(w["mean_novelty"])
            for w in frontier.get("waves", [])
            if w.get("mode") == "dense-cosine"
            and (w.get("coverage") or 0) >= 0.95
            and isinstance(w.get("mean_novelty"), (int, float))
            and 0 < w["wave"] < wave
        }
        w1_mean = prior.get(1)
        prev_mean = prior.get(wave - 1)
        rel_drop_from_w1 = (w1_mean - mean_nov) / w1_mean if w1_mean else None
        step_delta = prev_mean - mean_nov if prev_mean is not None else None
        if run_id:
            with self.reader() as conn:
                view = runs.status(conn, state)
            gaps = {"missing_subtopics": view["missing_subtopics"], "thin_subtopics": []}
            coverage_ok = not (view["missing_subtopics"] or view["missing"] or view["unverified"])
        else:
            gaps = self.compute_gaps()
            coverage_ok = bool(frontier.get("subtopics")) and not (
                gaps["missing_subtopics"] or gaps["thin_subtopics"]
            )
        low_mean = reliable and mean_nov < DEFAULT_CONVERGE_MEAN_NOVELTY
        low_high_ratio = reliable and high_ratio < 0.30
        rel_decayed = (
            reliable and rel_drop_from_w1 is not None and rel_drop_from_w1 >= DEFAULT_CONVERGE_REL_DROP
        )
        plateaued = (
            reliable and step_delta is not None and abs(step_delta) < DEFAULT_CONVERGE_PLATEAU_DELTA
        )
        rising = step_delta is not None and step_delta <= -DEFAULT_CONVERGE_PLATEAU_DELTA
        low_gain = bool(
            not rising
            and (low_mean or low_high_ratio or rel_decayed or (plateaued and mean_nov < high_threshold))
        )
        converged = bool(low_gain and coverage_ok)
        reasons = []
        if low_mean:
            reasons.append(
                f"Mean novelty below calibrated bge-m3 threshold ({mean_nov:.3f} < {DEFAULT_CONVERGE_MEAN_NOVELTY})"
            )
        if low_high_ratio:
            reasons.append(f"High-novelty chunk ratio low ({high_ratio:.1%} < 30% @ {high_threshold})")
        if rel_decayed and rel_drop_from_w1 is not None:
            reasons.append(
                f"Relative novelty dropped {rel_drop_from_w1:.1%} from Wave 1 ({w1_mean:.3f} -> {mean_nov:.3f})"
            )
        if plateaued and step_delta is not None:
            reasons.append(
                f"Novelty plateaued vs previous wave (prev={prev_mean:.3f} -> cur={mean_nov:.3f}, delta={step_delta:+.4f})"
            )
        if not reliable:
            reasons.append("Insufficient dense coverage. No semantic stop.")
        elif not low_gain:
            reasons.append(
                f"Still gaining meaningful new semantics (mean={mean_nov:.3f}, high_ratio={high_ratio:.1%})"
            )
        if gaps["missing_subtopics"]:
            reasons.append(f"Declared subtopics still missing docs: {gaps['missing_subtopics']}")
        if gaps["thin_subtopics"]:
            reasons.append(f"Subtopics still thin (<1 doc or <2 chunks): {gaps['thin_subtopics']}")

        return {
            "ok": True,
            "wave": wave,
            "baseline_wave": False,
            "mode": mode,
            "new_chunks": len(wave_rows),
            "scored_chunks": len(novelty_scores),
            "coverage": round(min(coverage, prior_coverage), 4),
            "low_gain": low_gain,
            "aggregation": "equal-subtopic/document",
            "chunk_mean": round(float(arr.mean()), 4),
            "prev_chunks": len(prev_rows),
            "mean_novelty": round(mean_nov, 4),
            "median_novelty": round(med_nov, 4),
            "w1_mean_novelty": round(w1_mean, 4) if w1_mean is not None else None,
            "prev_wave_mean_novelty": round(prev_mean, 4) if prev_mean is not None else None,
            "relative_drop_from_w1": round(rel_drop_from_w1, 4)
            if rel_drop_from_w1 is not None
            else None,
            "step_delta": round(step_delta, 4) if step_delta is not None else None,
            "high_novelty_threshold": high_threshold,
            "high_novelty_ratio": round(high_ratio, 4),
            "redundant_ratio": round(redundant_ratio, 4),
            "per_subtopic_novelty": per_sub_novelty,
            "converged_hint": converged,
            "reasons": reasons,
            "top_novel_chunks": top_chunks,
        }

    def compute_gaps(self) -> dict[str, Any]:
        """Inspect subtopic x role x modality coverage and flag blind spots (no rigid paper quota)."""
        frontier = self.load_frontier()
        declared_subs = [str(s) for s in (frontier.get("subtopics") or []) if str(s).strip()]

        with self.reader() as conn:
            fields = {r[1] for r in conn.execute("PRAGMA table_info(documents)")}
            cols = _role_columns(fields)
            docs = conn.execute(
                f"""
                SELECT doc_id, title, url, tier, {cols}, subtopic,
                       modality, wave, chunk_count, char_len, citation_hints_json
                FROM documents
                """
            ).fetchall()

        total_docs = len(docs)
        total_chunks = sum(int(d["chunk_count"]) for d in docs)
        total_chars = sum(int(d["char_len"]) for d in docs)

        by_tier: dict[str, int] = {"S": 0, "A": 0, "B": 0, "C": 0}
        by_role: dict[str, int] = {"root": 0, "branch": 0, "primary_check": 0}
        by_modality: dict[str, int] = {}
        by_wave: dict[str, int] = {}
        sub_matrix: dict[str, dict[str, Any]] = {}
        exemplar_docs: list[dict[str, Any]] = []
        agg_citations: dict[str, list[str]] = {
            "arxiv": [],
            "doi": [],
            "standards_appnotes": [],
            "github_repos": [],
        }

        for d in docs:
            t = d["tier"]
            role = d["source_role"] or "branch"
            m = d["modality"]
            st = d["subtopic"]
            w = str(d["wave"])
            by_tier[t] = by_tier.get(t, 0) + 1
            by_role[role] = by_role.get(role, 0) + 1
            by_modality[m] = by_modality.get(m, 0) + 1
            by_wave[w] = by_wave.get(w, 0) + 1
            if int(d["is_exemplar"] or 0) == 1:
                exemplar_docs.append(
                    {"doc_id": int(d["doc_id"]), "title": d["title"], "url": d["url"], "subtopic": st}
                )

            cell = sub_matrix.setdefault(
                st,
                {
                    "docs": 0,
                    "chunks": 0,
                    "S": 0,
                    "A": 0,
                    "B": 0,
                    "C": 0,
                    "root": 0,
                    "branch": 0,
                    "primary_check": 0,
                    "modalities": set(),
                },
            )
            cell["docs"] += 1
            cell["chunks"] += int(d["chunk_count"])
            cell[t] = cell.get(t, 0) + 1
            cell[role] = cell.get(role, 0) + 1
            cell["modalities"].add(m)

            try:
                ch = json.loads(d["citation_hints_json"] or "{}")
                for k in agg_citations:
                    for val in ch.get(k) or []:
                        if val not in agg_citations[k] and len(agg_citations[k]) < 20:
                            agg_citations[k].append(val)
            except Exception:
                pass

        for st, cell in sub_matrix.items():
            cell["modalities"] = sorted(cell["modalities"])

        missing_subtopics = [s for s in declared_subs if s not in sub_matrix]
        thin_subtopics = [
            st for st, cell in sorted(sub_matrix.items()) if (cell["docs"] < 1) or (cell["chunks"] < 2)
        ]

        sa_docs = by_tier["S"] + by_tier["A"]
        sa_ratio = (sa_docs / total_docs) if total_docs else 0.0

        return {
            "ok": True,
            "topic": self.slug,
            "total_docs": total_docs,
            "total_chunks": total_chunks,
            "total_chars": total_chars,
            "by_role": by_role,
            "by_tier": by_tier,
            "sa_doc_ratio": round(sa_ratio, 4),
            "by_modality": by_modality,
            "active_modalities": len(by_modality),
            "by_wave": by_wave,
            "exemplar_docs": exemplar_docs,
            "subtopic_matrix": sub_matrix,
            "missing_subtopics": missing_subtopics,
            "thin_subtopics": thin_subtopics,
            "snowball_citation_hints": {k: v for k, v in agg_citations.items() if v},
        }
