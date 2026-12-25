"""Bounded evidence packs and offline publication checks."""

import json
import re
import shutil
import subprocess
from pathlib import Path
from run_state import session, canonical
from maintenance import atomic

LENGTHS = {
    "quick": (1500, 3500),
    "explorer": (8000, 15000),
    "practitioner": (12000, 22000),
    "deep": (20000, 35000),
}


def pack(store, rid, params):
    state = session(store, "status", rid, {})
    docs = state["documents"]
    result = []
    questions = state["missing"] + state["unverified"]
    # Each document contributes an anchor even if a long source dominates the global rankings.
    query = " ".join(questions[:4] or state["questions"][:3])
    import time

    hybrid = bool(params.get("hybrid")) and not state["stop"] and state["deadline"] - time.time() > 35
    hits = (
        store.search(query, run_id=rid, top_k=32, per_doc=2, offline=not hybrid)
        if docs and query
        else {}
    )
    by_doc = {}
    for h in hits.get("results", []):
        by_doc.setdefault(h["doc_id"], []).append(h["chunk_id"])
    with store.reader() as db:
        for d in docs:
            did = d["doc_id"]
            ids = by_doc.get(did, [])
            ids.extend(
                i[0]
                for i in db.execute(
                    "SELECT chunk_id FROM chunks WHERE doc_id=? ORDER BY chunk_idx LIMIT 1", (did,)
                )
            )
            refs = db.execute(
                "SELECT citation_hints_json FROM documents WHERE doc_id=?", (did,)
            ).fetchone()
            extraction = db.execute(
                "SELECT value FROM meta WHERE key=?", ("extraction:" + str(did),)
            ).fetchone()
            item = {
                k: d[k]
                for k in (
                    "doc_id",
                    "url",
                    "role",
                    "subtopic",
                    "parent_doc_id",
                    "title",
                    "author",
                    "wave",
                    "why",
                )
            }
            item["extraction"] = json.loads(extraction[0]) if extraction else {"partial": None}
            item["links"] = json.loads(refs[0]).get("outbound", [])[:4]
            item["evidence"] = []
            for cid in list(dict.fromkeys(ids))[:2]:
                r = db.execute(
                    "SELECT section,content,metadata_json FROM chunks WHERE chunk_id=?", (cid,)
                ).fetchone()
                item["evidence"].append(
                    dict(id=cid, section=r[0][:140], text=r[1][:550], anchor=json.loads(r[2]))
                )
            result.append(item)
    path = Path(state["dir"]) / "evidence.json"
    atomic(path, json.dumps(result, ensure_ascii=False, indent=2))
    return dict(
        ok=True,
        path=str(path),
        count=len(result),
        retrieval=hits.get("mode"),
        recent=[x for x in result if x["wave"] == state["wave"]],
    )


def check_diagrams(diagrams):
    if not diagrams:
        return []
    node = shutil.which("node")
    if not node:
        return ["parser_unavailable"]
    try:
        r = subprocess.run(
            [node, str(Path(__file__).with_name("visual") / "check.mjs")],
            input=json.dumps(diagrams),
            text=True,
            capture_output=True,
            timeout=25,
        )
        return json.loads(r.stdout) if not r.returncode else ["parser_unavailable"]
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return ["parser_unavailable"]


def audit(store, rid, path):
    s = session(store, "status", rid, {})
    text = path.read_text(encoding="utf-8")
    errors = []
    if not text.strip() or not re.search(r"(?m)^#\s+\S", text):
        errors.append("missing_title")
    if any(x not in text for x in ("资料导航", "证据审计")):
        errors.append("missing_navigation_or_audit")
    sources = {canonical(d["url"]) for d in s["documents"]}
    links = re.findall(r"\]\((https?://[^\s)]+)\)", text)
    if not links:
        errors.append("missing_sources")
    unknown = sum(1 for u in links if not canonical(u) or canonical(u) not in sources)
    if unknown:
        errors.append("unknown_source")
    if re.search(
        r"(?i)vertexaisearch|api\.zhihu\.com|javascript:|<script|(?:cookie|authorization|api[_-]?key)\s*[:=]",
        text,
    ):
        errors.append("unsafe_content")
    if len(re.findall(r"(?m)^ *\x60{3}", text)) % 2:
        errors.append("fence")
    diagrams = re.findall(r"(?ms)^[ \t]*\x60{3}mermaid[ \t]*\n(.*?)^[ \t]*\x60{3}", text)
    bad = check_diagrams(diagrams)
    if bad:
        errors.append("mermaid")
    body = re.split(r"(?m)^#{1,4}\s+.*?(?:资料导航|证据审计)", text)[0]
    prose = re.sub(r"(?s)\x60{3}.*?\x60{3}|https?://[^\s)\]]+", "", body)
    units = len(re.findall(r"[\u3400-\u9fff]|[a-zA-Z0-9]+(?:[.-][a-zA-Z0-9]+)*", prose))
    lo, hi = s.get("length") or LENGTHS[s["mode"]]
    if not lo <= units <= hi:
        errors.append("length")
    if hi >= 1000 and s["mode"] != "quick" and not diagrams and not re.search(r"(?m)^\|.*\|\s*$", body):
        errors.append("missing_visual")
    if s["stop"] not in text:
        errors.append("missing_stop_reason")
    return dict(
        ok=not errors,
        errors=errors,
        body_units=units,
        target=[lo, hi],
        links=len(links),
        unknown=unknown,
        diagrams=len(diagrams),
        bad_diagrams=bad,
    )
