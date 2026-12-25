"""Run-scoped source graph, resource counters, and decisions. All mutations use BEGIN IMMEDIATE."""

import json
import math
import time
import uuid
import re
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
from maintenance import atomic
from config import EMBED_BATCH_SIZE

# These limits govern effort, never source genres. A caller can tighten them.
MODES = {
    "quick": (8, 1, 240, 100000, 200, 6, 1),
    "explorer": (20, 2, 600, 420000, 800, 12, 2),
    "practitioner": (32, 3, 1080, 900000, 1600, 20, 3),
    "deep": (48, 4, 1800, 1800000, 3200, 32, 3),
}

DDL = """
CREATE TABLE IF NOT EXISTS research_runs(
 run_id TEXT PRIMARY KEY, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS run_documents(
 run_id TEXT NOT NULL, doc_id INTEGER NOT NULL, wave INTEGER NOT NULL,
 role TEXT NOT NULL, subtopic TEXT NOT NULL, reused INTEGER NOT NULL,
 parent_doc_id INTEGER, why TEXT, url TEXT NOT NULL,
 PRIMARY KEY(run_id,doc_id), UNIQUE(run_id,url));
CREATE TABLE IF NOT EXISTS claim_evidence(
 run_id TEXT, question TEXT, claim TEXT, origin INTEGER, evidence INTEGER,
 anchor INTEGER, verdict TEXT, conditions TEXT,
 UNIQUE(run_id,question,claim,origin,evidence,anchor));
"""


def canonical(url):
    try:
        u = urlsplit(url.strip())
    except (ValueError, AttributeError):
        return ""
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password:
        return ""
    query = [
        (k, v)
        for k, v in parse_qsl(u.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in ("fbclid", "gclid", "spm")
    ]
    if any(
        re.search(r"(?i)(token|api.?key|authorization|cookie|signature|password|^sig$)", k)
        for k, v in query
    ):
        return ""
    return urlunsplit((u.scheme, u.netloc.lower(), u.path or "/", urlencode(query), ""))


def read(db, rid):
    row = db.execute("SELECT state FROM research_runs WHERE run_id=?", (rid,)).fetchone()
    if not row:
        raise ValueError("unknown run")
    return json.loads(row[0])


def save(db, s):
    db.execute(
        "INSERT OR REPLACE INTO research_runs VALUES(?,?)",
        (s["run_id"], json.dumps(s, ensure_ascii=False)),
    )


def members(db, rid):
    return [
        dict(row)
        for row in db.execute(
            """SELECT r.*,d.title,d.tier,d.modality,d.is_exemplar,d.raw_path,
                        d.char_len,d.chunk_count,d.author FROM run_documents r JOIN documents d USING(doc_id)
                        WHERE run_id=? ORDER BY r.wave,r.doc_id""",
            (rid,),
        )
    ]


def remaining(s):
    return {k: v - s["used"][k] for k, v in s["limits"].items()}


def guard(s, wave):
    if s["stop"] or int(wave) != s["wave"] or int(wave) > s["max_waves"]:
        raise ValueError("closed wave")
    if time.time() >= s["deadline"]:
        raise TimeoutError("deadline")


def start(store, p):
    mode = p.get("mode", "explorer")
    docs, waves, seconds, chars, chunks, searches, width = MODES[mode]

    def limit(name, ceiling):
        v = int(p.get(name, ceiling))
        if v <= 0:
            raise ValueError(name)
        return min(v, ceiling)

    limits = {
        "docs": limit("max_docs", docs),
        "chars": limit("max_chars", chars),
        "chunks": limit("max_chunks", chunks),
        "searches": limit("max_searches", searches),
        "fetches": limit("max_fetches", docs * 2),
        "batches": limit("max_batches", math.ceil(chunks / EMBED_BATCH_SIZE) + docs),
        "x_search": 2,
        "x_thread": 2,
    }
    rid = uuid.uuid4().hex
    cap = limit("max_waves", waves)
    goal = str(p["goal"]).strip()
    if not goal:
        raise ValueError("empty goal")
    s = dict(
        run_id=rid,
        topic=store.slug,
        mode=mode,
        goal=goal,
        limits=limits,
        used=dict.fromkeys(limits, 0),
        wave=0,
        max_waves=cap,
        min_waves=min(limit("min_waves", 2 if waves > 2 else 1), cap),
        deadline=time.time() + limit("seconds", seconds),
        width=width,
        stop="",
        waves=[],
        subtopics=[],
        questions=[],
        answers={},
        checks=[],
        roots=[],
        leads=[],
        seen=[],
        pending={},
        limitations=[],
        last_x=0,
    )
    s["length"] = [int(n) for n in p.get("length", [])]
    if s["length"] and (len(s["length"]) != 2 or not 1 <= s["length"][0] <= s["length"][1] <= 35000):
        raise ValueError("invalid length range")
    path = store.root / "runs" / rid
    path.mkdir(parents=True)
    s["dir"] = str(path)
    with store.connect() as db:
        save(db, s)
    return {"ok": True, **s}


def charge(db, rid, wave, url, nchars, nchunks, batches, role, subtopic):
    s = read(db, rid)
    guard(s, wave)
    u = canonical(url)
    item = s["pending"].get(u)
    if not item or item["role"] != role or item["subtopic"] != subtopic:
        raise ValueError("unreserved source")
    allot = {"docs": 1, "chars": nchars, "chunks": nchunks, "batches": batches}
    if any(v > remaining(s)[k] for k, v in allot.items()):
        raise OverflowError("budget_rejected")
    for k, v in allot.items():
        s["used"][k] += v
    return s, item


def attach(db, s, item, doc_id, reused):
    u = canonical(item["url"])
    db.execute(
        "INSERT INTO run_documents VALUES(?,?,?,?,?,?,?,?,?)",
        (
            s["run_id"],
            doc_id,
            s["wave"],
            item["role"],
            item["subtopic"],
            int(reused),
            item.get("parent_doc_id") or None,
            item["why"][:500],
            u,
        ),
    )
    if item["role"] == "root":
        s["roots"].append(doc_id)
    s["pending"].pop(u, None)
    save(db, s)


def bind(db, rid, p):
    s = read(db, rid)
    if s["stop"]:
        raise ValueError("closed run")
    for claim in p.get("new_checks", [])[:8]:
        claim = claim.strip()[:350]
        if claim and claim not in s["checks"] and len(s["checks"]) < 20:
            s["checks"].append(claim)
    s["rejected"] = []
    docs = members(db, rid)
    ids = {d["doc_id"] for d in docs}
    roles = {d["doc_id"]: d["role"] for d in docs}
    # Extend the provisional map once, after reading roots. Never silently remove a goal.
    for item in p.get("root_gaps", [])[:3]:
        anchor = db.execute(
            "SELECT doc_id FROM chunks WHERE chunk_id=?", (item.get("chunk_id"),)
        ).fetchone()
        if (
            s["wave"] != 0
            or not anchor
            or roles.get(anchor[0]) != "root"
            or len(s.get("root_gaps", [])) >= 3
        ):
            s["rejected"].append("invalid_root_gap")
            continue
        sub = str(item.get("subtopic") or "").strip()[:350]
        question = str(item.get("question") or "").strip()[:350]
        if (
            not sub
            or not question
            or (sub not in s["subtopics"] and len(s["subtopics"]) >= 12)
            or (question not in s["questions"] and len(s["questions"]) >= 12)
        ):
            s["rejected"].append("invalid_map_extension")
            continue
        if sub not in s["subtopics"]:
            s["subtopics"].append(sub)
        if question not in s["questions"]:
            s["questions"].append(question)
        gap = dict(subtopic=sub, question=question, chunk_id=item["chunk_id"], doc_id=anchor[0])
        if gap not in s.setdefault("root_gaps", []):
            s["root_gaps"].append(gap)
    for a in p.get("answers", [])[:24]:
        q = a["question"]
        if q not in s["questions"] or not a.get("answer", "").strip():
            s["rejected"].append("unknown_question_or_empty_answer")
            continue
        anchors = list(dict.fromkeys(a.get("chunks", [])))[:6]
        valid = [
            cid
            for cid in anchors
            if (r := db.execute("SELECT doc_id FROM chunks WHERE chunk_id=?", (cid,)).fetchone())
            and r[0] in ids
        ]
        if not valid:
            s["rejected"].append("unverified_answer_anchor")
        if valid:
            s["answers"][q] = {"answer": a["answer"][:600], "chunks": valid}
    for item in p.get("verdicts", [])[:24]:
        cid = item["chunk_id"]
        row = db.execute("SELECT doc_id FROM chunks WHERE chunk_id=?", (cid,)).fetchone()
        origin = item["origin"]
        if not row or origin not in ids or row[0] == origin or roles.get(row[0]) != "primary_check":
            s["rejected"].append("invalid_primary_anchor")
            continue
        if (
            db.execute(
                "SELECT count(DISTINCT sha256) FROM documents WHERE doc_id IN (?,?)", (origin, row[0])
            ).fetchone()[0]
            != 2
        ):
            s["rejected"].append("duplicate_evidence")
            continue
        if item["claim"] not in s["checks"] or item["verdict"] not in {
            "support",
            "partial",
            "contradict",
            "unresolved",
        }:
            s["rejected"].append("unknown_claim_or_verdict")
            continue
        db.execute(
            "INSERT OR REPLACE INTO claim_evidence VALUES(?,?,?,?,?,?,?,?)",
            (
                rid,
                item.get("question", ""),
                item["claim"],
                origin,
                row[0],
                cid,
                item["verdict"],
                item.get("conditions", "")[:600],
            ),
        )
    save(db, s)
    return s


def status(db, s):
    rid = s["run_id"]
    docs = members(db, rid)
    verdicts = [dict(r) for r in db.execute("SELECT * FROM claim_evidence WHERE run_id=?", (rid,))]
    checked = {v["claim"] for v in verdicts if v["verdict"] != "unresolved"}
    return dict(
        ok=True,
        **s,
        remaining=remaining(s),
        documents=docs,
        verdicts=verdicts,
        missing=[q for q in s["questions"] if q not in s["answers"]],
        unverified=[x for x in s["checks"] if x not in checked],
        missing_subtopics=[x for x in s["subtopics"] if x not in {d["subtopic"] for d in docs}],
    )


def book(db, s, p):
    guard(s, p["wave"])
    k = p["kind"]
    count = int(p.get("count", 1))
    if k not in {"searches", "x_search", "x_thread"} or count < 1 or count > remaining(s)[k]:
        raise OverflowError("budget_rejected")
    if k.startswith("x_"):
        if count != 1 or time.time() - s["last_x"] < 12:
            raise TimeoutError("rate_limit")
        s["last_x"] = time.time()
    s["used"][k] += count
    save(db, s)
    return {"ok": True, "reserved": count}


def choose(db, s, p):
    w = int(p["wave"])
    guard(s, w)
    if not w and not s["questions"]:
        for k in ["questions", "subtopics", "checks"]:
            s[k] = list(dict.fromkeys(x.strip()[:350] for x in p.get(k, []) if x.strip()))[:12]
        if not s["questions"] or not s["subtopics"]:
            raise ValueError("empty map")
    docs = members(db, s["run_id"])
    known = {d["doc_id"] for d in docs}
    parent_by_doc = {d["doc_id"]: d.get("parent_doc_id") for d in docs}

    def find_root(did):
        seen_ids = set()
        cur = did
        while cur and parent_by_doc.get(cur) and cur not in seen_ids:
            seen_ids.add(cur)
            cur = parent_by_doc[cur]
        return cur or 0

    author_counts = {}
    root_counts = {}
    covered_sub = set()
    for d in docs:
        ak = str(d.get("author") or "").strip().lower()
        if ak:
            author_counts[ak] = author_counts.get(ak, 0) + 1
        covered_sub.add(d["subtopic"])
        if d["role"] != "root":
            r0 = find_root(d["doc_id"])
            if r0:
                root_counts[r0] = root_counts.get(r0, 0) + 1
    by_url = {}
    for r in db.execute("SELECT doc_id,url FROM documents ORDER BY doc_id DESC"):
        if r["url"].startswith(("https://", "http://")):
            by_url.setdefault(canonical(r["url"]), r["doc_id"])
    # Favor relevance, evidence quality and complementary coverage. Popularity is not authority.
    pool = {}
    for x in p.get("candidates", [])[:80]:
        u = canonical(x["url"])
        if not u or u in s["seen"] or not x["why"].strip() or x["subtopic"] not in s["subtopics"]:
            continue
        if (not w and x["role"] != "root") or (
            w and (x["role"] not in {"branch", "primary_check"} or x.get("parent_doc_id") not in known)
        ):
            continue
        score = sum(
            max(0, min(5, int(x.get(k, 0)))) * v
            for k, v in {"relevance": 4, "quality": 3, "teaching": 2, "links": 1}.items()
        )
        if score < 20 or x.get("relevance", 0) < 3:
            continue
        x = dict(x, url=u, score=score)
        if u not in pool or pool[u]["score"] < score:
            pool[u] = x
    limit = min(
        max(0, int(p["limit"])), remaining(s)["docs"] - len(s["pending"]), remaining(s)["fetches"]
    )
    max_per_author = p.get("max_per_author")
    max_per_author = int(max_per_author) if max_per_author else None
    taken = []
    used_sub = set()
    used_hosts = set()
    reused = []
    while pool and len(taken) + len(reused) < limit:

        def rank(x):
            ak = str(x.get("author") or "").strip().lower()
            r0 = find_root(x.get("parent_doc_id") or 0) if x.get("parent_doc_id") else 0
            return (
                x["score"]
                + 15 * (x["subtopic"] not in covered_sub and x["subtopic"] not in used_sub)
                + 10 * (x["subtopic"] not in used_sub)
                + 5 * ((urlsplit(x["url"]).hostname or "").lower() not in used_hosts)
                - 12 * (author_counts.get(ak, 0) if ak else 0)
                - 8 * (root_counts.get(r0, 0) if r0 else 0)
                + 20
                * (
                    x["role"] == "primary_check"
                    and not any(t["role"] == "primary_check" for t in taken + reused)
                )
            )

        x = max(pool.values(), key=rank)
        u = x["url"]
        del pool[u]
        ak = str(x.get("author") or "").strip().lower()
        if max_per_author and ak and author_counts.get(ak, 0) >= max_per_author:
            continue
        is_reused = u in by_url and not x.get("refresh")
        hostname = (urlsplit(u).hostname or "").lower()
        # Local DB reuse never hits the network and must not consume X quota or be dropped by loop timing.
        if not is_reused and hostname in ("x.com", "twitter.com", "www.twitter.com", "www.x.com"):
            if remaining(s)["x_thread"] <= 0:
                continue
            s["used"]["x_thread"] += 1
        s["seen"].append(u)
        used_sub.add(x["subtopic"])
        used_hosts.add(hostname)
        if ak:
            author_counts[ak] = author_counts.get(ak, 0) + 1
        if x.get("parent_doc_id"):
            r0 = find_root(x["parent_doc_id"])
            if r0:
                root_counts[r0] = root_counts.get(r0, 0) + 1
        if is_reused:
            if by_url[u] not in known:
                attach(db, s, x, by_url[u], True)
                known.add(by_url[u])
                reused.append(x)
        else:
            if u in by_url:
                x = dict(x, fallback_doc_id=by_url[u])
            s["pending"][u] = x
            s["used"]["fetches"] += 1
            taken.append(x)
    s["leads"] = sorted(pool.values(), key=lambda x: -x["score"])[:12]
    save(db, s)
    return {"ok": True, "selected": taken, "reused": len(reused)}


def session(store, action, rid, p):
    if action == "start":
        if store.db_path.exists():
            from maintenance import legacy

            with store.reader() as db:
                if legacy(db):
                    return dict(ok=False, error="repair_fts_required")
        return start(store, p)
    if action == "status":
        with store.reader() as db:
            return status(db, read(db, rid))
    if action == "close":
        with store.reader() as db:
            prev = read(db, rid)
        w = int(p["wave"])
        novelty = (
            store.compute_wave_novelty(w, run_id=rid, top_n=0)
            if w and time.time() < prev["deadline"]
            else {}
        )
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        s = read(db, rid)
        if action == "book":
            return book(db, s, p)
        if action == "choose":
            return choose(db, s, p)
        if action == "review":
            s = bind(db, rid, p)
            if s["rejected"]:
                s["limitations"].append("review rejected: " + ",".join(s["rejected"][:6]))
        elif action == "close":
            if s["stop"] or s["wave"] != w:
                raise ValueError("closed wave")
            view = status(db, s)
            known_ids = {d["doc_id"] for d in view["documents"]}
            recovered = 0
            for pu, pitem in list(s["pending"].items()):
                fb = pitem.get("fallback_doc_id")
                if fb and fb not in known_ids:
                    attach(db, s, pitem, fb, True)
                    known_ids.add(fb)
                    recovered += 1
            if recovered:
                s["limitations"].append(
                    f"recovered {recovered} pre-ingested fallback doc(s) after refresh failure"
                )
                view = status(db, s)
            docs = [d for d in view["documents"] if d["wave"] == w]
            s["limitations"].extend([str(x)[:160] for x in p.get("limitations", [])[:8]])
            if s["pending"]:
                s["limitations"].append(f"{len(s['pending'])} uncommitted candidates in wave {w}")
            s["pending"] = {}
            record = dict(
                wave=w,
                docs_ingested=sum(1 - d["reused"] for d in docs),
                accepted=len(docs),
                answered=len(s["answers"]),
                checked=len(s["checks"]) - len(view["unverified"]),
                **{
                    k: novelty.get(k)
                    for k in (
                        "mode",
                        "mean_novelty",
                        "high_novelty_ratio",
                        "low_gain",
                        "coverage",
                        "step_delta",
                        "relative_drop_from_w1",
                    )
                },
            )
            s["waves"].append(record)
            ready = bool(
                s["roots"]
                and s["questions"]
                and not any(view[k] for k in ("missing", "unverified", "missing_subtopics"))
            )
            stop = ""
            if time.time() >= s["deadline"]:
                stop = "deadline"
            elif any(remaining(s)[k] <= 0 for k in ("docs", "chunks", "chars", "fetches")):
                stop = "budget"
            elif not s["roots"]:
                stop = "no_verified_roots"
            elif w and not docs and not s["waves"][-2]["accepted"]:
                stop = "no_progress"
            elif (
                w >= s["min_waves"]
                and ready
                and (novelty.get("low_gain") or not docs or p.get("audience_satisfied") is True)
            ):
                stop = "converged" if novelty.get("low_gain") else "audience_satisfied"
            elif w >= s["max_waves"]:
                stop = "wave_limit"
            elif not remaining(s)["searches"] and not s["leads"]:
                stop = "search_budget"
            s["stop"] = stop
            if not stop:
                s["wave"] += 1
        elif action == "abort":
            if s["stop"]:
                raise ValueError("closed run")
            s["stop"] = "interrupted"
            s["pending"] = {}
        else:
            raise ValueError("unknown action")
        save(db, s)
        result = status(db, s)
        db.commit()
    from pathlib import Path

    atomic(Path(s["dir"]) / "frontier.json", json.dumps(result, ensure_ascii=False, indent=2))
    return result
