#!/usr/bin/env python3
"""CLI for the universal per-topic hybrid Research-RAG engine."""

from __future__ import annotations

import argparse
import maintenance
import run_state
import sqlite3
import re
import style_bank
import json
import sys
from pathlib import Path

from config import DEFAULT_NOVELTY_HIGH_THRESHOLD, VAULT_ROOT
from store import TopicStore
from style_bank import add_exemplar, get_playbook, list_exemplars, update_playbook


def _print_json(data: dict) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def cmd_init(args: argparse.Namespace) -> int:
    store = TopicStore(args.topic)
    subs = [s.strip() for s in args.subtopics.split(",") if s.strip()] if args.subtopics else []
    _print_json(store.init_topic(goal=args.goal, subtopics=subs))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    store = TopicStore(args.topic)
    text = None
    file_path = args.file or None
    if args.stdin:
        text = sys.stdin.read()
    res = store.ingest_document(
        title=args.title,
        url=args.url,
        tier=args.tier,
        source_role=args.role,
        is_exemplar=args.exemplar,
        subtopic=args.subtopic,
        modality=args.modality,
        wave=args.wave,
        author=args.author,
        file_path=file_path,
        text=text,
        source_key=args.source_key,
        skip_embed=args.no_embed,
        max_pdf_pages=args.max_pdf_pages,
        run_id=args.run_id,
        defer_embed=args.defer_embed,
        extraction=json.loads(args.extraction),
    )
    _print_json(res)
    return 0 if res.get("ok") else 1


def cmd_ingest_batch(args: argparse.Namespace) -> int:
    store = TopicStore(args.topic)
    p = Path(args.jsonl).expanduser()
    if not p.is_file():
        _print_json({"ok": False, "error": f"batch jsonl not found: {p}"})
        return 1
    results = []
    ok_cnt = 0
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            item = json.loads(ln)
            if not isinstance(item, dict):
                raise ValueError()
        except ValueError:
            results.append({"ok": False, "error": "invalid_batch_row"})
            continue
        res = store.ingest_document(
            title=item.get("title", "Untitled"),
            url=item.get("url", ""),
            tier=item.get("tier", "B"),
            source_role=item.get("role", "branch"),
            is_exemplar=bool(item.get("is_exemplar", False)),
            subtopic=item.get("subtopic", "general"),
            modality=item.get("modality", "article"),
            wave=int(item.get("wave", args.wave)),
            author=item.get("author", ""),
            file_path=item.get("file"),
            text=item.get("text"),
            source_key=item.get("source_key", ""),
            skip_embed=args.no_embed,
            defer_embed=True,
        )
        if res.get("ok"):
            ok_cnt += 1
        results.append(res)
    if ok_cnt and not args.no_embed:
        store.backfill(doc_ids=[r["doc_id"] for r in results if r.get("ok")])
    _print_json(
        {
            "ok": ok_cnt == len(results) and bool(results),
            "partial": 0 < ok_cnt < len(results),
            "ingested_ok": ok_cnt,
            "total": len(results),
            "items": results,
        }
    )
    return 0 if ok_cnt == len(results) and ok_cnt else 1


def cmd_query(args: argparse.Namespace) -> int:
    store = TopicStore(args.topic)
    res = store.search(
        args.query,
        top_k=args.top_k,
        subtopic=args.subtopic,
        min_tier=args.min_tier,
        modality=args.modality,
        wave=args.wave,
        max_chars_per_chunk=args.max_chars,
        role=args.role,
        run_id=args.run_id,
        per_doc=args.per_doc,
        offline=args.offline,
    )
    if not res.get("ok"):
        _print_json(res)
        return 1
    if args.json:
        _print_json(res)
        return 0
    print(f"Query: {res['query']} | mode={res['mode']} | hits={res['count']}\n")
    for idx, r in enumerate(res["results"], 1):
        print(
            f"[{idx}] chunk_id={r['chunk_id']} | tier={r['tier']} | sub={r['subtopic']} | "
            f"mod={r['modality']} | wave={r['wave']} | score={r['score']}"
        )
        print(f"    Title: {r['title']} ({r['section']})")
        if r["url"]:
            print(f"    URL:   {r['url']}")
        print(f"    Text:  {r['content']}\n")
    return 0


def cmd_context(args: argparse.Namespace) -> int:
    store = TopicStore(args.topic)
    res = store.get_context(args.chunk_id, window=args.window)
    _print_json(res)
    return 0 if res.get("ok") else 1


def cmd_novelty(args: argparse.Namespace) -> int:
    store = TopicStore(args.topic)
    res = store.compute_wave_novelty(
        args.wave,
        high_threshold=args.threshold,
        top_n=args.top,
        run_id=args.run_id,
    )
    _print_json(res)
    return 0 if res.get("ok") else 1


def cmd_gaps(args: argparse.Namespace) -> int:
    store = TopicStore(args.topic)
    _print_json(store.compute_gaps())
    return 0


def cmd_frontier(args: argparse.Namespace) -> int:
    store = TopicStore(args.topic)
    if args.set_json:
        data = json.loads(Path(args.set_json).expanduser().read_text(encoding="utf-8"))
        store.save_frontier(data)
        _print_json({"ok": True, "saved": str(store.frontier_path)})
        return 0
    _print_json(store.load_frontier())
    return 0


def cmd_exemplars(args: argparse.Namespace) -> int:
    store = TopicStore(args.topic)
    items = store.list_exemplars()
    _print_json({"ok": True, "topic": store.slug, "count": len(items), "exemplars": items})
    return 0


def cmd_style_add(args: argparse.Namespace) -> int:
    title = args.title or ""
    url = args.url or ""
    content = ""
    source_topic = args.topic or ""
    doc_id = args.doc_id

    if args.topic and args.doc_id is not None:
        store = TopicStore(args.topic)
        doc = store.get_document_by_id(args.doc_id)
        if not doc:
            _print_json({"ok": False, "error": f"doc_id {args.doc_id} not found in topic {args.topic}"})
            return 1
        raw_p = Path(doc["raw_path"])
        if not raw_p.is_file():
            _print_json({"ok": False, "error": f"raw file missing: {raw_p}"})
            return 1
        content = re.sub(
            r"\A---\n.*?\n---\n+",
            "",
            raw_p.read_text(encoding="utf-8", errors="replace"),
            count=1,
            flags=re.S,
        )
        title = title or str(doc["title"])
        url = url or str(doc["url"])
    elif args.file:
        fp = Path(args.file).expanduser()
        if not fp.is_file():
            _print_json({"ok": False, "error": f"file not found: {fp}"})
            return 1
        content = fp.read_text(encoding="utf-8", errors="replace")
        title = title or fp.stem
    elif args.stdin:
        content = sys.stdin.read()
        if not title:
            _print_json({"ok": False, "error": "--title is required when using --stdin"})
            return 1
    else:
        _print_json({"ok": False, "error": "provide (--topic and --doc-id), --file, or --stdin"})
        return 1

    techniques = [t.strip() for t in (args.techniques or "").split(",") if t.strip()]
    res = add_exemplar(
        title=title,
        content=content,
        domain=args.domain,
        platform=args.platform,
        url=url,
        why_great=args.why,
        techniques=techniques,
        analysis=json.loads(args.analysis),
        source_topic=source_topic,
        doc_id=doc_id,
    )
    _print_json(res)
    return 0 if res.get("ok") else 1


def cmd_style_list(args: argparse.Namespace) -> int:
    _print_json(list_exemplars(domain=args.domain, limit=args.limit, pending_only=args.pending))
    return 0


def cmd_style_playbook(args: argparse.Namespace) -> int:
    if args.rollback:
        res = style_bank.rollback(args.rollback)
        _print_json(res)
        return 0 if res["ok"] else 1
    if args.update_file:
        fp = Path(args.update_file).expanduser()
        if not fp.is_file():
            _print_json({"ok": False, "error": f"update file not found: {fp}"})
            return 1
        res = update_playbook(
            fp.read_text(encoding="utf-8", errors="replace"),
            version=args.version,
            ids=args.ids.split(",") if args.ids else None,
        )
        _print_json(res)
        return 0 if res.get("ok") else 1
    res = get_playbook()
    if not res.get("ok"):
        _print_json(res)
        return 1
    if args.json:
        _print_json(res)
    else:
        print(res["content"])
    return 0


def cmd_list_topics(_args: argparse.Namespace) -> int:
    if not VAULT_ROOT.is_dir():
        _print_json({"topics": [], "count": 0})
        return 0
    topics = []
    for d in sorted(VAULT_ROOT.iterdir()):
        if d.is_dir() and (d / "index.sqlite").exists():
            st = TopicStore(d.name).compute_gaps()
            topics.append(
                {
                    "topic": d.name,
                    "docs": st["total_docs"],
                    "chunks": st["total_chunks"],
                    "sa_ratio": st["sa_doc_ratio"],
                    "modalities": st["active_modalities"],
                    "path": str(d),
                }
            )
    _print_json({"vault_root": str(VAULT_ROOT), "count": len(topics), "topics": topics})
    return 0


def cmd_control(a):
    store = TopicStore(a.topic)
    if a.cmd == "doctor":
        r = maintenance.inspect_db(store, a.probe)
    elif a.cmd == "repair-fts":
        r = maintenance.repair(store)
    elif a.cmd == "backfill-embeddings":
        r = store.backfill(a.run_id, a.wave, a.max_batches)
    elif a.cmd == "audit":
        from editorial import audit

        r = audit(store, a.run_id, Path(a.file))
    else:
        p = json.load(sys.stdin) if a.stdin else {}
        if a.action == "pack":
            from editorial import pack

            r = pack(store, a.run_id, p)
        else:
            r = run_state.session(store, a.action, a.run_id, p)
    _print_json(r)
    return 0 if r.get("ok") else 1


def main() -> int:
    p = argparse.ArgumentParser(description="Universal per-topic hybrid Research-RAG CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a research topic workspace")
    p_init.add_argument("topic")
    p_init.add_argument("--goal", default="")
    p_init.add_argument("--subtopics", default="", help="Comma-separated initial subtopics")
    p_init.set_defaults(func=cmd_init)

    p_ing = sub.add_parser("ingest", help="Ingest one document (PDF/MD/text/subtitle/repo/post)")
    p_ing.add_argument("topic")
    p_ing.add_argument("--file", default="")
    p_ing.add_argument("--stdin", action="store_true")
    p_ing.add_argument("--title", required=True)
    p_ing.add_argument("--url", default="")
    p_ing.add_argument("--tier", default="B", help="S, A, B, or C")
    p_ing.add_argument(
        "--role", default="branch", choices=["root", "branch", "primary_check"], help="Tree role"
    )
    p_ing.add_argument("--exemplar", action="store_true", help="Mark as standout human writing exemplar")
    p_ing.add_argument("--subtopic", default="general")
    p_ing.add_argument("--modality", default="article")
    p_ing.add_argument("--wave", type=int, default=0)
    p_ing.add_argument("--author", default="")
    p_ing.add_argument("--source-key", default="")
    p_ing.add_argument("--no-embed", action="store_true")
    p_ing.add_argument("--max-pdf-pages", type=int, default=300)
    p_ing.add_argument("--run-id", default="")
    p_ing.add_argument("--defer-embed", action="store_true")
    p_ing.add_argument("--extraction", default="{}")
    p_ing.set_defaults(func=cmd_ingest)

    p_bat = sub.add_parser("ingest-batch", help="Batch ingest documents from a JSONL manifest")
    p_bat.add_argument("topic")
    p_bat.add_argument("jsonl")
    p_bat.add_argument("--wave", type=int, default=0)
    p_bat.add_argument("--no-embed", action="store_true")
    p_bat.set_defaults(func=cmd_ingest_batch)

    p_q = sub.add_parser("query", help="Hybrid RRF search over a topic corpus")
    p_q.add_argument("topic")
    p_q.add_argument("query")
    p_q.add_argument("--top-k", type=int, default=12)
    p_q.add_argument("--subtopic", default="")
    p_q.add_argument("--min-tier", default="")
    p_q.add_argument("--modality", default="")
    p_q.add_argument("--wave", type=int, default=None)
    p_q.add_argument("--max-chars", type=int, default=1200)
    p_q.add_argument("--json", action="store_true")
    p_q.add_argument("--role", default="")
    p_q.add_argument("--run-id", default="")
    p_q.add_argument("--per-doc", type=int, default=2)
    p_q.add_argument("--offline", action="store_true")
    p_q.set_defaults(func=cmd_query)

    p_ctx = sub.add_parser("context", help="Expand +-window adjacent chunks around a chunk_id")
    p_ctx.add_argument("topic")
    p_ctx.add_argument("chunk_id", type=int)
    p_ctx.add_argument("--window", type=int, default=2)
    p_ctx.set_defaults(func=cmd_context)

    p_nov = sub.add_parser("novelty", help="Compute marginal semantic novelty (entropy gain) of Wave k")
    p_nov.add_argument("topic")
    p_nov.add_argument("--wave", type=int, required=True)
    p_nov.add_argument("--threshold", type=float, default=DEFAULT_NOVELTY_HIGH_THRESHOLD)
    p_nov.add_argument("--top", type=int, default=10)
    p_nov.add_argument("--run-id", default="")
    p_nov.set_defaults(func=cmd_novelty)

    p_gaps = sub.add_parser("gaps", help="Show subtopic x tier x modality coverage matrix & gaps")
    p_gaps.add_argument("topic")
    p_gaps.set_defaults(func=cmd_gaps)

    p_fr = sub.add_parser("frontier", help="Show or update frontier.json")
    p_fr.add_argument("topic")
    p_fr.add_argument("--set-json", default="")
    p_fr.set_defaults(func=cmd_frontier)

    p_ex = sub.add_parser("exemplars", help="List writing exemplar docs marked in a topic")
    p_ex.add_argument("topic")
    p_ex.set_defaults(func=cmd_exemplars)

    p_sa = sub.add_parser(
        "style-add", help="Save a great human post/essay into the cross-domain style bank"
    )
    p_sa.add_argument("--topic", default="")
    p_sa.add_argument("--doc-id", type=int, default=None)
    p_sa.add_argument("--file", default="")
    p_sa.add_argument("--stdin", action="store_true")
    p_sa.add_argument("--title", default="")
    p_sa.add_argument("--url", default="")
    p_sa.add_argument("--domain", default="general")
    p_sa.add_argument("--platform", default="web")
    p_sa.add_argument("--why", default="")
    p_sa.add_argument("--techniques", default="", help="Comma-separated writing techniques")
    p_sa.add_argument("--analysis", default="{}")
    p_sa.set_defaults(func=cmd_style_add)

    p_sl = sub.add_parser("style-list", help="List saved exemplars and distillation status")
    p_sl.add_argument("--domain", default="")
    p_sl.add_argument("--limit", type=int, default=20)
    p_sl.add_argument("--pending", action="store_true")
    p_sl.set_defaults(func=cmd_style_list)

    p_sp = sub.add_parser("style-playbook", help="Print or update distilled_playbook.md")
    p_sp.add_argument("--update-file", default="")
    p_sp.add_argument("--version", default="")
    p_sp.add_argument("--json", action="store_true")
    p_sp.add_argument("--ids", default="")
    p_sp.add_argument("--rollback", default="")
    p_sp.set_defaults(func=cmd_style_playbook)

    p_lt = sub.add_parser("list-topics", help="List all indexed research topics")
    p_lt.set_defaults(func=cmd_list_topics)

    for name in ("doctor", "repair-fts", "backfill-embeddings", "session", "audit"):
        a = sub.add_parser(name)
        a.add_argument("topic")
        if name == "doctor":
            a.add_argument("--probe", action="append", default=[])
        if name in ("session", "backfill-embeddings", "audit"):
            a.add_argument("--run-id", default="")
        if name == "session":
            a.add_argument(
                "action",
                choices=["start", "status", "book", "choose", "review", "close", "abort", "pack"],
            )
            a.add_argument("--stdin", action="store_true")
        if name == "backfill-embeddings":
            a.add_argument("--wave", type=int)
            a.add_argument("--max-batches", type=int)
        if name == "audit":
            a.add_argument("--file", required=True)
        a.set_defaults(func=cmd_control)
    args = p.parse_args()
    try:
        import io, contextlib
        from config import EMBED_API_KEY

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = args.func(args)
        data = out.getvalue()
        if EMBED_API_KEY and EMBED_API_KEY in data:
            data = data.replace(EMBED_API_KEY, "[redacted]")
        if re.search(
            r"(?i)(?:^|\s|\\n)(?:cookie|set-cookie|authorization|[a-z_]*api_key)\s*[:=]|\bsk-[A-Za-z0-9_-]{16,}",
            data,
        ):
            _print_json(dict(ok=False, error="sensitive_output"))
            return 1
        sys.stdout.write(data)
        return code
    except Exception as exc:
        category = {
            TimeoutError: "deadline_or_rate_limit",
            OverflowError: "budget_rejected",
            sqlite3.OperationalError: "database_unavailable",
            FileNotFoundError: "file_missing",
        }.get(type(exc), "invalid_or_failed_operation")
        _print_json({"ok": False, "error": category, "kind": type(exc).__name__})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
