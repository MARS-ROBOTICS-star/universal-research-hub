"""Offline tests. Run with the research-rag venv, unittest discover -s tests."""

import os, sys, unittest, sqlite3, tempfile, io, contextlib, subprocess, asyncio, ast
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
HUB = Path(
    os.environ.get(
        "RESEARCH_HUB_DIR",
        ROOT.parent / "skill"
        if (ROOT.parent / "skill").is_dir()
        else (
            ROOT.parent / "hub"
            if (ROOT.parent / "hub").is_dir()
            else Path.home() / ".gemini/config/skills/universal-research-hub"
        ),
    )
)
sys.path[:0] = [str(ROOT), str(HUB / "scripts")]
os.environ.update(
    EMBED_PROVIDER="none",
    RESEARCH_IGNORE_DOTENV="1",
    PYTHONDONTWRITEBYTECODE="1",
    OPENBLAS_NUM_THREADS="1",
)
import numpy as np
import store, parsers, maintenance, style_bank, run_state, editorial, tokenizer
import research_helper as helper


def candidate(i, role="root", parent=0):
    return dict(
        url=f"https://example.org/{i}",
        title=f"Origin {i}",
        author="Author",
        tier="A",
        subtopic="s",
        modality="article",
        why="independent",
        role=role,
        parent_doc_id=parent,
        relevance=5,
        quality=4,
        teaching=4,
        links=3,
    )


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.s = store.TopicStore("demo", self.root)
        self.s.init_topic("goal", ["s"])

    def put(self, i, text="purpose and narrative", **kw):
        payload = dict(
            url=f"https://example.org/{i}", title="Article", text=text, subtopic="s", skip_embed=True
        )
        return self.s.ingest_document(**dict(payload, **kw))

    def session(self, action, **p):
        return run_state.session(self.s, action, getattr(self, "rid", ""), p)

    def start(self, **kw):
        self.rid = self.session("start", goal="learn", **kw)["run_id"]

    def choose(self, xs, wave=0, limit=9):
        return self.session(
            "choose",
            wave=wave,
            candidates=xs,
            subtopics=["s"],
            questions=["why"],
            checks=["is it so"],
            limit=limit,
        )

    def test_read_only_missing(self):
        missing = store.TopicStore("absent", self.root)
        with self.assertRaises(sqlite3.Error):
            missing.compute_gaps()
        self.assertFalse(missing.root.exists())

    def test_index_update_and_title(self):
        a = self.put(1, "violet", title="Mauve")
        self.put(1, "violet", title="Lilac", subtopic="b", tier="S")
        self.assertEqual(self.s.search("Mauve")["count"], 0)
        self.assertEqual(self.s.search("Lilac", subtopic="b", min_tier="S")["count"], 1)
        self.put(1, "azure")
        self.assertEqual(self.s.search("violet")["count"], 0)
        self.assertEqual(self.s.search("azure")["count"], 1)
        self.assertTrue(maintenance.inspect_db(self.s, ["violet", "azure"])["ok"])

    def test_legacy_repair(self):
        self.put(1, "violet")
        with self.s.connect() as db:
            db.execute("DROP TABLE chunks_fts")
            db.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(tokens,content='')")
        self.assertFalse(maintenance.inspect_db(self.s)["ok"])
        result = maintenance.repair(self.s)
        self.assertTrue(Path(result["backup"]).exists())
        self.assertEqual(self.s.search("violet")["count"], 1)

    def test_filter_before_limit_and_diversity(self):
        self.put(1, "\n".join(f"## {i}\nmagenta" for i in range(260)), subtopic="other")
        self.put(2, "magenta " + "long " * 120)
        self.assertEqual(self.s.search("magenta", subtopic="s")["count"], 1)
        self.assertLessEqual(self.s.search("magenta")["count"], 3)

    def test_tech_term(self):
        self.assertIn(
            "xyz_88", tokenizer.build_fts_query("不同创作方法如何衡量优劣边界适用范围和行业争议 XYZ-88")
        )

    def test_online_recovery_and_bad_batch(self):
        self.put(1, "## New\none\n## Other\ntwo")

        def fake(texts):
            return [np.ones(store.EMBED_DIM, dtype="f") for _ in texts], None

        with patch.object(store, "EMBED_PROVIDER", "ollama"), patch.object(store, "EMBED_BATCH_SIZE", 1):
            with patch.object(store, "embed_texts", side_effect=[fake([0]), ([], "offline")]):
                result = self.s.backfill()
            self.assertEqual(result["pending"], 1)
            with patch.object(store, "embed_texts", side_effect=fake) as embed:
                self.put(1, "## New\none\n## Other\ntwo", skip_embed=False)
                self.assertEqual(embed.call_count, 1)
                self.assertEqual(self.s.backfill()["newly_embedded"], 0)
        self.assertEqual(self.s._load_vectors()[0].shape, (2, store.EMBED_DIM))
        (self.s.root / "vectors.json").write_text('{"pending":true}')
        self.assertIsNone(self.s._load_vectors()[0])

    def test_no_semantic_stop_if_offline(self):
        self.put(1)
        self.put(2, wave=1)
        r = self.s.compute_wave_novelty(1)
        self.assertEqual(r["coverage"], 0)
        self.assertFalse(r["converged_hint"])

    def test_cosine_rise_plateau_partial(self):
        for i in range(4):
            self.put(i, str(i) + " words", wave=min(i, 2))
        self.s.save_frontier(
            {
                "subtopics": ["s"],
                "waves": [dict(wave=1, mean_novelty=0.32, mode="dense-cosine", coverage=1)],
            }
        )

        def score(m, n=4):
            v = np.array(
                [[1.0, 0], [1.0, 0], [m, (1 - m * m) ** 0.5], [m, (1 - m * m) ** 0.5]], dtype="f"
            )
            with patch.object(self.s, "_load_vectors", return_value=(v[:n], np.arange(1, n + 1))):
                return self.s.compute_wave_novelty(2)

        self.assertFalse(score(0.45)["converged_hint"])
        self.assertTrue(score(0.68)["converged_hint"])
        self.assertFalse(score(0.85, 3)["converged_hint"])

    def test_run_budget_and_reuse(self):
        self.start(max_docs=2)
        r = self.choose([candidate(i) for i in range(6)])
        self.assertEqual(len(r["selected"]), 2)
        for i in (0, 1):
            self.put(i, run_id=self.rid, source_role="root")
        self.assertEqual(self.session("close", wave=0)["stop"], "budget")
        self.start(max_docs=1)
        self.assertEqual(self.choose([candidate(0)])["reused"], 1)
        self.assertEqual(self.session("status")["used"]["docs"], 0)

    def test_concurrent_cap(self):
        self.start(max_docs=3)
        self.choose([candidate(i) for i in range(6)])

        def collect(i):
            try:
                return self.put(i, run_id=self.rid, source_role="root")["ok"]
            except (ValueError, OverflowError):
                return False

        with ThreadPoolExecutor(max_workers=6) as pool:
            res = list(pool.map(collect, [0, 1, 2, 3, 4, 5, 0]))
        self.assertEqual(sum(res), 3)
        self.assertEqual(self.session("status")["used"]["docs"], 3)
        self.assertTrue(maintenance.inspect_db(self.s)["ok"])

    def test_process_writers(self):
        def put(i):
            env = dict(os.environ, RESEARCH_VAULT_DIR=str(self.root))
            r = subprocess.run(
                [
                    str(ROOT / "research-rag"),
                    "ingest",
                    "demo",
                    "--no-embed",
                    "--stdin",
                    "--title",
                    str(i),
                    "--url",
                    f"https://example.org/p{i}",
                ],
                input="bright text",
                text=True,
                capture_output=True,
                env=env,
                timeout=30,
            )
            return r.returncode

        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertEqual(sum(pool.map(put, range(5))), 0)
        self.assertEqual(self.s.compute_gaps()["total_docs"], 5)

    def test_run_coverage(self):
        self.start()
        self.choose([candidate(0)])
        a = self.put(0, run_id=self.rid, source_role="root")
        self.session("close", wave=0)
        self.choose([candidate(1, "primary_check", a["doc_id"])], wave=1)
        self.put(1, "independent corroboration", wave=1, run_id=self.rid, source_role="primary_check")
        self.session(
            "review",
            answers=[dict(question="why", answer="supported", chunks=[1])],
            verdicts=[dict(claim="is it so", origin=a["doc_id"], chunk_id=2, verdict="support")],
        )
        result = self.session("close", wave=1, audience_satisfied=True)
        self.assertEqual(result["stop"], "audience_satisfied")
        self.assertEqual(result["documents"][1]["parent_doc_id"], a["doc_id"])
        self.assertEqual(self.s.search("independent", role="primary_check", run_id=self.rid)["count"], 1)

    def test_rejected_caps(self):
        self.start(max_chars=3)
        self.choose([candidate(0)])
        with self.assertRaises(OverflowError):
            self.put(0, source_role="root", run_id=self.rid)
        self.assertEqual(self.s.compute_gaps()["total_docs"], 0)
        with self.assertRaises(OverflowError):
            self.session("book", wave=0, kind="searches", count=100)
        self.session("book", wave=0, kind="x_search")
        with self.assertRaises(TimeoutError):
            self.session("book", wave=0, kind="x_search")

    def test_time_and_empty(self):
        self.start(seconds=2)
        with patch("run_state.time.time", return_value=10**11):
            self.assertEqual(self.session("close", wave=0)["stop"], "deadline")
        self.start()
        self.assertEqual(self.session("close", wave=0)["stop"], "no_verified_roots")

    def test_style_ids_and_rollback(self):
        bank = self.root / "style"
        for i in range(5):
            style_bank.add_exemplar(
                title=str(i), content="essay " + str(i), url=f"https://example.org/{i}", root=bank
            )
        self.assertEqual(
            style_bank.add_exemplar(title="a", content="essay 0", root=bank)["status"], "already_exists"
        )
        batch = style_bank.list_exemplars(root=bank, pending_only=True, limit=3)
        self.assertTrue(batch["distillation_due"])
        ids = [e["id"] for e in batch["exemplars"]]
        res = style_bank.update_playbook(
            "## Hook\n" + "When and why " * 15 + "\n## Pacing\nExample", ids=ids, root=bank
        )
        self.assertEqual(style_bank.list_exemplars(root=bank, pending_only=True)["count"], 2)
        style_bank.rollback(res["backup"], root=bank)
        self.assertEqual(style_bank.list_exemplars(root=bank, pending_only=True)["count"], 5)

    def test_parsers(self):
        md = helper._html_to_markdown('<p><a href="https://example.org/path">Learn</a></p>')
        self.assertIn("https://example.org/path", parsers.extract_citation_hints(md)["outbound"])
        vtt = helper._clean_vtt_or_srt("WEBVTT\n00:01.000 --> 00:05.000\nHi\nHi again")
        self.assertIn("[00:01] Hi again", vtt)
        chunks = parsers.chunk_markdown_text("[00:04] " + "many words " * 250, modality="subtitle")
        self.assertTrue(all(x.metadata.get("timestamp") == "00:04" for x in chunks))
        self.assertEqual(parsers.chunk_markdown_text("## Page 12\nsample")[0].metadata["page"], 12)

    def test_pdf_partial(self):
        import pymupdf

        f = self.root / "doc.pdf"
        with pymupdf.open() as pdf:
            for i in range(2):
                pdf.new_page().insert_text((45, 65), "a short sample sentence " * 3)
            pdf.save(f)
        md, records, stats = parsers.extract_pdf_to_markdown_and_chunks(f, max_pages=1)
        self.assertTrue(stats["partial"])
        self.assertEqual(records[0].metadata["page"], 1)

    def test_block_and_failed_ingest(self):
        with (
            patch.object(helper, "_try_defuddle", return_value=(False, "CAPTCHA", "")),
            patch.object(helper, "_try_agent_reach_read") as fallback,
        ):
            with (
                patch.object(sys, "argv", ["helper", "fetch-clean", "https://example.org"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(helper.main(), 1)
            fallback.assert_not_called()
        with (
            patch.object(helper, "_try_defuddle", return_value=(True, "ok " * 100, "")),
            patch.object(helper, "_maybe_ingest_to_rag", return_value={"ok": False}),
        ):
            with (
                patch.object(
                    sys,
                    "argv",
                    ["helper", "fetch-clean", "https://example.org", "--ingest-topic", "test"],
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(helper.main(), 1)

    def test_sensitive_header_guard(self):
        with self.assertRaises(ValueError):
            helper.check_source("Authorization:")
        self.assertFalse(helper.safe_url("https://example.org/?signature=" + "x"))

    def test_diagrams(self):
        self.assertEqual(editorial.check_diagrams(["flowchart TD\n A-->B", "not a diagram"]), [2])

    def test_late_claim_and_frozen_run(self):
        self.start(max_docs=2)
        self.choose([candidate(1)])
        self.put(1, source_role="root", run_id=self.rid)
        self.session("close", wave=0)
        self.choose([candidate(2, "primary_check", 1)], wave=1)
        self.put(2, "test claim", source_role="primary_check", wave=1, run_id=self.rid)
        v = dict(claim="late", origin=1, chunk_id=2, verdict="partial", conditions="temporary")
        self.assertTrue(self.session("review", verdicts=[v])["rejected"])
        self.assertEqual(len(self.session("review", new_checks=["late"], verdicts=[v])["verdicts"]), 1)
        self.session("close", wave=1)
        with self.assertRaises(ValueError):
            self.session("review", verdicts=[v])

    def test_cjk_after_link(self):
        self.start(length=[150, 220])
        self.choose([candidate(0)])
        self.put(0, source_role="root", run_id=self.rid)
        self.session("abort")
        path = self.root / "report.md"
        path.write_text(
            "# 图文\n[来源](https://example.org/0)"
            + "话" * 170
            + "\n## 资料导航\n## 证据审计\ninterrupted"
        )
        a = editorial.audit(self.s, self.rid, path)
        self.assertTrue(a["ok"], a)
        self.assertEqual(
            parsers.extract_citation_hints("https://example.org/a。")["outbound"],
            ["https://example.org/a"],
        )

    def test_root_gap_requires_verified_root(self):
        self.start()
        self.choose([candidate(0)])
        self.put(0, source_role="root", run_id=self.rid)
        gap = dict(subtopic="new", question="how", chunk_id=1)
        state = self.session("review", root_gaps=[gap, gap, dict(gap, chunk_id=99)])
        self.assertEqual(state["missing_subtopics"], ["new"])
        self.assertIn("how", state["missing"])
        self.assertEqual(len(state["root_gaps"]), 1)
        self.assertIn("invalid_root_gap", state["rejected"])
        self.session("close", wave=0)
        self.assertIn("invalid_root_gap", self.session("review", root_gaps=[gap])["rejected"])
        branch = dict(candidate(1, "branch", 1), subtopic="new")
        self.assertEqual(len(self.choose([branch], wave=1)["selected"]), 1)

    def flow(self, mode, omit=False, blocked=False):
        path = HUB / "scripts/deep_research_workflow.py"
        program = compile(path.read_text(), str(path), "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        h = self.root / "fake_helper.py"
        h.write_text("""import subprocess,os,sys,json
args=sys.argv
if args[1]=='discover':
    print(json.dumps(dict(ok=True,items=[dict(url='https://example.org/'+args[2],title='Public',snippet='intro')])))
else:
    def value(k):return args[args.index(k)+1]
    cmd=[os.environ['RESEARCH_RAG_BIN'],'ingest',value('--ingest-topic'),'--stdin','--title','Public','--url',args[2],'--run-id',value('--run-id'),'--wave',value('--wave'),'--subtopic','s','--role',value('--role'),'--no-embed']
    r=subprocess.run(cmd,input='narrative '+args[2],text=True,capture_output=True)
    print(json.dumps(dict(ok=r.returncode==0)))
""")
        context = {}
        logs = []
        stage = []

        async def agent(prompt, schema, role, model):
            w = context.get("wave", 0)
            if role == "检索规划":
                return dict(queries=["topic" + str(w)])
            if "筛选" in role:
                x = candidate(w, "primary_check" if w else "root", 1 if w else 0)
                return dict(
                    questions=["why"],
                    subtopics=["s"],
                    checks=["is it so"],
                    candidates=[dict(x, index=0, refresh=False)],
                )
            if role == "核对证据与问题覆盖":
                return dict(
                    root_gaps=[],
                    new_checks=[],
                    answers=[dict(question="why", answer="something", chunks=[1])],
                    verdicts=[
                        dict(
                            question="why",
                            claim="is it so",
                            origin=1,
                            chunk_id=2,
                            verdict="support",
                            conditions="defined",
                        )
                    ]
                    if w
                    else [],
                    audience_satisfied=True,
                    limitations=[],
                )
            if role == "证据整理与范文初筛":
                return dict(cards=[], exemplars=[])
            if role == "叙事设计":
                return dict(title="总览", thesis="main", parts=["a"] * context["part_count"])
            if role == "独立审稿":
                return dict(changes=[], blocking=["missing evidence"] if blocked else [])
            if role == "关键问题复核":
                self.assertEqual(model, "inherit")
                return dict(unresolved=["missing evidence"])
            if role in ("统一主笔", "定点修订") or role.startswith("篇章"):
                out = Path(prompt.split("只写指定文件 ")[-1].split("，UTF")[0])
                if omit:
                    return dict(saved=True)
                head = "# 总览\n" if role in ("统一主笔", "定点修订") else "## 章节\n"
                end = "\n## 资料导航\n[讨论](https://example.org/topic0)\n## 证据审计\nbudget"
                final_part = role in ("统一主笔", "定点修订", "篇章 " + str(context["part_count"]))
                out.write_text(head + "读者问题" * 45 + (end if final_part else ""))
                return dict(saved=True)
            raise AssertionError("unexpected role")

        async def parallel(items, fn):
            return await asyncio.gather(*(fn(i) for i in items))

        async def pipeline(items, fn):
            return [await fn(i) for i in items]

        context.update(
            args=dict(topic="isolated", goal="test", mode=mode, length=[120, 900], max_docs=2),
            phase=stage.append,
            log=logs.append,
            parallel=parallel,
            pipeline=pipeline,
            agent=agent,
        )
        with (
            patch.dict(
                os.environ,
                dict(
                    RESEARCH_RAG_BIN=str(ROOT / "research-rag"),
                    RESEARCH_HELPER=str(h),
                    RESEARCH_VAULT_DIR=str(self.root / "isolated"),
                    RESEARCH_STYLE_BANK_DIR=str(self.root / "bank"),
                ),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            asyncio.run(eval(program, context))
        self.assertTrue(context["output"].is_file())
        self.assertEqual(context["state"]["stop"], "budget")
        self.assertEqual(context["state"]["used"]["docs"], 2)
        self.assertEqual(context["state"]["verdicts"][0]["verdict"], "support")
        self.assertEqual(len(stage), 7)

    def test_host_quick(self):
        self.flow("quick")

    def test_unresolved_review_prevents_publication(self):
        with self.assertRaisesRegex(RuntimeError, "unresolved findings"):
            self.flow("quick", blocked=True)
        self.assertFalse(list(self.root.rglob("final_report.md")))

    def test_host_explorer(self):
        self.flow("explorer")

    def test_host_parts(self):
        self.flow("practitioner")

    def test_host_deep(self):
        self.flow("deep")

    def test_missing_part(self):
        with self.assertRaisesRegex(RuntimeError, "missing draft"):
            self.flow("practitioner", True)

    def test_checkpointed_restricted_read(self):
        path = self.root / "sealed.sqlite"
        with contextlib.closing(sqlite3.connect(path)) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE items AS SELECT 1 AS id")
            c.commit()
        original = maintenance._reader

        def restricted(p, **kw):
            if p == path:
                error = sqlite3.OperationalError("read only")
                error.sqlite_errorcode = sqlite3.SQLITE_CANTOPEN
                raise error
            return original(p, **kw)

        with (
            patch.object(maintenance, "_reader", side_effect=restricted),
            patch.object(maintenance.os, "access", return_value=False),
        ):
            with contextlib.closing(maintenance.readonly(path)) as db:
                self.assertEqual(db.execute("SELECT id FROM items").fetchone()[0], 1)
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute("DELETE FROM items")
            for suffix in ("-wal", "-journal"):
                extra = Path(str(path) + suffix)
                extra.write_bytes(b"pending")
                with self.assertRaises(sqlite3.OperationalError):
                    maintenance.readonly(path)
                extra.unlink()
            with patch.object(
                maintenance, "_checkpoint_state", side_effect=[(0, 0, 0, 0, 0), (0, 1, 2, 3, 4)]
            ):
                with self.assertRaises(sqlite3.OperationalError):
                    maintenance.readonly(path)

    def test_read_only_bank(self):
        bank = self.root / "absent"
        self.assertEqual(style_bank.list_exemplars(root=bank)["count"], 0)
        self.assertEqual(style_bank.get_playbook(bank)["content"], style_bank.SEED_PLAYBOOK)
        self.assertFalse(bank.exists())
        bank.mkdir()
        (bank / ".bank.lock").touch()
        with patch.object(maintenance, "open", wraps=open, create=True) as access:
            self.assertEqual(style_bank.list_exemplars(root=bank)["count"], 0)
            access.assert_called_once_with(bank / ".bank.lock", "r")
        self.assertEqual(len(list(bank.iterdir())), 1)

    def test_old_role_fields_read_without_schema_change(self):
        self.put(1)
        with self.s.connect() as db:
            db.execute("ALTER TABLE documents DROP COLUMN source_role")
            db.execute("ALTER TABLE documents DROP COLUMN is_exemplar")
        self.assertEqual(self.s.list_exemplars(), [])
        self.assertEqual(self.s.get_document_by_id(1)["source_role"], "unknown")
        self.assertEqual(self.s.compute_gaps()["total_docs"], 1)
        with self.s.reader() as db:
            self.assertNotIn("source_role", [r[1] for r in db.execute("PRAGMA table_info(documents)")])

    def test_public_zhihu_only(self):
        for err in ("HTTP 403", "blocked"):
            response = subprocess.CompletedProcess([], 2, stdout="", stderr=err)
            with (
                patch.object(helper, "CNSCRAPER_PY", sys.executable),
                patch.object(helper.subprocess, "run", return_value=response) as call,
            ):
                result = helper._try_zhihu_api("https://zhuanlan.zhihu.com/p/123")
                self.assertEqual(result, (False, "", "blocked"))
                script = call.call_args.args[0][2]
                compile(script, "<public-reader>", "exec")
                self.assertFalse(
                    any(t in script.lower() for t in ("cookie", "read_text", "open(", "path.home"))
                )
                self.assertIn("allow_redirects=False", script)
