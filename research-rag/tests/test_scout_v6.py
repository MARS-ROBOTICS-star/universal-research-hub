"""Offline regression & replay tests for universal-research-hub v6.0 and research-rag fixes."""

import ast
import asyncio
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HUB = Path(
    os.environ.get(
        "RESEARCH_HUB_DIR",
        ROOT.parent / "skill"
        if (ROOT.parent / "skill").is_dir()
        else Path.home() / ".gemini/config/skills/universal-research-hub",
    )
)
sys.path[:0] = [str(ROOT), str(HUB / "scripts")]
os.environ.update(
    EMBED_PROVIDER="none",
    RESEARCH_IGNORE_DOTENV="1",
    PYTHONDONTWRITEBYTECODE="1",
    OPENBLAS_NUM_THREADS="1",
)

import research_helper as rh
import run_state
import scout
import store


def _cand(url, author="Alice", subtopic="s", role="root", parent=0, refresh=False, score_val=4):
    return dict(
        url=url,
        title=f"Title {url}",
        author=author,
        tier="A",
        subtopic=subtopic,
        modality="article",
        why="high signal primary material",
        role=role,
        parent_doc_id=parent,
        relevance=5,
        quality=score_val,
        teaching=score_val,
        links=score_val,
        refresh=refresh,
    )


class ScoutV6Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.s = store.TopicStore("v6demo", self.root)
        self.s.init_topic("goal", ["s", "s2"])

    def _start(self, **kw):
        return run_state.session(self.s, "start", "", dict(goal="learn", **kw))["run_id"]

    def test_x_local_reuse_does_not_burn_quota_or_drop_second_post(self):
        # Pre-ingest two X threads locally
        self.s.ingest_document(
            url="https://x.com/usera/status/1001",
            title="Thread A",
            text="rich thread A " * 100,
            subtopic="s",
            author="usera",
            skip_embed=True,
        )
        self.s.ingest_document(
            url="https://x.com/userb/status/1002",
            title="Thread B",
            text="rich thread B " * 100,
            subtopic="s",
            author="userb",
            skip_embed=True,
        )
        rid = self._start(max_docs=6)
        cands = [
            _cand("https://x.com/usera/status/1001", author="usera"),
            _cand("https://x.com/userb/status/1002", author="userb"),
            _cand("https://x.com/userc/status/1003", author="userc"),
            _cand("https://x.com/userd/status/1004", author="userd"),
            _cand("https://x.com/usere/status/1005", author="usere"),
        ]
        res = run_state.session(
            self.s,
            "choose",
            rid,
            dict(wave=0, limit=6, questions=["q"], subtopics=["s"], checks=["c"], candidates=cands),
        )
        # Both pre-ingested X threads reused cleanly with 0 network quota;
        # exactly 2 new X threads selected in same wave (not dropped by microsecond loop!), 3rd capped.
        self.assertEqual(res["reused"], 2)
        self.assertEqual(len(res["selected"]), 2)
        st = run_state.session(self.s, "status", rid, {})
        self.assertEqual(st["used"]["x_thread"], 2)

    def test_refresh_failure_recovers_pre_ingested_fallback(self):
        # Simulate 3 pre-ingested Zhihu long answers marked refresh=True whose live refresh fails
        urls = [
            "https://www.zhihu.com/question/1/answer/101",
            "https://www.zhihu.com/question/2/answer/102",
            "https://www.zhihu.com/question/3/answer/103",
        ]
        for idx, u in enumerate(urls, 1):
            self.s.ingest_document(
                url=u,
                title=f"Zhihu {idx}",
                text=("detailed community post " * 250),
                subtopic="s",
                author=f"zh_{idx}",
                skip_embed=True,
            )
        rid = self._start(max_docs=6)
        cands = [_cand(u, author=f"zh_{i}", refresh=True) for i, u in enumerate(urls, 1)]
        sel = run_state.session(
            self.s,
            "choose",
            rid,
            dict(wave=0, limit=5, questions=["q"], subtopics=["s"], checks=["c"], candidates=cands),
        )
        self.assertEqual(len(sel["selected"]), 3)
        # Do NOT re-ingest (simulating 403/blocked refresh); close wave should recover all 3 fallbacks!
        closed = run_state.session(self.s, "close", rid, dict(wave=0, limitations=["blocked"]))
        self.assertEqual(len(closed["documents"]), 3)
        self.assertTrue(all(d["reused"] == 1 for d in closed["documents"]))
        self.assertNotEqual(closed["stop"], "no_verified_roots")
        self.assertTrue(any("recovered 3" in x for x in closed["limitations"]))

    def test_store_refuses_degrading_overwrite(self):
        u = "https://x.com/author/status/2091872097723359673"
        rich = "Full post + 49 replies detail. " * 350  # ~10,850 chars
        stub = "Short main post only. " * 100  # ~2,200 chars (<55% of 10,850)
        first = self.s.ingest_document(url=u, title="Thread", text=rich, subtopic="s", skip_embed=True)
        self.assertTrue(first["ok"])
        second = self.s.ingest_document(url=u, title="Thread", text=stub, subtopic="s", skip_embed=True)
        self.assertTrue(second["ok"])
        self.assertEqual(second["status"], "kept_richer_existing")
        self.assertEqual(second["doc_id"], first["doc_id"])
        # Verify inside a run with refresh=True: attaches richer existing doc and refunds budget
        rid = self._start(max_docs=2)
        run_state.session(
            self.s,
            "choose",
            rid,
            dict(
                wave=0,
                limit=2,
                questions=["q"],
                subtopics=["s"],
                checks=["c"],
                candidates=[_cand(u, author="author", refresh=True)],
            ),
        )
        third = self.s.ingest_document(
            url=u, title="Thread", text=stub, subtopic="s", source_role="root", run_id=rid, skip_embed=True
        )
        self.assertEqual(third["status"], "kept_richer_existing")
        st = run_state.session(self.s, "status", rid, {})
        self.assertEqual(st["used"]["docs"], 0)
        self.assertEqual(len(st["documents"]), 1)
        self.assertEqual(st["documents"][0]["char_len"], len(rich))

    def test_single_author_diversity_and_cap(self):
        rid = self._start(max_docs=6)
        cands = [
            _cand(f"https://blog.example.org/p{i}", author="cameron", subtopic="s", score_val=5)
            for i in range(5)
        ] + [
            _cand("https://a.example.org/1", author="alice", subtopic="s", score_val=4),
            _cand("https://b.example.org/1", author="bob", subtopic="s2", score_val=4),
        ]
        res = run_state.session(
            self.s,
            "choose",
            rid,
            dict(
                wave=0,
                limit=4,
                max_per_author=2,
                questions=["q"],
                subtopics=["s", "s2"],
                checks=["c"],
                candidates=cands,
            ),
        )
        authors = [x["author"] for x in res["selected"]]
        self.assertLessEqual(authors.count("cameron"), 2)
        self.assertIn("alice", authors)
        self.assertIn("bob", authors)

    def test_scout_end_to_end_offline_and_outbound_snowball(self):
        out_dir = self.root / "scout_run"

        def fake_discover(query, provider="searxng", limit=8):
            if provider == "x":
                return {
                    "ok": True,
                    "items": [
                        {
                            "url": "https://twitter.com/i/status/999001?s=20&utm_source=x",
                            "title": "Great X post",
                            "author": "builder_x",
                            "snippet": "Practical workflow",
                            "engagement": {"likes": 500},
                            "platform": "x",
                        }
                    ],
                }
            if provider == "github":
                return {
                    "ok": True,
                    "items": [
                        {
                            "url": "https://github.com/org/awesome-tool",
                            "title": "org/awesome-tool",
                            "author": "org",
                            "snippet": "Open source tool",
                            "engagement": {"stars": 4200},
                            "platform": "github",
                        }
                    ],
                }
            return {
                "ok": True,
                "items": [
                    {
                        "url": "https://x.com/builder_x/status/999001",  # duplicate of twitter.com/i/status/999001!
                        "title": "Great X post canonical",
                        "author": "builder_x",
                        "snippet": "Duplicate via web",
                        "platform": "x",
                    },
                    {
                        "url": "https://blog.example.org/guide?utm_medium=social",
                        "title": "Deep Guide",
                        "author": "writer1",
                        "snippet": "Long essay",
                        "platform": "web",
                    },
                ],
            }

        buf = io.StringIO()
        with (
            patch.object(rh, "discover_items", side_effect=fake_discover),
            patch.object(scout.time, "sleep") as mock_sleep,
            contextlib.redirect_stdout(buf),
        ):
            rc = scout.cmd_scout_search(
                scout.build_parser().parse_args(
                    [
                        "scout-search",
                        "--out-dir",
                        str(out_dir),
                        "-q",
                        "topic alpha",
                        "-q",
                        "x:topic beta",
                        "-q",
                        "x:topic gamma",
                        "-q",
                        "x:topic delta",  # 3rd X query must be capped!
                        "--platforms",
                        "searxng,github",
                    ]
                )
            )
        self.assertEqual(rc, 0)
        s_out = json.loads(buf.getvalue())
        # twitter.com/i/status/999001 and x.com/builder_x/status/999001 collapsed into 1!
        self.assertEqual(s_out["total_candidates"], 3)
        self.assertEqual(s_out["x_quota"]["x_searches_used"], 2)
        self.assertTrue(mock_sleep.called)
        self.assertEqual(s_out["provider_status"]["x"][-1]["error"], "x_search_cap_reached")

        # Import Zhihu MCP payload (1 summary_only + 1 full_text answer with outbound links)
        zh_file = self.root / "zhihu.json"
        zh_file.write_text(
            json.dumps(
                {
                    "items": [
                        {
                            "url": "https://zhuanlan.zhihu.com/p/777888",
                            "title": "专栏摘要",
                            "author": "z_col",
                            "voteup_count": 320,
                            "snippet": "摘要而已",
                        },
                        {
                            "url": "https://www.zhihu.com/question/10/answer/20",
                            "title": "一线长答",
                            "author": "z_ans",
                            "voteup_count": 880,
                            "content": (
                                "这是一篇非常扎实的长回答，推荐大家看 "
                                "https://arxiv.org/pdf/2504.13837 和 https://github.com/org/awesome-tool "
                                "以及忽略噪声 https://zhida.zhihu.com/search?q=abc "
                                "和图片 https://pic1.zhimg.com/a.png 。"
                            )
                            * 8,
                        },
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = scout.cmd_scout_import(
                scout.build_parser().parse_args(
                    ["scout-import", "--out-dir", str(out_dir), "--file", str(zh_file), "--platform", "zhihu"]
                )
            )
        self.assertEqual(rc2, 0)
        imp_out = json.loads(buf2.getvalue())
        self.assertEqual(imp_out["docs_saved"], 1)

        # Now fetch remaining candidates: X thread + blog (blog also cites arxiv.org/pdf/2504.13837!)
        def fake_fetch_clean(url, tier="auto", max_chars=0):
            if "x.com" in url:
                return {
                    "ok": True,
                    "tier_used": "x_thread",
                    "content": "Full X thread with 40 replies citing https://arxiv.org/pdf/2504.13837 " * 140,
                }
            return {
                "ok": True,
                "tier_used": "defuddle",
                "content": "Blog article citing https://arxiv.org/pdf/2504.13837 and https://example.org/ref " * 20,
            }

        buf3 = io.StringIO()
        with (
            patch.object(rh, "fetch_url_clean", side_effect=fake_fetch_clean),
            patch.object(scout.time, "sleep"),
            contextlib.redirect_stdout(buf3),
        ):
            rc3 = scout.cmd_scout_fetch(
                scout.build_parser().parse_args(
                    ["scout-fetch", "--out-dir", str(out_dir), "--ids", "1,2,3"]
                )
            )
        self.assertEqual(rc3, 0)
        f_out = json.loads(buf3.getvalue())
        self.assertTrue(len(f_out["fetched"]) >= 2)
        # Top outbound link should be arxiv.org/pdf/2504.13837 cited by 3 docs, and zhida/pic1 filtered out!
        top_links = [r["url"] for r in f_out["outbound_top20"]]
        self.assertIn("https://arxiv.org/pdf/2504.13837", top_links)
        self.assertEqual(f_out["outbound_top20"][0]["url"], "https://arxiv.org/pdf/2504.13837")
        self.assertEqual(f_out["outbound_top20"][0]["cited_by_count"], 3)
        self.assertFalse(any("zhida.zhihu.com" in u or "zhimg.com" in u for u in top_links))

        # Re-fetching X ID must reuse locally without burning X quota; force-refresh with stub must keep rich doc!
        buf4 = io.StringIO()
        with (
            patch.object(rh, "fetch_url_clean", return_value={"ok": True, "tier_used": "x_thread", "content": "tiny stub " * 50}),
            patch.object(scout.time, "sleep"),
            contextlib.redirect_stdout(buf4),
        ):
            scout.cmd_scout_fetch(
                scout.build_parser().parse_args(
                    ["scout-fetch", "--out-dir", str(out_dir), "--urls", "https://x.com/builder_x/status/999001"]
                )
            )
        f_reuse = json.loads(buf4.getvalue())
        self.assertEqual(len(f_reuse["reused"]), 1)
        self.assertEqual(len(f_reuse["fetched"]), 0)

        radar_text = (out_dir / "radar_index.md").read_text(encoding="utf-8")
        self.assertIn("https://zhuanlan.zhihu.com/p/777888", radar_text)
        self.assertIn("https://arxiv.org/pdf/2504.13837", radar_text)

    def test_workflow_x_query_not_skipped_and_collect_only_checkpoint(self):
        path = HUB / "scripts/deep_research_workflow.py"
        program = compile(path.read_text(encoding="utf-8"), str(path), "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        h = self.root / "fake_helper.py"
        h.write_text(
            """import subprocess, os, sys, json
args = sys.argv
if args[1] == 'discover':
    prov = args[args.index('--provider') + 1]
    q = args[2]
    if prov == 'x':
        u = 'https://x.com/alice/status/555123'
    else:
        u = 'https://example.org/' + prov + '_' + str(abs(hash(q)) % 1000)
    print(json.dumps(dict(ok=True, items=[dict(url=u, title='T ' + prov, snippet='s')])))
else:
    def val(k): return args[args.index(k) + 1]
    cmd = [os.environ['RESEARCH_RAG_BIN'], 'ingest', val('--ingest-topic'), '--stdin', '--title', val('--title'),
           '--url', args[2], '--run-id', val('--run-id'), '--wave', val('--wave'),
           '--subtopic', val('--subtopic'), '--role', val('--role'), '--author', val('--author'), '--no-embed']
    r = subprocess.run(cmd, input='body text ' + args[2], text=True, capture_output=True)
    print(json.dumps(dict(ok=r.returncode == 0)))
""",
            encoding="utf-8",
        )
        seen_models = []
        seen_roles = []
        context = {}

        async def agent(prompt, schema, role, model):
            seen_roles.append(role)
            seen_models.append(model)
            if role == "检索规划":
                # X query deliberately placed 3rd (previously skipped by `or jobs` bug!)
                return dict(queries=["first general query", "second query", "site:x.com frontier thread"])
            if "筛选" in role:
                return dict(
                    questions=["q1"],
                    subtopics=["s1"],
                    checks=[],
                    candidates=[
                        dict(
                            index=0,
                            role="root",
                            parent_doc_id=0,
                            subtopic="s1",
                            why="good",
                            author="bob",
                            tier="A",
                            modality="article",
                            relevance=5,
                            quality=4,
                            teaching=4,
                            links=4,
                            refresh=False,
                        ),
                        dict(
                            index=2,
                            role="root",
                            parent_doc_id=0,
                            subtopic="s1",
                            why="x post",
                            author="alice",
                            tier="A",
                            modality="community",
                            relevance=5,
                            quality=4,
                            teaching=4,
                            links=4,
                            refresh=False,
                        ),
                    ],
                )
            if role == "核对证据与问题覆盖":
                return dict(
                    root_gaps=[],
                    new_checks=[],
                    answers=[dict(question="q1", answer="ok", chunks=[1])],
                    verdicts=[],
                    audience_satisfied=True,
                    limitations=[],
                )
            if role == "证据整理与范文初筛":
                return dict(
                    cards=[],
                    exemplars=[
                        dict(
                            doc_id=1,
                            why="clear",
                            techniques=["hook"],
                            human=True,
                            analysis=dict(opening="a", bridge="b", pacing="c", visual="d", plain_language="e"),
                        ),
                        dict(
                            doc_id=2,
                            why="sharp",
                            techniques=["contrast"],
                            human=True,
                            analysis=dict(opening="a", bridge="b", pacing="c", visual="d", plain_language="e"),
                        ),
                    ],
                )
            raise AssertionError(f"should not reach writing phase in collect_only: {role}")

        async def parallel(items, fn):
            return await asyncio.gather(*(fn(i) for i in items))

        async def pipeline(items, fn):
            return [await fn(i) for i in items]

        context.update(
            args=dict(
                topic="xcheck",
                goal="verify x routing",
                mode="quick",
                max_docs=3,
                max_waves=1,
                collect_only=True,
            ),
            phase=lambda _: None,
            log=lambda _: None,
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
                    RESEARCH_VAULT_DIR=str(self.root / "wf_vault"),
                    RESEARCH_STYLE_BANK_DIR=str(self.root / "wf_bank"),
                ),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            asyncio.run(eval(program, context))

        # 1) X query in 3rd position was actually booked & executed!
        self.assertGreaterEqual(context["state"]["used"]["x_search"], 1)
        # 2) Never touched inherit model (immune to dual-model Plan Mode deadlock!)
        self.assertTrue(all(m == "flash_lite" for m in seen_models))
        self.assertNotIn("叙事设计", seen_roles)
        # 3) radar_index.md, style_candidates.json, checkpoint.json all persisted!
        folder = Path(context["folder"])
        self.assertTrue((folder / "radar_index.md").is_file())
        self.assertTrue((folder / "style_candidates.json").is_file())
        self.assertTrue((folder / "checkpoint.json").is_file())
        sc = json.loads((folder / "style_candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(len(sc), 2)

    def test_offline_replay_large_community_batch(self):
        csv_env = os.environ.get("REPLAY_POSTS_CSV", "").strip()
        rows = []
        if csv_env and Path(csv_env).is_file():
            with Path(csv_env).open("r", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    u = (
                        r.get("链接")
                        or r.get("url")
                        or next((v for v in r.values() if str(v).startswith("http")), "")
                    )
                    if u:
                        rows.append(
                            {
                                "url": u,
                                "title": r.get("标题") or r.get("主题") or u,
                                "author": r.get("作者") or "",
                                "snippet": r.get("状态") or "",
                            }
                        )
        else:
            for i in range(365):
                rows.append(
                    {
                        "url": f"https://www.zhihu.com/question/{1000 + i}/answer/{2000 + i}",
                        "title": f"社区经验分享 #{i}",
                        "author": f"zh_user_{i % 60}",
                        "snippet": "summary_only",
                    }
                )
            for i in range(41):
                rows.append(
                    {
                        "url": f"https://x.com/builder_{i}/status/{9000000 + i}",
                        "title": f"Thread #{i}",
                        "author": f"builder_{i}",
                        "snippet": "summary_only",
                    }
                )
        self.assertGreaterEqual(len(rows), 406)
        out_dir = self.root / "replay_large"
        imp_json = self.root / "replay_posts.json"
        imp_json.write_text(json.dumps({"items": rows}, ensure_ascii=False), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            rc = scout.cmd_scout_import(
                scout.build_parser().parse_args(
                    ["scout-import", "--out-dir", str(out_dir), "--file", str(imp_json), "--mode", "candidates"]
                )
            )
        self.assertEqual(rc, 0)
        cand_data = json.loads((out_dir / "candidates.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cand_data["items"]), 406)
        radar = (out_dir / "radar_index.md").read_text(encoding="utf-8")
        self.assertIn("`zhihu`", radar)
        self.assertIn("`x`", radar)


if __name__ == "__main__":
    unittest.main()
