#!/usr/bin/env python3
"""Deterministic helper CLI for universal-research-hub v5.0.

Subcommands:
  fetch-clean <url>    Domain-aware clean full-text extraction:
                       L0: PDF (PyMuPDF) / Zhihu v4 API / Reddit (agent-reach)
                       L1-L3: defuddle -> agent-reach web read (no browser launch)
                       Optional --ingest-topic to pipe directly into research-rag.
  gh-arch <owner/repo> Extract GitHub repository architecture, directory tree & README via gh api.
  resolve-urls <u...>  Batch resolve redirect URLs with alive / guarded_403 / dead verdicts.
  verify-bvid <bv...>  Batch verify Bilibili BV IDs via public view API with buvid3.
  yt-sub <url>         Extract clean deduplicated subtitles (YouTube/Bilibili) via latest yt-dlp
                       reusing running daily Chrome cookies via the existing local profile (zero popups).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HOME = Path.home()
DEFUDDLE_BIN = os.environ.get("DEFUDDLE_BIN") or shutil.which("defuddle") or ""
AGENT_REACH_BIN = (
    os.environ.get("AGENT_REACH_BIN")
    or shutil.which("agent-reach")
    or str(HOME / ".local/bin/agent-reach")
)
CHUBBY_PY = os.environ.get("CHUBBY_PY") or str(HOME / "tools/chubbyskills-venv/bin/python")
CNSCRAPER_PY = os.environ.get("CNSCRAPER_PY") or str(HOME / ".local/share/cn-scraper-mcp-venv/bin/python")
RAG_PY = os.environ.get("RESEARCH_RAG_PY") or str(HOME / "tools/research-rag/.venv/bin/python")
RAG_BIN = (
    os.environ.get("RESEARCH_RAG_BIN")
    or shutil.which("research-rag")
    or str(HOME / ".local/bin/research-rag")
)
GH_BIN = (
    os.environ.get("GH_BIN")
    or shutil.which("gh")
    or (str(HOME / ".local/bin/gh") if (HOME / ".local/bin/gh").exists() else "/usr/bin/gh")
)

YTDLP_CANDIDATES = (
    os.environ.get("YTDLP_BIN") or "",
    shutil.which("yt-dlp") or "",
    str(HOME / "tools/chubbyskills-venv/bin/yt-dlp"),
    str(HOME / "tools/agent-reach-venv/bin/yt-dlp"),
    str(HOME / ".local/bin/yt-dlp"),
)
YTDLP_BIN = next((p for p in YTDLP_CANDIDATES if p and Path(p).exists()), "")

NODE_BIN = os.environ.get("NODE_BIN") or shutil.which("node") or "node"
NODE_BIN_DIR = str(Path(NODE_BIN).parent) if "/" in NODE_BIN else ""


def blocked(text):
    return any(m in text.lower()[:2400] for m in BLOCKED_MARKERS) or bool(
        re.search(
            r"(?i)\b(?:403|401|429|waf|captcha|login required|sign in to confirm|login wall|network.blocked|rate.limited)\b|验证码|请登录|安全验证|登录后",
            text[:2400],
        )
    )


def clean_error(text):
    return "blocked" if blocked(str(text)) else "unavailable"


def safe_url(url):
    x = urllib.parse.urlsplit(url)
    return (
        x.scheme in ("http", "https")
        and x.hostname
        and not (x.username or x.password)
        and not any(
            re.search(r"(?i)(token|api.?key|authorization|cookie|signature|password|^sig$)", k)
            for k, v in urllib.parse.parse_qsl(x.query)
        )
    )


def check_source(text):
    if re.search(
        r"(?im)(?:^|\s)(?:set-cookie|cookie|authorization|(?:[A-Za-z_]*API_KEY))\s*[:=]|\bsk-[A-Za-z0-9_-]{16,}",
        text,
    ):
        raise ValueError("unsafe response")
    return text


UA = (
    "Mozilla/5.0 (X11; Linux x86_64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36"
)

BLOCKED_MARKERS = (
    "just a moment...",
    "attention required! | cloudflare",
    "verify you are human",
    "enable javascript and cookies to continue",
    "access denied",
    "403 forbidden",
    "captcha",
    "blocked by network security",
    "请您登录后查看更多",
    "account/unhuman",
    "need_login=true",
    ".theme-light,:root{",
)

ZHIHU_ARTICLE_RE = re.compile(r"https?://zhuanlan\.zhihu\.com/p/(\d+)")
ZHIHU_ANSWER_RE = re.compile(r"https?://(?:www\.)?zhihu\.com/question/\d+/answer/(\d+)")
X_STATUS_RE = re.compile(r"https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/[^/]+/status/(\d+)", re.I)
REDDIT_POST_RE = re.compile(
    r"https?://(?:www\.|old\.|np\.)?reddit\.com/r/[^/]+/comments/[a-z0-9]+", re.I
)
DISCOVER_PROVIDERS = ("searxng", "exa", "x", "github", "youtube", "bilibili", "arxiv")


def _node_env() -> dict[str, str]:
    env = os.environ.copy()
    path = env.get("PATH", "")
    if NODE_BIN_DIR and NODE_BIN_DIR not in path:
        env["PATH"] = f"{NODE_BIN_DIR}:{path}" if path else NODE_BIN_DIR
    return env


def _looks_blocked(text: str) -> bool:
    low = text.strip().lower()
    if len(low) < 200:
        return True
    head = low[:1200]
    return any(m in head for m in BLOCKED_MARKERS)


def _clean_markdown_noise(text: str) -> str:
    """Strip common web boilerplate (Zhihu Zhida tracking links, empty image stubs, excess blanks)."""
    # Unwrap Zhihu Zhida inline search links: [term](https://zhida.zhihu.com/search?...) -> term
    text = re.sub(r"\[([^\]]+)\]\(https?://zhida\.zhihu\.com/[^\)]+\)", r"\1", text)
    # Remove bare Zhida URLs
    text = re.sub(r"https?://zhida\.zhihu\.com/\S+", "", text)
    # Remove empty/data-uri markdown images
    text = re.sub(r"!\[[^\]]*\]\(data:image/[^\)]+\)", "", text)
    text = re.sub(r"!\[\]\([^\)]+\)", "", text)
    # Remove common Zhihu nav/login lines at top
    lines = text.splitlines()
    cleaned = []
    skip_exact = {
        "登录/注册",
        "知乎",
        "首页",
        "知学堂",
        "等你来答",
        "直答",
        "切换模式",
        "下载App",
        "无障碍",
    }
    for ln in lines:
        s = ln.strip()
        if s in skip_exact:
            continue
        cleaned.append(ln)
    out = "\n".join(cleaned)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def _html_to_markdown(raw_html: str) -> str:
    """Convert HTML fragment to clean Markdown (uses markdownify if available, else clean regex)."""
    raw_html = re.sub(r"<script[^>]*>.*?</script>", "", raw_html, flags=re.S | re.I)
    raw_html = re.sub(r"<style[^>]*>.*?</style>", "", raw_html, flags=re.S | re.I)
    # Strip Zhihu Zhida anchor tags while preserving inner text
    raw_html = re.sub(
        r'<a[^>]+href="https?://zhida\.zhihu\.com[^"]*"[^>]*>(.*?)</a>',
        r"\1",
        raw_html,
        flags=re.S | re.I,
    )

    def link(m):
        target = html.unescape(m.group(2))
        label = re.sub(r"<[^>]*>", "", m.group(3))
        return f"[{label}]({target})" if safe_url(target) else label

    raw_html = re.sub(
        r"""<a\b[^>]*?href=(["'])(.*?)\1[^>]*>(.*?)</a>""", link, raw_html, flags=re.S | re.I
    )
    raw_html = re.sub(r"<h1[^>]*>(.*?)</h1>", r"\n# \1\n", raw_html, flags=re.S | re.I)
    raw_html = re.sub(r"<h2[^>]*>(.*?)</h2>", r"\n## \1\n", raw_html, flags=re.S | re.I)
    raw_html = re.sub(r"<h3[^>]*>(.*?)</h3>", r"\n### \1\n", raw_html, flags=re.S | re.I)
    raw_html = re.sub(r"<h4[^>]*>(.*?)</h4>", r"\n#### \1\n", raw_html, flags=re.S | re.I)
    raw_html = re.sub(r"<li[^>]*>(.*?)</li>", r"\n- \1", raw_html, flags=re.S | re.I)
    raw_html = re.sub(r"<blockquote[^>]*>(.*?)</blockquote>", r"\n> \1\n", raw_html, flags=re.S | re.I)
    raw_html = re.sub(
        r"<pre[^>]*><code[^>]*>(.*?)</code></pre>", r"\n```\n\1\n```\n", raw_html, flags=re.S | re.I
    )
    raw_html = re.sub(r"<code[^>]*>(.*?)</code>", r"`\1`", raw_html, flags=re.S | re.I)
    raw_html = re.sub(r"<(?:strong|b)[^>]*>(.*?)</(?:strong|b)>", r"**\1**", raw_html, flags=re.S | re.I)
    raw_html = re.sub(r"<br\s*/?>", "\n", raw_html, flags=re.I)
    raw_html = re.sub(r"</p\s*>", "\n\n", raw_html, flags=re.I)
    raw_html = re.sub(r"<[^>]+>", "", raw_html)
    text = html.unescape(raw_html)
    return _clean_markdown_noise(text)


def _try_zhihu_api(url: str) -> tuple[bool, str, str]:
    m_art = ZHIHU_ARTICLE_RE.search(url)
    m_ans = ZHIHU_ANSWER_RE.search(url)
    if not m_art and not m_ans:
        return False, "", "not a zhihu article/answer URL"
    if not Path(CNSCRAPER_PY).exists():
        return False, "", "cn-scraper-mcp-venv python not found"

    if m_art:
        aid = m_art.group(1)
        api_url = f"https://zhuanlan.zhihu.com/api/articles/{aid}"
        kind = "article"
    else:
        ans_id = m_ans.group(1)
        api_url = (
            f"https://www.zhihu.com/api/v4/answers/{ans_id}"
            "?include=content,voteup_count,comment_count,author,question"
        )
        kind = "answer"

    # Only public responses here. The helper never imports a separate login profile.
    code = (
        "import sys\n"
        "from curl_cffi import requests\n"
        "api_url, ref = sys.argv[1], sys.argv[2]\n"
        "r = requests.get(api_url, headers={'Accept':'application/json', 'Referer':ref}, "
        "timeout=15, allow_redirects=False)\n"
        "if r.status_code != 200:\n"
        "    sys.stderr.write('blocked' if 300 <= r.status_code < 400 else f'HTTP {r.status_code}')\n"
        "    sys.exit(2)\n"
        "print(r.text)\n"
    )
    try:
        env = os.environ.copy()
        env["ALL_PROXY"] = ""
        env["all_proxy"] = ""
        r = subprocess.run(
            [CNSCRAPER_PY, "-c", code, api_url, url], capture_output=True, text=True, timeout=25, env=env
        )
        if r.returncode != 0:
            return False, "", "blocked" if r.stderr == "blocked" else clean_error(r.stderr or r.stdout)
        if blocked(r.stdout):
            return False, "", "blocked"
        payload = json.loads(r.stdout)
        body_html = payload.get("content") or ""
        if not body_html:
            return False, "", "empty zhihu content"
        author = (payload.get("author") or {}).get("name") or ""
        votes = payload.get("voteup_count", 0)
        comments = payload.get("comment_count", 0)
        if kind == "article":
            title = payload.get("title") or f"Zhihu Article {m_art.group(1)}"
        else:
            title = (payload.get("question") or {}).get("title") or f"Zhihu Answer {m_ans.group(1)}"
        md_body = _html_to_markdown(body_html)
        full = f"# {title}\n\n> 作者：{author} | 赞同：{votes} | 评论：{comments} | 来源：{url}\n\n{md_body}"
        if len(md_body) >= 120:
            return True, full, ""
        return False, full, f"zhihu body too short ({len(md_body)} chars)"
    except Exception as exc:
        return False, "", f"zhihu api error: {exc}"


def _try_reddit_native(url: str) -> tuple[bool, str, str]:
    if not REDDIT_POST_RE.search(url):
        return False, "", "not a reddit post URL"
    if Path(AGENT_REACH_BIN).exists():
        try:
            r = subprocess.run(
                [AGENT_REACH_BIN, "reddit", "read", url, "--backend", "public-web"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            raw = (r.stdout or "").strip()
            data = json.loads(raw) if raw.startswith("{") else {}
            if data.get("ok"):
                items = data.get("items") or []
                parts = []
                for it in items:
                    title = it.get("title") or ""
                    body = it.get("text") or it.get("body") or ""
                    if title:
                        parts.append(f"# {title}")
                    if body:
                        parts.append(str(body))
                out = _clean_markdown_noise("\n\n".join(parts))
                if len(out) >= 150 and not _looks_blocked(out):
                    return True, out, ""
            err_msg = ((data.get("error") or {}).get("message") or "").strip()
            if (
                "blocked by network security" in err_msg.lower()
                or "refused this network" in err_msg.lower()
            ):
                return False, "", f"reddit network-blocked: {err_msg[:180]}"
        except Exception as exc:
            return False, "", f"reddit cli error: {exc}"
    return (
        False,
        "",
        "reddit direct read unavailable on current network (use last30days or search snippets)",
    )


def _try_pdf_native(url: str) -> tuple[bool, str, str]:
    """Download and extract clean page-anchored Markdown from a PDF URL via PyMuPDF."""
    py_bin = RAG_PY if Path(RAG_PY).exists() else CHUBBY_PY
    if not Path(py_bin).exists():
        return False, "", "PyMuPDF python venv not found"

    parsed = urllib.parse.urlparse(url)
    is_pdf_ext = parsed.path.lower().endswith(".pdf")
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": UA,
                "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if not is_pdf_ext and "application/pdf" not in ctype:
                return False, "", "not a PDF response"
            data = resp.read(60 * 1024 * 1024 + 1)
            if len(data) > 60 * 1024 * 1024:
                return False, "", "oversize"
        if not data.startswith(b"%PDF"):
            return False, "", "response bytes not valid PDF"
        with tempfile.TemporaryDirectory(prefix="fetch-pdf-") as tmp:
            pdf_p = Path(tmp) / "doc.pdf"
            pdf_p.write_bytes(data)
            code = (
                "import sys,json; from parsers import extract_pdf_to_markdown_and_chunks as parse; "
                "from pathlib import Path; md,_,stats=parse(Path(sys.argv[1])); "
                "print(json.dumps([md,stats],ensure_ascii=False))"
            )
            r = subprocess.run(
                [py_bin, "-c", code, str(pdf_p)],
                cwd=Path(RAG_BIN).resolve().parent,
                capture_output=True,
                text=True,
                timeout=60,
            )
            out = (r.stdout or "").strip()
            if r.returncode == 0:
                md, stats = json.loads(out)
                if len(md) >= 200:
                    return True, md, json.dumps(stats)
            return False, out, (r.stderr or f"pdf extract len={len(out)}").strip()[:200]
    except Exception as exc:
        return False, "", f"pdf fetch error: {exc}"


def _try_defuddle(url: str) -> tuple[bool, str, str]:
    if not Path(DEFUDDLE_BIN).exists():
        return False, "", "defuddle not found"
    try:
        r = subprocess.run(
            [DEFUDDLE_BIN, "parse", url, "--md"],
            capture_output=True,
            text=True,
            timeout=25,
            env=_node_env(),
        )
        out = _clean_markdown_noise(r.stdout or "")
        if r.returncode == 0 and not _looks_blocked(out):
            return True, out, ""
        return False, out, (r.stderr or f"exit={r.returncode} len={len(out)}").strip()[:200]
    except Exception as exc:
        return False, "", str(exc)


def _try_x_thread(url: str) -> tuple[bool, str, str]:
    """Read an X/Twitter post + replies via agent-reach (bound to daily Chrome, never pops blank browser)."""
    if not X_STATUS_RE.search(url):
        return False, "", "not an X status URL"
    if not Path(AGENT_REACH_BIN).exists():
        return False, "", "agent-reach not found"
    try:
        r = subprocess.run(
            [AGENT_REACH_BIN, "twitter", "thread", url, "--timeout", "35"],
            capture_output=True,
            text=True,
            timeout=45,
        )
        raw = (r.stdout or "").strip()
        data = json.loads(raw) if raw.startswith("{") else {}
        if data.get("ok"):
            items = data.get("items") or []
            if not items:
                return False, "", "empty x thread"
            parts = []
            for idx, it in enumerate(items):
                author = it.get("author") or ""
                pub = it.get("published_at") or ""
                text = str(it.get("text") or "").strip()
                item_url = it.get("url") or ""
                if idx == 0:
                    parts.append(f"# X Post by {author or 'unknown'}\n\n> 来源：{item_url or url} | 时间：{pub}\n\n{text}")
                else:
                    parts.append(f"### Reply {idx} · {author} ({pub})\n\n{text}")
            full = _clean_markdown_noise("\n\n".join(parts))
            if len(full) >= 40:
                return True, full, ""
            return False, full, "x thread too short"
        err = data.get("error") or {}
        code = str(err.get("code") or "").upper()
        if code in ("NEED_LOGIN", "RATE_LIMITED", "PLATFORM_BLOCKED", "BUSY"):
            return False, "", "blocked"
        return False, "", clean_error(err.get("message") or r.stderr or raw[:200])
    except Exception as exc:
        return False, "", clean_error(exc)


def _try_agent_reach_read(url: str) -> tuple[bool, str, str]:
    if not Path(AGENT_REACH_BIN).exists():
        return False, "", "agent-reach not found"
    try:
        r = subprocess.run(
            [AGENT_REACH_BIN, "web", "read", url, "--timeout", "25"],
            capture_output=True,
            text=True,
            timeout=35,
        )
        raw = (r.stdout or "").strip()
        data = json.loads(raw) if raw.startswith("{") else {}
        if data.get("ok"):
            items = data.get("items") or []
            text = _clean_markdown_noise("\n\n".join(str(it.get("text") or "") for it in items))
            if not _looks_blocked(text):
                return True, text, ""
            return False, text, f"too short or blocked (len={len(text)})"
        err = data.get("error") or {}
        return False, "", str(err.get("message") or r.stderr or raw[:200])
    except Exception as exc:
        return False, "", str(exc)


def _maybe_ingest_to_rag(args: argparse.Namespace, content: str, saved_path: Path | None) -> dict | None:
    topic = getattr(args, "ingest_topic", "") or ""
    if not topic:
        return None
    if not content or not Path(RAG_BIN).is_file():
        return {"ok": False, "error": "missing_input_or_cli"}
    check_source(content)
    title = getattr(args, "title", "") or args.url
    cmd = [
        RAG_BIN,
        "ingest",
        topic,
        "--title",
        title,
        "--url",
        args.url,
        "--tier",
        getattr(args, "tier_rank", "B"),
        "--role",
        getattr(args, "role", "branch"),
        "--subtopic",
        getattr(args, "subtopic", "general"),
        "--modality",
        getattr(args, "modality", "article"),
        "--wave",
        str(getattr(args, "wave", 0)),
    ]
    if getattr(args, "run_id", ""):
        cmd.extend(["--run-id", args.run_id, "--defer-embed"])
    if getattr(args, "author", ""):
        cmd.extend(["--author", args.author])
    if getattr(args, "extraction", None):
        cmd.extend(["--extraction", json.dumps(args.extraction)])
    if getattr(args, "exemplar", False):
        cmd.append("--exemplar")
    if saved_path and saved_path.is_file():
        cmd.extend(["--file", str(saved_path)])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=115)
    else:
        cmd.append("--stdin")
        r = subprocess.run(cmd, input=content, capture_output=True, text=True, timeout=115)
    try:
        obj = json.loads(r.stdout)
        if r.returncode:
            obj["ok"] = False
        return obj
    except Exception:
        return {"ok": False, "error": "invalid_ingest_response"}


def fetch_url_clean(url: str, *, tier: str = "auto", max_chars: int = 0) -> dict:
    """Programmatic full-text fetch with strict block short-circuiting."""
    if not safe_url(url):
        return {"ok": False, "url": url, "error": "invalid_url"}
    fn_map = {
        "x_thread": _try_x_thread,
        "zhihu_api": _try_zhihu_api,
        "reddit": _try_reddit_native,
        "pdf": _try_pdf_native,
        "defuddle": _try_defuddle,
        "reach": _try_agent_reach_read,
    }
    if tier != "auto":
        tiers = [tier]
    else:
        tiers = []
        if X_STATUS_RE.search(url):
            tiers = ["x_thread"]
        elif REDDIT_POST_RE.search(url):
            # A positive block signal terminates this source immediately.
            tiers = ["reddit", "defuddle", "reach"]
        else:
            if ZHIHU_ARTICLE_RE.search(url) or ZHIHU_ANSWER_RE.search(url):
                tiers.append("zhihu_api")
            if (
                urllib.parse.urlparse(url).path.lower().endswith(".pdf")
                or "/pdf/" in url.lower()
            ):
                tiers.append("pdf")
            if "pdf" not in tiers:
                tiers.extend(["defuddle", "reach"])

    attempts = []
    chosen_tier = None
    content = ""
    extraction = {}
    modality = "article"
    for t in tiers:
        ok, text, err = fn_map[t](url)
        if not ok and (blocked(err) or blocked(text) or err == "blocked"):
            attempts.append({"tier": t, "ok": False, "error": "blocked"})
            return {
                "ok": False,
                "url": url,
                "tier_used": None,
                "chars": 0,
                "content": "",
                "truncated": False,
                "partial": False,
                "extraction": {"partial": False},
                "modality": modality,
                "attempts": attempts,
                "error": "blocked",
            }
        attempts.append(
            {
                "tier": t,
                "ok": ok,
                "chars": len(text),
                "error": None if ok else ("oversize" if err == "oversize" else "unavailable"),
            }
        )
        if ok and t == "pdf":
            extraction = json.loads(err or "{}")
            modality = "report_pdf"
        if ok:
            chosen_tier = t
            content = text
            break

    truncated = bool(extraction.get("partial"))
    check_source(content)
    if content and max_chars > 0 and len(content) > max_chars:
        content = content[:max_chars] + "\n\n...[truncated]"
        truncated = True
    extraction["partial"] = truncated
    return {
        "ok": chosen_tier is not None,
        "url": url,
        "tier_used": chosen_tier,
        "chars": len(content),
        "content": content,
        "truncated": truncated,
        "partial": truncated,
        "extraction": extraction,
        "modality": modality,
        "attempts": attempts,
        "error": None if chosen_tier is not None else "unavailable",
    }


def cmd_fetch_clean(args: argparse.Namespace) -> int:
    # Smart truncation: unlimited by default when writing to disk (--out) or ingesting into RAG
    effective_max = args.max_chars
    if effective_max is None:
        effective_max = 0 if (args.out or args.ingest_topic) else 12000

    res = fetch_url_clean(args.url, tier=args.tier, max_chars=effective_max)
    chosen_tier = res["tier_used"]
    content = res["content"]
    truncated = res["truncated"]
    attempts = res["attempts"]
    if res["modality"] == "report_pdf" and args.modality == "article":
        args.modality = "report_pdf"
    args.extraction = res["extraction"]

    saved_path: Path | None = None
    if args.out and content:
        saved_path = Path(args.out).expanduser()
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        saved_path.write_text(content, encoding="utf-8")

    rag_res = _maybe_ingest_to_rag(args, content, saved_path)

    result = {
        "ok": chosen_tier is not None and (not args.ingest_topic or bool((rag_res or {}).get("ok"))),
        "extraction": args.extraction,
        "url": args.url,
        "tier_used": chosen_tier,
        "chars": len(content),
        "truncated": truncated,
        "saved_to": str(saved_path) if saved_path else None,
        "rag_ingest": rag_res,
        "attempts": attempts,
    }
    if not args.out and not args.ingest_topic:
        result["content"] = content
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def cmd_gh_arch(args: argparse.Namespace) -> int:
    """Extract GitHub repository architecture, directory tree, docs list, and README via gh api."""
    repo = args.repo.strip().removeprefix("https://github.com/").strip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        print(json.dumps({"ok": False, "error": "invalid_repo"}))
        return 1

    def _gh_json(endpoint: str) -> dict | list:
        r = subprocess.run([GH_BIN, "api", endpoint], capture_output=True, text=True, timeout=25)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip()[:240])
        return json.loads(r.stdout)

    try:
        meta = _gh_json(f"repos/{repo}")
        default_branch = meta.get("default_branch") or "main"
        tree_data = _gh_json(f"repos/{repo}/git/trees/{default_branch}?recursive=1")
        tree_items = tree_data.get("tree") if isinstance(tree_data, dict) else []

        readme_text = ""
        try:
            rd = _gh_json(f"repos/{repo}/readme")
            if isinstance(rd, dict) and rd.get("content"):
                readme_text = base64.b64decode(rd["content"]).decode("utf-8", errors="replace")
        except Exception as exc:
            if blocked(str(exc)):
                raise

        top_dirs = sorted(
            {it["path"].split("/")[0] + "/" for it in tree_items if "/" in it.get("path", "")}
        )
        top_files = sorted([it["path"] for it in tree_items if "/" not in it.get("path", "")])
        depth2 = sorted(
            [
                it["path"] + ("/" if it.get("type") == "tree" else "")
                for it in tree_items
                if it.get("path", "").count("/") <= 1
            ]
        )[: args.max_files]
        doc_files = sorted(
            [
                it["path"]
                for it in tree_items
                if it.get("type") == "blob"
                and (
                    it["path"].lower().endswith((".md", ".rst"))
                    and any(
                        k in it["path"].lower()
                        for k in (
                            "arch",
                            "design",
                            "doc",
                            "guide",
                            "spec",
                            "overview",
                            "protocol",
                            "readme",
                        )
                    )
                )
            ]
        )[:40]

        lic = (meta.get("license") or {}).get("spdx_id") or "Unknown"
        md_lines = [
            f"# GitHub Repository Architecture: {repo}",
            f"\n- **URL**: https://github.com/{repo}",
            f"- **Description**: {meta.get('description') or ''}",
            f"- **Stars**: {meta.get('stargazers_count', 0)} | **Forks**: {meta.get('forks_count', 0)} | **Language**: {meta.get('language') or 'N/A'} | **License**: {lic}",
            f"- **Default Branch**: `{default_branch}` | **Last Pushed**: {meta.get('pushed_at') or ''}",
            f"- **Topics**: {', '.join(meta.get('topics') or [])}",
            "\n## Top-Level Structure (Depth <= 2)\n```text",
            *depth2,
            "```",
            "\n## Key Architecture & Documentation Files",
            *[f"- `{d}`" for d in doc_files],
            "\n## README\n",
            _clean_markdown_noise(readme_text) if readme_text else "(No README found)",
        ]
        full_md = check_source("\n".join(md_lines))
        args.extraction = {
            "partial": bool(tree_data.get("truncated"))
            or not readme_text
            or len(tree_items) > len(depth2)
        }
        saved_path = None
        if args.out:
            saved_path = Path(args.out).expanduser()
            saved_path.parent.mkdir(parents=True, exist_ok=True)
            saved_path.write_text(full_md, encoding="utf-8")

        args.url = getattr(args, "source_url", "") or f"https://github.com/{repo}"
        if not args.title:
            args.title = f"GitHub Architecture: {repo}"
        rag_res = _maybe_ingest_to_rag(args, full_md, saved_path)

        res = {
            "ok": not args.ingest_topic or bool((rag_res or {}).get("ok")),
            "partial": args.extraction["partial"],
            "repo": repo,
            "url": args.url,
            "stars": meta.get("stargazers_count", 0),
            "language": meta.get("language"),
            "pushed_at": meta.get("pushed_at"),
            "top_dirs": top_dirs[:30],
            "top_files": top_files[:30],
            "doc_files_count": len(doc_files),
            "chars": len(full_md),
            "saved_to": str(saved_path) if saved_path else None,
            "rag_ingest": rag_res,
        }
        if not args.out and not args.ingest_topic:
            res["content"] = full_md[: args.max_chars] if args.max_chars > 0 else full_md
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 1
    except Exception as exc:
        print(
            json.dumps(
                {"ok": False, "repo": repo, "error": clean_error(exc)}, ensure_ascii=False, indent=2
            )
        )
        return 1


def _resolve_one(url: str, timeout: float = 12.0) -> dict:
    headers = {
        "User-Agent": UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8",
    }
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if method == "GET":
                    resp.read(256)
                return {
                    "input": url,
                    "final_url": resp.geturl() if safe_url(resp.geturl()) else None,
                    "status": resp.status,
                    "verdict": "alive",
                    "ok": True,
                    "error": None,
                }
        except urllib.error.HTTPError as e:
            if method == "HEAD" and e.code in (405, 400, 501):
                continue
            final = e.geturl() or url
            if e.code in (401, 403, 405, 429):
                verdict = "rate_limited" if e.code == 429 else "guarded"
            elif e.code in (404, 410):
                verdict = "dead"
            else:
                verdict = "error"
            return {
                "input": url,
                "final_url": final if safe_url(final) else None,
                "status": e.code,
                "verdict": verdict,
                "ok": verdict == "alive",
                "error": f"HTTP {e.code}",
            }
        except Exception as exc:
            if method == "HEAD":
                continue
            return {
                "input": url,
                "final_url": url,
                "status": 0,
                "verdict": "unavailable",
                "ok": False,
                "error": type(exc).__name__,
            }
    return {
        "input": url,
        "final_url": url,
        "status": 0,
        "verdict": "unavailable",
        "ok": False,
        "error": "unreachable",
    }


def cmd_resolve_urls(args: argparse.Namespace) -> int:
    urls = list(args.urls)
    if args.stdin:
        for ln in sys.stdin:
            u = ln.strip()
            if u:
                urls.append(u)
    results = [
        _resolve_one(u, timeout=args.timeout) if safe_url(u) else {"ok": False, "verdict": "invalid"}
        for u in urls
    ]
    print(json.dumps({"count": len(results), "results": results}, ensure_ascii=False, indent=2))
    return 0


def _get_bili_buvid3() -> str:
    try:
        req = urllib.request.Request(
            "https://api.bilibili.com/x/frontend/finger/spi",
            headers={"User-Agent": UA, "Referer": "https://www.bilibili.com/"},
        )
        with urllib.request.urlopen(req, timeout=8) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace")).get("data") or {}
            b3 = d.get("b_3", "")
            b4 = d.get("b_4", "")
            parts = [p for p in (f"buvid3={b3}" if b3 else "", f"buvid4={b4}" if b4 else "") if p]
            return "; ".join(parts)
    except Exception:
        return ""


def cmd_verify_bvid(args: argparse.Namespace) -> int:
    cookie = _get_bili_buvid3()
    headers = {"User-Agent": UA, "Referer": "https://www.bilibili.com/"}
    if cookie:
        headers["Cookie"] = cookie
    out = []
    for i, raw in enumerate(args.bvids):
        m = re.search(r"(BV[0-9A-Za-z]+)", raw)
        bvid = m.group(1) if m else raw.strip()
        if i > 0:
            time.sleep(0.4)
        url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as r:
                payload = json.loads(r.read().decode("utf-8", errors="replace"))
            if payload.get("code") == 0 and isinstance(payload.get("data"), dict):
                d = payload["data"]
                stat = d.get("stat") or {}
                owner = d.get("owner") or {}
                out.append(
                    {
                        "bvid": bvid,
                        "ok": True,
                        "title": d.get("title", ""),
                        "author": owner.get("name", ""),
                        "views": stat.get("view", 0),
                        "likes": stat.get("like", 0),
                        "duration_sec": d.get("duration", 0),
                        "pages": d.get("videos", 1),
                        "url": f"https://www.bilibili.com/video/{bvid}",
                        "desc": (d.get("desc") or "")[:180],
                    }
                )
            else:
                out.append(
                    {
                        "bvid": bvid,
                        "ok": False,
                        "error": f"code={payload.get('code')} {payload.get('message')}",
                    }
                )
        except Exception as exc:
            out.append({"bvid": bvid, "ok": False, "error": type(exc).__name__})
    print(json.dumps({"count": len(out), "items": out}, ensure_ascii=False, indent=2))
    return 0


def _clean_vtt_or_srt(raw_text: str) -> str:
    lines = raw_text.splitlines()
    out: list[str] = []
    last_ts_bucket = -1
    prev_line = ""
    ts_re = re.compile(r"(?:(\d+):)?(\d{2}):(\d{2})[.,]\d{3}\s*-->")
    tag_re = re.compile(r"<[^>]+>")
    current_sec = 0

    for ln in lines:
        s = ln.strip()
        if not s or s == "WEBVTT" or s.startswith(("Kind:", "Language:", "NOTE", "STYLE")):
            continue
        if s.isdigit():
            continue
        m = ts_re.search(s)
        if m:
            h = int(m.group(1) or 0)
            mi = int(m.group(2))
            sec = int(m.group(3))
            current_sec = h * 3600 + mi * 60 + sec
            continue
        clean = html.unescape(tag_re.sub("", s)).strip()
        clean = re.sub(r"\s+", " ", clean)
        if not clean or clean == prev_line:
            continue
        if prev_line and clean.startswith(prev_line) and len(clean) > len(prev_line):
            if out:
                marker = re.match(r"^(\n?\[[0-9:]+\] )", out[-1])
                out[-1] = (marker.group(0) if marker else "") + clean
                prev_line = clean
                continue
        bucket = current_sec // 60
        if bucket != last_ts_bucket:
            mm, ss = divmod(current_sec, 60)
            hh, mm = divmod(mm, 60)
            marker = f"[{hh:02d}:{mm:02d}:{ss:02d}]" if hh else f"[{mm:02d}:{ss:02d}]"
            out.append(f"\n{marker} {clean}")
            last_ts_bucket = bucket
        else:
            out.append(clean)
        prev_line = clean
    return " ".join(out).replace(" \n", "\n").strip()


def cmd_yt_sub(args: argparse.Namespace) -> int:
    if not YTDLP_BIN or not Path(YTDLP_BIN).exists():
        print(json.dumps({"ok": False, "error": "yt-dlp not found"}))
        return 1

    host = urllib.parse.urlsplit(args.url).hostname or ""
    if not any(
        host == h or host.endswith("." + h)
        for h in ("youtube.com", "youtu.be", "bilibili.com", "b23.tv")
    ):
        raise ValueError("unsupported video domain")
    is_youtube = host.endswith(("youtube.com", "youtu.be"))
    if args.cookies_browser == "none":
        cookie_modes = ["none"]
    else:
        cookie_modes = [args.cookies_browser]

    attempts = []
    for mode in cookie_modes:
        with tempfile.TemporaryDirectory(prefix="yt-sub-") as tmp:
            tmp_p = Path(tmp)
            cmd = [
                YTDLP_BIN,
                "--ignore-config",
                "--no-playlist",
                "--playlist-end",
                "1",
                "--retries",
                "1",
                "--js-runtimes",
                f"node:{NODE_BIN}",
                "--sleep-requests",
                "0.5",
                "--sleep-subtitles",
                "1",
                "--skip-download",
                "--write-subs",
                "--write-auto-subs",
                "--sub-langs",
                args.lang,
                "--sub-format",
                "vtt/srt/best",
                "--write-info-json",
                "-o",
                str(tmp_p / "video.%(ext)s"),
            ]
            if is_youtube:
                cmd.extend(["--extractor-args", "youtube:player_skip=webpage"])

            if mode != "none":
                cmd.extend(["--cookies-from-browser", mode])

            cmd.append(args.url)
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=65)
            if blocked(r.stderr or ""):
                print(json.dumps({"ok": False, "error": "blocked"}))
                return 1
            sub_files = sorted(
                list(tmp_p.glob("*.vtt")) + list(tmp_p.glob("*.srt")),
                key=lambda p: (
                    0 if ".zh-Hans." in p.name or ".ai-zh." in p.name else (1 if ".zh" in p.name else 2),
                    -p.stat().st_size,
                ),
            )
            info_files = list(tmp_p.glob("*.info.json"))
            meta = {}
            if info_files:
                try:
                    info = json.loads(info_files[0].read_text(encoding="utf-8", errors="replace"))
                    meta = {
                        "title": info.get("title"),
                        "channel": info.get("channel") or info.get("uploader"),
                        "duration_sec": info.get("duration"),
                        "view_count": info.get("view_count"),
                        "upload_date": info.get("upload_date"),
                    }
                except Exception:
                    pass
            if sub_files:
                chosen = sub_files[0]
                text = _clean_vtt_or_srt(chosen.read_text(encoding="utf-8", errors="replace"))
                if not check_source(text):
                    continue
                effective_max = args.max_chars
                if effective_max is None:
                    effective_max = 0 if (args.out or args.ingest_topic) else 15000
                truncated = False
                if effective_max > 0 and len(text) > effective_max:
                    text = text[:effective_max] + "\n\n...[truncated]"
                    truncated = True
                saved_path = None
                if args.out:
                    saved_path = Path(args.out).expanduser()
                    saved_path.parent.mkdir(parents=True, exist_ok=True)
                    saved_path.write_text(text, encoding="utf-8")

                if not args.title and meta.get("title"):
                    args.title = str(meta["title"])
                args.author = args.author or meta.get("channel") or ""
                args.extraction = {"partial": truncated}
                args.modality = "subtitle"
                rag_res = _maybe_ingest_to_rag(args, text, saved_path)

                res = {
                    "ok": not args.ingest_topic or bool((rag_res or {}).get("ok")),
                    "url": args.url,
                    "yt_dlp": YTDLP_BIN,
                    "cookies_mode": mode,
                    "subtitle_file": chosen.name,
                    "chars": len(text),
                    "truncated": truncated,
                    "saved_to": str(saved_path) if saved_path else None,
                    "rag_ingest": rag_res,
                    **meta,
                }
                if not args.out and not args.ingest_topic:
                    res["transcript"] = text
                print(json.dumps(res, ensure_ascii=False, indent=2))
                return 0 if res["ok"] else 1
            err_tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
            attempts.append(
                {
                    "cookies_mode": mode,
                    "exit": r.returncode,
                    "has_meta": bool(meta),
                    "error": clean_error(" ".join(err_tail)),
                }
            )

    print(
        json.dumps(
            {"ok": False, "url": args.url, "yt_dlp": YTDLP_BIN, "attempts": attempts},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 1


def _add_rag_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--ingest-topic", default="", help="Directly ingest extracted text into research-rag topic"
    )
    p.add_argument("--title", default="")
    p.add_argument("--run-id", default="")
    p.add_argument("--author", default="")
    p.add_argument("--tier-rank", default="A", help="Authority tier S/A/B/C for RAG ingest")
    p.add_argument(
        "--role", default="branch", choices=["root", "branch", "primary_check"], help="Tree-search role"
    )
    p.add_argument("--exemplar", action="store_true", help="Mark as standout human writing exemplar")
    p.add_argument("--subtopic", default="general")
    p.add_argument("--modality", default="article")
    p.add_argument("--wave", type=int, default=0)


def fetch_gh_arch_text(repo: str, source_url: str = "") -> dict:
    """Thread-safe programmatic GitHub architecture & README fetch (no global stdout redirect)."""
    clean_repo = repo.strip().removeprefix("https://github.com/").strip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", clean_repo):
        return {"ok": False, "error": "invalid_repo"}

    def _gh_json(endpoint: str) -> dict | list:
        r = subprocess.run([GH_BIN, "api", endpoint], capture_output=True, text=True, timeout=25)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip()[:240])
        return json.loads(r.stdout)

    try:
        meta = _gh_json(f"repos/{clean_repo}")
        default_branch = meta.get("default_branch") or "main"
        tree_data = _gh_json(f"repos/{clean_repo}/git/trees/{default_branch}?recursive=1")
        tree_items = tree_data.get("tree") if isinstance(tree_data, dict) else []
        readme_text = ""
        try:
            rd = _gh_json(f"repos/{clean_repo}/readme")
            if isinstance(rd, dict) and rd.get("content"):
                readme_text = base64.b64decode(rd["content"]).decode("utf-8", errors="replace")
        except Exception as exc:
            if blocked(str(exc)):
                raise
        depth2 = sorted(
            [
                it["path"] + ("/" if it.get("type") == "tree" else "")
                for it in tree_items
                if it.get("path", "").count("/") <= 1
            ]
        )[:120]
        doc_files = sorted(
            [
                it["path"]
                for it in tree_items
                if it.get("type") == "blob"
                and it["path"].lower().endswith((".md", ".rst"))
                and any(
                    k in it["path"].lower()
                    for k in ("arch", "design", "doc", "guide", "spec", "overview", "protocol", "readme")
                )
            ]
        )[:40]
        lic = (meta.get("license") or {}).get("spdx_id") or "Unknown"
        md_lines = [
            f"# GitHub Repository Architecture: {clean_repo}",
            f"\n- **URL**: https://github.com/{clean_repo}",
            f"- **Description**: {meta.get('description') or ''}",
            f"- **Stars**: {meta.get('stargazers_count', 0)} | **Forks**: {meta.get('forks_count', 0)} | **Language**: {meta.get('language') or 'N/A'} | **License**: {lic}",
            f"- **Default Branch**: `{default_branch}` | **Last Pushed**: {meta.get('pushed_at') or ''}",
            f"- **Topics**: {', '.join(meta.get('topics') or [])}",
            "\n## Top-Level Structure (Depth <= 2)\n```text",
            *depth2,
            "```",
            "\n## Key Architecture & Documentation Files",
            *[f"- `{d}`" for d in doc_files],
            "\n## README\n",
            _clean_markdown_noise(readme_text) if readme_text else "(No README found)",
        ]
        full_md = check_source("\n".join(md_lines))
        return {
            "ok": True,
            "partial": bool(tree_data.get("truncated")) or not readme_text or len(tree_items) > len(depth2),
            "tier_used": "gh_arch",
            "repo": clean_repo,
            "url": source_url or f"https://github.com/{clean_repo}",
            "title": f"GitHub: {clean_repo}",
            "author": clean_repo.split("/")[0],
            "stars": meta.get("stargazers_count", 0),
            "content": full_md,
        }
    except Exception as exc:
        return {"ok": False, "repo": clean_repo, "error": clean_error(exc)}


def fetch_yt_sub_text(url: str) -> dict:
    """Thread-safe programmatic subtitle extraction (uses subprocess, no global stdout redirect)."""
    if not YTDLP_BIN or not Path(YTDLP_BIN).exists():
        return {"ok": False, "error": "yt-dlp not found"}
    try:
        r = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "yt-sub", url, "--max-chars", "0"],
            capture_output=True,
            text=True,
            timeout=80,
        )
        data = json.loads(r.stdout) if (r.stdout or "").strip().startswith("{") else {}
    except Exception as exc:
        return {"ok": False, "error": clean_error(exc)}
    if r.returncode == 0 and data.get("ok"):
        return {
            "ok": True,
            "tier_used": "yt_sub",
            "title": data.get("title") or url,
            "author": data.get("channel") or "",
            "content": data.get("transcript") or "",
            "partial": bool(data.get("truncated")),
        }
    return {"ok": False, "error": data.get("error") or "unavailable"}


def _discover_arxiv(query: str, limit: int) -> list[dict]:
    import xml.etree.ElementTree as ET

    clean_q = re.sub(r"(?i)\bsite:\S+", "", query).strip() or query
    params = urllib.parse.urlencode({"search_query": f"all:{clean_q}", "start": 0, "max_results": limit})
    req = urllib.request.Request(f"https://export.arxiv.org/api/query?{params}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=15) as resp:
        xml_bytes = resp.read(2_000_000)
    root = ET.fromstring(xml_bytes)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    items = []
    for entry in root.findall("a:entry", ns)[:limit]:
        aid = (entry.findtext("a:id", "", ns) or "").strip()
        title = re.sub(r"\s+", " ", entry.findtext("a:title", "", ns) or "").strip()
        summary = re.sub(r"\s+", " ", entry.findtext("a:summary", "", ns) or "").strip()
        pub = (entry.findtext("a:published", "", ns) or "")[:10]
        authors = [
            (a.findtext("a:name", "", ns) or "").strip()
            for a in entry.findall("a:author", ns)[:3]
        ]
        if aid:
            items.append(
                {
                    "url": aid.replace("http://", "https://"),
                    "title": title[:180],
                    "author": ", ".join(a for a in authors if a),
                    "snippet": summary[:320],
                    "published_at": pub,
                    "platform": "arxiv",
                }
            )
    return items


def discover_items(query: str, provider: str = "searxng", limit: int = 8) -> dict:
    """Multi-provider candidate discovery without launching blank browsers."""
    n = max(1, min(20, int(limit)))
    prov = provider.lower()
    items = []
    try:
        if prov == "searxng":
            q = urllib.parse.urlencode({"q": query, "format": "json"})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open("http://127.0.0.1:8888/search?" + q, timeout=12) as resp:
                raw_items = json.loads(resp.read(2500000)).get("results", [])
            for x in raw_items:
                items.append(
                    {
                        "url": x.get("url") or "",
                        "title": str(x.get("title") or ""),
                        "snippet": str(x.get("content") or x.get("text") or ""),
                        "platform": "web",
                    }
                )
        elif prov == "exa":
            r = subprocess.run(
                [AGENT_REACH_BIN, "web", "search", query, "--limit", str(n), "--timeout", "18"],
                capture_output=True,
                text=True,
                timeout=23,
            )
            data = json.loads(r.stdout) if (r.stdout or "").strip().startswith("{") else {}
            if not data.get("ok"):
                err_code = str((data.get("error") or {}).get("code") or "").upper()
                if err_code in ("RATE_LIMITED", "PLATFORM_BLOCKED", "NEED_LOGIN"):
                    return {"ok": False, "error": "blocked", "items": []}
            for x in data.get("items") or []:
                items.append(
                    {
                        "url": x.get("url") or "",
                        "title": str(x.get("title") or ""),
                        "author": str(x.get("author") or ""),
                        "snippet": str(x.get("text") or x.get("content") or ""),
                        "published_at": str(x.get("published_at") or ""),
                        "platform": "web",
                    }
                )
        elif prov == "x":
            clean_q = re.sub(r"(?i)\bsite:(?:x|twitter)\.com\b", "", query).strip() or query
            r = subprocess.run(
                [AGENT_REACH_BIN, "twitter", "search", clean_q, "--limit", str(n), "--timeout", "25"],
                capture_output=True,
                text=True,
                timeout=35,
            )
            data = json.loads(r.stdout) if (r.stdout or "").strip().startswith("{") else {}
            if not data.get("ok"):
                err_code = str((data.get("error") or {}).get("code") or "").upper()
                return {
                    "ok": False,
                    "error": "blocked" if err_code in ("NEED_LOGIN", "RATE_LIMITED", "PLATFORM_BLOCKED", "BUSY") else "unavailable",
                    "items": [],
                }
            for x in data.get("items") or []:
                raw_meta = x.get("raw") if isinstance(x.get("raw"), dict) else {}
                eng = {}
                for src_k, dst_k in (("likes", "likes"), ("retweets", "retweets"), ("replies", "comments"), ("views", "views")):
                    if isinstance(raw_meta.get(src_k), (int, float)):
                        eng[dst_k] = raw_meta[src_k]
                items.append(
                    {
                        "url": x.get("url") or "",
                        "title": str(x.get("title") or (x.get("text") or "")[:90]),
                        "author": str(x.get("author") or ""),
                        "snippet": str(x.get("text") or ""),
                        "engagement": eng,
                        "published_at": str(x.get("published_at") or ""),
                        "platform": "x",
                    }
                )
        elif prov == "github":
            clean_q = re.sub(r"(?i)\bsite:github\.com\b", "", query).strip() or query
            qs = urllib.parse.urlencode({"q": clean_q, "sort": "stars", "per_page": str(n)})
            r = subprocess.run(
                [GH_BIN, "api", f"search/repositories?{qs}"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if r.returncode == 0 and (r.stdout or "").strip().startswith("{"):
                for x in json.loads(r.stdout).get("items") or []:
                    full_name = str(x.get("full_name") or "")
                    items.append(
                        {
                            "url": x.get("html_url") or "",
                            "title": full_name,
                            "author": (x.get("owner") or {}).get("login") or full_name.split("/")[0],
                            "snippet": str(x.get("description") or ""),
                            "engagement": {"stars": x.get("stargazers_count", 0)},
                            "published_at": str(x.get("pushed_at") or x.get("updated_at") or "")[:10],
                            "platform": "github",
                        }
                    )
        elif prov in ("youtube", "bilibili"):
            clean_q = re.sub(r"(?i)\bsite:\S+", "", query).strip() or query
            r = subprocess.run(
                [AGENT_REACH_BIN, prov, "search", clean_q, "--limit", str(n), "--timeout", "25"],
                capture_output=True,
                text=True,
                timeout=35,
            )
            data = json.loads(r.stdout) if (r.stdout or "").strip().startswith("{") else {}
            for x in data.get("items") or []:
                items.append(
                    {
                        "url": x.get("url") or "",
                        "title": str(x.get("title") or ""),
                        "author": str(x.get("author") or ""),
                        "snippet": str(x.get("text") or ""),
                        "published_at": str(x.get("published_at") or ""),
                        "platform": prov,
                    }
                )
        elif prov == "arxiv":
            items = _discover_arxiv(query, n)
        else:
            return {"ok": False, "error": "unknown_provider", "items": []}
    except Exception as exc:
        return {"ok": False, "error": clean_error(exc), "items": []}

    out = []
    for x in items:
        url = x.get("url") or ""
        if not safe_url(url):
            continue
        snippet = str(x.get("snippet") or x.get("content") or x.get("text") or "")[:320]
        if blocked(snippet):
            continue
        rec = {
            "url": url,
            "title": str(x.get("title") or "")[:160],
            "snippet": snippet,
        }
        for opt in ("author", "engagement", "published_at", "platform"):
            if x.get(opt):
                rec[opt] = x[opt]
        out.append(rec)
        if len(out) >= n:
            break
    return {"ok": bool(out), "items": out, "error": None if out else "empty"}


def cmd_discover(args):
    """Retrieve candidates only. No page rendering, sessions or full text."""
    res = discover_items(args.query, provider=args.provider, limit=args.limit)
    print(json.dumps({"ok": res["ok"], "items": res["items"], "error": res.get("error")}, ensure_ascii=False))
    return 0 if res["ok"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Universal Research Hub deterministic helper v6.0")
    sub = parser.add_subparsers(dest="cmd", required=True)

    search = sub.add_parser("discover", help="Bounded multi-platform metadata search")
    search.add_argument("query")
    search.add_argument("--provider", choices=DISCOVER_PROVIDERS, default="searxng")
    search.add_argument("--limit", type=int, default=6)
    search.set_defaults(func=cmd_discover)

    p_fetch = sub.add_parser(
        "fetch-clean", help="Domain-aware clean full-text extraction (X/PDF/Zhihu/Reddit/Web)"
    )
    p_fetch.add_argument("url")
    p_fetch.add_argument("--max-chars", type=int, default=None)
    p_fetch.add_argument("--out", default="")
    p_fetch.add_argument(
        "--tier",
        choices=["auto", "x_thread", "zhihu_api", "reddit", "pdf", "defuddle", "reach"],
        default="auto",
    )
    _add_rag_flags(p_fetch)
    p_fetch.set_defaults(func=cmd_fetch_clean)

    p_gh = sub.add_parser("gh-arch", help="Inspect GitHub repository architecture & README via gh api")
    p_gh.add_argument("--source-url", default="")
    p_gh.add_argument("repo", help="owner/repo or https://github.com/owner/repo")
    p_gh.add_argument("--out", default="")
    p_gh.add_argument("--max-files", type=int, default=120)
    p_gh.add_argument("--max-chars", type=int, default=15000)
    _add_rag_flags(p_gh)
    p_gh.set_defaults(func=cmd_gh_arch, modality="repo", tier_rank="S")

    p_res = sub.add_parser(
        "resolve-urls", help="Batch resolve redirect URLs with alive/guarded_403/dead verdict"
    )
    p_res.add_argument("urls", nargs="*")
    p_res.add_argument("--stdin", action="store_true")
    p_res.add_argument("--timeout", type=float, default=12.0)
    p_res.set_defaults(func=cmd_resolve_urls)

    p_bv = sub.add_parser("verify-bvid", help="Batch verify Bilibili BV IDs")
    p_bv.add_argument("bvids", nargs="+")
    p_bv.set_defaults(func=cmd_verify_bvid)

    p_yt = sub.add_parser(
        "yt-sub", help="Extract deduplicated video subtitles via latest yt-dlp + daily Chrome"
    )
    p_yt.add_argument("url")
    p_yt.add_argument("--lang", default="zh-Hans,zh,ai-zh,en,en-orig")
    p_yt.add_argument("--cookies-browser", choices=("chrome", "none"), default="chrome")
    p_yt.add_argument("--max-chars", type=int, default=None)
    p_yt.add_argument("--out", default="")
    _add_rag_flags(p_yt)
    p_yt.set_defaults(func=cmd_yt_sub)

    try:
        if str(Path(__file__).resolve().parent) not in sys.path:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
        import scout as _scout

        _scout.add_scout_subparsers(sub)
    except Exception:
        pass

    args = parser.parse_args()
    try:
        if getattr(args, "source_url", "") and not safe_url(args.source_url):
            raise ValueError("invalid source")
        if hasattr(args, "url") and not safe_url(args.url):
            raise ValueError("invalid source")
        import io, contextlib

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = args.func(args)
        print(check_source(buf.getvalue()).strip())
        return code
    except Exception as exc:
        print(json.dumps({"ok": False, "error": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
