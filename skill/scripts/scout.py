#!/usr/bin/env python3
"""Lightweight concurrent collector & radar generator for universal-research-hub v6.0.

Zero-LLM deterministic layer:
  - scout-search: concurrent multi-platform search + canonical dedup + radar_index.md
  - scout-import: merge MCP-fetched candidates/docs (e.g. cn-scraper Zhihu, academic-search)
  - scout-fetch:  concurrent full-text fetch with local reuse, strict X rate limits,
                  1-hop outbound link extraction & ranking, and updated radar_index.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import research_helper as rh

TRACKING_PARAMS = {
    "fbclid",
    "gclid",
    "spm",
    "vd_source",
    "share_source",
    "share_medium",
    "is_copy_url",
    "ref",
    "ref_src",
    "ref_url",
    "s",
    "t",
}

NOISE_HOST_RE = re.compile(
    r"(?i)(?:^|\.)(?:"
    r"zhida\.zhihu\.com|pic[0-9a-z]*\.zhimg\.com|static\.zhihu\.com|"
    r"pbs\.twimg\.com|abs\.twimg\.com|video\.twimg\.com|"
    r"avatars\.githubusercontent\.com|user-images\.githubusercontent\.com|"
    r"camo\.githubusercontent\.com|img\.shields\.io|badge\.fury\.io|"
    r"fonts\.googleapis\.com|fonts\.gstatic\.com|googletagmanager\.com|"
    r"doubleclick\.net|w3\.org|schema\.org|creativecommons\.org"
    r")$"
)

STATIC_EXT_RE = re.compile(
    r"(?i)\.(?:png|jpe?g|gif|webp|svg|ico|css|js|woff2?|ttf|eot|mp4|mp3|wav|zip|tar\.gz)$"
)

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\},;`]+")
SHORTLINK_HOSTS = {"t.co", "b23.tv", "bit.ly", "tinyurl.com", "ow.ly"}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def normalize_url(url: str) -> str:
    """Canonicalize URL for deduplication without ever passing credentials/secrets."""
    raw = str(url or "").strip().rstrip(".,;:!?。，；：！？）》】」』'\"`")
    if not raw or not rh.safe_url(raw):
        return ""
    try:
        u = urllib.parse.urlsplit(raw)
        port = u.port
    except ValueError:
        return ""
    host = (u.hostname or "").lower()
    if host in ("twitter.com", "www.twitter.com", "mobile.twitter.com", "www.x.com", "mobile.x.com"):
        host = "x.com"
    netloc = host if not port else f"{host}:{port}"
    path = u.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    # Canonicalize X status URLs: /i/status/<id> or /user/status/<id> -> keep user if known, strip /photo/1
    if host == "x.com":
        m = re.match(r"^/([^/]+)/status/(\d+)", path)
        if m:
            path = f"/{m.group(1)}/status/{m.group(2)}"
    query_pairs = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(u.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS
    ]
    query = urllib.parse.urlencode(query_pairs)
    return urllib.parse.urlunsplit((u.scheme.lower(), netloc, path, query, ""))


def url_dedup_key(url: str) -> str:
    """Stronger dedup key so x.com/i/status/123 and x.com/alice/status/123 collapse to one entry."""
    norm = normalize_url(url)
    if not norm:
        return ""
    u = urllib.parse.urlsplit(norm)
    host = (u.hostname or "").lower()
    if host == "x.com":
        m = re.match(r"^/[^/]+/status/(\d+)$", u.path)
        if m:
            return f"x:status:{m.group(1)}"
    if host in ("arxiv.org", "www.arxiv.org"):
        m = re.match(r"^/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$", u.path)
        if m:
            return f"arxiv:{m.group(1)}"
    return norm


def detect_platform(url: str, hint: str = "") -> str:
    h = (urllib.parse.urlsplit(url).hostname or "").lower()
    if "zhihu.com" in h:
        return "zhihu"
    if h in ("x.com", "twitter.com") or h.endswith(".x.com"):
        return "x"
    if h == "github.com" or h.endswith(".github.com"):
        return "github"
    if h == "arxiv.org" or h.endswith(".arxiv.org"):
        return "arxiv"
    if any(h == d or h.endswith("." + d) for d in ("youtube.com", "youtu.be")):
        return "youtube"
    if any(h == d or h.endswith("." + d) for d in ("bilibili.com", "b23.tv")):
        return "bilibili"
    if "reddit.com" in h:
        return "reddit"
    return hint or "web"


def classify_link(url: str) -> str:
    u = urllib.parse.urlsplit(url)
    h = (u.hostname or "").lower()
    p = u.path.lower()
    if h == "github.com" and len(u.path.strip("/").split("/")) == 2:
        return "github_repo"
    if h == "gist.github.com":
        return "github_gist"
    if "arxiv.org" in h:
        return "arxiv_paper"
    if p.endswith(".pdf") or "/pdf/" in p:
        return "pdf"
    if h in ("x.com", "twitter.com") and "/status/" in p:
        return "x_post"
    if "zhihu.com" in h:
        return "zhihu"
    if any(h == d or h.endswith("." + d) for d in ("youtube.com", "youtu.be", "bilibili.com", "b23.tv")):
        return "video"
    return "web"


def _slugify(text: str, max_len: int = 44) -> str:
    s = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "_", str(text or "")).strip("_")
    return (s[:max_len] or "doc").strip("_")


def _engagement_score(eng: Any) -> int:
    if isinstance(eng, (int, float)):
        return int(eng)
    if isinstance(eng, dict):
        total = 0
        for k in ("likes", "voteup_count", "votes", "stars", "stargazersCount", "views", "comments", "retweets"):
            v = eng.get(k)
            if isinstance(v, (int, float)):
                weight = 1 if k != "views" else 0
                total += int(v) * weight
        if total == 0 and isinstance(eng.get("views"), (int, float)):
            total = int(eng["views"]) // 100
        return total
    return 0


def _format_engagement(eng: Any) -> str:
    if not eng:
        return "-"
    if isinstance(eng, (int, float)):
        return str(int(eng))
    if isinstance(eng, dict):
        parts = []
        for k, label in (
            ("voteup_count", "赞"),
            ("votes", "赞"),
            ("likes", "赞"),
            ("stars", "★"),
            ("stargazersCount", "★"),
            ("retweets", "转"),
            ("comments", "评"),
            ("comment_count", "评"),
            ("views", "看"),
        ):
            v = eng.get(k)
            if isinstance(v, (int, float)) and v > 0:
                parts.append(f"{label}{int(v)}")
        return " ".join(parts[:3]) or "-"
    return str(eng)[:32]


STATUS_PRIORITY = {
    "full_text": 5,
    "partial": 4,
    "summary_only": 3,
    "blocked": 2,
    "unavailable": 1,
}


class ScoutStore:
    """File-backed candidate & document ledger inside an output directory."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir).expanduser().resolve()
        self.docs_dir = self.out_dir / "docs"
        self.candidates_path = self.out_dir / "candidates.json"
        self.outbound_path = self.out_dir / "outbound_links.json"
        self.radar_path = self.out_dir / "radar_index.md"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if self.candidates_path.is_file():
            try:
                obj = json.loads(self.candidates_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                    obj.setdefault("meta", {})
                    return obj
            except Exception:
                pass
        return {
            "schema_version": 1,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "meta": {
                "x_searches_used": 0,
                "x_threads_used": 0,
                "last_x_ts": 0.0,
                "queries": [],
            },
            "items": [],
        }

    def save(self) -> None:
        self.data["updated_at"] = utc_now()
        atomic_write(self.candidates_path, json.dumps(self.data, ensure_ascii=False, indent=2))

    def _index(self) -> dict[str, dict[str, Any]]:
        return {url_dedup_key(it["url"]): it for it in self.data["items"] if it.get("url")}

    def upsert(
        self,
        url: str,
        *,
        title: str = "",
        author: str = "",
        snippet: str = "",
        platform: str = "",
        engagement: Any = None,
        published_at: str = "",
        status: str = "summary_only",
        discovered_via: str = "",
        doc_path: str = "",
        chars: int = 0,
        error: str = "",
    ) -> dict[str, Any] | None:
        norm = normalize_url(url)
        if not norm:
            return None
        key = url_dedup_key(norm)
        idx = self._index()
        plat = detect_platform(norm, platform)
        existing = idx.get(key)
        if existing:
            # Prefer real username X URL over /i/status/
            if plat == "x" and "/i/status/" in existing["url"] and "/i/status/" not in norm:
                existing["url"] = norm
            if title and (not existing.get("title") or existing["title"] == existing["url"]):
                existing["title"] = str(title).strip()[:200]
            if author and not existing.get("author"):
                existing["author"] = str(author).strip()[:100]
            if snippet and len(str(snippet)) > len(existing.get("snippet") or ""):
                existing["snippet"] = str(snippet).strip()[:400]
            if _engagement_score(engagement) > _engagement_score(existing.get("engagement")):
                existing["engagement"] = engagement
            if published_at and not existing.get("published_at"):
                existing["published_at"] = str(published_at)[:40]
            if discovered_via:
                via = existing.setdefault("discovered_via", [])
                if discovered_via not in via:
                    via.append(discovered_via)
            # Never downgrade full_text/partial back to summary_only/blocked
            old_prio = STATUS_PRIORITY.get(existing.get("status", "summary_only"), 0)
            new_prio = STATUS_PRIORITY.get(status, 0)
            if new_prio >= old_prio:
                existing["status"] = status
                if error:
                    existing["error"] = error
                elif status in ("full_text", "partial"):
                    existing["error"] = ""
            if doc_path and (chars >= int(existing.get("chars") or 0) or not existing.get("doc_path")):
                existing["doc_path"] = doc_path
                existing["chars"] = chars
            return existing

        next_id = max((int(it.get("id", 0)) for it in self.data["items"]), default=0) + 1
        item = {
            "id": next_id,
            "url": norm,
            "platform": plat,
            "title": (str(title).strip() or norm)[:200],
            "author": str(author or "").strip()[:100],
            "engagement": engagement if engagement is not None else {},
            "published_at": str(published_at or "")[:40],
            "snippet": str(snippet or "").strip()[:400],
            "status": status,
            "discovered_via": [discovered_via] if discovered_via else [],
            "doc_path": doc_path,
            "chars": chars,
            "error": error,
        }
        self.data["items"].append(item)
        return item

    def write_doc(self, item: dict[str, Any], content: str, *, status: str = "full_text") -> tuple[str, bool]:
        """Persist fetched full text with non-degradation protection."""
        clean = rh.check_source(content).strip()
        old_path_str = item.get("doc_path") or ""
        old_chars = int(item.get("chars") or 0)
        if old_path_str and Path(old_path_str).is_file() and old_chars >= 4000 and len(clean) < int(old_chars * 0.55):
            # Refuse to overwrite a richer existing document with a much shorter stub
            return old_path_str, False
        fname = f"{int(item['id']):03d}_{item['platform']}_{_slugify(item.get('title') or item['url'])}.md"
        doc_path = self.docs_dir / fname
        header = (
            "---\n"
            f"id: {item['id']}\n"
            f"platform: {item['platform']}\n"
            f"title: {json.dumps(item.get('title') or '', ensure_ascii=False)}\n"
            f"author: {json.dumps(item.get('author') or '', ensure_ascii=False)}\n"
            f"url: {item['url']}\n"
            f"status: {status}\n"
            f"chars: {len(clean)}\n"
            f"fetched_at: {utc_now()}\n"
            "---\n\n"
        )
        atomic_write(doc_path, header + clean + "\n")
        item["doc_path"] = str(doc_path)
        item["chars"] = len(clean)
        item["status"] = status
        item["error"] = ""
        return str(doc_path), True

    def extract_outbound_links(self, resolve_shortlinks: bool = False) -> list[dict[str, Any]]:
        """Deterministically mine & rank outbound links across all fetched docs."""
        known_full = {
            url_dedup_key(it["url"])
            for it in self.data["items"]
            if it.get("status") in ("full_text", "partial")
        }
        raw_hits: dict[str, dict[str, Any]] = {}
        shortlinks_to_resolve: list[str] = []

        for it in self.data["items"]:
            dp = it.get("doc_path")
            if not dp or not Path(dp).is_file():
                continue
            text = Path(dp).read_text(encoding="utf-8", errors="replace")
            # Skip frontmatter block
            if text.startswith("---\n"):
                parts = text.split("\n---\n", 1)
                if len(parts) == 2:
                    text = parts[1]
            self_key = url_dedup_key(it["url"])
            seen_in_doc: set[str] = set()
            for m in URL_RE.finditer(text):
                norm = normalize_url(m.group(0))
                if not norm:
                    continue
                u = urllib.parse.urlsplit(norm)
                host = (u.hostname or "").lower()
                if NOISE_HOST_RE.search(host) or STATIC_EXT_RE.search(u.path):
                    continue
                dk = url_dedup_key(norm)
                if not dk or dk == self_key or dk in seen_in_doc:
                    continue
                seen_in_doc.add(dk)
                if host in SHORTLINK_HOSTS and norm not in shortlinks_to_resolve:
                    shortlinks_to_resolve.append(norm)
                rec = raw_hits.setdefault(
                    dk,
                    {
                        "url": norm,
                        "kind": classify_link(norm),
                        "cited_by_ids": [],
                        "already_fetched": dk in known_full,
                    },
                )
                rec["cited_by_ids"].append(it["id"])

        resolved_map: dict[str, str] = {}
        if resolve_shortlinks and shortlinks_to_resolve:
            targets = shortlinks_to_resolve[:30]
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = {pool.submit(rh._resolve_one, u, 8.0): u for u in targets}
                for fut in as_completed(futs):
                    src = futs[fut]
                    try:
                        res = fut.result()
                        fin = normalize_url(res.get("final_url") or "")
                        if fin and fin != src:
                            resolved_map[src] = fin
                    except Exception:
                        pass

        merged: dict[str, dict[str, Any]] = {}
        for rec in raw_hits.values():
            final_u = resolved_map.get(rec["url"], rec["url"])
            u = urllib.parse.urlsplit(final_u)
            if NOISE_HOST_RE.search((u.hostname or "").lower()) or STATIC_EXT_RE.search(u.path):
                continue
            dk = url_dedup_key(final_u)
            if dk in merged:
                merged[dk]["cited_by_ids"] = sorted(
                    set(merged[dk]["cited_by_ids"]) | set(rec["cited_by_ids"])
                )
            else:
                merged[dk] = {
                    "url": final_u,
                    "kind": classify_link(final_u),
                    "cited_by_ids": sorted(set(rec["cited_by_ids"])),
                    "already_fetched": dk in known_full,
                }

        kind_boost = {
            "arxiv_paper": 3,
            "pdf": 3,
            "github_repo": 2,
            "github_gist": 2,
            "x_post": 1,
            "zhihu": 1,
            "video": 1,
            "web": 0,
        }
        ranked = []
        for rec in merged.values():
            rec["cited_by_count"] = len(rec["cited_by_ids"])
            ranked.append(rec)
        ranked.sort(
            key=lambda r: (
                r["already_fetched"],
                -r["cited_by_count"],
                -kind_boost.get(r["kind"], 0),
                r["url"],
            )
        )
        atomic_write(self.outbound_path, json.dumps({"count": len(ranked), "links": ranked}, ensure_ascii=False, indent=2))
        return ranked

    def render_radar(self, outbound: list[dict[str, Any]] | None = None) -> str:
        """Render 100% deterministic radar_index.md with zero LLM output tokens."""
        items = self.data["items"]
        if outbound is None and self.outbound_path.is_file():
            try:
                outbound = json.loads(self.outbound_path.read_text(encoding="utf-8")).get("links", [])
            except Exception:
                outbound = []
        outbound = outbound or []

        by_status: dict[str, int] = {}
        by_plat: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            st = it.get("status", "summary_only")
            by_status[st] = by_status.get(st, 0) + 1
            by_plat.setdefault(it.get("platform", "web"), []).append(it)

        lines = [
            "# 全量检索雷达清单（自动生成 · 零遗漏）",
            "",
            f"> 更新时间：`{utc_now()}` | 去重候选总数：**{len(items)}** | "
            + " / ".join(f"{k}: {v}" for k, v in sorted(by_status.items())),
            "",
            "## 平台分布概览",
            "",
            "| 平台 | 总候选 | 已读全文 | 部分读取 | 仅摘要 | 受限/失败 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for plat in sorted(by_plat):
            plist = by_plat[plat]
            c_full = sum(1 for x in plist if x.get("status") == "full_text")
            c_part = sum(1 for x in plist if x.get("status") == "partial")
            c_sum = sum(1 for x in plist if x.get("status") == "summary_only")
            c_err = sum(1 for x in plist if x.get("status") in ("blocked", "unavailable"))
            lines.append(f"| `{plat}` | {len(plist)} | {c_full} | {c_part} | {c_sum} | {c_err} |")

        for plat in sorted(by_plat):
            plist = sorted(
                by_plat[plat],
                key=lambda x: (
                    -STATUS_PRIORITY.get(x.get("status", "summary_only"), 0),
                    -_engagement_score(x.get("engagement")),
                    int(x.get("id", 0)),
                ),
            )
            lines.extend(
                [
                    "",
                    f"## 平台明细：`{plat}`（{len(plist)} 条）",
                    "",
                    "| ID | 状态 | 作者 | 互动 | 标题与链接 | 摘要 / 本地存档 |",
                    "| ---: | :---: | :--- | :--- | :--- | :--- |",
                ]
            )
            for it in plist:
                title = str(it.get("title") or it["url"]).replace("|", "\\|").replace("\n", " ")[:90]
                author = (str(it.get("author") or "-")[:24]).replace("|", "\\|")
                eng = _format_engagement(it.get("engagement")).replace("|", "\\|")
                st = it.get("status", "summary_only")
                snip = str(it.get("snippet") or "").replace("|", "\\|").replace("\n", " ")[:110]
                if it.get("doc_path"):
                    snip = f"`{Path(it['doc_path']).name}` ({it.get('chars', 0)}字) " + snip[:60]
                elif it.get("error"):
                    snip = f"[{it['error']}] " + snip[:70]
                lines.append(f"| {it['id']} | `{st}` | {author} | {eng} | [{title}]({it['url']}) | {snip} |")

        if outbound:
            unfetched = [r for r in outbound if not r.get("already_fetched")]
            lines.extend(
                [
                    "",
                    f"## 顺藤摸瓜高频延伸外链（未抓全文 {len(unfetched)} / 总计 {len(outbound)}）",
                    "",
                    "| 引用次数 | 类型 | 来源文档 ID | 链接 |",
                    "| ---: | :---: | :--- | :--- |",
                ]
            )
            for r in unfetched[:60]:
                ids_str = ",".join(str(i) for i in r.get("cited_by_ids", [])[:6])
                lines.append(f"| {r.get('cited_by_count', 1)} | `{r.get('kind', 'web')}` | {ids_str} | {r['url']} |")

        md = "\n".join(lines) + "\n"
        atomic_write(self.radar_path, md)
        return md


def _parse_generic_records(payload: Any) -> list[dict[str, Any]]:
    """Normalize heterogeneous MCP / JSON payloads (cn-scraper Zhihu, academic-search, custom)."""
    if isinstance(payload, list):
        raw_list = payload
    elif isinstance(payload, dict):
        for key in ("items", "results", "data", "answers", "papers", "tweets", "posts"):
            if isinstance(payload.get(key), list):
                raw_list = payload[key]
                break
        else:
            raw_list = [payload] if (payload.get("url") or payload.get("link") or payload.get("answer_id")) else []
    else:
        return []

    out = []
    for obj in raw_list:
        if not isinstance(obj, dict):
            continue
        url = (
            obj.get("url")
            or obj.get("link")
            or obj.get("pdf_url")
            or obj.get("source_url")
            or ""
        )
        if not url and obj.get("question_id") and obj.get("answer_id"):
            url = f"https://www.zhihu.com/question/{obj['question_id']}/answer/{obj['answer_id']}"
        elif not url and obj.get("article_id"):
            url = f"https://zhuanlan.zhihu.com/p/{obj['article_id']}"
        if not url:
            continue
        author = obj.get("author") or obj.get("author_name") or obj.get("user") or ""
        if isinstance(author, dict):
            author = author.get("name") or author.get("username") or ""
        elif isinstance(author, list):
            author = ", ".join(str(a) for a in author[:3])
        content = obj.get("content") or obj.get("text") or obj.get("body") or obj.get("markdown") or ""
        snippet = obj.get("snippet") or obj.get("excerpt") or obj.get("abstract") or obj.get("description") or ""
        if not snippet and content:
            snippet = str(content)[:320]
        eng = obj.get("engagement") if isinstance(obj.get("engagement"), dict) else {}
        for k in ("voteup_count", "votes", "likes", "stars", "stargazersCount", "comments", "comment_count", "retweets", "views"):
            if k in obj and isinstance(obj[k], (int, float)):
                eng[k] = obj[k]
        out.append(
            {
                "url": str(url),
                "title": str(obj.get("title") or obj.get("question_title") or ""),
                "author": str(author),
                "snippet": str(snippet),
                "content": str(content),
                "engagement": eng,
                "published_at": str(obj.get("published_at") or obj.get("created_at") or obj.get("date") or ""),
                "platform": str(obj.get("platform") or ""),
            }
        )
    return out


def cmd_scout_search(args: argparse.Namespace) -> int:
    store = ScoutStore(Path(args.out_dir))
    platforms = [p.strip().lower() for p in str(args.platforms or "").split(",") if p.strip()]
    limit = max(1, min(20, int(args.limit)))
    max_x = max(0, min(2, int(args.max_x_searches)))
    x_interval = max(12.0, float(args.x_interval))

    jobs: list[tuple[str, str]] = []
    for raw_q in args.query or []:
        q = raw_q.strip()
        if not q:
            continue
        if ":" in q and q.split(":", 1)[0].lower() in rh.DISCOVER_PROVIDERS:
            prov, body = q.split(":", 1)
            jobs.append((prov.lower(), body.strip()))
        else:
            for p in platforms:
                if p in rh.DISCOVER_PROVIDERS:
                    jobs.append((p, q))

    non_x_jobs = [j for j in jobs if j[0] != "x"]
    x_jobs = [j for j in jobs if j[0] == "x"]
    provider_status: dict[str, list[dict[str, Any]]] = {}

    if non_x_jobs:
        with ThreadPoolExecutor(max_workers=min(4, len(non_x_jobs))) as pool:
            futs = {pool.submit(rh.discover_items, q, prov, limit): (prov, q) for prov, q in non_x_jobs}
            for fut in as_completed(futs):
                prov, q = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"ok": False, "error": type(exc).__name__, "items": []}
                provider_status.setdefault(prov, []).append(
                    {"query": q, "ok": bool(res.get("ok")), "count": len(res.get("items") or []), "error": res.get("error")}
                )
                for it in res.get("items") or []:
                    store.upsert(
                        it.get("url", ""),
                        title=it.get("title", ""),
                        author=it.get("author", ""),
                        snippet=it.get("snippet", ""),
                        platform=it.get("platform") or prov,
                        engagement=it.get("engagement"),
                        published_at=it.get("published_at", ""),
                        discovered_via=f"{prov}:{q[:40]}",
                    )

    # X searches are strictly serialized with hard cap (<=2/run) and >=12s spacing.
    meta = store.data["meta"]
    x_stopped = False
    for prov, q in x_jobs:
        if x_stopped:
            provider_status.setdefault("x", []).append({"query": q, "ok": False, "count": 0, "error": "stopped_after_block"})
            continue
        if int(meta.get("x_searches_used", 0)) >= max_x:
            provider_status.setdefault("x", []).append({"query": q, "ok": False, "count": 0, "error": "x_search_cap_reached"})
            continue
        last_ts = float(meta.get("last_x_ts", 0.0))
        wait = x_interval - (time.time() - last_ts)
        if last_ts > 0 and wait > 0:
            time.sleep(wait)
        meta["last_x_ts"] = time.time()
        meta["x_searches_used"] = int(meta.get("x_searches_used", 0)) + 1
        res = rh.discover_items(q, "x", limit)
        err = res.get("error")
        provider_status.setdefault("x", []).append(
            {"query": q, "ok": bool(res.get("ok")), "count": len(res.get("items") or []), "error": err}
        )
        if err == "blocked":
            x_stopped = True
            continue
        for it in res.get("items") or []:
            store.upsert(
                it.get("url", ""),
                title=it.get("title", ""),
                author=it.get("author", ""),
                snippet=it.get("snippet", ""),
                platform="x",
                engagement=it.get("engagement"),
                published_at=it.get("published_at", ""),
                discovered_via=f"x:{q[:40]}",
            )

    # Merge any imported JSON files (e.g., from cn-scraper MCP or academic-search MCP)
    imported = 0
    for imp in args.import_json or []:
        p = Path(imp).expanduser()
        if not p.is_file():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        for rec in _parse_generic_records(payload):
            item = store.upsert(
                rec["url"],
                title=rec["title"],
                author=rec["author"],
                snippet=rec["snippet"],
                platform=rec["platform"],
                engagement=rec["engagement"],
                published_at=rec["published_at"],
                discovered_via=f"import:{p.name}",
            )
            if item:
                imported += 1
                if len(rec["content"]) >= 300:
                    store.write_doc(item, rec["content"], status="full_text")

    meta.setdefault("queries", []).extend(q for _, q in jobs if q not in meta.get("queries", []))
    store.save()
    outbound = store.extract_outbound_links(resolve_shortlinks=False) if any(
        it.get("doc_path") for it in store.data["items"]
    ) else []
    store.render_radar(outbound)

    by_plat: dict[str, int] = {}
    for it in store.data["items"]:
        by_plat[it["platform"]] = by_plat.get(it["platform"], 0) + 1

    preview = sorted(
        store.data["items"],
        key=lambda x: (-_engagement_score(x.get("engagement")), x["id"]),
    )[:30]
    summary = {
        "ok": True,
        "out_dir": str(store.out_dir),
        "radar_md": str(store.radar_path),
        "candidates_json": str(store.candidates_path),
        "total_candidates": len(store.data["items"]),
        "imported": imported,
        "by_platform": by_plat,
        "provider_status": provider_status,
        "x_quota": {
            "x_searches_used": meta.get("x_searches_used", 0),
            "x_threads_used": meta.get("x_threads_used", 0),
        },
        "top_preview": [
            {
                "id": it["id"],
                "platform": it["platform"],
                "status": it["status"],
                "author": it["author"],
                "engagement": _format_engagement(it.get("engagement")),
                "title": it["title"],
                "url": it["url"],
                "snippet": it["snippet"][:140],
            }
            for it in preview
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_scout_import(args: argparse.Namespace) -> int:
    store = ScoutStore(Path(args.out_dir))
    if args.stdin:
        raw = sys.stdin.read()
    else:
        raw = Path(args.file).expanduser().read_text(encoding="utf-8")
    payload = json.loads(raw)
    records = _parse_generic_records(payload)
    added = 0
    docs_saved = 0
    for rec in records:
        item = store.upsert(
            rec["url"],
            title=rec["title"],
            author=rec["author"],
            snippet=rec["snippet"],
            platform=args.platform or rec["platform"],
            engagement=rec["engagement"],
            published_at=rec["published_at"],
            discovered_via=args.source_label or "mcp_import",
        )
        if not item:
            continue
        added += 1
        save_as_doc = args.mode == "docs" or (args.mode == "auto" and len(rec["content"]) >= 300)
        if save_as_doc and rec["content"]:
            _, updated = store.write_doc(item, rec["content"], status="full_text")
            if updated:
                docs_saved += 1
    store.save()
    outbound = store.extract_outbound_links(resolve_shortlinks=bool(args.resolve_shortlinks))
    store.render_radar(outbound)
    print(
        json.dumps(
            {
                "ok": True,
                "out_dir": str(store.out_dir),
                "records_processed": added,
                "docs_saved": docs_saved,
                "total_candidates": len(store.data["items"]),
                "outbound_count": len(outbound),
                "radar_md": str(store.radar_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _fetch_single_target(url: str) -> dict[str, Any]:
    """Dispatch a single URL to the best zero-popup extractor."""
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower()
    path_parts = [p for p in u.path.strip("/").split("/") if p]
    if host in ("github.com", "www.github.com") and len(path_parts) == 2:
        return rh.fetch_gh_arch_text(f"{path_parts[0]}/{path_parts[1]}", url)
    if any(host == d or host.endswith("." + d) for d in ("youtube.com", "youtu.be", "bilibili.com", "b23.tv")):
        return rh.fetch_yt_sub_text(url)
    return rh.fetch_url_clean(url)


def cmd_scout_fetch(args: argparse.Namespace) -> int:
    store = ScoutStore(Path(args.out_dir))
    id_set: set[int] = set()
    for raw_ids in args.ids or []:
        for tok in str(raw_ids).split(","):
            tok = tok.strip()
            if tok.isdigit():
                id_set.add(int(tok))

    targets: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for it in store.data["items"]:
        if int(it["id"]) in id_set:
            dk = url_dedup_key(it["url"])
            if dk not in seen_keys:
                targets.append(it)
                seen_keys.add(dk)

    for raw_u in args.urls or []:
        norm = normalize_url(raw_u)
        if not norm:
            continue
        it = store.upsert(norm, discovered_via="direct_fetch")
        if it:
            dk = url_dedup_key(it["url"])
            if dk not in seen_keys:
                targets.append(it)
                seen_keys.add(dk)

    reused: list[dict[str, Any]] = []
    non_x_targets: list[dict[str, Any]] = []
    x_targets: list[dict[str, Any]] = []

    for it in targets:
        # Local reuse first — zero network calls, zero X quota spent!
        if (
            not args.force_refresh
            and it.get("status") in ("full_text", "partial")
            and it.get("doc_path")
            and Path(it["doc_path"]).is_file()
        ):
            reused.append(
                {"id": it["id"], "url": it["url"], "doc_path": it["doc_path"], "chars": it.get("chars", 0)}
            )
            continue
        if it["platform"] == "x" and rh.X_STATUS_RE.search(it["url"]):
            x_targets.append(it)
        else:
            non_x_targets.append(it)

    fetched: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    if non_x_targets:
        workers = max(1, min(6, int(args.max_workers), len(non_x_targets)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_fetch_single_target, it["url"]): it for it in non_x_targets}
            for fut in as_completed(futs):
                it = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"ok": False, "error": type(exc).__name__}
                if res.get("ok") and res.get("content"):
                    if res.get("title") and (not it.get("title") or it["title"] == it["url"]):
                        it["title"] = str(res["title"])[:200]
                    if res.get("author") and not it.get("author"):
                        it["author"] = str(res["author"])[:100]
                    st = "partial" if res.get("partial") or res.get("truncated") else "full_text"
                    doc_path, updated = store.write_doc(it, res["content"], status=st)
                    fetched.append(
                        {
                            "id": it["id"],
                            "url": it["url"],
                            "platform": it["platform"],
                            "status": st,
                            "tier": res.get("tier_used"),
                            "chars": it["chars"],
                            "doc_path": doc_path,
                            "kept_existing": not updated,
                        }
                    )
                else:
                    err = res.get("error") or "unavailable"
                    st = "blocked" if err == "blocked" else "unavailable"
                    # Preserve existing status if it was already summary_only or better
                    if STATUS_PRIORITY.get(it.get("status", "summary_only"), 0) < STATUS_PRIORITY["partial"]:
                        it["status"] = st
                        it["error"] = err
                    failed.append({"id": it["id"], "url": it["url"], "status": st, "error": err})

    # X threads strictly serialized: <=2 new threads per run, >=12s spacing, stop on block
    meta = store.data["meta"]
    max_x = max(0, min(2, int(args.max_x_threads)))
    x_interval = max(12.0, float(args.x_interval))
    x_stopped = False
    for it in x_targets:
        if x_stopped:
            failed.append({"id": it["id"], "url": it["url"], "status": "blocked", "error": "stopped_after_block"})
            continue
        if int(meta.get("x_threads_used", 0)) >= max_x:
            failed.append({"id": it["id"], "url": it["url"], "status": "skipped", "error": "x_thread_cap_reached"})
            continue
        last_ts = float(meta.get("last_x_ts", 0.0))
        wait = x_interval - (time.time() - last_ts)
        if last_ts > 0 and wait > 0:
            time.sleep(wait)
        meta["last_x_ts"] = time.time()
        meta["x_threads_used"] = int(meta.get("x_threads_used", 0)) + 1
        res = rh.fetch_url_clean(it["url"], tier="x_thread")
        if res.get("ok") and res.get("content"):
            doc_path, updated = store.write_doc(it, res["content"], status="full_text")
            fetched.append(
                {
                    "id": it["id"],
                    "url": it["url"],
                    "platform": "x",
                    "status": "full_text",
                    "tier": "x_thread",
                    "chars": it["chars"],
                    "doc_path": doc_path,
                    "kept_existing": not updated,
                }
            )
        else:
            err = res.get("error") or "unavailable"
            st = "blocked" if err == "blocked" else "unavailable"
            if STATUS_PRIORITY.get(it.get("status", "summary_only"), 0) < STATUS_PRIORITY["partial"]:
                it["status"] = st
                it["error"] = err
            failed.append({"id": it["id"], "url": it["url"], "status": st, "error": err})
            if err == "blocked":
                x_stopped = True

    store.save()
    outbound = store.extract_outbound_links(resolve_shortlinks=bool(args.resolve_shortlinks))
    store.render_radar(outbound)

    unfetched_outbound = [r for r in outbound if not r.get("already_fetched")][:20]
    print(
        json.dumps(
            {
                "ok": True,
                "out_dir": str(store.out_dir),
                "radar_md": str(store.radar_path),
                "outbound_json": str(store.outbound_path),
                "fetched": fetched,
                "reused": reused,
                "failed": failed,
                "outbound_top20": unfetched_outbound,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lightweight Scout CLI for universal-research-hub v6.0")
    sub = parser.add_subparsers(dest="cmd", required=True)
    add_scout_subparsers(sub)
    return parser


def add_scout_subparsers(sub: argparse._SubParsersAction) -> None:
    p_s = sub.add_parser("scout-search", help="Concurrent multi-platform search + radar_index.md")
    p_s.add_argument("--out-dir", required=True, help="Directory for candidates.json, docs/, radar_index.md")
    p_s.add_argument("--query", "-q", action="append", default=[], help="Search query (optional provider:query)")
    p_s.add_argument(
        "--platforms",
        default="searxng,exa,github",
        help="Comma-separated providers: searxng,exa,x,github,youtube,bilibili,arxiv",
    )
    p_s.add_argument("--limit", type=int, default=8)
    p_s.add_argument("--import-json", action="append", default=[], help="Merge external JSON candidates/docs")
    p_s.add_argument("--max-x-searches", type=int, default=2)
    p_s.add_argument("--x-interval", type=float, default=12.0)
    p_s.set_defaults(func=cmd_scout_search)

    p_f = sub.add_parser("scout-fetch", help="Concurrent full-text fetch + 1-hop outbound link mining")
    p_f.add_argument("--out-dir", required=True)
    p_f.add_argument("--ids", action="append", default=[], help="Comma-separated candidate IDs from candidates.json")
    p_f.add_argument("--urls", nargs="*", default=[], help="Explicit URLs to fetch")
    p_f.add_argument("--max-workers", type=int, default=4)
    p_f.add_argument("--max-x-threads", type=int, default=2)
    p_f.add_argument("--x-interval", type=float, default=12.0)
    p_f.add_argument("--resolve-shortlinks", action="store_true")
    p_f.add_argument("--force-refresh", action="store_true")
    p_f.set_defaults(func=cmd_scout_fetch)

    p_i = sub.add_parser("scout-import", help="Import MCP JSON results (Zhihu/arXiv/etc.) into radar")
    p_i.add_argument("--out-dir", required=True)
    p_i.add_argument("--file", default="", help="JSON file to import")
    p_i.add_argument("--stdin", action="store_true", help="Read JSON from stdin")
    p_i.add_argument("--platform", default="", help="Optional platform override")
    p_i.add_argument("--source-label", default="mcp_import")
    p_i.add_argument("--mode", choices=("auto", "candidates", "docs"), default="auto")
    p_i.add_argument("--resolve-shortlinks", action="store_true")
    p_i.set_defaults(func=cmd_scout_import)


def main() -> int:
    args = build_parser().parse_args()
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = args.func(args)
    print(rh.check_source(buf.getvalue()).strip())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
