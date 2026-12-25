"""Cross-domain Writing Style Bank & Distillation Store for universal-research-hub v5.0.

Directory layout under STYLE_BANK_ROOT (~/info-vault/style-bank/):
  - exemplars/            Full Markdown copies of standout human posts/threads/essays
  - exemplars.jsonl       Metadata log (title, url, domain, platform, why_great, techniques, ...)
  - meta.json             Distillation state (last_distilled_count, distill_version, updated_at)
  - distilled_playbook.md Evolving cross-domain writing playbook distilled from collected exemplars
"""

from __future__ import annotations

import hashlib
import time
import functools
import inspect
from maintenance import locked, atomic
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import STYLE_BANK_ROOT

DISTILL_TRIGGER_NEW_COUNT = 3

SEED_PLAYBOOK = """# 跨领域写作手册

这份种子手册用于首次写作。获得有明确作者和出处的人类范文后，保留经得起跨题材验证的技巧。记录适用条件，允许例外。

## 先抓住一个读者真想问的问题

从证据里找一个可复述的瞬间。谁想完成什么，在哪一步遇到意外，哪个观察改变了原先的解释？读者能在一两段内看懂这个问题，才有理由跟着文章走。缺少可靠故事时，直接用真实的选择、数字或对立解释开篇。假设情境须明说是假设。

## 让读者看见整体怎样运转

选一条能穿过多个板块的线索。角色交接、一次选择的后果、一件事情的前因后果都可以。先让读者知道每一块负责什么，再把专业名称放到恰好需要区分它们的位置。若一张图能让读者少记几层关系，尽早给图。只需比较几个选择时，用一张小表即可。

## 把篇幅给真正改变理解的部分

问自己，删掉这段会让读者误解什么？最值得展开的地方通常是直觉会走错的一步。让读者先猜，再展示证据和机制。关键解释讲清后及时停下，旁支留在延伸阅读。类比只承担一个明确任务，交代它在哪个边界失效。给数字配一个基准和同口径的比较对象。

## 让不同来源真正对话

把一线体验与独立证据放在同一个问题下。先交代作者亲眼看见了什么，再说明其解释得到哪些支持、受到哪些限制。不同来源若只是转述同一材料，不能算独立印证。没有证据的动机、对白、心理活动和数字宁可省去。重要事实附近保留准确链接，长文或视频给出位置。

## 用节奏和视觉帮助阅读

先用短句点出变化，再用连贯段落解释原因。连续几节若都长得一样，检查是否只是按资料顺序在写。图承担关系或过程，表承担比较，正文说清最需要注意的变化。图文无需重复同一串数据。结尾回到开篇，让读者知道现在能做出什么判断、哪里仍有争议、哪一条学习路径值得先走。

## 动笔和交付前

有合适范文时，先找出作者完成上述动作的具体位置。学习动作与节奏，保留自己的措辞、观点和证据。范本库为空时如实跳过。交付前复核是否符合读者深度、数字能追溯、图表可读、资料导航有推荐理由、证据审计说清限制。
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _paths(root: Path = STYLE_BANK_ROOT) -> dict[str, Path]:
    return {
        "root": root,
        "exemplars_dir": root / "exemplars",
        "jsonl": root / "exemplars.jsonl",
        "meta": root / "meta.json",
        "playbook": root / "distilled_playbook.md",
    }


def ensure_style_bank(root: Path = STYLE_BANK_ROOT) -> dict[str, Path]:
    p = _paths(root)
    p["root"].mkdir(parents=True, exist_ok=True)
    p["exemplars_dir"].mkdir(parents=True, exist_ok=True)
    if not p["jsonl"].exists():
        p["jsonl"].write_text("", encoding="utf-8")
    if not p["playbook"].exists():
        p["playbook"].write_text(SEED_PLAYBOOK.strip() + "\n", encoding="utf-8")
    if not p["meta"].exists():
        meta = {
            "distill_version": "1.1-seed",
            "last_distilled_count": 0,
            "updated_at": _now_iso(),
        }
        p["meta"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def _load_all_entries(jsonl_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for ln in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            entries.append(json.loads(s))
        except Exception:
            continue
    return entries


def _load_meta(meta_path: Path) -> dict[str, Any]:
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {"distill_version": "1.1-seed", "last_distilled_count": 0, "updated_at": _now_iso()}


def synchronized(fn):
    signature = inspect.signature(fn)
    read_only = fn.__name__ in {"list_exemplars", "get_playbook"}

    @functools.wraps(fn)
    def call(*args, **kwargs):
        root = signature.bind(*args, **kwargs).arguments.get("root", STYLE_BANK_ROOT)
        lock = root / ".bank.lock"
        if read_only and not lock.exists():
            return fn(*args, **kwargs)
        if not read_only:
            root.mkdir(parents=True, exist_ok=True)
        with locked(lock, shared=read_only):
            return fn(*args, **kwargs)

    return call


def processed(meta, entries):
    if "processed" in meta:
        return set(meta["processed"])
    return {e["id"] for e in entries[: int(meta.get("last_distilled_count", 0))]}


@synchronized
def add_exemplar(
    *,
    title: str,
    content: str,
    domain: str = "general",
    platform: str = "web",
    url: str = "",
    why_great: str = "",
    techniques: list[str] | None = None,
    analysis: dict | None = None,
    source_topic: str = "",
    doc_id: int | None = None,
    root: Path = STYLE_BANK_ROOT,
) -> dict[str, Any]:
    p = ensure_style_bank(root)
    entries = _load_all_entries(p["jsonl"])

    clean_text = (content or "").strip()
    if not clean_text:
        return {"ok": False, "error": "empty exemplar content"}

    content_hash = hashlib.sha256(clean_text.encode()).hexdigest()
    digest = hashlib.sha256(
        (url or title + clean_text[:500]).encode("utf-8", errors="replace")
    ).hexdigest()[:12]
    for e in entries:
        if (
            e.get("content_hash") == content_hash
            or e.get("id") == digest
            or (url and e.get("url") == url)
        ):
            return {
                "ok": True,
                "status": "already_exists",
                "id": e.get("id"),
                "saved_path": e.get("saved_path"),
                "total_exemplars": len(entries),
            }

    safe_title = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", title)[:50].strip("_") or "exemplar"
    safe_domain = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", domain)[:24].strip("_") or "general"
    out_file = p["exemplars_dir"] / f"{safe_domain}_{safe_title}_{digest[:8]}.md"
    header = (
        f"---\n"
        f"id: {digest}\n"
        f"title: {json.dumps(title, ensure_ascii=False)}\n"
        f"url: {json.dumps(url, ensure_ascii=False)}\n"
        f"domain: {json.dumps(domain, ensure_ascii=False)}\n"
        f"platform: {json.dumps(platform, ensure_ascii=False)}\n"
        f"why_great: {json.dumps(why_great, ensure_ascii=False)}\n"
        f"techniques: {json.dumps(techniques or [], ensure_ascii=False)}\n"
        f"---\n\n"
    )
    atomic(out_file, header + clean_text + "\n")
    if analysis:
        atomic(
            root / "analyses" / (digest + ".json"), json.dumps(analysis, ensure_ascii=False, indent=2)
        )

    record = {
        "id": digest,
        "content_hash": content_hash,
        "analysis": analysis or {},
        "title": title,
        "url": url,
        "domain": domain,
        "platform": platform,
        "why_great": why_great,
        "techniques": techniques or [],
        "chars": len(clean_text),
        "saved_path": str(out_file),
        "source_topic": source_topic,
        "doc_id": doc_id,
        "added_at": _now_iso(),
    }
    atomic(p["jsonl"], p["jsonl"].read_text() + json.dumps(record, ensure_ascii=False) + "\n")

    meta = _load_meta(p["meta"])
    total = len(entries) + 1
    new_since = total - int(meta.get("last_distilled_count") or 0)
    return {
        "ok": True,
        "status": "added",
        "id": digest,
        "saved_path": str(out_file),
        "total_exemplars": total,
        "new_since_distill": new_since,
        "distillation_due": new_since >= DISTILL_TRIGGER_NEW_COUNT,
    }


@synchronized
def list_exemplars(
    *,
    domain: str = "",
    limit: int = 20,
    pending_only: bool = False,
    root: Path = STYLE_BANK_ROOT,
) -> dict[str, Any]:
    p = _paths(root)
    entries = _load_all_entries(p["jsonl"])
    meta = _load_meta(p["meta"])
    total = len(entries)
    new_since = total - int(meta.get("last_distilled_count") or 0)

    filtered = [e for e in entries if not pending_only or e["id"] not in processed(meta, entries)]
    if domain:
        d_low = domain.strip().lower()
        filtered = [e for e in filtered if d_low in str(e.get("domain") or "").lower()]
    filtered = (filtered if pending_only else list(reversed(filtered)))[:limit]

    return {
        "ok": True,
        "style_bank_root": str(p["root"]),
        "playbook_path": str(p["playbook"]),
        "distill_version": meta.get("distill_version", "1.1-seed"),
        "total_exemplars": total,
        "last_distilled_count": int(meta.get("last_distilled_count") or 0),
        "new_since_distill": new_since,
        "distillation_due": new_since >= DISTILL_TRIGGER_NEW_COUNT,
        "count": len(filtered),
        "exemplars": filtered,
    }


@synchronized
def get_playbook(root: Path = STYLE_BANK_ROOT) -> dict[str, Any]:
    p = _paths(root)
    meta = _load_meta(p["meta"])
    text = (
        p["playbook"].read_text(encoding="utf-8", errors="replace")
        if p["playbook"].is_file()
        else SEED_PLAYBOOK
    )
    return {
        "ok": True,
        "playbook_path": str(p["playbook"]),
        "distill_version": meta.get("distill_version", "1.1-seed"),
        "updated_at": meta.get("updated_at"),
        "content": text,
    }


def _snapshot(root, p):
    name = str(time.time_ns())
    atomic(
        root / "versions" / (name + ".json"),
        json.dumps(
            dict(content=p["playbook"].read_text(), meta=_load_meta(p["meta"])), ensure_ascii=False
        ),
    )
    return name


@synchronized
def rollback(name, root=STYLE_BANK_ROOT):
    if not re.fullmatch(r"[0-9]+", name):
        raise ValueError()
    p = ensure_style_bank(root)
    prior = json.loads((root / "versions" / (name + ".json")).read_text())
    snap = _snapshot(root, p)
    atomic(p["playbook"], prior["content"])
    atomic(p["meta"], json.dumps(prior["meta"], ensure_ascii=False))
    return dict(ok=True, backup=snap)


@synchronized
def update_playbook(markdown_text, *, version="", root=STYLE_BANK_ROOT, ids=None):
    p = ensure_style_bank(root)
    clean = markdown_text.strip()
    entries = _load_all_entries(p["jsonl"])
    meta = _load_meta(p["meta"])
    done = processed(meta, entries)
    batch = set(ids or [])
    pending = {e["id"] for e in entries} - done
    if (
        not 120 <= len(clean) <= 2500
        or clean == p["playbook"].read_text().strip()
        or batch - pending
        or (batch and (len(batch) < 3 or len(re.findall(r"(?m)^#{2,3} ", clean)) < 2))
        or re.search(r"(?i)(?:https?://|<script|javascript:)", clean)
    ):
        return dict(ok=False, error="invalid_revision")
    snap = _snapshot(root, p)
    done.update(batch)
    if not version:
        old = str(meta.get("distill_version", "1.0")).split("-")[0]
        major, _, minor = old.partition(".")
        version = f"{major}.{int(minor) + 1}" if minor.isdigit() else "1.1"
    meta.update(
        distill_version=version,
        last_distilled_count=len(done),
        processed=sorted(done),
        updated_at=_now_iso(),
    )
    atomic(p["playbook"], clean + "\n")
    atomic(p["meta"], json.dumps(meta, ensure_ascii=False, indent=2))
    return dict(
        ok=True,
        playbook_path=str(p["playbook"]),
        distill_version=version,
        last_distilled_count=len(done),
        chars=len(clean),
        backup=snap,
    )
