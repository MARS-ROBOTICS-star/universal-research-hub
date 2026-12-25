"""Mixed Chinese + English + domain identifier tokenizer for SQLite FTS5."""

from __future__ import annotations

import io
import logging
import re
import warnings
from contextlib import redirect_stderr, redirect_stdout

_jieba = None

IDENT_RE = re.compile(r"(?:0x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9_.\-/]{1,31}|[0-9]+(?:\.[0-9]+)?%?)")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
CHINESE_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
FTS_SAFE_RE = re.compile(r"[^0-9A-Za-z_\u4e00-\u9fff]+")

STOP_TOKENS = {
    "的",
    "了",
    "呢",
    "啊",
    "吧",
    "呀",
    "吗",
    "嘛",
    "哦",
    "嗯",
    "哈",
    "是",
    "在",
    "和",
    "与",
    "或",
    "就",
    "也",
    "都",
    "而",
    "及",
    "着",
    "被",
    "把",
    "让",
    "给",
    "对",
    "于",
    "这",
    "那",
    "个",
    "些",
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "not",
    "but",
    "can",
    "into",
    "their",
}


def _get_jieba():
    global _jieba
    if _jieba is None:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                import jieba

                jieba.setLogLevel(logging.ERROR)
                jieba.initialize()
        _jieba = jieba
    return _jieba


def extract_identifiers(text: str) -> list[str]:
    """Extract technical, financial, register, standard, or code identifiers."""
    found: list[str] = []
    seen: set[str] = set()
    for m in IDENT_RE.finditer(text):
        tok = m.group(0).strip(".,/-")
        if len(tok) < 2:
            continue
        is_special = (
            tok.startswith("0x")
            or "_" in tok
            or "-" in tok
            or "/" in tok
            or (any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok))
            or (any(c.isupper() for c in tok) and any(c.islower() for c in tok) and len(tok) >= 4)
            or (tok.isupper() and len(tok) >= 2)
        )
        if is_special:
            low = tok.lower()
            if low not in seen:
                seen.add(low)
                found.append(low)
    return found


def tokenize_for_fts(text: str) -> list[str]:
    """Tokenize mixed Chinese/English/technical text into FTS5-safe tokens."""
    if not text:
        return []
    jb = _get_jieba()
    tokens: list[str] = []

    for m in CHINESE_RUN_RE.finditer(text):
        seg = m.group(0)
        for tok in jb.cut_for_search(seg):
            tok = tok.strip()
            if tok and tok not in STOP_TOKENS:
                tokens.append(tok)

    for m in IDENT_RE.finditer(text):
        raw = m.group(0).strip(".,/-")
        if not raw:
            continue
        clean = FTS_SAFE_RE.sub("_", raw).strip("_").lower()
        if clean and clean not in STOP_TOKENS and len(clean) >= 2:
            tokens.append(clean)
        # Split camelCase and underscore/hyphen subwords for better recall
        parts = re.split(r"[_.\-/]+", raw)
        if len(parts) > 1:
            for p in parts:
                p_clean = FTS_SAFE_RE.sub("", p).lower()
                if p_clean and p_clean not in STOP_TOKENS and len(p_clean) >= 2 and p_clean != clean:
                    tokens.append(p_clean)
        camel = CAMEL_SPLIT_RE.split(raw)
        if len(camel) > 1:
            for p in camel:
                p_clean = FTS_SAFE_RE.sub("", p).lower()
                if p_clean and p_clean not in STOP_TOKENS and len(p_clean) >= 2 and p_clean != clean:
                    tokens.append(p_clean)

    return tokens


def build_fts_query(query: str, max_terms: int = 18) -> str:
    """Build a safe OR-joined FTS5 MATCH expression."""
    toks = [
        FTS_SAFE_RE.sub("_", s).strip("_") for s in extract_identifiers(query)[: max_terms // 2]
    ] + tokenize_for_fts(query)
    seen: set[str] = set()
    uniq: list[str] = []
    for t in toks:
        safe = FTS_SAFE_RE.sub("", t)
        if not safe or safe in seen:
            continue
        seen.add(safe)
        uniq.append(safe)
        if len(uniq) >= max_terms:
            break
    if not uniq:
        return ""
    return " OR ".join(f'"{t}"' for t in uniq)
