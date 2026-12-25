"""Multi-modal document parsers, semantic chunkers, and citation hint extractors."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from config import (
    DEFAULT_OVERLAP_CHARS,
    DEFAULT_TARGET_CHARS,
    PDF_OVERLAP_CHARS,
    PDF_TARGET_CHARS,
    SUBTITLE_OVERLAP_CHARS,
    SUBTITLE_TARGET_CHARS,
)

MD_HEAD_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
TS_PREFIX_RE = re.compile(r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*")
DOT_LEADER_RE = re.compile(r"\.{5,}|…{3,}")
BREAK_CHARS = set("。！？；;.\n")

# Lightweight citation/snowball hint regexes
ARXIV_RE = re.compile(r"\barXiv[:\s]*(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.I)
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
APPNOTE_RE = re.compile(r"\b((?:AN|TN|UM|RM|DS|SLAA|SLVA|SLYT|APNT|RFC)[-\s]?\d{3,5})\b")
GH_REPO_RE = re.compile(r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")


@dataclass
class ChunkRecord:
    section: str
    content: str
    content_hash: str
    metadata: dict = field(default_factory=dict)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_citation_hints(text: str, max_each: int = 8) -> dict[str, list[str]]:
    """Extract referenced papers, DOIs, app notes, and GitHub repos for Wave-2 snowballing."""

    def _uniq(matches: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for m in matches:
            v = m.strip().rstrip(".,);:]。，；：！？】、））》")
            if v and v.lower() not in seen:
                seen.add(v.lower())
                out.append(v)
                if len(out) >= max_each:
                    break
        return out

    return {
        "outbound": _uniq(re.findall(r"https?://[^\s<>()\]]+", text)),
        "arxiv": _uniq(ARXIV_RE.findall(text)),
        "doi": _uniq(DOI_RE.findall(text)),
        "standards_appnotes": _uniq(APPNOTE_RE.findall(text)),
        "github_repos": _uniq(GH_REPO_RE.findall(text)),
    }


def _split_long_block(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= target_chars:
        return [text]

    chunks: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(n, start + target_chars)
        if end < n:
            # Snap to nearest paragraph or sentence break in the trailing 35% window
            window_start = start + int(target_chars * 0.65)
            para = text.rfind("\n\n", window_start, end)
            if para != -1:
                end = para + 2
            else:
                best = -1
                for i in range(end - 1, window_start - 1, -1):
                    if text[i] in BREAK_CHARS:
                        best = i + 1
                        break
                if best != -1:
                    end = best
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_chars)
        # Avoid starting mid-word for ASCII text
        if next_start < n and text[next_start - 1].isalnum() and text[next_start].isalnum():
            sp = text.find(" ", next_start, min(n, next_start + 30))
            if sp != -1:
                next_start = sp + 1
        start = next_start
    return chunks


def chunk_markdown_text(
    text: str,
    *,
    default_section: str = "Body",
    target_chars: int = DEFAULT_TARGET_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    modality: str = "article",
) -> list[ChunkRecord]:
    """Chunk Markdown/text/subtitles while preserving heading breadcrumbs and timestamps."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    if modality in ("subtitle", "podcast"):
        target_chars = SUBTITLE_TARGET_CHARS
        overlap_chars = SUBTITLE_OVERLAP_CHARS

    headings: list[tuple[int, str]] = []
    blocks: list[tuple[str, list[str]]] = []
    cur_section = default_section
    cur_lines: list[str] = []

    def _flush() -> None:
        nonlocal cur_lines
        if cur_lines:
            blocks.append((cur_section, cur_lines))
            cur_lines = []

    for ln in text.splitlines():
        m = MD_HEAD_RE.match(ln)
        if m:
            _flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            headings = [(lv, t) for lv, t in headings if lv < level]
            headings.append((level, title))
            cur_section = " > ".join(t for _, t in headings)
        else:
            cur_lines.append(ln)
    _flush()

    records: list[ChunkRecord] = []
    for section, lines in blocks:
        body = "\n".join(lines).strip()
        if not body:
            continue
        pieces = _split_long_block(body, target_chars=target_chars, overlap_chars=overlap_chars)
        offset = 0
        anchors = [
            (m.start(), m.group(1)) for m in re.finditer(r"(?m)^\[(\d{1,2}:\d{2}(?::\d{2})?)\]", body)
        ]
        for idx, piece in enumerate(pieces):
            meta: dict = {"part": idx}
            pos = max(0, body.find(piece, offset))
            offset = pos + 1
            if anchors:
                starts = [ts for i, ts in anchors if i <= pos]
                ends = [ts for i, ts in anchors if i < pos + len(piece)]
                if ends:
                    meta["timestamp"] = starts[-1] if starts else ends[0]
                    meta["last_timestamp"] = ends[-1]
            page = re.search(r"(?:^| > )Page (\d+)$", section)
            if page:
                meta["page"] = int(page.group(1))
            full_content = f"[{section}]\n{piece}" if section and section != "Body" else piece
            records.append(
                ChunkRecord(
                    section=section or default_section,
                    content=full_content,
                    content_hash=sha256_text(full_content),
                    metadata=meta,
                )
            )
    return records


def extract_pdf_to_markdown_and_chunks(
    pdf_path: Path,
    *,
    max_pages: int = 300,
) -> tuple[str, list[ChunkRecord], dict]:
    """Extract clean page-anchored Markdown + semantic chunks from a PDF via PyMuPDF."""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    total_pages = len(doc)
    read_pages = min(total_pages, max_pages)
    md_parts: list[str] = []
    records: list[ChunkRecord] = []
    text_pages = 0
    skipped_toc = 0

    for pno in range(read_pages):
        page = doc[pno]
        raw = page.get_text("text") or ""
        raw = re.sub(r"\n{3,}", "\n\n", raw).strip()
        if len(raw) < 40:
            continue
        # Skip obvious TOC pages full of dot leaders
        lines = raw.splitlines()
        dot_lines = sum(1 for ln in lines if DOT_LEADER_RE.search(ln))
        if lines and dot_lines / len(lines) > 0.45:
            skipped_toc += 1
            continue
        text_pages += 1
        page_label = f"Page {pno + 1}"
        md_parts.append(f"## {page_label}\n\n{raw}")
        pieces = _split_long_block(raw, target_chars=PDF_TARGET_CHARS, overlap_chars=PDF_OVERLAP_CHARS)
        for idx, piece in enumerate(pieces):
            content = f"[{page_label}]\n{piece}"
            records.append(
                ChunkRecord(
                    section=page_label,
                    content=content,
                    content_hash=sha256_text(content),
                    metadata={"page": pno + 1, "part": idx},
                )
            )

    doc.close()
    full_md = "\n\n".join(md_parts)
    stats = {
        "total_pages": total_pages,
        "partial": read_pages < total_pages or text_pages + skipped_toc < read_pages,
        "read_pages": read_pages,
        "text_pages": text_pages,
        "skipped_toc": skipped_toc,
    }
    return full_md, records, stats
