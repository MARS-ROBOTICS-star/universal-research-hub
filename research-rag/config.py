"""Configuration for the universal per-topic hybrid Research-RAG engine."""

from __future__ import annotations

import os
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
DEFAULT_VAULT_ROOT = Path.home() / "info-vault" / "research"
DEFAULT_STYLE_BANK_ROOT = Path.home() / "info-vault" / "style-bank"
FALLBACK_ENV_FILES = (TOOL_DIR / ".env",)


def _load_dotenv_if_missing(path: Path) -> None:
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


for _env_path in FALLBACK_ENV_FILES:
    if os.getenv("RESEARCH_IGNORE_DOTENV") != "1":
        _load_dotenv_if_missing(_env_path)

VAULT_ROOT = Path(os.environ.get("RESEARCH_VAULT_DIR", str(DEFAULT_VAULT_ROOT))).expanduser()
STYLE_BANK_ROOT = Path(
    os.environ.get("RESEARCH_STYLE_BANK_DIR", str(DEFAULT_STYLE_BANK_ROOT))
).expanduser()

EMBED_PROVIDER = os.environ.get("EMBED_PROVIDER", "openai").strip().lower()
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
EMBED_API_BASE = os.environ.get("EMBED_API_BASE", "https://api.siliconflow.cn/v1").strip()
EMBED_API_KEY = os.environ.get("EMBED_API_KEY", "").strip()
EMBED_MODEL = os.environ.get(
    "EMBED_MODEL",
    "BAAI/bge-m3" if EMBED_PROVIDER == "openai" else "bge-m3:latest",
).strip()
EMBED_DIM = int(os.environ.get("EMBED_DIM", "1024"))
EMBED_BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", "32"))
EMBED_WORKERS = int(os.environ.get("EMBED_WORKERS", "4"))
EMBED_MAX_CHARS = int(os.environ.get("EMBED_MAX_CHARS", "1800"))

# Chunking defaults
DEFAULT_TARGET_CHARS = 900
DEFAULT_OVERLAP_CHARS = 150
PDF_TARGET_CHARS = 950
PDF_OVERLAP_CHARS = 160
SUBTITLE_TARGET_CHARS = 850
SUBTITLE_OVERLAP_CHARS = 130

# Hybrid RRF search defaults
DENSE_TOP_K = 80
BM25_TOP_K = 80
RRF_K = 60
DENSE_WEIGHT = 0.65
BM25_WEIGHT = 0.35
EXACT_IDENT_BOOST = 0.001
TIER_TIEBREAK_BOOST = 0.0001

# Entropy / Novelty convergence defaults (calibrated for 1024-dim BAAI/bge-m3)
# Initial cross-topic defaults. Do not transfer dense thresholds to lexical overlap.
DEFAULT_NOVELTY_HIGH_THRESHOLD = 0.34
DEFAULT_REDUNDANT_SIM_THRESHOLD = 0.80
DEFAULT_CONVERGE_MEAN_NOVELTY = 0.28
DEFAULT_CONVERGE_REL_DROP = 0.15
DEFAULT_CONVERGE_PLATEAU_DELTA = 0.015

TIER_ORDER: dict[str, int] = {"S": 4, "A": 3, "B": 2, "C": 1}
VALID_TIERS: tuple[str, ...] = ("S", "A", "B", "C")
VALID_ROLES: tuple[str, ...] = ("root", "branch", "primary_check")
VALID_MODALITIES: tuple[str, ...] = (
    "curated",
    "paper",
    "report_pdf",
    "official_doc",
    "repo",
    "article",
    "subtitle",
    "podcast",
    "community",
    "book",
)


def normalize_tier(raw: str) -> str:
    t = (raw or "B").strip().upper()
    return t if t in TIER_ORDER else "B"


def normalize_role(raw: str) -> str:
    r = (raw or "branch").strip().lower()
    aliases = {
        "seed": "root",
        "hub": "root",
        "channel": "root",
        "verify": "primary_check",
        "primary": "primary_check",
        "check": "primary_check",
        "fact_check": "primary_check",
    }
    r = aliases.get(r, r)
    return r if r in VALID_ROLES else "branch"


def normalize_modality(raw: str) -> str:
    m = (raw or "article").strip().lower()
    aliases = {
        "pdf": "report_pdf",
        "report": "report_pdf",
        "doc": "official_doc",
        "docs": "official_doc",
        "github": "repo",
        "code": "repo",
        "video": "subtitle",
        "transcript": "subtitle",
        "post": "community",
        "thread": "community",
        "comments": "community",
        "forum": "community",
        "channel": "curated",
        "curated_thread": "curated",
        "roadmap": "curated",
        "list": "curated",
    }
    m = aliases.get(m, m)
    return m if m in VALID_MODALITIES else "article"
