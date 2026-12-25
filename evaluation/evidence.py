"""Decide whether a retrieved chunk contains the evidence for a question.

Each question lists passages that answer it, as file + page + exact quote. A
quote is located by character position on the page, so the same labels work for
any chunk size.

Labelling rule: a passage counts only if the reference answer can be drawn from
it alone. Passages that only mention the topic do not count. When no single
passage is enough, "part" names what each one supplies, and all are needed.
"""

import json
from functools import lru_cache
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "evaluation" / "questions.json"

LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}


def load_questions(ci_gate_only: bool = False) -> list[dict]:
    rows = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return [r for r in rows if r["ci_gate"]] if ci_gate_only else rows


@lru_cache(maxsize=None)
def page_texts(source: str) -> tuple[str, ...]:
    with fitz.open(ROOT / "data" / source) as pdf:
        return tuple(page.get_text() for page in pdf)


def squash(text: str) -> tuple[str, list[int]]:
    """Drop whitespace and hyphens, which PDFs add at line breaks; keep offsets."""
    chars, offsets = [], []
    for i, ch in enumerate(text):
        if ch.isspace() or ch in "-\u00ad":
            continue
        for c in LIGATURES.get(ch, ch):
            chars.append(c)
            offsets.append(i)
    return "".join(chars), offsets


@lru_cache(maxsize=None)
def quote_span(source: str, page: int, quote: str) -> tuple[int, int]:
    """Start and end of the quote in the page text. `page` counts from 1."""
    text, offsets = squash(page_texts(source)[page - 1])
    needle, _ = squash(quote)
    at = text.find(needle)
    if at < 0:
        raise ValueError(f"Quote not found in {source} page {page}: {quote!r}")
    return offsets[at], offsets[at + len(needle) - 1] + 1


def found_parts(evidence: list[dict], source: str, page: int, start: int, length: int) -> set[str]:
    """Which parts of the answer this chunk contains in full. Most questions have one part."""
    found = set()
    for item in evidence:
        if item["source"] != source or item["page"] != page:
            continue
        q_start, q_end = quote_span(source, page, item["quote"])
        if start <= q_start and q_end <= start + length:
            found.add(item.get("part", ""))
    return found


def hit_rank(evidence: list[dict], chunks: list[tuple[str, int, int, int]]) -> int | None:
    """Rank at which the chunks so far hold the whole answer, or None.

    Chunks are (source, page from 1, start, length), best first.
    """
    missing = {item.get("part", "") for item in evidence}
    for rank, chunk in enumerate(chunks, start=1):
        missing -= found_parts(evidence, *chunk)
        if not missing:
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions whose answer is in the top k (also called hit rate)."""
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr_at_k(ranks: list[int | None], k: int) -> float:
    """Mean of 1/rank; 0 when the answer is not in the top k."""
    return sum(1 / r if r is not None and r <= k else 0.0 for r in ranks) / len(ranks)
