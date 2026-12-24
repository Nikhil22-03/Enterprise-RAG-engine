"""Decide whether a retrieved chunk contains the evidence for a question.

Each question lists passages that answer it, as file + page + exact quote. A
quote is located by character position on the page, so the same labels work for
any chunk size.

Labelling rule: a passage counts only if the reference answer can be drawn from
it alone. Passages that only mention the topic do not count.
"""

import json
from functools import lru_cache
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "evaluation" / "questions.json"

# A chunk counts if it holds at least this share of the quote, so a passage cut
# by a chunk boundary is credited to the chunk that has most of it.
MIN_COVERAGE = 0.6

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


def is_relevant(evidence: list[dict], source: str, page: int, start: int, length: int) -> bool:
    for item in evidence:
        if item["source"] != source or item["page"] != page:
            continue
        q_start, q_end = quote_span(source, page, item["quote"])
        overlap = min(q_end, start + length) - max(q_start, start)
        if overlap >= MIN_COVERAGE * (q_end - q_start):
            return True
    return False


def recall_at_k(relevance: list[list[bool]], k: int) -> float:
    """Share of questions with at least one answering passage in the top k."""
    return sum(any(r[:k]) for r in relevance) / len(relevance)


def mrr(relevance: list[list[bool]]) -> float:
    """Mean of 1/rank of the first answering passage; 0 when none was found."""
    return sum(1 / (r.index(True) + 1) if True in r else 0.0 for r in relevance) / len(relevance)
