"""Compare retrievers and chunk sizes on the 40 labelled questions. No LLM calls.

    python -m evaluation.compare_retrieval --out results.json

Uses the raw question as the search query, so the numbers show retrieval only.
"""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from evaluation.evidence import ROOT, hit_rank, load_questions, mrr_at_k, page_texts, recall_at_k
from retrieval import (
    CHUNK_SEPARATORS, EMBEDDING_MODEL, RERANK_POOL, RERANKER_MODEL, load_embedding_function, split_words,
)

SIZES = {"small": (400, 80), "large": (1200, 300)}
POOL = 20  # results taken from each ranked list, as in the app
RRF_K = 60
EMBED_BATCH = 64


def make_chunks(unit: str, size: str, tokenizer) -> list[dict]:
    chunk_size, overlap = SIZES[size]
    options = {"chunk_size": chunk_size, "chunk_overlap": overlap, "separators": CHUNK_SEPARATORS}
    if unit == "tokens":
        splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(tokenizer, **options)
    else:
        splitter = RecursiveCharacterTextSplitter(**options)

    chunks = []
    for path in sorted((ROOT / "data").glob("*.pdf")):
        for number, text in enumerate(page_texts(path.name), start=1):
            start = -1
            for piece in splitter.split_text(text):
                start = text.index(piece, start + 1)
                chunks.append({"source": path.name, "page": number, "start": start, "text": piece})
    return chunks


def split_on_spaces(text: str) -> list[str]:
    return text.split()  # what LangChain's BM25Retriever does by default


def cache_path(texts: list[str], cache_dir: Path) -> Path:
    digest = hashlib.sha256("\0".join([EMBEDDING_MODEL, *texts]).encode()).hexdigest()[:16]
    return cache_dir / f"{digest}.npy"


def embed(texts: list[str], model, cache_dir: Path) -> np.ndarray:
    """Embed in small batches, saving each one so an interrupted run can resume."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        path = cache_path(batch, cache_dir)
        if not path.exists():
            np.save(path, np.array(model().embed_documents(batch), dtype=np.float32))
        parts.append(np.load(path))
    return np.concatenate(parts)


def fuse(rankings: list[list]) -> list:
    """Reciprocal rank fusion, as in LangChain's EnsembleRetriever."""
    scores: dict = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=scores.get, reverse=True)


def drop_overlaps(ranked: list[dict], threshold: float = 0.7) -> list[dict]:
    kept: list[dict] = []
    for c in ranked:
        end = c["start"] + len(c["text"])
        for k in kept:
            if (k["source"], k["page"]) == (c["source"], c["page"]):
                k_end = k["start"] + len(k["text"])
                shared = min(end, k_end) - max(c["start"], k["start"])
                if shared >= threshold * min(len(c["text"]), len(k["text"])):
                    break
        else:
            kept.append(c)
    return kept


class Index:
    """One chunk size: exact cosine search plus two BM25 tokenisers."""

    def __init__(self, chunks: list[dict], vectors: np.ndarray):
        self.chunks, self.vectors = chunks, vectors
        self.bm25 = {
            name: (tokenise, BM25Okapi([tokenise(c["text"]) for c in chunks]))
            for name, tokenise in (("spaces", split_on_spaces), ("words", split_words))
        }

    def dense(self, vector: np.ndarray) -> list[tuple[float, int]]:
        scores = self.vectors @ vector
        return [(float(scores[i]), int(i)) for i in np.argsort(-scores, kind="stable")[:POOL]]

    def sparse(self, question: str, name: str) -> list[int]:
        tokenise, bm25 = self.bm25[name]
        scores = bm25.get_scores(tokenise(question))
        return [int(i) for i in np.argsort(-scores, kind="stable")[:POOL]]


class Reranker:
    """Scores each question and chunk pair once, in batches of similar length."""

    def __init__(self, cache_dir: Path):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(RERANKER_MODEL, max_length=512, device="cpu")
        self.path = cache_dir / f"scores-{RERANKER_MODEL.replace('/', '--')}.json"
        saved = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
        self.known = {(question, text): score for question, text, score in saved}

    def save(self) -> None:
        rows = [[question, text, score] for (question, text), score in self.known.items()]
        self.path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    def scores(self, question: str, texts: list[str]) -> np.ndarray:
        new = sorted({t for t in texts if (question, t) not in self.known}, key=len)
        if new:
            values = self.model.predict([(question, t) for t in new], batch_size=16, show_progress_bar=False)
            self.known.update({(question, t): float(v) for t, v in zip(new, values)})
        return np.array([self.known[question, t] for t in texts])


def rank_all(indexes: dict[str, Index], question: str, vector: np.ndarray, reranker) -> dict[str, list[dict]]:
    def look_up(keys):
        return drop_overlaps([indexes[size].chunks[i] for size, i in keys])

    dense = {s: ix.dense(vector) for s, ix in indexes.items()}
    dense_lists = [[(s, i) for _, i in hits] for s, hits in dense.items()]
    by_score = sorted(((score, s, i) for s, hits in dense.items() for score, i in hits), reverse=True)
    results = {"dense": look_up((s, i) for _, s, i in by_score)}
    for name in ("spaces", "words"):
        sparse_lists = [[(s, i) for i in ix.sparse(question, name)] for s, ix in indexes.items()]
        results[f"bm25 ({name})"] = look_up(fuse(sparse_lists))
        hybrid = look_up(fuse(sparse_lists + dense_lists))
        results[f"hybrid ({name})"] = hybrid
        pool = hybrid[:RERANK_POOL]
        order = np.argsort(-reranker.scores(question, [c["text"] for c in pool]), kind="stable")
        results[f"hybrid ({name}) + reranker"] = [pool[i] for i in order]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", nargs="+", default=["chars", "tokens"], choices=["chars", "tokens"])
    parser.add_argument("--sizes", nargs="+", default=["small", "large", "both"], choices=["small", "large", "both"])
    parser.add_argument("--cache", type=Path, default=ROOT / ".eval_cache")
    parser.add_argument("--embed-only", action="store_true", help="Fill the embedding cache and stop.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    model = lru_cache(maxsize=1)(load_embedding_function)  # loaded only if something is not cached
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    rows = load_questions()
    questions = [r["question"] for r in rows]
    question_vectors = embed(questions, model, args.cache)

    indexes = {}
    for unit in args.units:
        for size in SIZES:
            chunks = make_chunks(unit, size, tokenizer)
            indexes[unit, size] = Index(chunks, embed([c["text"] for c in chunks], model, args.cache))
            print(f"{unit}/{size}: {len(chunks)} chunks", flush=True)
    if args.embed_only:
        return

    reranker = Reranker(args.cache)
    report = []
    for unit in args.units:
        for size in args.sizes:
            chosen = {s: indexes[unit, s] for s in (SIZES if size == "both" else [size])}
            runs: dict[str, list] = {}
            for row, question, vector in zip(rows, questions, question_vectors):
                for method, ranked in rank_all(chosen, question, vector, reranker).items():
                    rank = hit_rank(row["evidence"], [(c["source"], c["page"], c["start"], len(c["text"])) for c in ranked])
                    top5 = ranked[:5]
                    tokens = sum(len(tokenizer.encode(c["text"], add_special_tokens=False)) for c in top5)
                    runs.setdefault(method, []).append((row["id"], rank, tokens, top5))
            reranker.save()
            for method, results in runs.items():
                ranks = [r[1] for r in results]
                misses = [r for r in results if r[1] is None or r[1] > 5]
                report.append({
                    "unit": unit, "size": size, "method": method,
                    "recall@5": round(recall_at_k(ranks, 5), 4), "mrr@5": round(mrr_at_k(ranks, 5), 4),
                    "median_top5_tokens": int(np.median([r[2] for r in results])),
                    "misses@5": [r[0] for r in misses],
                    "hit_rank": {r[0]: r[1] for r in results},
                    "missed_top5": {r[0]: r[3] for r in misses},
                })
                line = report[-1]
                print(f"{unit:6} {size:5} {method:28} recall@5={line['recall@5']:.3f} mrr@5={line['mrr@5']:.3f} "
                      f"tokens={line['median_top5_tokens']} misses={line['misses@5']}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
