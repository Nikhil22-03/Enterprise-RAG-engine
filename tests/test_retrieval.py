"""The app's real retriever on the labelled questions. No LLM calls."""
import hashlib

import pytest

from evaluation.evidence import ROOT, hit_rank, load_questions, mrr_at_k, recall_at_k
from retrieval import INDEX_PATH, TOP_K, load_embedding_function, load_prebuilt_retriever, split_words


def test_bm25_tokens_ignore_case_and_punctuation():
    assert split_words("What is Multi-Head Attention?") == ["what", "is", "multi", "head", "attention"]


def index_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted((ROOT / INDEX_PATH).rglob("*")):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture(scope="module")
def ranks():
    before = index_hash()
    retriever = load_prebuilt_retriever(load_embedding_function(), ROOT / INDEX_PATH)
    results = []
    for row in load_questions():
        docs = retriever.invoke(row["question"])
        assert len(docs) == TOP_K
        results.append(hit_rank(row["evidence"], [
            (d.metadata["source"].replace("\\", "/").split("/")[-1],
             d.metadata["page"] + 1, d.metadata["start_index"], len(d.page_content))
            for d in docs
        ]))
    assert index_hash() == before, "using the index changed the committed files"
    return results


def test_retrieval_quality_does_not_drop(ranks):
    recall, rank = recall_at_k(ranks, 5), mrr_at_k(ranks, 5)
    print(f"recall@5={recall:.3f} mrr@5={rank:.3f}")
    # Measured 0.925 and 0.775; the margin allows for one or two questions.
    assert recall >= 0.875
    assert rank >= 0.72
