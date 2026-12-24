"""The app's real retriever on the labelled questions. No LLM calls."""
import shutil

import pytest

from evaluation.evidence import ROOT, is_relevant, load_questions, mrr, recall_at_k
from retrieval import INDEX_PATH, TOP_K, load_embedding_function, load_prebuilt_retriever, split_words


def test_bm25_tokens_ignore_case_and_punctuation():
    assert split_words("What is Multi-Head Attention?") == ["what", "is", "multi", "head", "attention"]


@pytest.fixture(scope="module")
def relevance(tmp_path_factory):
    # Chroma may write to an index when it opens it, so use a copy.
    index = tmp_path_factory.mktemp("index") / "chroma"
    shutil.copytree(ROOT / INDEX_PATH, index)
    retriever = load_prebuilt_retriever(load_embedding_function(), index)
    results = []
    for row in load_questions():
        docs = retriever.invoke(row["question"])
        assert len(docs) == TOP_K
        results.append([
            is_relevant(row["evidence"], d.metadata["source"].replace("\\", "/").split("/")[-1],
                        d.metadata["page"] + 1, d.metadata["start_index"], len(d.page_content))
            for d in docs
        ])
    return results


def test_retrieval_quality_does_not_drop(relevance):
    recall, rank = recall_at_k(relevance, 5), mrr(relevance)
    print(f"recall@5={recall:.3f} mrr@5={rank:.3f}")
    # Measured 0.95 and 0.80; the margin allows for one or two questions.
    assert recall >= 0.90
    assert rank >= 0.75
