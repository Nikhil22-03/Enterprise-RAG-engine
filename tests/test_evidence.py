import pytest

from evaluation.evidence import found_parts, hit_rank, load_questions, mrr_at_k, quote_span, recall_at_k

QUESTIONS = load_questions()


def test_full_set_has_40_questions_and_the_ci_gate_has_20():
    assert len(QUESTIONS) == 40
    assert len({q["question"] for q in QUESTIONS}) == 40
    assert len(load_questions(ci_gate_only=True)) == 20


@pytest.mark.parametrize("row", QUESTIONS, ids=lambda r: f"q{r['id']}")
def test_every_quote_is_really_on_its_page(row):
    assert row["evidence"]
    for item in row["evidence"]:
        start, end = quote_span(item["source"], item["page"], item["quote"])
        assert end > start


def test_relevance_needs_the_right_file_page_and_the_whole_quote():
    item = QUESTIONS[9]["evidence"][0]
    src, page = item["source"], item["page"]
    start, end = quote_span(src, page, item["quote"])
    size = end - start
    assert found_parts([item], src, page, start, size)
    assert not found_parts([item], src, page + 1, start, size)
    assert not found_parts([item], "other.pdf", page, start, size)
    assert not found_parts([item], src, page, start, size - 1)


def test_a_two_part_answer_counts_only_when_both_parts_are_found():
    evidence = next(q for q in QUESTIONS if q["id"] == 9)["evidence"]
    chunks = []
    for item in evidence:
        start, end = quote_span(item["source"], item["page"], item["quote"])
        chunks.append((item["source"], item["page"], start, end - start))
    assert hit_rank(evidence, chunks) == 2
    assert hit_rank(evidence, chunks[:1]) is None
    assert hit_rank(evidence, chunks[1:]) is None


def test_recall_and_mrr_ignore_hits_below_k():
    ranks = [1, 2, None, 6]
    assert recall_at_k(ranks, 5) == 0.5
    assert mrr_at_k(ranks, 5) == pytest.approx((1 + 1 / 2) / 4)
