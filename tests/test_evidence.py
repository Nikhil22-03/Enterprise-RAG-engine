import pytest

from evaluation.evidence import is_relevant, load_questions, mrr, quote_span, recall_at_k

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


def test_relevance_needs_the_right_file_page_and_most_of_the_quote():
    item = QUESTIONS[9]["evidence"][0]
    src, page = item["source"], item["page"]
    start, end = quote_span(src, page, item["quote"])
    size = end - start
    assert is_relevant([item], src, page, start, size)
    assert not is_relevant([item], src, page + 1, start, size)
    assert not is_relevant([item], "other.pdf", page, start, size)
    assert not is_relevant([item], src, page, start, size // 4)


def test_recall_and_mrr():
    runs = [[True, False], [False, True], [False, False], [False] * 5 + [True]]
    assert recall_at_k(runs, 5) == 0.5
    assert mrr(runs) == pytest.approx((1 + 1 / 2 + 0 + 1 / 6) / 4)
