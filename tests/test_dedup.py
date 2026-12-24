"""start_index restarts at 0 on every PDF page, so spans only compare within a page."""
from langchain_core.documents import Document

from main import deduplicate_by_span


def chunk(text, page, start, source="a.pdf"):
    return Document(page_content=text, metadata={"source": source, "page": page, "start_index": start})


def test_same_offsets_on_different_pages_are_both_kept():
    docs = [chunk("x" * 100, page=0, start=0), chunk("y" * 100, page=1, start=0)]
    assert deduplicate_by_span(docs, threshold=0.7) == docs


def test_same_offsets_in_different_files_are_both_kept():
    docs = [chunk("x" * 100, 0, 0, "a.pdf"), chunk("y" * 100, 0, 0, "b.pdf")]
    assert deduplicate_by_span(docs, threshold=0.7) == docs


def test_overlapping_chunk_on_the_same_page_is_dropped():
    first, inside = chunk("x" * 400, 0, 0), chunk("x" * 100, 0, 50)
    assert deduplicate_by_span([first, inside], threshold=0.7) == [first]


def test_small_overlap_on_the_same_page_is_kept():
    docs = [chunk("x" * 100, 0, 0), chunk("x" * 100, 0, 80)]
    assert deduplicate_by_span(docs, threshold=0.7) == docs
