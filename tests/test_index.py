"""Building and opening an index, with fake models."""
import chromadb
import pytest
from fastapi.testclient import TestClient
from langchain_classic.retrievers.document_compressors.cross_encoder import BaseCrossEncoder
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import build_index
import main
import retrieval

EMBEDDINGS = DeterministicFakeEmbedding(size=8)


class FakeCrossEncoder(BaseCrossEncoder):
    calls = []

    def __init__(self, **_):
        pass

    def score(self, text_pairs):
        self.calls.append(len(text_pairs))
        return [0.0] * len(text_pairs)


class FailingEmbeddings(DeterministicFakeEmbedding):
    def embed_documents(self, texts):
        raise RuntimeError("out of memory")


def chunks(count):
    return [Document(page_content=f"chunk {n} about attention", metadata={"page": n}) for n in range(count)]


def stored_count(path):
    client = chromadb.PersistentClient(path=str(path))
    try:
        return client.get_collection("langchain").count()
    finally:
        client.close()


@pytest.fixture
def index(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "HuggingFaceCrossEncoder", FakeCrossEncoder)
    path = tmp_path / "index"
    build_index.build_store(chunks(60), str(path), EMBEDDINGS, force=False)
    return path


def test_only_the_best_candidates_are_reranked(index):
    FakeCrossEncoder.calls.clear()
    found = retrieval.load_prebuilt_retriever(EMBEDDINGS, index).invoke("attention")
    assert FakeCrossEncoder.calls == [retrieval.RERANK_POOL]
    assert len(found) == retrieval.TOP_K


def test_an_index_from_another_embedding_model_is_rejected(index, monkeypatch):
    monkeypatch.setattr(retrieval, "EMBEDDING_MODEL", "some/other-model")
    with pytest.raises(RuntimeError, match="build_index.py --force"):
        retrieval.load_prebuilt_retriever(EMBEDDINGS, index)


def test_a_failed_rebuild_keeps_the_old_index(index):
    with pytest.raises(RuntimeError, match="out of memory"):
        build_index.build_store(chunks(5), str(index), FailingEmbeddings(size=8), force=True)
    assert stored_count(index) == 60


def test_a_failed_swap_puts_the_old_index_back(index, monkeypatch):
    real_replace = build_index.os.replace

    def replace(source, target):
        if str(source).endswith(".new"):
            raise PermissionError("file in use")
        real_replace(source, target)

    monkeypatch.setattr(build_index.os, "replace", replace)
    with pytest.raises(PermissionError):
        build_index.build_store(chunks(5), str(index), EMBEDDINGS, force=True)
    assert stored_count(index) == 60


def test_a_rebuild_after_an_interrupted_swap_keeps_the_only_good_index(index, monkeypatch):
    real_replace = build_index.os.replace
    real_replace(index, f"{index}.old")  # where an interrupted swap leaves it

    def replace(source, target):
        if str(source).endswith(".new"):
            raise PermissionError("file in use")
        real_replace(source, target)

    monkeypatch.setattr(build_index.os, "replace", replace)
    with pytest.raises(PermissionError):
        build_index.build_store(chunks(5), str(index), EMBEDDINGS, force=False)
    assert stored_count(index) == 60


def test_only_force_replaces_an_existing_index(index):
    build_index.build_store(chunks(5), str(index), EMBEDDINGS, force=False)
    assert stored_count(index) == 60
    build_index.build_store(chunks(5), str(index), EMBEDDINGS, force=True)
    assert stored_count(index) == 5


def test_a_missing_index_stops_startup_before_the_models_load(tmp_path, monkeypatch):
    def load():
        raise AssertionError("loaded the embedding model first")

    monkeypatch.setattr(main, "require_index", lambda: retrieval.require_index(tmp_path))
    monkeypatch.setattr(main, "load_embedding_function", load)
    with pytest.raises(RuntimeError, match="Missing index"):
        with TestClient(main.app):
            pass


def test_an_interrupted_swap_says_how_to_recover(tmp_path):
    (tmp_path / "index.old").mkdir()
    with pytest.raises(RuntimeError, match="interrupted"):
        retrieval.require_index(str(tmp_path / "index"))
