"""Startup wiring, with model loading and the network replaced by fakes."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main

ROOT = Path(__file__).resolve().parent.parent
SHUT_DOWN_MODELS = {"llama-3.1-8b-instant", "llama-3.3-70b-versatile"}


@pytest.fixture
def started_app(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-placeholder")
    monkeypatch.setattr(main, "load_embedding_function", lambda: "embeddings", raising=False)
    monkeypatch.setattr(main, "load_prebuilt_retriever", lambda *args: "retriever")
    with TestClient(main.app):
        yield main.app


def test_startup_sets_every_state_attribute_the_ragas_gate_reads(started_app):
    needed = set(re.findall(r"app\.state\.(\w+)", (ROOT / "test_rag.py").read_text(encoding="utf-8")))
    assert needed
    assert not {name for name in needed if not hasattr(started_app.state, name)}


def test_startup_gives_the_answerer_the_loaded_retriever(started_app):
    assert started_app.state.answerer.retriever == "retriever"


def test_answering_model_is_not_one_groq_shut_down(started_app):
    assert started_app.state.llm.model_name not in SHUT_DOWN_MODELS


def test_judge_model_differs_from_answering_model():
    import models

    assert models.JUDGE_MODEL != models.ANSWER_MODEL
