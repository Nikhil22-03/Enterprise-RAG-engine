"""Startup wiring, with model loading and the network replaced by fakes."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
import models

ROOT = Path(__file__).resolve().parent.parent
SHUT_DOWN_MODELS = {"llama-3.1-8b-instant", "llama-3.3-70b-versatile"}


@pytest.fixture
def started_app(offline_app):
    with TestClient(offline_app):
        yield offline_app


def test_startup_sets_every_state_attribute_the_ragas_gate_reads(started_app):
    needed = set(re.findall(r"app\.state\.(\w+)", (ROOT / "test_rag.py").read_text(encoding="utf-8")))
    assert needed
    assert not {name for name in needed if not hasattr(started_app.state, name)}


def test_startup_gives_the_answerer_the_loaded_retriever(started_app):
    assert started_app.state.answerer.retriever == "retriever"


def test_answering_model_is_not_one_groq_shut_down(started_app):
    assert started_app.state.llm.model_name not in SHUT_DOWN_MODELS


@pytest.mark.parametrize("model", [models.ANSWER_MODEL, models.FALLBACK_MODEL])
def test_answer_clients_use_the_requested_model_and_disable_sdk_retries(started_app, model):
    llm = main.make_answer_llm(model)
    assert llm.model_name == model
    assert llm.request_timeout == 20
    assert llm.max_retries == 0


def test_the_server_starts_with_private_logs_and_one_process():
    command = (ROOT / "start.sh").read_text(encoding="utf-8").splitlines()[-1]
    for option in ("--workers 1", "--no-access-log", "--ws none", "--no-proxy-headers"):
        assert option in command


def test_judge_model_differs_from_answering_model():
    assert models.JUDGE_MODEL != models.ANSWER_MODEL
