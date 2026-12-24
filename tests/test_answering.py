"""Follow-ups, citations and refusals, with fake models and a fake retriever."""
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

import main
from answering import REFUSAL, Answerer, ModelAnswer, build_answerer

ROOT = Path(__file__).resolve().parent.parent

HISTORY = [HumanMessage("What is LoRA?"), AIMessage("LoRA is a fine-tuning method.")]
DOCS = [
    Document(page_content="LoRA adds no inference latency.", metadata={"source": "data\\LORA.pdf", "page": 0}),
    Document(page_content="Adapters add latency.", metadata={"source": "data/LORA.pdf", "page": 2}),
    Document(page_content="Llama 3 has 405B parameters.", metadata={"source": "data/Llama3.pdf", "page": 0}),
]


class Fake:
    """Records every input and returns a fixed output."""

    def __init__(self, output):
        self.output, self.calls = output, []

    def invoke(self, value, config=None):
        self.calls.append(value)
        return self.output


def build(model_answer, docs=DOCS, resolved="Does LoRA affect inference latency?"):
    parts = {"resolver": Fake(resolved), "retriever": Fake(docs), "generator": Fake(model_answer)}
    return Answerer(**parts), parts


def ok(sources, answer="LoRA adds no inference latency."):
    return ModelAnswer(answerable=True, answer=answer, sources=sources)


def test_follow_up_is_searched_and_answered_with_the_resolved_question():
    answerer, parts = build(ok([1]))
    reply = answerer.reply("does it affect latency?", HISTORY)
    assert reply.question == "Does LoRA affect inference latency?"
    assert parts["retriever"].calls == [reply.question]
    assert parts["generator"].calls[0]["question"] == reply.question


def test_first_question_is_used_as_is_without_a_model_call():
    answerer, parts = build(ok([1]))
    assert answerer.reply("What is LoRA?", []).question == "What is LoRA?"
    assert parts["resolver"].calls == []


@pytest.mark.parametrize("blank", ["", "  \n"])
def test_blank_resolution_falls_back_to_the_users_words(blank):
    answerer, _ = build(ok([1]), resolved=blank)
    assert answerer.reply("does it affect latency?", HISTORY).question == "does it affect latency?"


def test_sources_are_numbered_from_one_in_the_prompt():
    answerer, parts = build(ok([1]))
    answerer.reply("What is LoRA?", [])
    context = parts["generator"].calls[0]["context"]
    assert context.index("[1]") < context.index(DOCS[0].page_content) < context.index("[2]")


def test_only_the_sources_the_answer_used_are_cited():
    answerer, _ = build(ok([3, 1]))
    reply = answerer.reply("What is LoRA?", [])
    assert reply.citations == ["Llama3.pdf (Page 1)", "LORA.pdf (Page 1)"]
    assert not reply.refused


def test_repeated_and_unknown_source_numbers_are_ignored():
    answerer, _ = build(ok([2, 2, 0, -1, 99]))
    assert answerer.reply("What is LoRA?", []).citations == ["LORA.pdf (Page 3)"]


@pytest.mark.parametrize(
    "model_answer",
    [
        ModelAnswer(answerable=False, answer="Paris", sources=[1]),
        ok([]),
        ok([0, 99]),
        ok([1], answer="  "),
    ],
    ids=["not answerable", "no sources", "only unknown sources", "blank answer"],
)
def test_refuses_without_citations_when_evidence_is_missing(model_answer):
    answerer, _ = build(model_answer)
    reply = answerer.reply("What is the capital of France?", [])
    assert (reply.answer, reply.citations, reply.refused) == (REFUSAL, [], True)


def test_refuses_without_a_model_call_when_nothing_was_retrieved():
    answerer, parts = build(ok([1]), docs=[])
    assert answerer.reply("What is LoRA?", []).refused
    assert parts["generator"].calls == []


def test_reply_keeps_the_retrieved_documents_for_evaluation():
    answerer, _ = build(ok([1]))
    assert answerer.reply("What is LoRA?", []).documents == DOCS


def test_groq_is_asked_for_strict_json_and_the_reply_is_parsed():
    class FakeLLM:
        def bind(self, **kwargs):
            self.kwargs = kwargs
            return RunnableLambda(lambda _: AIMessage('{"answerable": true, "answer": "A.", "sources": [1]}'))

        def __call__(self, _):
            raise AssertionError("the resolver is not needed for a first question")

    llm = FakeLLM()
    prompts = yaml.safe_load((ROOT / "prompts.yaml").read_text(encoding="utf-8"))
    reply = build_answerer(llm, Fake(DOCS), prompts).reply("What is LoRA?", [])
    assert llm.kwargs["response_format"]["json_schema"]["strict"] is True
    assert (reply.answer, reply.citations) == ("A.", ["LORA.pdf (Page 1)"])


def test_ask_endpoint_resolves_a_follow_up_from_saved_history(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-placeholder")
    monkeypatch.setattr(main, "load_embedding_function", lambda: None)
    monkeypatch.setattr(main, "load_prebuilt_retriever", lambda *_: Fake(DOCS))
    monkeypatch.setattr(main, "HISTORY_URL", f"sqlite:///{(tmp_path / 'chat.db').as_posix()}")
    monkeypatch.setattr(main, "CallbackHandler", lambda: None)
    answerer, parts = build(ok([1]))
    with TestClient(main.app) as client:
        main.app.state.answerer = answerer
        client.post("/ask", json={"session_id": "s1", "query": "What is LoRA?"}).raise_for_status()
        body = client.post("/ask", json={"session_id": "s1", "query": "does it affect latency?"}).json()
    assert body == {"answer": "LoRA adds no inference latency.", "citations": ["LORA.pdf (Page 1)"]}
    assert "What is LoRA?" in parts["resolver"].calls[0]["chat_history"]
    assert parts["resolver"].calls[0]["question"] == "does it affect latency?"
