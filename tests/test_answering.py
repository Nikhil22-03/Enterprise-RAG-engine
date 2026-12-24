"""Follow-ups, citations and refusals, with fake models and a fake retriever."""
from pathlib import Path

import groq
import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

import answering
from answering import REFUSAL, Answerer, IncompleteAnswer, ModelAnswer, build_answerer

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


def test_ask_endpoint_resolves_a_follow_up_from_saved_history(offline_app):
    answerer, parts = build(ok([1]))
    with TestClient(offline_app, base_url="https://testserver") as client:
        offline_app.state.answerer = answerer
        client.post("/ask", json={"query": "What is LoRA?"}).raise_for_status()
        body = client.post("/ask", json={"query": "does it affect latency?"}).json()
    assert body == {"answer": "LoRA adds no inference latency.", "citations": ["LORA.pdf (Page 1)"], "refused": False}
    assert "What is LoRA?" in parts["resolver"].calls[0]["chat_history"]
    assert parts["resolver"].calls[0]["question"] == "does it affect latency?"


GROQ_REQUEST = httpx.Request("POST", "https://example.invalid")
GOOD_ANSWER = AIMessage('{"answerable": true, "answer": "A.", "sources": [1]}')


def groq_error(error_type, code):
    return error_type("model error", response=httpx.Response(code, request=GROQ_REQUEST), body=None)


class ScriptedModel:
    def __init__(self, resolver=(), generator=()):
        self.responses = {"resolver": iter(resolver), "generator": iter(generator)}
        self.calls = {"resolver": [], "generator": []}

    def run(self, stage, value):
        self.calls[stage].append(value)
        result = next(self.responses[stage])
        if isinstance(result, Exception):
            raise result
        return result

    def __call__(self, value):
        return self.run("resolver", value)

    def bind(self, **kwargs):
        return RunnableLambda(lambda value: self.run("generator", value))


@pytest.fixture
def prompts():
    return yaml.safe_load((ROOT / "prompts.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("stage", ["resolver", "generator"])
@pytest.mark.parametrize("failure,primary_calls", [
    (groq.APIConnectionError(request=GROQ_REQUEST), 2),
    (groq_error(groq.InternalServerError, 502), 2),
    (groq.APITimeoutError(request=GROQ_REQUEST), 1),
    (groq_error(groq.RateLimitError, 429), 1),
    (groq_error(groq.BadRequestError, 400), 1),
    (groq.APIError("model error", GROQ_REQUEST, body=None), 1),
])
def test_model_failures_retry_or_fall_back_by_type(monkeypatch, prompts, stage, failure, primary_calls):
    waits = []
    monkeypatch.setattr(answering, "sleep", waits.append)
    good = {"resolver": [AIMessage("resolved")], "generator": [GOOD_ANSWER]}
    primary = ScriptedModel(**(good | {stage: [failure] * primary_calls}))
    fallback = ScriptedModel(**good)
    timings = {}
    reply = build_answerer(primary, Fake(DOCS), prompts, fallback).reply("follow-up", HISTORY, timings=timings)
    assert reply.answer == "A."
    assert len(primary.calls[stage]) == primary_calls
    assert len(fallback.calls[stage]) == 1
    other = "generator" if stage == "resolver" else "resolver"
    assert len(primary.calls[other]) == 1 and fallback.calls[other] == []
    assert len(waits) == primary_calls - 1
    assert all(0 < wait < 1 for wait in waits)
    assert set(timings) == {"resolve_seconds", "search_seconds", "generate_seconds"}


@pytest.mark.parametrize("stage", ["resolver", "generator"])
def test_successful_retry_stays_on_primary(monkeypatch, prompts, stage):
    monkeypatch.setattr(answering, "sleep", lambda _: None)
    good = {"resolver": [AIMessage("resolved")], "generator": [GOOD_ANSWER]}
    primary = ScriptedModel(**(good | {stage: [groq.APIConnectionError(request=GROQ_REQUEST), *good[stage]]}))
    fallback = ScriptedModel()
    assert build_answerer(primary, Fake(DOCS), prompts, fallback).reply("follow-up", HISTORY).answer == "A."
    assert len(primary.calls[stage]) == 2
    assert fallback.calls == {"resolver": [], "generator": []}


@pytest.mark.parametrize("message", [
    AIMessage(""), AIMessage("invalid JSON"), AIMessage('{"answerable": true, "answer":'),
    AIMessage('{"answerable": true, "answer": " ", "sources": [1]}'),
    AIMessage(GOOD_ANSWER.content, response_metadata={"finish_reason": "length"}),
])
def test_invalid_or_cut_off_answer_goes_straight_to_fallback(prompts, message):
    primary, fallback = ScriptedModel(generator=[message]), ScriptedModel(generator=[GOOD_ANSWER])
    assert build_answerer(primary, Fake(DOCS), prompts, fallback).reply("question", []).answer == "A."
    assert len(primary.calls["generator"]) == len(fallback.calls["generator"]) == 1


def test_cut_off_resolution_goes_straight_to_fallback(prompts):
    primary = ScriptedModel(resolver=[AIMessage("fragment", response_metadata={"finish_reason": "length"})],
                            generator=[GOOD_ANSWER])
    fallback = ScriptedModel(resolver=[AIMessage("complete question")])
    assert build_answerer(primary, Fake(DOCS), prompts, fallback).reply("follow-up", HISTORY).question == "complete question"
    assert len(primary.calls["resolver"]) == len(fallback.calls["resolver"]) == 1


@pytest.mark.parametrize("stage", ["resolver", "generator"])
def test_the_final_fallback_error_reaches_the_caller(prompts, stage):
    failure = groq_error(groq.RateLimitError, 429)
    final = groq_error(groq.BadRequestError, 400)
    good = {"resolver": [AIMessage("resolved")], "generator": [GOOD_ANSWER]}
    primary = ScriptedModel(**(good | {stage: [failure]}))
    fallback = ScriptedModel(**{stage: [final]})
    with pytest.raises(groq.BadRequestError) as caught:
        build_answerer(primary, Fake(DOCS), prompts, fallback).reply("follow-up", HISTORY)
    assert caught.value is final
    assert len(primary.calls[stage]) == len(fallback.calls[stage]) == 1


def test_primary_only_evaluation_preserves_rate_limit_error(prompts):
    failure = groq_error(groq.RateLimitError, 429)
    primary = ScriptedModel(generator=[failure])
    with pytest.raises(groq.RateLimitError) as caught:
        build_answerer(primary, Fake(DOCS), prompts).reply("question", [])
    assert caught.value is failure
    assert len(primary.calls["generator"]) == 1


def test_empty_fallback_answer_is_a_failure(prompts):
    primary = ScriptedModel(generator=[AIMessage("invalid JSON")])
    fallback = ScriptedModel(generator=[AIMessage(GOOD_ANSWER.content, response_metadata={"finish_reason": "length"})])
    with pytest.raises(IncompleteAnswer):
        build_answerer(primary, Fake(DOCS), prompts, fallback).reply("question", [])
    assert len(primary.calls["generator"]) == len(fallback.calls["generator"]) == 1
