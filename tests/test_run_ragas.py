import math
from types import SimpleNamespace

import httpx
import pytest
import yaml
from groq import APIStatusError, RateLimitError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from evaluation import run_ragas
from evaluation.run_ragas import LimitReached, add_answers, add_scores, load_run, summaries
from evaluation.scores import gate_problems
from models import make_answer_llm

QUESTIONS = [{"id": i, "question": f"q{i}", "reference": f"r{i}",
              "evidence": [{"source": "a.pdf", "page": i, "quote": "x"}]} for i in (1, 2)]
VERSION = {"commit": "abc"}


def rate_limit(period):
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    return RateLimitError(f"Rate limit reached on requests per {period}", response=response, body=None)


class FakeAnswerer:
    def __init__(self, refuse=(), limit_after=99):
        self.refuse, self.limit_after, self.asked = refuse, limit_after, []

    def reply(self, question, history):
        if len(self.asked) >= self.limit_after:
            raise rate_limit("day (RPD)")
        self.asked.append(question)
        return SimpleNamespace(answer="a", citations=["a.pdf (Page 1)"], refused=question in self.refuse, documents=[])


def new_run(**kwargs):
    run = load_run(None, VERSION)
    add_answers(run, QUESTIONS, FakeAnswerer(**kwargs), None)
    return run


def test_a_failed_score_is_retried_once_and_good_scores_are_not_redone():
    calls = []

    def judge(metric, row):
        calls.append((metric, row["question"]))
        return math.nan if calls.count((metric, row["question"])) == 1 and row["question"] == "q1" else 0.9

    run = new_run()
    add_scores(run, judge, None)
    assert calls.count(("faithfulness", "q1")) == 2 and calls.count(("faithfulness", "q2")) == 1
    assert [(s.failed, round(s.mean, 2)) for s in summaries(run)] == [(0, 0.9)] * 3


def test_gated_metrics_are_retried_before_correctness_starts():
    calls = []

    def judge(metric, row):
        calls.append(metric)
        return math.nan if metric == "faithfulness" else 1.0

    add_scores(new_run(), judge, None)
    assert calls == ["faithfulness"] * 4 + ["answer_relevancy"] * 2 + ["correctness"] * 2


def test_a_score_that_fails_twice_is_reported_as_failed():
    run = new_run()
    add_scores(run, lambda metric, row: math.nan if row["question"] == "q1" else 1.0, None)
    assert [(s.failed, s.total, s.mean) for s in summaries(run)] == [(1, 2, 1.0)] * 3


def test_a_refusal_scores_zero_without_asking_the_judge():
    judged = []
    run = new_run(refuse=("q1",))
    add_scores(run, lambda metric, row: judged.append(row["question"]) or 1.0, None)
    assert set(judged) == {"q2"}
    assert [s.mean for s in summaries(run)] == [0.5] * 3


def test_a_run_stopped_by_the_limit_resumes_without_repeating_work(tmp_path):
    path = tmp_path / "run.json"
    with pytest.raises(LimitReached):
        add_answers(load_run(path, VERSION), QUESTIONS, FakeAnswerer(limit_after=1), path)

    def stops_after_one(metric, row, calls=[]):
        calls.append(1)
        if len(calls) > 1:
            raise LimitReached("daily limit")
        return 0.7

    second = FakeAnswerer()
    run = load_run(path, VERSION)
    add_answers(run, QUESTIONS, second, path)
    assert second.asked == ["q2"]
    with pytest.raises(LimitReached):
        add_scores(run, stops_after_one, path)

    judged = []
    run = load_run(path, VERSION)
    add_scores(run, lambda metric, row: judged.append((metric, row["question"])) or 1.0, path)
    assert ("faithfulness", "q1") not in judged and len(judged) == 5


def test_results_from_different_versions_are_never_mixed(tmp_path):
    path = tmp_path / "run.json"
    run_ragas.save_run(path, {"version": VERSION, "rows": {}})
    with pytest.raises(SystemExit):
        load_run(path, {"commit": "other"})


def test_a_run_of_20_cannot_be_resumed_as_a_run_of_40():
    from evaluation.evidence import load_questions

    assert run_ragas.current_version(load_questions()) != run_ragas.current_version(load_questions(ci_gate_only=True))


def test_citations_are_checked_against_the_labelled_pages():
    rows = new_run()["rows"]
    assert [rows["1"]["cited_labelled_page"], rows["2"]["cited_labelled_page"]] == [True, False]


@pytest.mark.parametrize("status, code", [(401, "invalid_api_key"), (404, "model_not_found"), (400, "model_decommissioned")])
def test_setup_errors_stop_the_run_instead_of_counting_as_failed_scores(monkeypatch, status, code):
    class Broken:
        def invoke(self, _):
            response = httpx.Response(status, request=httpx.Request("POST", "https://example.test"))
            raise APIStatusError("broken", response=response, body={"error": {"code": code}})

    monkeypatch.setattr(run_ragas, "make_judge_llm", Broken)
    judge = run_ragas.make_judge(embeddings=None)
    with pytest.raises(APIStatusError):
        judge("correctness", {"question": "q", "reference": "r", "answer": "a"})


def test_evaluation_waits_for_groq_and_never_uses_the_fallback(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-placeholder")
    made = []
    monkeypatch.setattr(run_ragas, "make_answer_llm", lambda **options: made.append(options) or make_answer_llm(**options))
    prompts = yaml.safe_load((run_ragas.ROOT / "prompts.yaml").read_text(encoding="utf-8"))
    answerer = run_ragas.evaluation_answerer(SimpleNamespace(retriever=None, prompts=prompts))
    assert made == [{"max_retries": 5}]
    assert answerer.fallback_generator is None and answerer.fallback_resolver is None


@pytest.fixture
def waits(monkeypatch):
    waited = []
    monkeypatch.setattr(run_ragas, "sleep", waited.append)
    return waited


def judge_that_hits(monkeypatch, *errors):
    """A judge whose requests raise the given errors first, then answer CORRECT."""
    pending = list(errors)

    class Limited:
        def invoke(self, _):
            if pending:
                raise pending.pop(0)
            return SimpleNamespace(content="CORRECT")

    monkeypatch.setattr(run_ragas, "make_judge_llm", Limited)
    judge = run_ragas.make_judge(embeddings=None)
    return lambda: judge("correctness", {"question": "q", "reference": "r", "answer": "a"})


def test_a_limit_per_minute_is_waited_out(monkeypatch, waits):
    judge = judge_that_hits(monkeypatch, rate_limit("minute (OTPM)"), rate_limit("minute (OTPM)"))
    assert judge() == 1.0
    assert waits == [65, 65]


def test_a_limit_per_day_stops_the_run_without_waiting(monkeypatch, waits):
    judge = judge_that_hits(monkeypatch, rate_limit("day (RPD)"))
    with pytest.raises(LimitReached):
        judge()
    assert waits == []


def test_a_limit_per_minute_that_never_clears_stops_the_run(monkeypatch, waits):
    judge = judge_that_hits(monkeypatch, *[rate_limit("minute (OTPM)")] * 4)
    with pytest.raises(LimitReached):
        judge()
    assert waits == list(run_ragas.LIMIT_WAITS)


class ScriptedJudge(BaseChatModel):
    """Goes through the real Ragas code: raises or returns each scripted step in order."""

    steps: list

    @property
    def _llm_type(self):
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        message = AIMessage(step, response_metadata={"finish_reason": "stop"})
        return ChatResult(generations=[ChatGeneration(message=message)])


def faithfulness_judge(monkeypatch, *steps):
    monkeypatch.setattr(run_ragas, "SECONDS_BETWEEN_JUDGE_REQUESTS", 0.01)
    monkeypatch.setattr(run_ragas, "make_judge_llm", lambda: ScriptedJudge(steps=list(steps)))
    judge = run_ragas.make_judge(embeddings=None)
    return lambda: judge("faithfulness", {"question": "q", "reference": "r", "answer": "a", "contexts": ["c"]})


CLAIMS = '{"statements": ["a"]}'
VERDICT = '{"statements": [{"statement": "a", "reason": "in c", "verdict": 1}]}'


def test_a_limit_per_minute_inside_ragas_is_waited_out(monkeypatch, waits):
    judge = faithfulness_judge(monkeypatch, CLAIMS, rate_limit("minute (OTPM)"), CLAIMS, VERDICT)
    assert judge() == 1.0
    assert waits == [65]


def test_a_limit_per_day_inside_ragas_stops_the_run(monkeypatch, waits):
    judge = faithfulness_judge(monkeypatch, CLAIMS, rate_limit("day (RPD)"))
    with pytest.raises(LimitReached):
        judge()
    assert waits == []


@pytest.mark.parametrize("missing, passes", [("correctness", True), ("answer_relevancy", False)])
def test_only_missing_gated_scores_fail_the_gate(tmp_path, missing, passes):
    def judge(metric, row):
        if metric == missing:
            raise LimitReached("daily limit")
        return 0.9

    path = tmp_path / "run.json"
    run = load_run(path, VERSION)
    add_answers(run, QUESTIONS, FakeAnswerer(), path)
    with pytest.raises(LimitReached):
        add_scores(run, judge, path)
    problems = gate_problems(summaries(load_run(path, VERSION)), {"faithfulness": 0.85, "answer_relevancy": 0.85})
    assert (problems == []) == passes


def test_judge_requests_are_spaced_out(monkeypatch):
    class Judge:
        rate_limiter = None

    llm = Judge()
    monkeypatch.setattr(run_ragas, "make_judge_llm", lambda: llm)
    run_ragas.make_judge(embeddings=None)
    assert llm.rate_limiter.requests_per_second == pytest.approx(1 / 15)  # Groq failed the run when unspaced
    assert llm.rate_limiter.max_bucket_size == 1


def test_only_a_reworded_question_is_answered_again():
    run = new_run()
    reworded = [QUESTIONS[0], {**QUESTIONS[1], "question": "q2 reworded"}]
    answerer = FakeAnswerer()
    add_answers(run, reworded, answerer, None)
    assert answerer.asked == ["q2 reworded"]


def test_the_version_covers_the_text_in_the_index(monkeypatch):
    before = run_ragas.current_version([])
    monkeypatch.setattr(run_ragas, "indexed_texts", lambda: ["another document"])
    assert run_ragas.current_version([]) != before
