import asyncio
import hmac
import json
import logging
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore, Event

import groq
import httpx
import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import select

import main
from answering import REFUSAL, Answerer, ModelAnswer, UnusableReply, build_answerer
from models import ANSWER_MODEL
from request_safety import BODY_LIMIT, BUSY, network_hash
from storage import messages, sessions, token_hash, usage

QUESTION = "secret_question_marker"
HISTORY = "secret_history_marker"
RESOLVED = "secret_resolved_marker"
ANSWER = "secret_answer_marker"
SOCKET = "192.0.2.20"
CHOSEN = "z" * 43
DOCS = [Document(page_content="Evidence", metadata={"source": "paper.pdf"})]
GROQ_REQUEST = httpx.Request("POST", "https://example.invalid")


@pytest.fixture
def api(offline_app):
    with TestClient(offline_app, base_url="https://testserver", client=(SOCKET, 1234)) as client:
        offline_app.state.answerer = fake_answerer()
        yield client


def fake_answerer(result=None, docs=DOCS):
    def generate(_):
        if isinstance(result, Exception):
            raise result
        return result or ModelAnswer(answerable=True, answer="A cited answer.", sources=[1])

    return Answerer(RunnableLambda(lambda _: RESOLVED), RunnableLambda(lambda _: docs), RunnableLambda(generate))


def ask(client, question=QUESTION):
    return client.post("/ask", json={"query": question})


def test_cookie_settings_and_unknown_client_cookie(api):
    api.cookies.set("session", CHOSEN, domain="testserver.local")
    response = ask(api)
    response.raise_for_status()
    assert response.cookies["session"] != CHOSEN
    for attribute in ("httponly", "secure", "samesite=strict", "path=/", "max-age=2592000"):
        assert attribute in response.headers["set-cookie"].lower()
    # The same session, with its 30 days starting again.
    assert ask(api).cookies["session"] == response.cookies["session"]


def test_insecure_cookie_for_local_http(offline_app, monkeypatch):
    monkeypatch.setenv("COOKIE_SECURE", "false")
    with TestClient(offline_app) as client:
        offline_app.state.answerer = fake_answerer()
        assert "secure" not in ask(client).headers["set-cookie"].lower()
        assert len(client.get("/history").json()) == 2


def test_two_browsers_and_delete_session(api):
    other = TestClient(main.app, base_url="https://testserver")
    observed = []
    main.app.state.answerer.resolver = RunnableLambda(lambda data: observed.append(data["chat_history"]) or RESOLVED)
    ask(api, "browser one")
    ask(other, "browser two")
    ask(api, "one follow-up")
    ask(other, "two follow-up")
    assert len(observed) == 2
    assert "browser one" in observed[0] and "browser two" not in observed[0]
    assert "browser two" in observed[1] and "browser one" not in observed[1]
    token = api.cookies["session"]
    deleted = api.delete("/session")
    assert deleted.status_code == 204 and deleted.content == b""
    assert "max-age=0" in deleted.headers["set-cookie"].lower()
    assert api.cookies.get("session") is None
    assert main.app.state.storage.history(token) == []
    assert api.delete("/session", headers={"Cookie": f"session={CHOSEN}"}).status_code == 204
    assert ask(api).cookies["session"] != token
    assert len(observed) == 2


@pytest.mark.parametrize("payload", [
    {"query": QUESTION, "session_id": CHOSEN}, {"query": "  "}, {"query": "x" * 501},
    {"query": 123}, {}, [QUESTION], {"query": f"{QUESTION}\x00"},
])
def test_invalid_queries_get_the_same_private_422(api, payload):
    response = api.post("/ask", json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": "Please send a question between 1 and 500 characters."}
    assert "set-cookie" not in response.headers


def test_query_is_stripped_and_boundary_length_is_allowed(api):
    sent = "x" * 500
    response = ask(api, f" \t{sent}\n ")
    response.raise_for_status()
    assert main.app.state.storage.history(api.cookies["session"])[0].content == sent
    malformed = api.post("/ask", content=f'{{"query": "{QUESTION}', headers={"Content-Type": "application/json"})
    assert malformed.status_code == 422 and QUESTION not in malformed.text


def test_body_at_byte_limit_is_read(api):
    data = json.dumps({"query": QUESTION}).encode().ljust(BODY_LIMIT)
    assert api.post("/ask", content=data, headers={"Content-Type": "application/json"}).status_code == 200


@pytest.mark.parametrize("content_length", [True, False])
def test_oversized_request_stops_reading_early(api, content_length):
    headers = [(b"content-length", b"20000")] if content_length else [(b"transfer-encoding", b"chunked")]
    reads, responses = [], []
    chunks = iter([b"x" * 10000, b"x" * 10000]) if not content_length else iter(())

    async def receive():
        reads.append(1)
        return {"type": "http.request", "body": next(chunks), "more_body": True}

    async def send(message):
        responses.append(message)

    scope = {"type": "http", "method": "POST", "path": "/ask", "headers": headers}
    asyncio.run(main.app(scope, receive, send))
    assert responses[0]["status"] == 413
    assert len(reads) == (0 if content_length else 2)


@pytest.mark.parametrize("socket,forwarded,hops,expected", [
    (SOCKET, ["198.51.100.4"], 0, SOCKET),
    (SOCKET, ["198.51.100.4, 198.51.100.5, 198.51.100.6"], 2, "198.51.100.5"),
    (SOCKET, ["198.51.100.4", "198.51.100.5, 198.51.100.6"], 2, "198.51.100.5"),
    (SOCKET, ["198.51.100.4"], 2, SOCKET),
    (SOCKET, ["invalid, 198.51.100.4"], 1, "198.51.100.4"),
    (SOCKET, ["198.51.100.4, invalid"], 1, SOCKET),
    ("2001:db8:1234:5678::123", [], 0, "2001:db8:1234:5678::"),
    ("2001:db8:1234:5678::456", [], 0, "2001:db8:1234:5678::"),
    ("::ffff:192.0.2.20", [], 0, SOCKET),
])
def test_network_identity(socket, forwarded, hops, expected):
    headers = [(b"x-forwarded-for", value.encode()) for value in forwarded]
    request = Request({"type": "http", "headers": headers, "client": (socket, 1234)})
    assert network_hash(request, hops, b"key") == hmac.digest(b"key", expected.encode(), "sha256").hex()


def test_usage_stores_only_hashes_and_rate_limit_sends_retry_after(api):
    for _ in range(3):
        assert api.post("/ask", json={"query": QUESTION}, headers={"X-Forwarded-For": "203.0.113.2"}).status_code == 200
    response = api.post("/ask", json={"query": QUESTION}, headers={"X-Forwarded-For": "203.0.113.3"})
    assert response.status_code == 429 and 0 < int(response.headers["Retry-After"]) <= 60
    assert QUESTION not in response.text
    with main.app.state.storage.engine.connect() as conn:
        rows = conn.execute(select(usage)).all()
        assert len(rows) == 3
        assert {row.network for row in rows} == {hmac.digest(b"unit-test-key", SOCKET.encode(), "sha256").hex()}
        assert {row.token_hash for row in rows} == {conn.scalar(select(sessions.c.token_hash))}


def test_a_blocked_newcomer_gets_no_session(api):
    store = main.app.state.storage
    network = network_hash(Request({"type": "http", "headers": [], "client": (SOCKET, 1)}), 0, b"unit-test-key")
    for n in range(40):
        assert store.take_slot(f"visitor{n}", network) is None
    response = ask(api)
    assert response.status_code == 429 and "set-cookie" not in response.headers
    assert response.json() == {"detail": "You have reached the question limit. Please try again in about 24 hours."}
    with store.engine.connect() as conn:
        assert conn.execute(select(sessions)).all() == []


@pytest.mark.parametrize("name,seconds,expected", [
    ("session_minute", 60, "You have reached the question limit. Please try again in about 1 minute."),
    ("session_day", 3601, "You have reached the question limit. Please try again in about 2 hours."),
    ("global_day", 119, "The app has reached the question limit. Please try again in about 2 minutes."),
])
def test_limit_messages(name, seconds, expected):
    assert main.limit_message(name, seconds) == expected


def test_concurrent_requests_cannot_exceed_the_session_limit(api):
    token, _ = main.app.state.storage.open_session(None)

    def request_status(_):
        return api.post("/ask", json={"query": QUESTION}, headers={"Cookie": f"session={token}"}).status_code

    with ThreadPoolExecutor(max_workers=8) as workers:
        statuses = list(workers.map(request_status, range(8)))
    assert sorted(statuses) == [200] * 3 + [429] * 5


def groq_status(code, marker):
    return groq.APIStatusError(marker, response=httpx.Response(code, request=GROQ_REQUEST),
                               body={"failed_generation": marker})


@pytest.mark.parametrize("outcome", ["success", "refusal", "groq", "database"])
def test_chat_markers_and_addresses_never_leak_into_logs_or_errors(api, monkeypatch, caplog, outcome):
    store = main.app.state.storage
    token, _ = store.open_session(None)
    store.save_exchange(token, HISTORY, ANSWER)
    api.cookies.set("session", token, domain="testserver.local")
    if outcome == "refusal":
        main.app.state.answerer = fake_answerer(ModelAnswer(answerable=False, answer=ANSWER, sources=[]))
    if outcome == "groq":
        main.app.state.answerer = fake_answerer(groq_status(429, f"{QUESTION} {ANSWER} {HISTORY}"))
    if outcome == "database":
        def fail_save(*_):
            try:
                raise ValueError(HISTORY)
            except ValueError as exc:
                raise RuntimeError(f"{QUESTION} {ANSWER} {token} {SOCKET}") from exc

        monkeypatch.setattr(store, "save_exchange", fail_save)
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        response = ask(api)
    assert response.status_code == {"success": 200, "refusal": 200, "groq": 503, "database": 500}[outcome]
    if outcome == "success":
        assert response.json() == {"answer": "A cited answer.", "citations": ["paper.pdf (Page 1)"], "refused": False}
    if outcome == "refusal":
        assert response.json() == {"answer": REFUSAL, "citations": [], "refused": True}
    if outcome == "groq":
        assert response.json() == {"detail": BUSY}
        assert "APIStatusError(429)" in caplog.text
    if outcome == "database":
        assert response.json()["error_id"] in caplog.text
        assert "RuntimeError" in caplog.text and "ValueError" in caplog.text and "test_api.py:" in caplog.text
    for marker in (QUESTION, ANSWER, HISTORY, RESOLVED, token, token_hash(token), SOCKET):
        assert marker not in caplog.text and marker not in response.text
    request_logs = [record.getMessage() for record in caplog.records if record.name == "rag_engine"]
    assert len(request_logs) == 1
    assert all(field in request_logs[0] for field in ("status=", "duration=", "refused=", "model="))
    with store.engine.connect() as conn:
        assert len(conn.execute(select(usage)).all()) == 1
        assert len(conn.execute(select(messages)).all()) == (2 if outcome in ("groq", "database") else 4)


@pytest.mark.parametrize("operation", ["open_session", "take_slot", "history", "delete_session"])
def test_storage_errors_get_one_generic_response(api, monkeypatch, caplog, operation):
    def fail(*_):
        raise RuntimeError(QUESTION)

    monkeypatch.setattr(main.app.state.storage, operation, fail)
    response = api.delete("/session") if operation == "delete_session" else ask(api)
    assert response.status_code == 500 and response.json()["error_id"] in caplog.text
    assert QUESTION not in response.text and QUESTION not in caplog.text


@pytest.mark.parametrize("failure,status", [
    (groq.APIConnectionError(request=GROQ_REQUEST), 503),
    (groq.APITimeoutError(request=GROQ_REQUEST), 503),
    (groq_status(503, QUESTION), 503),
    (groq_status(400, QUESTION), 500),
    (UnusableReply(), 503),
])
def test_groq_failure_status(api, failure, status):
    main.app.state.answerer = fake_answerer(failure)
    response = ask(api)
    assert response.status_code == status and QUESTION not in response.text
    assert "session" in response.cookies


class MeteredModel(FakeMessagesListChatModel):
    model_name: str = ANSWER_MODEL


def test_langfuse_spans_never_contain_question_answer_or_history(offline_app, monkeypatch, caplog):
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-unit-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-unit-test")
    monkeypatch.setattr(main, "Langfuse", lambda **kwargs: Langfuse(span_exporter=exporter, **kwargs))

    def metered(content):
        return AIMessage(content, response_metadata={"model_name": ANSWER_MODEL},
                         usage_metadata={"input_tokens": 2, "output_tokens": 3, "total_tokens": 5})

    with TestClient(offline_app, base_url="https://testserver") as client:
        token, _ = offline_app.state.storage.open_session(None)
        offline_app.state.storage.save_exchange(token, HISTORY, "earlier reply")
        client.cookies.set("session", token, domain="testserver.local")
        model = MeteredModel(responses=[metered(RESOLVED), metered(json.dumps({
            "answerable": True, "answer": ANSWER, "sources": [1],
        }))])
        offline_app.state.answerer = build_answerer(model, RunnableLambda(lambda _: DOCS), offline_app.state.prompts)
        with caplog.at_level(logging.INFO, logger="rag_engine"):
            assert ask(client).json()["answer"] == ANSWER
        offline_app.state.answerer = fake_answerer(groq_status(503, f"{QUESTION} {ANSWER} {HISTORY}"))
        assert ask(client).status_code == 503
        offline_app.state.langfuse.flush()
        success, failure = exporter.get_finished_spans()
    serialized = success.to_json() + failure.to_json()
    for marker in (QUESTION, ANSWER, HISTORY, RESOLVED, token):
        assert marker not in serialized and marker not in caplog.text
    assert f"model={ANSWER_MODEL}" in caplog.text
    attributes = success.attributes
    assert attributes["langfuse.observation.model.name"] == ANSWER_MODEL
    assert json.loads(attributes["langfuse.observation.usage_details"])["total_tokens"] == 10
    assert json.loads(attributes["langfuse.observation.metadata.tokens_by_model"]) == {ANSWER_MODEL: 10}
    assert failure.attributes["langfuse.observation.metadata.error_class"] == "APIStatusError"
    for span in (success, failure):
        assert not any(field in key for key in span.attributes
                       for field in ("input", "output", "session", "user", "prompt", "status_message"))


@pytest.mark.parametrize("missing_key", ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"])
def test_langfuse_requires_both_keys(offline_app, monkeypatch, missing_key):
    other = "LANGFUSE_SECRET_KEY" if missing_key == "LANGFUSE_PUBLIC_KEY" else "LANGFUSE_PUBLIC_KEY"
    monkeypatch.setenv(other, "unit-test")
    def unexpected_client(**kwargs):
        pytest.fail("Langfuse started with only one key")

    monkeypatch.setattr(main, "Langfuse", unexpected_client)
    with TestClient(offline_app):
        assert offline_app.state.langfuse is None


def test_langfuse_errors_do_not_break_a_request_or_shutdown(offline_app, monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "unit-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "unit-test")

    class BrokenLangfuse:
        def __init__(self, **kwargs):
            pass

        def start_observation(self, **kwargs):
            raise RuntimeError(QUESTION)

        def flush(self):
            raise RuntimeError(QUESTION)

    monkeypatch.setattr(main, "Langfuse", BrokenLangfuse)
    with TestClient(offline_app) as client:
        offline_app.state.answerer = fake_answerer()
        assert ask(client).status_code == 200


def test_health_and_swagger(offline_app, monkeypatch):
    with TestClient(offline_app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/docs").status_code == 200
        monkeypatch.setattr(offline_app.state, "answerer", None)
        assert client.get("/health").status_code == 503


def test_page_only_allows_its_own_code(api):
    page = api.get("/")
    assert page.status_code == 200 and "<title>" in page.text
    policy = page.headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "unsafe" not in policy
    for path in ("/static/app.js", "/static/style.css"):
        assert path in page.text and api.get(path).status_code == 200
    assert api.get("/static/index.html").status_code == 404  # it would lack these headers
    assert "innerHTML =" not in api.get("/static/app.js").text


def test_only_the_papers_can_be_downloaded(api, monkeypatch):
    papers = sorted(path.name for path in Path("data").glob("*.pdf"))
    assert sorted(main.PAPERS) == papers and len(papers) == 5
    for name in papers:
        paper = api.get(f"/papers/{name}")
        assert paper.status_code == 200 and paper.headers["content-type"] == "application/pdf"
    for name in ("unknown.pdf", "main.py", "../main.py", "%2e%2e/main.py", "..%2fmain.py", "..%5cmain.py"):
        assert api.get(f"/papers/{name}").status_code == 404
    monkeypatch.delitem(main.PAPERS, "LORA.pdf")  # a file that is in data/ but not on the list
    assert api.get("/papers/LORA.pdf").status_code == 404


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_a_source_is_shown_as_a_link_to_its_page():
    script = Path("static/app.js").read_text(encoding="utf-8")
    code = script[script.index("const PAPERS"):script.index("function setBusy")]
    sources = [f"{name} (Page 12)" for name in sorted(main.PAPERS)] + ["a b&c.pdf (Page 3)", "no page"]
    code += f"""
        const element = (tag) => ({{ tag, children: [], append(child) {{ this.children.push(child); }}, scrollIntoView() {{}} }});
        const document = {{ createElement: element }}, intro = {{}}, messages = element("main");
        const [list] = addMessage("answer", "text", {json.dumps(sources)}).children;
        console.log(JSON.stringify(list.children.map((item) => item.children[0])));"""
    links = json.loads(subprocess.run(["node", "-e", code], capture_output=True, check=True, encoding="utf-8").stdout)
    assert [link["textContent"] for link in links[:5]] == [
        f"{title}, page 12" for title in ("FlashAttention-2", "LoRA", "Llama 3", "Attention Is All You Need", "PyTorch 2")
    ]
    assert (links[1]["tag"], links[1]["href"], links[1]["target"]) == ("a", "/papers/LORA.pdf#page=12", "_blank")
    assert links[5]["href"] == "/papers/a%20b%26c.pdf#page=3" and links[5]["textContent"] == "a b&c.pdf, page 3"
    assert links[6] == "no page"


def test_history_is_reloaded_only_for_its_own_session(api):
    assert api.get("/history").json() == []
    ask(api)
    saved = api.get("/history")
    assert saved.headers["Cache-Control"] == "no-store"
    assert saved.json() == [
        {"role": "human", "content": QUESTION, "citations": []},
        {"role": "ai", "content": "A cited answer.", "citations": ["paper.pdf (Page 1)"]},
    ]
    other = TestClient(main.app, base_url="https://testserver")
    assert other.get("/history").json() == []
    api.delete("/session")
    assert api.get("/history").json() == []


def test_only_questions_reach_langfuse_and_logs_name_the_route(api, monkeypatch, caplog):
    import request_safety

    observed = []
    monkeypatch.setattr(request_safety, "observe", lambda *args: observed.append(args))
    with caplog.at_level(logging.INFO, logger="rag_engine"):
        api.get("/health")
        api.get(f"/{QUESTION}")
        assert observed == []
        ask(api)
    assert len(observed) == 1
    assert "GET /health status=200" in caplog.text and "POST /ask status=200" in caplog.text
    assert "GET - status=404" in caplog.text and QUESTION not in caplog.text


def test_a_late_answer_does_not_bring_back_a_deleted_chat(api):
    def delete_meanwhile(_):
        token = api.cookies["session"]
        main.app.state.storage.delete_session(token)
        return ModelAnswer(answerable=True, answer="late", sources=[1])

    ask(api).raise_for_status()
    main.app.state.answerer.generator = RunnableLambda(delete_meanwhile)
    late = ask(api)
    assert late.status_code == 200
    assert "set-cookie" not in late.headers


def test_a_failed_answer_keeps_the_session(api):
    main.app.state.answerer = fake_answerer(UnusableReply())
    failed = ask(api)
    assert failed.status_code == 503
    assert "session" in failed.cookies


def test_too_many_questions_at_once_leave_the_rest_of_the_app_working(api, monkeypatch):
    monkeypatch.setattr(main, "asking", BoundedSemaphore(1))
    started, finish = Event(), Event()

    def slow(_):
        started.set()
        assert finish.wait(10)
        return ModelAnswer(answerable=True, answer="done", sources=[1])

    main.app.state.answerer.generator = RunnableLambda(slow)
    other = TestClient(main.app, base_url="https://testserver")
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(ask, api)
        try:
            assert started.wait(10)
            busy = ask(other)
            assert (busy.status_code, busy.json()) == (503, {"detail": BUSY})
            assert "set-cookie" not in busy.headers
            assert other.get("/health").status_code == 200
            assert other.delete("/session").status_code == 204
        finally:
            finish.set()
        assert first.result().status_code == 200
    with main.app.state.storage.engine.connect() as conn:
        assert len(conn.execute(select(usage)).all()) == 1  # the busy visitor lost no question
    assert ask(other).status_code == 200  # the place is free again


def test_an_answer_with_a_character_postgresql_rejects_is_still_saved():
    from answering import parse_answer

    reply = AIMessage('{"answerable": true, "answer": "a\\u0000b", "sources": [1]}')
    assert parse_answer(reply).answer == "ab"
