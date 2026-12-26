import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import create_engine, func, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateSchema, DropSchema

import storage
from storage import Storage, messages, sessions, usage


@pytest.fixture(params=["sqlite", "postgresql"])
def url(request, tmp_path):
    if request.param == "sqlite":
        yield f"sqlite:///{(tmp_path / 'chat.db').as_posix()}"
        return
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("TEST_DATABASE_URL is unset")
    db_url = make_url(os.environ["TEST_DATABASE_URL"])
    engine = create_engine(db_url.set(drivername="postgresql+psycopg"))
    schema = "rag_test_" + uuid4().hex
    try:
        with engine.begin() as conn:
            conn.execute(CreateSchema(schema))
        options = db_url.query.get("options", "") + f" -csearch_path={schema}"
        yield db_url.update_query_dict({"options": options})
    finally:
        with engine.begin() as conn:
            conn.execute(DropSchema(schema, cascade=True, if_exists=True))
        engine.dispose()


@pytest.fixture
def store(url):
    db = Storage(url)
    yield db
    db.engine.dispose()


@pytest.fixture
def clock(monkeypatch):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def advance(**kwargs):
        nonlocal now
        now += timedelta(**kwargs)
        return now

    monkeypatch.setattr(storage, "utcnow", lambda: now)
    return advance


def count(store, table):
    with store.engine.connect() as conn:
        return conn.scalar(select(func.count()).select_from(table))


@pytest.mark.parametrize("supplied", [None, "not-a-session", "a" * 43])
def test_only_a_server_issued_token_is_accepted(store, supplied):
    token, issued = store.open_session(supplied)
    assert issued and token != supplied and len(token) == 43
    assert store.open_session(token) == (token, False)
    with store.engine.connect() as conn:
        row = conn.execute(select(sessions)).one()
        assert row.token_hash == storage.token_hash(token) != token
        assert row.created_at.tzinfo is timezone.utc
        assert row.last_used_at >= row.created_at


def test_history_is_isolated_and_reads_last_four_in_order(store):
    token, _ = store.open_session(None)
    other, _ = store.open_session(None)
    for n in range(3):
        store.save_exchange(token, f"question {n}", f"answer {n}")
    assert store.history(other) == []
    assert store.history(token) == [HumanMessage("question 1"), AIMessage("answer 1"),
                                    HumanMessage("question 2"), AIMessage("answer 2")]


def test_exchange_is_atomic(store):
    token, _ = store.open_session(None)
    with pytest.raises(IntegrityError):
        store.save_exchange(token, "question", None)
    assert count(store, messages) == 0


def test_expiry_uses_the_last_question_and_cascades_at_the_boundary(store, clock):
    token, _ = store.open_session(None)
    store.save_exchange(token, "question", "answer")
    clock(days=29)
    assert store.take_slot(token, "network") is None
    clock(days=29)
    assert store.open_session(token) == (token, False)
    clock(days=1)
    replacement, issued = store.open_session(token)
    assert issued and replacement != token
    assert count(store, sessions) == 1
    assert count(store, messages) == 0


def test_a_question_over_the_limit_does_not_keep_the_chat_longer(store, clock):
    token, _ = store.open_session(None)
    clock(days=29)
    for n in range(40):
        assert store.take_slot(f"visitor{n}", "network") is None
    assert store.open_session(token) == (token, False)
    assert store.take_slot(token, "network") == ("network_day", 86400)
    clock(days=1)  # the visitor's cookie expires now too, because a refusal does not renew it
    assert store.open_session(token)[0] != token


def test_startup_prunes_expired_rows_and_leaves_legacy_table_alone(store, url, clock):
    token, _ = store.open_session(None)
    store.save_exchange(token, "question", "answer")
    assert store.take_slot(token, "network") is None
    with store.engine.begin() as conn:
        conn.execute(text("CREATE TABLE message_store (id INTEGER PRIMARY KEY)"))
        conn.execute(text("INSERT INTO message_store VALUES (1)"))
    clock(days=30)
    reopened = Storage(url)
    try:
        assert all(count(reopened, table) == 0 for table in (sessions, messages, usage))
        assert inspect(reopened.engine).has_table("message_store")
        with reopened.engine.connect() as conn:
            assert conn.scalar(text("SELECT id FROM message_store")) == 1
        assert reopened.engine.pool._pre_ping is True
    finally:
        reopened.engine.dispose()


def test_delete_keeps_usage_and_a_late_answer_cannot_restore_history(store):
    token, _ = store.open_session(None)
    store.take_slot(token, "network")
    store.save_exchange(token, "question", "answer")
    store.delete_session(token)
    store.save_exchange(token, "late question", "late answer")
    assert count(store, sessions) == count(store, messages) == 0
    assert count(store, usage) == 1
    assert store.open_session(token)[0] != token


def test_minute_limit_expires_at_exact_boundary(store, clock):
    token, _ = store.open_session(None)
    for _ in range(3):
        assert store.take_slot(token, "network") is None
    assert store.take_slot(token, "network") == ("session_minute", 60)
    clock(seconds=59, microseconds=999999)
    assert store.take_slot(token, "network") == ("session_minute", 1)
    assert count(store, usage) == 3
    clock(microseconds=1)
    assert store.take_slot(token, "network") is None
    clock(seconds=61)
    assert store.take_slot(token, "network") is None


def test_session_daily_limit_and_exact_expiry(store, clock):
    token, _ = store.open_session(None)
    for block in range(5):
        for _ in range(3):
            assert store.take_slot(token, "network") is None
        if block < 4:
            clock(minutes=1)
    assert store.take_slot(token, "network") == ("session_day", 24 * 3600 - 240)
    clock(hours=23, minutes=55, seconds=59)
    assert store.take_slot(token, "network") == ("session_day", 1)
    clock(seconds=1)
    assert store.take_slot(token, "network") is None
    store.open_session(token)
    assert count(store, usage) == 13


def test_network_and_global_limits_survive_deleted_sessions(store, clock):
    for network in ("first", "second"):
        for _ in range(40):
            token, _ = store.open_session(None)
            assert store.take_slot(token, network) is None
            store.delete_session(token)
        token, _ = store.open_session(None)
        assert store.take_slot(token, network) == ("network_day", 86400)
    assert store.take_slot(token, "third") == ("global_day", 86400)
    assert count(store, usage) == 80
    clock(hours=24)
    assert store.take_slot(token, "first") is None
    store.open_session(token)
    assert count(store, usage) == 1
    clock(seconds=1)
    assert store.take_slot(token, "second") is None


def test_concurrent_checks_cannot_exceed_the_limit(store, clock):
    token, _ = store.open_session(None)
    with ThreadPoolExecutor(max_workers=12) as workers:
        results = list(workers.map(lambda _: store.take_slot(token, "network"), range(24)))
    assert results.count(None) == 3
    assert results.count(("session_minute", 60)) == 21
    assert count(store, usage) == 3


@pytest.mark.parametrize("driver", ["postgres", "postgresql"])
def test_postgres_urls_use_psycopg(url, driver):
    db_url = make_url(url)
    if db_url.get_backend_name() == "sqlite":
        pytest.skip("PostgreSQL only")
    db = Storage(db_url.set(drivername=driver))
    try:
        assert db.engine.dialect.driver == "psycopg"
    finally:
        db.engine.dispose()
