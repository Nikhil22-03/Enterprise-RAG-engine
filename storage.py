import hashlib
import math
import re
import secrets
from datetime import datetime, timedelta, timezone
from threading import Lock

from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import JSON, Column, DateTime, ForeignKey, Index, Integer, MetaData, String, Table, Text
from sqlalchemy import create_engine, delete, event, insert, select, update
from sqlalchemy.engine import make_url
from sqlalchemy.pool import StaticPool
from sqlalchemy.types import TypeDecorator

DEFAULT_URL = "sqlite:///chat_memory.db"
SESSION_AGE = timedelta(days=30)
DAY = timedelta(days=1)
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


class UTCDateTime(TypeDecorator):
    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value, dialect):
        # SQLite drops the timezone when storing a datetime.
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


metadata = MetaData()
sessions = Table(
    "sessions", metadata,
    Column("token_hash", String(64), primary_key=True),
    Column("created_at", UTCDateTime(), nullable=False),
    Column("last_used_at", UTCDateTime(), nullable=False, index=True),
)
messages = Table(
    "messages", metadata,
    Column("id", Integer, primary_key=True),
    Column("token_hash", ForeignKey("sessions.token_hash", ondelete="CASCADE"), nullable=False),
    Column("role", String(5), nullable=False),
    Column("content", Text, nullable=False),
    Column("citations", JSON, nullable=False),
    Column("created_at", UTCDateTime(), nullable=False),
)
Index("ix_messages_token_id", messages.c.token_hash, messages.c.id)

usage = Table(
    "usage", metadata,
    Column("id", Integer, primary_key=True),
    Column("token_hash", String(64), nullable=False),
    Column("network", String(64), nullable=False),
    Column("created_at", UTCDateTime(), nullable=False, index=True),
)


def utcnow():
    return datetime.now(timezone.utc)


def token_hash(token):
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def cleanup(conn, now):
    conn.execute(delete(sessions).where(sessions.c.last_used_at <= now - SESSION_AGE))
    conn.execute(delete(usage).where(usage.c.created_at <= now - DAY))


class Storage:
    def __init__(self, url):
        url = make_url(url)
        if url.drivername in ("postgres", "postgresql"):
            url = url.set(drivername="postgresql+psycopg")
        options = {}
        if url.get_backend_name() == "sqlite" and url.database in (None, "", ":memory:"):
            options = {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
        if url.get_backend_name() == "postgresql":
            options = {"connect_args": {"connect_timeout": 10}}  # otherwise one dead connection blocks everyone
        self.engine = create_engine(url, pool_pre_ping=True, hide_parameters=True, **options)
        if url.get_backend_name() == "sqlite":
            @event.listens_for(self.engine, "connect")
            def enable_foreign_keys(connection, _):
                connection.execute("PRAGMA foreign_keys=ON").close()

        # The app runs as one process, so this lock makes check-and-insert atomic.
        self.lock = Lock()
        try:
            with self.engine.begin() as conn:
                metadata.create_all(conn)
                cleanup(conn, utcnow())
        except Exception:
            self.engine.dispose()
            raise

    def open_session(self, token):
        """Return the active token and whether it was newly issued."""
        with self.lock, self.engine.begin() as conn:
            now = utcnow()
            cleanup(conn, now)
            if token and TOKEN.fullmatch(token):
                query = select(sessions.c.token_hash).where(sessions.c.token_hash == token_hash(token))
                if conn.scalar(query) is not None:
                    return token, False
            token = secrets.token_urlsafe(32)
            conn.execute(insert(sessions).values(token_hash=token_hash(token), created_at=now, last_used_at=now))
            return token, True

    def has_session(self, token):
        with self.lock, self.engine.connect() as conn:
            query = select(sessions.c.token_hash).where(sessions.c.token_hash == token_hash(token))
            return conn.scalar(query) is not None

    def delete_session(self, token):
        with self.lock, self.engine.begin() as conn:
            cleanup(conn, utcnow())
            if token and TOKEN.fullmatch(token):
                conn.execute(delete(sessions).where(sessions.c.token_hash == token_hash(token)))

    def history(self, token):
        with self.lock, self.engine.connect() as conn:
            rows = conn.execute(select(messages.c.role, messages.c.content)
                                .where(messages.c.token_hash == token_hash(token))
                                .order_by(messages.c.id.desc()).limit(4)).all()
        return [HumanMessage(content) if role == "human" else AIMessage(content)
                for role, content in reversed(rows)]

    def transcript(self, token):
        """The newest 100 messages, for showing the chat again after a page reload."""
        if not token or not TOKEN.fullmatch(token):
            return []
        with self.lock, self.engine.begin() as conn:
            cleanup(conn, utcnow())
            rows = conn.execute(select(messages.c.role, messages.c.content, messages.c.citations)
                                .where(messages.c.token_hash == token_hash(token))
                                .order_by(messages.c.id.desc()).limit(100)).mappings().all()
        return [dict(row) for row in reversed(rows)]

    def save_exchange(self, token, question, answer, citations=()):
        hashed = token_hash(token)
        with self.lock, self.engine.begin() as conn:
            # A chat may have been deleted while its answer was being generated.
            if conn.scalar(select(sessions.c.token_hash).where(sessions.c.token_hash == hashed)) is None:
                return
            now = utcnow()
            conn.execute(insert(messages), [
                {"token_hash": hashed, "role": "human", "content": question, "citations": [], "created_at": now},
                {"token_hash": hashed, "role": "ai", "content": answer, "citations": list(citations), "created_at": now},
            ])

    def take_slot(self, token, network):
        """Return (limit, seconds to wait) if blocked, or None if accepted."""
        hashed = token_hash(token)
        with self.lock, self.engine.begin() as conn:
            now = utcnow()
            minute = timedelta(minutes=1)
            # The global cap keeps this indexed window to at most 80 rows.
            rows = conn.execute(select(usage.c.token_hash, usage.c.network, usage.c.created_at)
                                .where(usage.c.created_at > now - DAY).order_by(usage.c.created_at)).all()
            session_times = [created for session, _, created in rows if session == hashed]
            limits = [
                ("session_minute", 3, minute, [created for created in session_times if created > now - minute]),
                ("session_day", 15, DAY, session_times),
                ("network_day", 40, DAY, [created for _, addr, created in rows if addr == network]),
                ("global_day", 80, DAY, [created for _, _, created in rows]),
            ]
            blocked = [(name, math.ceil((times[-count] + window - now).total_seconds()))
                       for name, count, window, times in limits if len(times) >= count]
            if blocked:
                return max(blocked, key=lambda limit: limit[1])
            conn.execute(insert(usage).values(token_hash=hashed, network=network, created_at=now))
            # Only an accepted question restarts the 30 days, because only then is the cookie renewed.
            conn.execute(update(sessions).where(sessions.c.token_hash == hashed).values(last_used_at=now))
            return None
