import pytest

import main


@pytest.fixture
def offline_app(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "unit-test-placeholder")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'chat.db').as_posix()}")
    monkeypatch.setenv("IP_HASH_KEY", "unit-test-key")
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "0")
    monkeypatch.setenv("COOKIE_SECURE", "true")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(main, "load_embedding_function", lambda: "embeddings")
    monkeypatch.setattr(main, "load_prebuilt_retriever", lambda *_: "retriever")
    return main.app
