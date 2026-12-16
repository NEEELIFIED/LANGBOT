"""Shared setup for the tests.

    pip install -r requirements-dev.txt
    docker compose up -d postgres
    pytest              # fast, no Gemini calls
    pytest --live       # also the few tests that call Gemini (uses free quota)

The tests use their own database, chatbot_test, which is created if missing,
and their own empty document library. Each test works as its own user and
removes what it saved, so your real chats and memories are never touched.
Text embeddings are faked (see FakeEmbedder), so memory search can be tested
without calling Gemini.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
TEST_DB = "chatbot_test"
ADMIN_URL = os.environ.get("TEST_ADMIN_DATABASE_URL", "postgresql://chatbot:chatbot@127.0.0.1:5442/chatbot")

# Set before any project module is imported: they read these when imported
os.environ["DATABASE_URL"] = ADMIN_URL.rsplit("/", 1)[0] + f"/{TEST_DB}"
os.environ["RAG_STORE_DIR"] = tempfile.mkdtemp(prefix="chatbot-test-library-")
sys.path.insert(0, str(ROOT / "app"))
os.chdir(ROOT)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live", action="store_true", help="also run tests that call the Gemini API")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="calls Gemini: run with --live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def backend() -> Any:
    """The chatbot's backend module, connected to the test database."""
    import psycopg

    try:
        with psycopg.connect(ADMIN_URL, autocommit=True, connect_timeout=5) as conn:
            if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)).fetchone():
                conn.execute(f"CREATE DATABASE {TEST_DB}")
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres isn't running (docker compose up -d postgres): {exc}")
    import langgraph_backend

    # Never run against real data: these tests delete every chat in their database
    assert os.environ["DATABASE_URL"].endswith(f"/{TEST_DB}")
    for thread in langgraph_backend.retrieve_all_threads():
        langgraph_backend.memory_store.checkpointer.delete_thread(thread)  # Left by an earlier crashed run
    return langgraph_backend


class FakeEmbedder:
    """Word-hash embeddings: texts that share words are close, others are not.

    Good enough to test how memories are saved, searched and filtered, which
    is what the code under test does, without calling Gemini.
    """

    def __init__(self) -> None:
        self.embedded: list[str] = []  # Every text embedded, to count them

    def _vector(self, text: str) -> list[float]:
        vector = np.zeros(768)
        for word in re.findall(r"[a-z0-9]+", text.lower()) or ["empty"]:
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 768] += 1.0
        return (vector / np.linalg.norm(vector)).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded += texts
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.embedded.append(text)
        return self._vector(text)


@pytest.fixture
def embedder(backend: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Replace Gemini embeddings with FakeEmbedder for one test."""
    fake = FakeEmbedder()
    monkeypatch.setattr(backend.memory_store.rag_store, "_require_embedder", lambda: fake)
    backend.memory_store._embeddings.clear()  # Don't reuse vectors from the real or an earlier fake embedder
    yield fake
    backend.memory_store._embeddings.clear()


@pytest.fixture
def user_id(backend: Any) -> Any:
    """A user of its own for one test; everything saved for them is removed afterwards."""
    uid = f"test-{uuid.uuid4().hex[:8]}"
    yield uid
    store = backend.memory_store.store
    for prefix in ("memories", "chatlog", "summarised", "indexed"):
        for item in store.search((prefix, uid), limit=1000):
            store.delete(item.namespace, item.key)


@pytest.fixture
def threads(backend: Any, user_id: str) -> Any:
    """Make chats from messages, without calling the model. They are deleted afterwards."""
    from langchain_core.messages import AIMessage, HumanMessage

    made: list[str] = []

    def make(*turns: tuple, extra: dict[str, Any] | None = None) -> str:
        """Each turn is (question, answer) or (question, answer, the answer's additional_kwargs)."""
        thread = f"t-{uuid.uuid4().hex[:8]}"
        made.append(thread)
        messages = [
            m
            for q, a, *kwargs in turns
            for m in (HumanMessage(q), AIMessage(a, additional_kwargs=kwargs[0] if kwargs else {}))
        ]
        backend.chatbot.update_state(
            {"configurable": {"thread_id": thread}}, {"messages": messages, **(extra or {})}, as_node="chat_node"
        )
        return thread

    yield make
    for thread in made:
        backend.delete_thread(thread, user_id)


def config_for(user: str, thread: str = "thread-x") -> dict[str, Any]:
    return {"configurable": {"user_id": user, "thread_id": thread}}


def fake_model(text: str = "summary") -> SimpleNamespace:
    """Stands in for a chat model: always answers ``text``."""
    return SimpleNamespace(invoke=lambda *a, **k: SimpleNamespace(text=text), model="fake")
