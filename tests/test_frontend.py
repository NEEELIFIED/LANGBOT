"""The Streamlit page, run without a browser (Streamlit's AppTest).

Chats are written straight into the database, so no model is called.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_frontend.py")


@pytest.fixture
def page(backend, embedder, user_id, monkeypatch):
    """Open the page for a given chat. Memories are read and written as a test user."""
    monkeypatch.setattr(backend.memory_store, "DEFAULT_USER", user_id)
    monkeypatch.setattr(backend, "learn_in_background", lambda *a, **k: None)  # Don't start a model call

    def open_page(thread: str | None = None) -> AppTest:
        at = AppTest.from_file(PAGE, default_timeout=60)
        if thread:
            at.query_params["chat"] = thread
        return at.run()

    return open_page


def shown(at: AppTest) -> list[str]:
    return [c.value for chat in at.chat_message for c in chat.caption]


def test_a_new_chat_shows_the_welcome_page_without_errors(page):
    at = page()
    assert not at.exception
    assert "How can I help you today?" in [t.value for t in at.title]


def test_a_saved_chat_is_shown_with_its_messages(page, threads):
    at = page(threads(("What is polars?", "A fast dataframe library.")))
    assert not at.exception
    texts = [m.value for chat in at.chat_message for m in chat.markdown]
    assert texts == ["What is polars?", "A fast dataframe library."]


def test_a_checked_answer_shows_the_green_badge(page, threads):
    at = page(threads(("Leave?", "24 days.", {"grounding": {"verdict": "supported", "issues": []}})))
    assert shown(at) == [":green[:material/verified:] Checked against your documents"]


@pytest.mark.parametrize(
    ("verdict", "wording"), [("partly", "Some of this isn't backed"), ("unsupported", "This isn't backed")]
)
def test_a_flagged_answer_shows_a_warning_and_the_unsupported_claims(page, threads, verdict, wording):
    grounding = {"verdict": verdict, "issues": ["The allowance isn't in the passages."]}
    at = page(threads(("Leave?", "24 days and an allowance.", {"grounding": grounding})))
    captions = shown(at)
    assert wording in captions[0] and "warning" in captions[0]
    assert captions[1] == "- The allowance isn't in the passages."


def test_an_unchecked_answer_shows_no_badge(page, threads):
    assert shown(page(threads(("Hi", "Hello!")))) == []


def test_a_summarised_chat_shows_where_the_summary_starts(page, threads):
    thread = threads(
        ("First question", "First answer"), ("Second question", "Second answer"),
        extra={"summary": "They discussed two things.", "summarised": 2},
    )
    at = page(thread)
    notes = [e for e in at.expander if e.label == "Older messages summarized"]
    assert len(notes) == 1
    assert "They discussed two things." in [m.value for m in notes[0].markdown]
    # Every message is still on screen
    assert [m.value for chat in at.chat_message for m in chat.markdown if m.value.endswith(("question", "answer"))] == [
        "First question", "First answer", "Second question", "Second answer",
    ]


def test_the_memory_dialog_lists_memories_and_deletes_them(page, backend, user_id):
    memory = backend.memory_store
    memory.remember(user_id, "semantic", "Lives in Pune.")
    memory.remember(user_id, "procedural", "Keep answers short.")
    at = page()
    next(b for b in at.button if b.label == "Memory").click().run()
    assert not at.exception
    assert [t.label for t in at.tabs] == [":material/person: About you", ":material/tune: Preferences", ":material/history: Past chats"]
    assert "Lives in Pune." in " ".join(m.value for m in at.tabs[0].markdown)

    delete = next(b for b in at.tabs[0].button if b.key.startswith("memory_semantic_"))
    delete.click().run()
    assert memory.list_memories(user_id, "semantic") == []
    assert [m.text for m in memory.list_memories(user_id, "procedural")] == ["Keep answers short."]


def test_the_page_explains_when_the_database_is_down():
    """Without Postgres the page shows a message, not a traceback (run apart, with a dead port)."""
    script = (
        "import os; os.environ['DATABASE_URL'] = 'postgresql://x:x@127.0.0.1:1/x'\n"
        "from streamlit.testing.v1 import AppTest\n"
        f"at = AppTest.from_file({PAGE!r}, default_timeout=90).run()\n"
        "print('EXCEPTIONS', len(at.exception))\n"
        "print('ERROR', [(e.title, e.value) for e in at.error])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, cwd=Path(PAGE).parent
    ).stdout
    assert "EXCEPTIONS 0" in out
    assert "The database isn't running" in out and "docker compose up -d postgres" in out
