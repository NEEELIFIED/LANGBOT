"""The HTTP API behind the React page (app/api.py). No Gemini calls: the model is faked."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

import api

APP = Path(__file__).resolve().parent.parent / "app"


@pytest.fixture
def client(backend, embedder, user_id, monkeypatch):
    """The API as a test user, with a fresh title cache."""
    monkeypatch.setattr(backend.memory_store, "DEFAULT_USER", user_id)
    monkeypatch.setattr(backend, "learn_in_background", lambda *a, **k: None)  # Don't start a model call
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    api._titles.clear()
    return TestClient(api.app)


@pytest.fixture
def model(backend, monkeypatch):
    """Make the chat model answer with these messages, in order."""

    def answer(*replies: AIMessage) -> None:
        monkeypatch.setattr(backend, "llm_with_tools", FakeMessagesListChatModel(responses=list(replies)))

    return answer


def events(response) -> list[dict]:
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_a_saved_chat_is_listed_and_returned(client, threads):
    thread = threads(("What is polars?", "A fast dataframe library."))
    assert {"id": thread, "title": "What is polars?"} in client.get("/api/threads").json()
    messages = client.get(f"/api/threads/{thread}").json()["messages"]
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "What is polars?"),
        ("assistant", "A fast dataframe library."),
    ]


def test_the_document_check_is_returned_with_the_answer(client, threads):
    grounding = {"verdict": "partly", "issues": ["The allowance isn't in the passages."]}
    thread = threads(("Leave?", "24 days.", {"grounding": grounding}))
    assert client.get(f"/api/threads/{thread}").json()["messages"][1]["grounding"] == grounding


def test_a_reply_streams_and_is_saved(client, backend, threads, monkeypatch):
    thread = threads(("Hi", "Hello!"))
    # This fake sends its answer word by word, as Gemini does
    fake = GenericFakeChatModel(messages=iter([AIMessage("Forty two.")]))
    monkeypatch.setattr(backend, "llm_with_tools", fake)
    got = events(client.post(f"/api/threads/{thread}/chat", json={"message": "Meaning of life?"}))
    tokens = [e["text"] for e in got if e["type"] == "token"]
    assert len(tokens) > 1 and "".join(tokens) == "Forty two."
    assert got[-1] == {"type": "done"}
    assert client.get(f"/api/threads/{thread}").json()["messages"][-1]["content"] == "Forty two."


def test_tool_steps_are_streamed(client, model, threads, user_id, backend):
    thread = threads(("Hi", "Hello!"))
    call = {"name": "save_memory", "args": {"kind": "semantic", "text": "Lives in Pune."}, "id": "call-1"}
    model(AIMessage("", tool_calls=[call]), AIMessage("Noted."))
    got = events(client.post(f"/api/threads/{thread}/chat", json={"message": "I live in Pune"}))

    start = next(e for e in got if e["type"] == "tool_start")
    end = next(e for e in got if e["type"] == "tool_end")
    assert (start["id"], start["name"], end["id"], end["error"]) == ("call-1", "save_memory", "call-1", False)
    assert [m.text for m in backend.memory_store.list_memories(user_id, "semantic")] == ["Lives in Pune."]
    reply = client.get(f"/api/threads/{thread}").json()["messages"][-1]
    assert [s["name"] for s in reply["steps"]] == ["save_memory"] and reply["content"] == "Noted."


def test_a_model_failure_is_reported_and_can_be_retried(client, model, threads, backend, monkeypatch):
    thread = threads(("Hi", "Hello!"))

    class Broken:
        def invoke(self, *a, **k):
            raise RuntimeError("Quota exceeded")

    monkeypatch.setattr(backend, "llm_with_tools", Broken())
    got = events(client.post(f"/api/threads/{thread}/chat", json={"message": "Still there?"}))
    assert got[-1] == {"type": "error", "message": "Quota exceeded"}

    model(AIMessage("Yes."))
    events(client.post(f"/api/threads/{thread}/chat", json={"retry": True}))
    messages = client.get(f"/api/threads/{thread}").json()["messages"]
    # The question wasn't sent twice
    assert [m["content"] for m in messages] == ["Hi", "Hello!", "Still there?", "Yes."]


def test_retrying_an_answered_chat_does_nothing(client, model, threads):
    thread = threads(("Hi", "Hello!"))
    model(AIMessage("Another answer"))
    assert events(client.post(f"/api/threads/{thread}/chat", json={"retry": True})) == [{"type": "done"}]
    assert len(client.get(f"/api/threads/{thread}").json()["messages"]) == 2


def stop_after_first_word(thread: str, question: str) -> None:
    """Run a reply as the server does, pressing Stop as soon as text appears."""
    run = api.Run()
    api.run_reply(
        thread, {"messages": [HumanMessage(question)]},
        lambda event: run.stop.set() if event["type"] == "token" else None, run,
    )


def test_a_stopped_reply_is_kept_and_survives_the_next_question(client, model, threads, backend, monkeypatch):
    thread = threads(("Hi", "Hello!"))
    long_answer = "one two three four five six"
    monkeypatch.setattr(backend, "llm_with_tools", GenericFakeChatModel(messages=iter([AIMessage(long_answer)])))
    stop_after_first_word(thread, "Count")

    kept = client.get(f"/api/threads/{thread}").json()["messages"][-1]["content"]
    assert kept and kept != long_answer and long_answer.startswith(kept)

    model(AIMessage("Seven."))
    events(client.post(f"/api/threads/{thread}/chat", json={"message": "And then?"}))
    contents = [m["content"] for m in client.get(f"/api/threads/{thread}").json()["messages"]]
    assert contents == ["Hi", "Hello!", "Count", kept, "And then?", "Seven."]


def test_stopping_before_any_text_leaves_the_question_to_retry(client, model, threads):
    thread = threads(("Hi", "Hello!"))
    model(AIMessage("Never shown."))
    run = api.Run()
    run.stop.set()
    api.run_reply(thread, {"messages": [HumanMessage("Count")]}, lambda event: None, run)
    assert [m["content"] for m in client.get(f"/api/threads/{thread}").json()["messages"]][-1] == "Count"

    model(AIMessage("One."))
    events(client.post(f"/api/threads/{thread}/chat", json={"retry": True}))
    contents = [m["content"] for m in client.get(f"/api/threads/{thread}").json()["messages"]]
    assert contents == ["Hi", "Hello!", "Count", "One."]


def test_a_chat_can_be_deleted(client, threads):
    thread = threads(("Delete me", "Fine."))
    assert client.delete(f"/api/threads/{thread}").status_code == 204
    assert client.get(f"/api/threads/{thread}").json()["messages"] == []


@pytest.mark.parametrize("body", [{}, {"message": "   "}, {"message": "x" * 8001}])
def test_empty_and_oversized_messages_are_refused(client, body):
    assert client.post("/api/threads/abc/chat", json=body).status_code == 422


def test_memories_are_listed_and_forgotten(client, backend, user_id):
    memory_id = backend.memory_store.remember(user_id, "semantic", "Lives in Pune.")
    assert [m["text"] for m in client.get("/api/memories").json()["semantic"]] == ["Lives in Pune."]
    assert client.delete(f"/api/memories/{memory_id}").status_code == 204
    assert client.delete(f"/api/memories/{memory_id}").status_code == 404


def test_documents_can_be_added_and_removed(client):
    file = {"file": ("notes.txt", b"The office opens at nine.", "text/plain")}
    got = events(client.post("/api/documents", files=file))
    assert {"type": "added", "name": "notes.txt", "duplicate": False} in got
    assert events(client.post("/api/documents", files=file))[0]["duplicate"] is True
    [doc] = client.get("/api/documents").json()
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.get("/api/documents").json() == []


def test_unsupported_and_large_files_are_refused(client, monkeypatch):
    assert client.post("/api/documents", files={"file": ("a.exe", b"x")}).status_code == 415
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    assert client.post("/api/documents", files={"file": ("a.txt", b"x" * 11)}).status_code == 413


def test_a_password_protects_everything_but_the_health_check(client, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "open sesame")
    header = lambda pw: {"Authorization": "Basic " + base64.b64encode(f"me:{pw}".encode()).decode()}
    assert client.get("/api/info").status_code == 401
    assert client.get("/api/info", headers=header("wrong")).status_code == 401
    assert client.get("/api/info", headers=header("open sesame")).status_code == 200
    assert client.get("/api/health").status_code == 200


def test_other_websites_cannot_post(client):
    response = client.post("/api/threads/abc/open", headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403


def test_the_page_still_opens_when_the_database_is_down():
    script = (
        "import os; os.environ['DATABASE_URL'] = 'postgresql://x:x@127.0.0.1:1/x'\n"
        "from fastapi.testclient import TestClient\n"
        "import api\n"
        "r = TestClient(api.app).get('/api/info')\n"
        "print(r.status_code, r.json()['detail'])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, cwd=APP
    ).stdout
    assert out.startswith("503 ") and "docker compose up -d postgres" in out
