"""How the steps of the chatbot's graph are wired together, with the model faked."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from conftest import config_for


class ScriptedModel:
    """Answers with the given messages, one per call, and remembers what it was sent."""

    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.sent: list[Any] = []

    def invoke(self, messages: Any) -> AIMessage:
        self.sent.append(messages)
        return self.replies.pop(0)


def visited(backend: Any, question: str, user: str, thread: str) -> list[str]:
    """The steps the graph ran for one question, in order."""
    stream = backend.chatbot.stream(
        {"messages": [HumanMessage(question)]}, config_for(user, thread), stream_mode="updates"
    )
    return [node for update in stream for node in update]


@pytest.fixture
def chat_thread(backend, user_id):
    thread = f"graph-{user_id}"
    yield thread
    backend.delete_thread(thread, user_id)


def test_a_plain_question_goes_recall_summarise_answer_verify(backend, monkeypatch, user_id, chat_thread):
    monkeypatch.setattr(backend, "llm_with_tools", ScriptedModel(AIMessage("Hello!")))
    assert visited(backend, "hi", user_id, chat_thread) == ["recall", "summarise", "chat_node", "verify"]


def test_after_a_tool_runs_the_passage_check_comes_before_the_next_answer(backend, monkeypatch, user_id, chat_thread):
    call = {"name": "calculator", "args": {"expression": "2+2"}, "id": "k1"}
    monkeypatch.setattr(
        backend, "llm_with_tools", ScriptedModel(AIMessage("", tool_calls=[call]), AIMessage("It is 4."))
    )
    assert visited(backend, "what is 2+2", user_id, chat_thread) == [
        "recall", "summarise", "chat_node", "tools", "grade", "chat_node", "verify",
    ]


def test_the_model_is_given_what_memory_recalled(backend, embedder, monkeypatch, user_id, chat_thread):
    backend.memory_store.remember(user_id, "semantic", "Lives in Pune.")
    backend.memory_store.remember(user_id, "procedural", "Keep answers short.")
    model = ScriptedModel(AIMessage("Hi!"))
    monkeypatch.setattr(backend, "llm_with_tools", model)
    visited(backend, "hello", user_id, chat_thread)
    system = model.sent[0][0].text
    assert "Lives in Pune." in system and "Keep answers short." in system


def test_a_saved_chat_has_the_graphs_messages_and_nothing_extra(backend, monkeypatch, user_id, chat_thread):
    monkeypatch.setattr(backend, "llm_with_tools", ScriptedModel(AIMessage("Hello!")))
    visited(backend, "hi", user_id, chat_thread)
    messages = backend.chatbot.get_state(config_for(user_id, chat_thread)).values["messages"]
    assert [m.text for m in messages] == ["hi", "Hello!"]
