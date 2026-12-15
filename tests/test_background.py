"""What happens to a chat after the user leaves it: a summary and a searchable log.

The model is faked and embeddings are fake, so these tests check what is
saved, when, and what is skipped.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from conftest import fake_model


@pytest.fixture
def learning(backend, embedder, monkeypatch, user_id):
    """The memory module plus a faked model; counts how often it was asked to summarise."""
    asked: list[str] = []
    monkeypatch.setattr(
        backend, "llm", SimpleNamespace(invoke=lambda prompt: (asked.append(prompt), SimpleNamespace(text="A summary."))[1])
    )
    return SimpleNamespace(memory=backend.memory_store, asked=asked)


def chat_log(learning, user_id) -> list[str]:
    return sorted(i.value["text"] for i in learning.memory.store.search(("chatlog", user_id), limit=100))


def test_a_past_chat_gets_a_summary_and_its_questions_become_searchable(backend, learning, threads, user_id):
    thread = threads(("What is polars?", "A fast dataframe library."), ("And duckdb?", "An in-process SQL engine."))
    backend.learn_from_past_chats("another-chat", user_id)

    assert [m.text for m in learning.memory.list_memories(user_id, "episodic")] == ["A summary."]
    assert chat_log(learning, user_id) == [
        "User: And duckdb?\nAssistant: An in-process SQL engine.",
        "User: What is polars?\nAssistant: A fast dataframe library.",
    ]
    assert learning.memory.summarised_messages(user_id, thread) == 4
    assert learning.memory.indexed_messages(user_id, thread) == 4


def test_the_open_chat_is_left_for_later(backend, learning, threads, user_id):
    thread = threads(("What is polars?", "A fast dataframe library."))
    backend.learn_from_past_chats(thread, user_id)
    assert learning.memory.list_memories(user_id, "episodic") == []
    assert chat_log(learning, user_id) == []


def test_nothing_is_done_twice(backend, learning, threads, user_id):
    threads(("What is polars?", "A fast dataframe library."))
    backend.learn_from_past_chats("x", user_id)
    backend.learn_from_past_chats("x", user_id)
    assert len(learning.asked) == 1
    assert len(chat_log(learning, user_id)) == 1


def test_only_what_was_added_since_the_last_time_is_indexed(backend, learning, threads, user_id):
    thread = threads(("First question?", "First answer."))
    backend.learn_from_past_chats("x", user_id)
    backend.chatbot.update_state(
        {"configurable": {"thread_id": thread}},
        {"messages": [HumanMessage("Second question?"), AIMessage("Second answer.")]},
        as_node="chat_node",
    )
    backend.learn_from_past_chats("x", user_id)
    assert len(chat_log(learning, user_id)) == 2
    assert len(learning.asked) == 2  # The summary is rewritten for the longer chat


def test_a_chat_that_was_never_answered_is_not_summarised(backend, learning, threads, user_id):
    thread = f"t-unanswered-{user_id}"
    backend.chatbot.update_state(
        {"configurable": {"thread_id": thread}}, {"messages": [HumanMessage("Hello?")]}, as_node="chat_node"
    )
    try:
        backend.learn_from_past_chats("x", user_id)
        assert learning.asked == [] and chat_log(learning, user_id) == []
    finally:
        backend.delete_thread(thread, user_id)


def test_when_the_model_fails_the_chat_is_still_made_searchable(backend, learning, threads, user_id, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("503")

    monkeypatch.setattr(backend, "llm", SimpleNamespace(invoke=fail))
    thread = threads(("What is polars?", "A fast dataframe library."))
    backend.learn_from_past_chats("x", user_id)
    assert learning.memory.list_memories(user_id, "episodic") == []
    assert len(chat_log(learning, user_id)) == 1
    # ...and the summary is written next time
    monkeypatch.setattr(backend, "llm", fake_model("Now written."))
    backend.learn_from_past_chats("x", user_id)
    assert [m.text for m in learning.memory.list_memories(user_id, "episodic")] == ["Now written."]
    assert learning.memory.indexed_messages(user_id, thread) == 2


def test_when_embedding_fails_the_summary_is_still_saved_but_the_chat_is_not_made_searchable(
    backend, learning, threads, user_id, embedder, monkeypatch
):
    def fail(texts):
        raise RuntimeError("quota")

    monkeypatch.setattr(embedder, "embed_documents", fail)
    thread = threads(("What is polars?", "A fast dataframe library."))
    backend.learn_from_past_chats("x", user_id)
    # A summary is saved without its embedding; the chat log needs embeddings, so it waits
    assert [m.text for m in learning.memory.list_memories(user_id, "episodic")] == ["A summary."]
    assert chat_log(learning, user_id) == []
    assert learning.memory.indexed_messages(user_id, thread) == 0
    monkeypatch.undo()  # Embeddings work again: the next run catches up
    monkeypatch.setattr(backend.memory_store.rag_store, "_require_embedder", lambda: embedder)
    backend.learn_from_past_chats("x", user_id)
    assert len(chat_log(learning, user_id)) == 1


def test_only_a_few_chats_are_summarised_per_run(backend, learning, threads, user_id, monkeypatch):
    monkeypatch.setattr(backend, "MAX_EPISODES_PER_RUN", 1)
    for n in range(3):
        threads((f"Question {n}?", f"Answer {n}."))
    backend.learn_from_past_chats("x", user_id)
    assert len(learning.memory.list_memories(user_id, "episodic")) == 1
    backend.learn_from_past_chats("x", user_id)
    assert len(learning.memory.list_memories(user_id, "episodic")) == 2  # The rest follow on later runs


def test_deleting_a_chat_removes_its_summary_and_searchable_text(backend, learning, threads, user_id):
    thread = threads(("What is polars?", "A fast dataframe library."))
    backend.learn_from_past_chats("x", user_id)
    backend.delete_thread(thread, user_id)
    assert learning.memory.list_memories(user_id, "episodic") == []
    assert chat_log(learning, user_id) == []
    assert thread not in backend.retrieve_all_threads()


def test_a_unanswered_last_question_waits_for_its_answer(backend):
    messages = [HumanMessage("Done?"), AIMessage("Yes."), HumanMessage("Still waiting?")]
    turns, next_start = backend.chat_turns(messages, 0, 100)
    assert [i for i, _ in turns] == [0] and next_start == 2


def test_chat_turns_joins_a_split_answer_and_notes_attachments(backend):
    messages = [
        HumanMessage("Summarise it", additional_kwargs={"attachments": ["report.pdf"]}),
        AIMessage("Part one."),
        AIMessage("Part two."),
    ]
    (turn,), _ = backend.chat_turns(messages, 0, 100)
    assert "report.pdf" in turn[1] and "Part one.\n\nPart two." in turn[1]


def test_chat_turns_cut_very_long_text(backend):
    (turn,), _ = backend.chat_turns([HumanMessage("q" * 5_000), AIMessage("a" * 5_000)], 0, 100)
    assert len(turn[1]) < sum(backend.TURN_CHARS) + 50


def test_chat_turns_stop_at_the_limit_and_say_where_to_continue(backend):
    messages = [m for n in range(5) for m in (HumanMessage(f"q{n}"), AIMessage(f"a{n}"))]
    turns, next_start = backend.chat_turns(messages, 0, 2)
    assert [i for i, _ in turns] == [0, 2] and next_start == 4
