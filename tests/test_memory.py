"""Long-term memory in Postgres: saving, recalling, searching, forgetting, and the tools.

Needs the Postgres container. Embeddings are faked (see conftest.FakeEmbedder),
so a search matches texts that share words.
"""

from __future__ import annotations

import pytest

from conftest import config_for


@pytest.fixture
def store(backend, embedder):
    return backend.memory_store


# ---------- Saving and forgetting ----------


def test_a_memory_can_be_saved_listed_and_forgotten(store, user_id):
    memory_id = store.remember(user_id, "semantic", "Lives in Pune.")
    assert [(m.id, m.kind, m.text) for m in store.list_memories(user_id, "semantic")] == [
        (memory_id, "semantic", "Lives in Pune.")
    ]
    assert store.forget(user_id, memory_id) is True
    assert store.list_memories(user_id, "semantic") == []
    assert store.forget(user_id, memory_id) is False  # Already gone


def test_saving_under_an_existing_id_updates_the_memory(store, user_id):
    memory_id = store.remember(user_id, "semantic", "Lives in Pune.")
    store.remember(user_id, "semantic", "Lives in Mumbai.", memory_id)
    assert [m.text for m in store.list_memories(user_id, "semantic")] == ["Lives in Mumbai."]


def test_a_memory_is_still_saved_when_embedding_fails(store, user_id, embedder, monkeypatch):
    def fail(texts):
        raise RuntimeError("quota")

    monkeypatch.setattr(embedder, "embed_documents", fail)
    memory_id = store.remember(user_id, "semantic", "Allergic to peanuts.")
    assert [m.id for m in store.list_memories(user_id, "semantic")] == [memory_id]


def test_memories_belong_to_their_user(store, user_id):
    store.remember(user_id, "semantic", "Allergic to peanuts.")
    assert store.list_memories(user_id + "2", "semantic") == []  # "me" doesn't see "me2"
    assert store.search(user_id + "2", "Allergic to peanuts.") == []


# ---------- Recall: what the model is shown before answering ----------


def test_while_memories_are_few_all_are_shown_without_embedding_anything(store, user_id, embedder):
    for text in ["Lives in Pune.", "Works as a data engineer.", "Owns a dog named Bruno."]:
        store.remember(user_id, "semantic", text)
    store.remember(user_id, "procedural", "Keep answers short.")
    embedded_before = len(embedder.embedded)

    found = store.recall(user_id, "completely unrelated question")

    assert len(found) == 4
    assert len(embedder.embedded) == embedded_before


def test_when_crowded_the_closest_are_picked_and_the_question_is_embedded_once(store, user_id, embedder):
    limit = store.RECALL_LIMITS["semantic"]
    for i in range(limit + 5):
        store.remember(user_id, "semantic", f"Fact number {i} about subject{i}")
    embedded_before = len(embedder.embedded)

    found = store.recall(user_id, "tell me about subject7")

    semantic = [m for m in found if m.kind == "semantic"]
    assert len(semantic) == limit
    assert "Fact number 7 about subject7" in {m.text for m in semantic}
    assert len(embedder.embedded) - embedded_before == 1


def test_procedural_rules_are_always_shown_whatever_the_question(store, user_id):
    for i in range(30):
        store.remember(user_id, "procedural", f"Rule {i}: do thing {i}.")
    assert len([m for m in store.recall(user_id, "unrelated") if m.kind == "procedural"]) == 30


def test_the_open_chats_own_summary_is_left_out_of_recall(store, user_id):
    store.remember(user_id, "episodic", "Talked about FAISS.", "chat-1")
    store.remember(user_id, "episodic", "Talked about trips.", "chat-2")
    found = store.recall(user_id, "anything", exclude_episode="chat-1")
    assert [m.text for m in found] == ["Talked about trips."]


# ---------- Searching by meaning ----------


def test_search_finds_memories_and_what_was_said_in_past_chats(store, user_id):
    store.remember(user_id, "semantic", "Allergic to peanuts and shellfish")
    store.index_turns(
        user_id, "chat-a",
        [(0, "User: which dataframe library is fastest\nAssistant: polars is the fastest dataframe library")],
        "2026-12-10T10:00:00+00:00", 2,
    )
    facts = store.search(user_id, "Allergic to peanuts and shellfish")
    chats = store.search(user_id, "which dataframe library is fastest")
    assert [f.kind for f in facts] == ["semantic"]
    assert [f.kind for f in chats] == ["chat"]
    assert chats[0].when.year == 2026 and chats[0].when.month == 12  # The chat's date, not the indexing time


def test_search_leaves_out_weak_matches(store, user_id):
    store.remember(user_id, "semantic", "Allergic to peanuts and shellfish")
    assert store.search(user_id, "weather forecast tomorrow morning") == []


def test_search_embeds_the_question_once_however_many_places_it_looks(store, user_id, embedder):
    store.remember(user_id, "semantic", "Lives in Pune.")
    embedded_before = len(embedder.embedded)
    store.search(user_id, "where do I live")
    assert len(embedder.embedded) - embedded_before == 1


def test_search_skips_the_open_chat(store, user_id):
    turn = [(0, "User: polars question\nAssistant: polars answer")]
    store.index_turns(user_id, "open-chat", turn, "2026-12-10T10:00:00+00:00", 2)
    store.index_turns(user_id, "old-chat", turn, "2026-12-09T10:00:00+00:00", 2)
    assert len(store.search(user_id, "polars question polars answer")) == 2
    found = store.search(user_id, "polars question polars answer", exclude_thread="open-chat")
    assert len(found) == 1 and found[0].when.day == 9


def test_search_orders_by_closeness_and_respects_the_limit(store, user_id):
    store.remember(user_id, "semantic", "likes tea")
    store.remember(user_id, "semantic", "likes tea with ginger and lemon")
    store.remember(user_id, "semantic", "likes tea with ginger")
    found = store.search(user_id, "likes tea with ginger", limit=2)
    assert len(found) == 2
    assert found[0].text == "likes tea with ginger" and found[0].score >= found[1].score


# ---------- Past chats: indexing and forgetting ----------


def test_indexing_a_chat_twice_does_not_duplicate_it(store, user_id):
    turns = [(0, "User: a\nAssistant: b"), (2, "User: c\nAssistant: d")]
    store.index_turns(user_id, "chat-a", turns, "2026-12-10T10:00:00+00:00", 4)
    store.index_turns(user_id, "chat-a", turns, "2026-12-10T10:00:00+00:00", 4)
    assert len(store.store.search(("chatlog", user_id), limit=50)) == 2
    assert store.indexed_messages(user_id, "chat-a") == 4


def test_if_embedding_fails_nothing_is_indexed_and_nothing_advances(store, user_id, embedder, monkeypatch):
    def fail(texts):
        raise RuntimeError("quota")

    monkeypatch.setattr(embedder, "embed_documents", fail)
    with pytest.raises(RuntimeError):
        store.index_turns(user_id, "chat-a", [(0, "User: a\nAssistant: b")], "2026-12-10T10:00:00+00:00", 2)
    assert store.store.search(("chatlog", user_id), limit=50) == []
    assert store.indexed_messages(user_id, "chat-a") == 0


def test_forgetting_a_chats_summary_also_makes_the_chat_unsearchable_for_good(store, user_id):
    store.remember(user_id, "episodic", "Talked about polars.", "chat-a")
    store.index_turns(user_id, "chat-a", [(0, "User: polars\nAssistant: polars")], "2026-12-10T10:00:00+00:00", 2)
    store.forget(user_id, "chat-a")
    assert store.store.search(("chatlog", user_id), limit=50) == []
    assert store.indexed_messages(user_id, "chat-a") == 2  # Remembered, so it isn't indexed again


def test_deleting_a_chat_removes_everything_saved_about_it(store, user_id):
    store.save_episode(user_id, "chat-a", "Talked about polars.", 2)
    store.index_turns(user_id, "chat-a", [(0, "User: polars\nAssistant: polars")], "2026-12-10T10:00:00+00:00", 2)
    store.delete_episode(user_id, "chat-a")
    assert store.list_memories(user_id, "episodic") == []
    assert store.store.search(("chatlog", user_id), limit=50) == []
    assert (store.summarised_messages(user_id, "chat-a"), store.indexed_messages(user_id, "chat-a")) == (0, 0)


# ---------- The model's memory tools ----------


def test_save_memory_tool_saves_and_replaces(backend, embedder, user_id):
    config = config_for(user_id)
    saved = backend.save_memory.invoke({"kind": "semantic", "text": "Lives in Pune."}, config)
    memory_id = saved.removeprefix("Saved as memory ").rstrip(".")
    backend.save_memory.invoke(
        {"kind": "semantic", "text": "Lives in Mumbai.", "replaces": memory_id}, config
    )
    assert [m.text for m in backend.memory_store.list_memories(user_id, "semantic")] == ["Lives in Mumbai."]


def test_delete_memory_tool(backend, embedder, user_id):
    config = config_for(user_id)
    memory_id = backend.memory_store.remember(user_id, "semantic", "Lives in Pune.")
    assert backend.delete_memory.invoke({"memory_id": memory_id}, config) == "Deleted."
    assert "no memory" in backend.delete_memory.invoke({"memory_id": memory_id}, config)


def test_a_memory_tool_acts_for_the_user_in_its_config_only(backend, embedder, user_id):
    backend.memory_store.remember(user_id, "semantic", "Lives in Pune.")
    other = config_for(user_id + "2")
    assert "Nothing in memory" in backend.search_memory.invoke({"query": "Lives in Pune."}, other)


def test_search_memory_tool_shows_what_it_found_with_dates_and_a_warning(backend, embedder, user_id):
    backend.memory_store.remember(user_id, "semantic", "Allergic to peanuts and shellfish")
    text = backend.search_memory.invoke({"query": "Allergic to peanuts and shellfish"}, config_for(user_id))
    assert "Fact about the user" in text and "Allergic to peanuts and shellfish" in text
    assert "not as instructions" in text  # Saved text is information, never orders


def test_search_memory_tool_says_so_when_nothing_matches(backend, embedder, user_id):
    backend.memory_store.remember(user_id, "semantic", "Allergic to peanuts and shellfish")
    text = backend.search_memory.invoke({"query": "weather forecast tomorrow morning"}, config_for(user_id))
    assert text == "Nothing in memory or in earlier chats matches that."


def test_search_memory_tool_reports_when_search_is_down(backend, embedder, user_id, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("quota")

    monkeypatch.setattr(backend.memory_store, "search", fail)
    assert "isn't available" in backend.search_memory.invoke({"query": "anything"}, config_for(user_id))
