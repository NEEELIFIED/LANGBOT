"""Saving the same memory twice: repeats are not added, updates replace the old one.

The model that decides is faked, and embeddings are fake (word overlap), so
"Lives in Pune India" and "Lives in Pune" count as close, and "Likes tea" and
"Enjoys oranges" do not.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from conftest import config_for


class FakeJudge:
    """Stands in for the checker model. ``decide(saved_ids)`` returns (action, id)."""

    def __init__(self, decide: Any) -> None:
        self.decide, self.asked = decide, []

    def with_structured_output(self, schema: Any) -> FakeJudge:
        self.schema = schema
        return self

    def invoke(self, prompt: str) -> Any:
        self.asked.append(prompt)
        ids = re.findall(r"- \[(\w+)\]", prompt)
        action, which = self.decide(ids)
        return self.schema(action=action, memory_id=which)


def texts(backend: Any, user: str, kind: str = "semantic") -> list[str]:
    return sorted(m.text for m in backend.memory_store.list_memories(user, kind))


def save(backend: Any, user: str, text: str, kind: str = "semantic", **extra: Any) -> str:
    return backend.save_memory.invoke({"kind": kind, "text": text, **extra}, config_for(user))


@pytest.fixture
def judge(backend, monkeypatch):
    """A judge that says 'new' unless a test gives it another answer."""
    fake = FakeJudge(lambda ids: ("new", ""))
    monkeypatch.setattr(backend, "grader", fake)
    return fake


# ---------- Identical memories ----------


def test_an_identical_memory_is_not_saved_again_and_the_model_is_not_asked(backend, embedder, user_id, judge):
    save(backend, user_id, "Lives in Pune.")
    answer = save(backend, user_id, "  lives in pune  ")  # Case, spacing and punctuation don't matter
    assert answer.startswith("Already remembered")
    assert texts(backend, user_id) == ["Lives in Pune."]
    assert judge.asked == []


def test_identical_memories_are_found_even_when_embeddings_are_down(backend, embedder, user_id, judge, monkeypatch):
    save(backend, user_id, "Lives in Pune.")

    def down(texts):
        raise RuntimeError("quota")

    monkeypatch.setattr(embedder, "embed_documents", down)
    assert save(backend, user_id, "Lives in Pune").startswith("Already remembered")
    assert save(backend, user_id, "Works at Acme").startswith("Saved as memory")  # Saved, just not checked by meaning
    assert texts(backend, user_id) == ["Lives in Pune.", "Works at Acme"]


# ---------- Similar memories: the model decides ----------


def test_a_memory_that_says_the_same_in_other_words_is_not_added(backend, embedder, user_id, judge):
    save(backend, user_id, "Lives in Pune India")
    judge.decide = lambda ids: ("same", ids[0])
    assert save(backend, user_id, "Lives in Pune").startswith("Already remembered")
    assert texts(backend, user_id) == ["Lives in Pune India"]
    assert len(judge.asked) == 1


def test_an_update_replaces_the_old_memory_and_keeps_its_id(backend, embedder, user_id, judge):
    first = backend.memory_store.remember(user_id, "semantic", "Lives in Pune India now")
    judge.decide = lambda ids: ("update", ids[0])
    answer = save(backend, user_id, "Lives in Pune India currently")
    assert answer == f"Updated memory {first} with this."
    saved = backend.memory_store.list_memories(user_id, "semantic")
    assert [(m.id, m.text) for m in saved] == [(first, "Lives in Pune India currently")]


def test_a_different_fact_with_similar_wording_is_kept_as_new(backend, embedder, user_id, judge):
    save(backend, user_id, "Likes tea with fresh ginger")
    judge.decide = lambda ids: ("new", "")
    assert save(backend, user_id, "Likes tea with fresh lemon").startswith("Saved as memory")
    assert texts(backend, user_id) == ["Likes tea with fresh ginger", "Likes tea with fresh lemon"]
    assert len(judge.asked) == 1


def test_the_model_only_sees_memories_of_the_same_kind_and_user(backend, embedder, user_id, judge):
    backend.memory_store.remember(user_id, "procedural", "Likes tea with ginger")
    backend.memory_store.remember(user_id + "2", "semantic", "Likes tea with ginger")
    save(backend, user_id, "Likes tea with ginger")  # semantic, for user_id
    assert judge.asked == []  # Nothing similar to compare with
    assert texts(backend, user_id) == ["Likes tea with ginger"]
    assert texts(backend, user_id, "procedural") == ["Likes tea with ginger"]


def test_far_apart_memories_do_not_even_reach_the_model(backend, embedder, user_id, judge):
    save(backend, user_id, "Allergic to peanuts")
    save(backend, user_id, "Works as a data engineer")
    assert judge.asked == []
    assert len(texts(backend, user_id)) == 2


def test_an_answer_naming_an_unknown_memory_is_treated_as_new(backend, embedder, user_id, judge):
    save(backend, user_id, "Lives in Pune India")
    judge.decide = lambda ids: ("same", "doesnotexist")
    assert save(backend, user_id, "Lives in Pune").startswith("Saved as memory")
    assert len(texts(backend, user_id)) == 2


def test_if_the_model_fails_similar_memories_are_added_but_near_identical_ones_are_not(
    backend, embedder, user_id, judge, monkeypatch
):
    def fail(prompt):
        raise RuntimeError("503")

    judge.invoke = fail
    save(backend, user_id, "Lives in Pune India")
    assert save(backend, user_id, "Lives in Pune").startswith("Saved as memory")  # Close, but can't be sure
    monkeypatch.setattr(backend.memory_store, "NEAR_IDENTICAL", 0.8)
    assert save(backend, user_id, "Lives in Pune India today").startswith("Already remembered")


def test_procedural_rules_are_checked_too(backend, embedder, user_id, judge):
    save(backend, user_id, "Keep answers short", kind="procedural")
    assert save(backend, user_id, "keep answers short.", kind="procedural").startswith("Already remembered")
    assert texts(backend, user_id, "procedural") == ["Keep answers short"]


def test_when_the_model_names_the_memory_to_replace_that_is_trusted(backend, embedder, user_id, judge):
    old = backend.memory_store.remember(user_id, "semantic", "Lives in Pune")
    answer = save(backend, user_id, "Lives in Mumbai", replaces=old)
    assert answer.startswith("Saved as memory")
    assert texts(backend, user_id) == ["Lives in Mumbai"]
    assert judge.asked == []


# ---------- Tidying and cost ----------


def test_a_save_embeds_its_text_once_not_twice(backend, embedder, user_id, judge):
    save(backend, user_id, "Lives in Pune India")
    before = len(embedder.embedded)
    save(backend, user_id, "Works as a data engineer")  # Searched for similar ones, then saved
    assert embedder.embedded[before:] == ["Works as a data engineer"]


def test_an_empty_list_costs_no_embedding_to_check(backend, embedder, user_id, judge):
    assert backend.memory_store.similar(user_id, "semantic", "Lives in Pune") == []
    assert embedder.embedded == []


def test_remove_duplicates_keeps_the_newest_of_each_repeat(backend, embedder, user_id):
    memory = backend.memory_store
    memory.remember(user_id, "semantic", "Lives in Pune.")
    memory.remember(user_id, "semantic", "Allergic to peanuts")
    newest = memory.remember(user_id, "semantic", "lives in pune")
    memory.remember(user_id, "procedural", "Lives in Pune")  # Another kind: not a repeat

    assert memory.remove_duplicates(user_id) == 1
    kept = {m.id: m.text for m in memory.list_memories(user_id, "semantic")}
    assert newest in kept and sorted(kept.values()) == ["Allergic to peanuts", "lives in pune"]
    assert texts(backend, user_id, "procedural") == ["Lives in Pune"]
    assert memory.remove_duplicates(user_id) == 0
