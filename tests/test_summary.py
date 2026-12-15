"""Summarising long chats: when it happens, what the model is sent, and what is kept."""

from __future__ import annotations

import random
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from conftest import fake_model


def exchange(n: int, size: int, tools: int = 0) -> list[Any]:
    """A question, `tools` tool calls with results, and the answer."""
    messages: list[Any] = [HumanMessage(f"question {n} " + "x" * size)]
    for t in range(tools):
        call = {"name": "web_search", "args": {"query": "z"}, "id": f"{n}-{t}"}
        messages += [AIMessage("", tool_calls=[call]), ToolMessage("r" * size, tool_call_id=f"{n}-{t}", name="web_search")]
    return [*messages, AIMessage(f"answer {n} " + "y" * size)]


def test_a_short_chat_is_left_alone(backend, monkeypatch):
    monkeypatch.setattr(backend, "llm", fake_model())
    messages = exchange(0, 50) + [HumanMessage("and now?")]
    assert backend.summarise_node({"messages": messages}) == {}


def test_a_long_chat_is_summarised_up_to_a_question(backend, monkeypatch):
    monkeypatch.setattr(backend, "llm", fake_model("THE SUMMARY"))
    messages = [m for n in range(6) for m in exchange(n, 6_000)] + [HumanMessage("newest question")]
    update = backend.summarise_node({"messages": messages})

    assert update["summary"] == "THE SUMMARY"
    cut = update["summarised"]
    assert isinstance(messages[cut], HumanMessage)  # Never starts mid-exchange
    kept_questions = [m for m in messages[cut:] if isinstance(m, HumanMessage)]
    assert len(kept_questions) >= 2  # The newest question and the exchange before it
    assert messages[-1] in messages[cut:]


def test_the_summariser_is_given_the_previous_summary_and_only_the_new_messages(backend, monkeypatch):
    prompts: list[str] = []
    monkeypatch.setattr(
        backend, "llm", type("L", (), {"invoke": lambda self, p: (prompts.append(p), fake_model("NEW").invoke())[1]})()
    )
    messages = [m for n in range(8) for m in exchange(n, 6_000)] + [HumanMessage("newest")]
    first = backend.summarise_node({"messages": messages})
    state = {"messages": messages, "summary": "OLD SUMMARY", "summarised": first["summarised"]}
    messages += exchange(99, 6_000) + exchange(100, 6_000) + [HumanMessage("another")]
    second = backend.summarise_node(state)

    assert second["summarised"] > first["summarised"]
    assert "OLD SUMMARY" in prompts[-1]
    assert "question 0 " not in prompts[-1]  # Already covered by the old summary


def test_if_the_summariser_fails_the_chat_is_sent_in_full(backend, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("503")

    monkeypatch.setattr(backend, "llm", type("L", (), {"invoke": broken})())
    messages = [m for n in range(6) for m in exchange(n, 6_000)] + [HumanMessage("newest")]
    assert backend.summarise_node({"messages": messages}) == {}


def test_the_chat_stays_in_full_in_the_database(backend, monkeypatch):
    # The summary is stored beside the messages; none of them is removed
    monkeypatch.setattr(backend, "llm", fake_model())
    messages = [m for n in range(6) for m in exchange(n, 6_000)] + [HumanMessage("newest")]
    update = backend.summarise_node({"messages": messages})
    assert "messages" not in update


def test_the_model_reads_the_summary_then_only_the_recent_messages(backend, monkeypatch):
    sent: list[Any] = []
    monkeypatch.setattr(
        backend, "llm_with_tools", type("L", (), {"invoke": lambda self, m: (sent.append(m), AIMessage("ok"))[1]})()
    )
    messages = exchange(0, 20) + exchange(1, 20) + [HumanMessage("newest")]
    backend.chat_node({"messages": messages, "memory": "", "summary": "WHAT WAS SAID", "summarised": 4})

    system, summary, *rest = sent[0]
    assert isinstance(system, SystemMessage)
    assert isinstance(summary, HumanMessage) and "WHAT WAS SAID" in summary.text
    assert [m.text for m in rest] == ["newest"]  # Everything before message 4 is left out


def test_input_size_uses_the_exact_count_the_model_reported(backend):
    reported = AIMessage("answer", usage_metadata={"input_tokens": 5_000, "output_tokens": 10, "total_tokens": 5_010})
    messages = [HumanMessage("x" * 40_000), reported, HumanMessage("y" * 400)]
    size = backend.input_tokens(messages)
    assert 5_000 < size < 5_400  # The reported 5,000 plus an estimate for what came after, not 10,000 for the first message


def test_cuts_never_separate_a_tool_call_from_its_result(backend, monkeypatch):
    """Many random chats: after every summary the kept messages are a consistent chat."""
    monkeypatch.setattr(backend, "llm", fake_model())
    rng = random.Random(7)
    summaries = 0
    for _ in range(60):
        state: dict[str, Any] = {"messages": []}
        for n in range(30):
            turn_messages = exchange(n, rng.choice([50, 800, 4_000, 12_000]), rng.choice([0, 0, 1, 3]))
            state["messages"].append(turn_messages[0])
            before = state.get("summarised", 0)
            update = backend.summarise_node(state)
            state.update(update)
            cut = state.get("summarised", 0)
            if update:
                summaries += 1
                assert cut > before
                assert backend.summarise_node(state) == {}  # Already short enough: no second summary
            kept = state["messages"][cut:]
            assert isinstance(kept[0], HumanMessage)
            asked = {c["id"] for m in kept if isinstance(m, AIMessage) for c in m.tool_calls}
            assert asked == {m.tool_call_id for m in kept if isinstance(m, ToolMessage)}
            if n > 0:
                assert sum(isinstance(m, HumanMessage) for m in kept) >= 2
            state["messages"] += turn_messages[1:]
    assert summaries > 100  # The test really did exercise summarising
