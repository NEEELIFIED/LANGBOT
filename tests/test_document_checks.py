"""The passage check and the answer check for questions about documents.

The model calls are replaced by fakes, so these tests check the plumbing:
parsing the search output, keeping or dropping passages, retrying, marking an
answer, and carrying on when a check fails. How good the real checks are is
measured by evals/run_eval.py instead.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

STATS = "Searched 9 chunks with FAISS Flat in 0.5 ms (embedding the query took 100 ms)."


def search_output(*passages: str, stats: str = STATS) -> str:
    """Text shaped like what mcp_server.search_documents returns."""
    body = "\n\n".join(
        f"[{i}] handbook.pdf, page {i} (similarity 0.{90 - i})\n{text}" for i, text in enumerate(passages, 1)
    )
    return f"{body}\n\n{stats}"


def turn(*results: str, answer: str | None = None) -> dict[str, Any]:
    """A chat state: a question, the model's document searches, and optionally its answer."""
    calls = [
        {"name": "search_documents", "args": {"query": "leave days"}, "id": f"c{i}"}
        for i, _ in enumerate(results)
    ]
    messages: list[Any] = [HumanMessage("How many days of leave?"), AIMessage("", tool_calls=calls)]
    messages += [
        ToolMessage(text, tool_call_id=f"c{i}", name="search_documents", id=f"tool{i}")
        for i, text in enumerate(results)
    ]
    if answer:
        messages.append(AIMessage(answer, id="answer"))
    return {"messages": messages}


# ---------- Reading the search output ----------


def test_split_passages_reads_each_passage_and_the_statistics(backend):
    passages, stats = backend.split_passages(search_output("First text.", "Second text."))
    assert [backend.passage_number(p) for p in passages] == [1, 2]
    assert passages[1].endswith("Second text.")
    assert stats == STATS


def test_split_passages_finds_nothing_in_other_messages(backend):
    assert backend.split_passages("The document library is empty. Ask the user to attach a PDF.")[0] == []


def test_split_passages_does_not_split_inside_a_passage(backend):
    # A numbered line inside the text is not a passage: it has no similarity score
    tricky = "Intro.\n\n[3] See the appendix for details.\n\nMore text."
    passages, _ = backend.split_passages(search_output(tricky, "Other."))
    assert len(passages) == 2
    assert "[3] See the appendix" in passages[0]


def test_tool_text_joins_the_blocks_mcp_tools_return(backend):
    blocks = [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    assert backend.tool_text(blocks) == "onetwo"
    assert backend.tool_text("plain") == "plain"


# ---------- Checking the passages ----------


def test_only_the_relevant_passages_are_kept(backend, monkeypatch):
    monkeypatch.setattr(backend, "grade_passages", lambda *a: backend.PassageGrade(relevant=[2]))
    passages, stats = backend.split_passages(search_output("Dress code.", "24 days of leave.", "Travel."))
    text = backend.check_passages("leave?", {"query": "leave"}, passages, stats)
    assert text.startswith("Relevance check: 1 of 3 passages")
    assert "24 days of leave." in text
    assert "Dress code." not in text and "Travel." not in text
    assert STATS in text


def test_a_search_with_nothing_relevant_is_repeated_with_the_better_query(backend, monkeypatch):
    asked: list[str] = []

    def grade(question, query, passages):
        asked.append(query)
        if len(asked) == 1:
            return backend.PassageGrade(relevant=[], better_query="refund window for software")
        return backend.PassageGrade(relevant=[1])

    searched: list[dict] = []

    def search(query: str, k: int = 5):
        searched.append({"query": query, "k": k})
        return [{"type": "text", "text": search_output("Software is refundable for 7 days.")}]

    fake = StructuredTool.from_function(func=search, name="search_documents", description="x")
    monkeypatch.setattr(backend, "grade_passages", grade)
    monkeypatch.setattr(backend, "TOOLS", [fake])

    passages, stats = backend.split_passages(search_output("Dress code.", "Travel."))
    text = backend.check_passages("refunds?", {"query": "banana", "k": 4}, passages, stats)

    assert asked == ["banana", "refund window for software"]
    assert searched == [{"query": "refund window for software", "k": 4}]  # Same k as the model chose
    assert "repeated as “refund window for software”" in text
    assert "Software is refundable for 7 days." in text


def test_when_nothing_is_found_the_model_is_told_the_documents_dont_cover_it(backend, monkeypatch):
    monkeypatch.setattr(
        backend, "grade_passages", lambda *a: backend.PassageGrade(relevant=[], better_query="pets policy")
    )
    fake = StructuredTool.from_function(
        func=lambda query: search_output("Dress code."), name="search_documents", description="x"
    )
    monkeypatch.setattr(backend, "TOOLS", [fake])
    passages, stats = backend.split_passages(search_output("Travel."))
    text = backend.check_passages("pets?", {"query": "pets"}, passages, stats)
    assert "none of the passages found" in text and "“pets” and “pets policy”" in text
    assert "documents don't seem to cover it" in text
    assert "Travel." not in text


def test_no_second_search_without_a_better_query(backend, monkeypatch):
    monkeypatch.setattr(backend, "grade_passages", lambda *a: backend.PassageGrade(relevant=[]))
    monkeypatch.setattr(backend, "TOOLS", [])  # Would fail if it tried to search
    passages, stats = backend.split_passages(search_output("Travel."))
    assert "none of the passages" in backend.check_passages("q", {"query": "q"}, passages, stats)


def test_a_failing_second_search_keeps_the_first_verdict(backend, monkeypatch):
    monkeypatch.setattr(
        backend, "grade_passages", lambda *a: backend.PassageGrade(relevant=[], better_query="again")
    )

    def broken(query: str) -> str:
        raise RuntimeError("search is down")

    monkeypatch.setattr(
        backend, "TOOLS", [StructuredTool.from_function(func=broken, name="search_documents", description="x")]
    )
    passages, stats = backend.split_passages(search_output("Travel."))
    assert "none of the passages" in backend.check_passages("q", {"query": "q"}, passages, stats)


def test_grade_node_replaces_the_tool_message_instead_of_adding_one(backend, monkeypatch):
    monkeypatch.setattr(backend, "grade_passages", lambda *a: backend.PassageGrade(relevant=[1]))
    update = backend.grade_node(turn(search_output("24 days of leave.", "Dress code.")))
    (checked,) = update["messages"]
    assert isinstance(checked, ToolMessage)
    assert checked.id == "tool0" and checked.tool_call_id == "c0" and checked.name == "search_documents"
    assert "1 of 2 passages" in checked.text


def test_grade_node_checks_every_search_of_a_turn(backend, monkeypatch):
    monkeypatch.setattr(backend, "grade_passages", lambda *a: backend.PassageGrade(relevant=[1]))
    update = backend.grade_node(turn(search_output("A."), search_output("B.")))
    assert [m.id for m in update["messages"]] == ["tool0", "tool1"]


def test_grade_node_leaves_other_tools_errors_and_empty_libraries_alone(backend, monkeypatch):
    def fail(*a):
        raise AssertionError("nothing here should be graded")

    monkeypatch.setattr(backend, "grade_passages", fail)
    state = turn(search_output("Text."))
    other = ToolMessage("4", tool_call_id="c9", name="calculator", id="calc")
    errored = ToolMessage("Error: boom", tool_call_id="c8", name="search_documents", id="err", status="error")
    empty = ToolMessage("The document library is empty.", tool_call_id="c7", name="search_documents", id="empty")
    state["messages"] = [state["messages"][0], state["messages"][1], other, errored, empty]
    assert backend.grade_node(state) == {}


def test_grade_node_carries_on_unchecked_when_the_model_fails(backend, monkeypatch):
    def fail(*a):
        raise RuntimeError("quota")

    monkeypatch.setattr(backend, "grade_passages", fail)
    assert backend.grade_node(turn(search_output("Text."))) == {}


def test_grade_node_does_nothing_when_checks_are_off(backend, monkeypatch):
    monkeypatch.setattr(backend, "CHECK_DOCUMENT_ANSWERS", False)
    monkeypatch.setattr(backend, "grade_passages", lambda *a: pytest.fail("should not run"))
    assert backend.grade_node(turn(search_output("Text."))) == {}


def test_grade_node_ignores_a_chat_without_tool_calls(backend):
    assert backend.grade_node({"messages": [HumanMessage("hi")]}) == {}


# ---------- Checking the answer ----------


def test_verify_node_marks_the_answer_and_keeps_its_id(backend, monkeypatch):
    seen: dict[str, Any] = {}

    def check(passages, others, answer):
        seen.update(passages=passages, others=others, answer=answer)
        return backend.AnswerCheck(verdict="partly", issues=["The 2,000 rupee allowance isn't in the passages."])

    monkeypatch.setattr(backend, "check_answer", check)
    state = turn(search_output("24 days."), answer="24 days, plus a 2,000 rupee allowance.")
    state["messages"].insert(-1, ToolMessage("web result", tool_call_id="w", name="web_search", id="web"))
    (marked,) = backend.verify_node(state)["messages"]

    assert marked.id == "answer" and marked.text == "24 days, plus a 2,000 rupee allowance."
    assert marked.additional_kwargs["grounding"] == {
        "verdict": "partly",
        "issues": ["The 2,000 rupee allowance isn't in the passages."],
    }
    assert "24 days." in seen["passages"][0]
    assert seen["others"] == ["web_search: web result"]  # Other tools' results count as support


def test_verify_node_keeps_at_most_three_issues(backend, monkeypatch):
    monkeypatch.setattr(
        backend, "check_answer", lambda *a: backend.AnswerCheck(verdict="unsupported", issues=list("abcde"))
    )
    (marked,) = backend.verify_node(turn(search_output("T."), answer="Answer."))["messages"]
    assert marked.additional_kwargs["grounding"]["issues"] == ["a", "b", "c"]


def test_verify_node_skips_turns_that_did_not_search_documents(backend, monkeypatch):
    monkeypatch.setattr(backend, "check_answer", lambda *a: pytest.fail("should not run"))
    assert backend.verify_node({"messages": [HumanMessage("hi"), AIMessage("Hello!")]}) == {}
    calculator = {
        "messages": [
            HumanMessage("2+2"),
            AIMessage("", tool_calls=[{"name": "calculator", "args": {}, "id": "k"}]),
            ToolMessage("4", tool_call_id="k", name="calculator"),
            AIMessage("It is 4."),
        ]
    }
    assert backend.verify_node(calculator) == {}


def test_verify_node_skips_an_empty_library_and_answers_that_still_use_tools(backend, monkeypatch):
    monkeypatch.setattr(backend, "check_answer", lambda *a: pytest.fail("should not run"))
    assert backend.verify_node(turn("The document library is empty.", answer="You have no documents.")) == {}
    midway = turn(search_output("T."))
    midway["messages"].append(AIMessage("", tool_calls=[{"name": "web_search", "args": {}, "id": "x"}]))
    assert backend.verify_node(midway) == {}


def test_verify_node_checks_an_answer_after_the_relevance_check_found_nothing(backend, monkeypatch):
    checked: list[list[str]] = []

    def check(passages, others, answer):
        checked.append(passages)
        return backend.AnswerCheck(verdict="supported")

    monkeypatch.setattr(backend, "check_answer", check)
    nothing = "Relevance check: none of the passages found (searched for “pets”) answer the question."
    assert backend.verify_node(turn(nothing, answer="Your documents don't cover pets."))["messages"]
    assert checked == [[nothing]]


def test_verify_node_carries_on_unmarked_when_the_model_fails(backend, monkeypatch):
    def fail(*a):
        raise RuntimeError("quota")

    monkeypatch.setattr(backend, "check_answer", fail)
    assert backend.verify_node(turn(search_output("T."), answer="Answer.")) == {}


def test_verify_node_does_nothing_when_checks_are_off(backend, monkeypatch):
    monkeypatch.setattr(backend, "CHECK_DOCUMENT_ANSWERS", False)
    monkeypatch.setattr(backend, "check_answer", lambda *a: pytest.fail("should not run"))
    assert backend.verify_node(turn(search_output("T."), answer="Answer.")) == {}
