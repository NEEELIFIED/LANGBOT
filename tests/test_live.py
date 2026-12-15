"""A few tests that call Gemini for real. Skipped unless you run: pytest --live

They check what the fakes can't: that Gemini's embeddings and judgements behave
as the code assumes. Each uses a handful of calls from the free daily quota.
For broader checks use evals/run_eval.py.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.live

LEAVE = (
    "[1] handbook.md (similarity 0.80)\n## 2. Leave and absence\nFull-time employees receive 24 days of paid "
    "leave per year. Up to 10 unused days carry over to the next year."
)
DRESS = "[2] handbook.md (similarity 0.70)\n## 8. Dress code\nBusiness casual in the office; jeans on Fridays."
TRAVEL = "[3] handbook.md (similarity 0.60)\n## 4. Travel\nMeals are reimbursed up to 1,500 rupees per day."


def test_memory_search_matches_by_meaning_and_leaves_unrelated_questions_out(backend, user_id):
    memory = backend.memory_store
    memory.remember(user_id, "semantic", "Allergic to peanuts.")
    memory.remember(user_id, "semantic", "Works as a data engineer in Pune.")
    found = memory.search(user_id, "do I have any food allergies")
    assert found and found[0].text == "Allergic to peanuts."  # No word in common with the question
    assert memory.search(user_id, "write a poem about the ocean") == []


def test_the_passage_grader_picks_the_passage_that_answers(backend):
    grade = backend.grade_passages("How many days of paid leave do I get?", "paid leave days", [LEAVE, DRESS, TRAVEL])
    assert grade.relevant == [1]


def test_the_passage_grader_suggests_a_better_query_when_nothing_fits(backend):
    grade = backend.grade_passages("how many days can i carry over", "dress code", [DRESS, TRAVEL])
    assert grade.relevant == [] and grade.better_query.strip()


def test_the_answer_check_accepts_a_correct_answer_and_flags_a_wrong_one(backend):
    right = backend.check_answer([LEAVE], [], "You get 24 days of paid leave a year.")
    wrong = backend.check_answer([LEAVE], [], "You get 30 days of paid leave a year, with no carry-over limit.")
    assert right.verdict == "supported"
    assert wrong.verdict in ("partly", "unsupported") and wrong.issues
