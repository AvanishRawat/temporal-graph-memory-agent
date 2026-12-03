r"""Pytest version of agent/test_question_router.py (same cases, one test per question).

test_question_router.py is a plain script (its checks run at import time), so pytest collects 0 tests from it.
Its cases are copied here rather than imported, because importing it would run the script.
    .venv\Scripts\python.exe -m pytest agent      # from the repo root
"""
import pytest

from question_router import route_question

# (question, expected query_type, expected target_layer), copied from test_question_router.py
CASES = [
    ("What exactly did Caroline say about the adoption process?", "raw_dialogue", 1),
    ("Where did Caroline live in 2023?", "historical", 2),
    ("Is Caroline still researching adoption agencies?", "current_state", 2),
    ("Did Melanie's camping plan actually happen?", "plan_outcome", 2),
    ("How did John's sponsorship situation change over time?", "change_detection", 2),
    ("What did Caroline say on May 7, 2023?", "raw_dialogue", 1),
]


@pytest.mark.parametrize(("question", "expected_type", "expected_layer"), CASES)
def test_route_question(question, expected_type, expected_layer):
    result = route_question(question)
    assert result.query_type == expected_type
    assert result.target_layer == expected_layer
