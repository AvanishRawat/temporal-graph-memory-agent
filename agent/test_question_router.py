import pytest

from agent.question_router import route_question


tests = [
    (
        "What exactly did Caroline say about the adoption process?",
        "raw_dialogue",
        1,
    ),
    (
        "Where did Caroline live in 2023?",
        "historical",
        2,
    ),
    (
        "Is Caroline still researching adoption agencies?",
        "current_state",
        2,
    ),
    (
        "Did Melanie's camping plan actually happen?",
        "plan_outcome",
        2,
    ),
    (
        "How did John's sponsorship situation change over time?",
        "change_detection",
        2,
    ),
    (
        "What did Caroline say on May 7, 2023?",
        "raw_dialogue",
        1,
    ),
    ("When is Melanie's daughter's birthday?", "historical", 2),
    ("When is Caroline's youth center putting on a talent show?", "historical", 2),
    ("How long ago was Caroline's 18th birthday?", "historical", 2),
    ("How long has Melanie been practicing art?", "historical", 2),
    ("What happened before and after the trip?", "change_detection", 2),
    ("Who looks after the children?", "general_fact", 2),
    ("Would she still do it if she moved?", "general_fact", 2),
    ("Would she be interested in going to a theme park?", "general_fact", 2),
    # Plain "did it happen" questions go to the event layer (plan status and outcomes).
    ("Did James visit Vancouver?", "plan_outcome", 2),
    ("Has Caroline adopted a child?", "plan_outcome", 2),
    ("Was the demo of John's game released?", "plan_outcome", 2),
    # ...but only at the start: these are not yes/no outcome questions.
    ("When did James visit Vancouver?", "historical", 2),
    ("What was the name of the dog James adopted?", "general_fact", 2),
]


@pytest.mark.parametrize("question, expected_type, expected_layer", tests)
def test_route_question(question, expected_type, expected_layer):
    result = route_question(question)

    assert result.query_type == expected_type
    assert result.target_layer == expected_layer


@pytest.mark.parametrize(
    "question, expected_reference",
    [
        ("What did Melanie paint in July?", "July"),
        ("What did Melanie paint in July 2023?", "July 2023"),
        ("What did Melanie do after the road trip?", "after the road trip"),
        ("Where did Melanie live before she moved?", "before she moved"),
    ],
)
def test_historical_time_reference(question, expected_reference):
    result = route_question(question)

    assert result.query_type == "historical"
    assert result.time_reference == expected_reference
