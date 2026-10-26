from question_router import route_question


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
]


for question, expected_type, expected_layer in tests:
    result = route_question(question)

    assert result.query_type == expected_type
    assert result.target_layer == expected_layer

    print(f"Question: {question}")
    print(f"Type: {result.query_type}")
    print(f"Layer: {result.target_layer}")
    print(f"Strategy: {result.retrieval_strategy}")
    print(f"Time: {result.time_reference}")
    print()


print("All router tests passed.")
