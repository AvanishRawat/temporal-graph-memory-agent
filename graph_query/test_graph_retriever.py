"""pytest graph_query/  (conv-26 only; reads repo files, no model calls, no Neo4j)

Camping in conv-26: plan D2:7 (s2, "next month") -> outcome D4:6 / D4:8 (s4, 2023-06-19/2023-06-25);
second trip D9:1 (s9, 2023-07-08/2023-07-09).
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_query.graph_retriever import (  # noqa: E402
    TFIDF_STORE, GraphRetriever, SYSTEMS, plan_question, question_dates,
)

CONV = "conv-26"
CAMPING = {"D2:7", "D4:6", "D4:8"}
QUESTIONS = [
    "When did Melanie go camping?",
    "When is Melanie planning on going camping?",
    "Did Melanie actually go camping, or was it only planned?",
    "When did Caroline go to the LGBTQ support group?",
    "What did Caroline research?",  # no event name matches -> graph returns nothing
    "When did Caroline attend a pride parade in August?",
]
needs_tfidf = pytest.mark.skipif(not (TFIDF_STORE / "info.json").exists(), reason="flat TF-IDF store not built")


@pytest.fixture(scope="module")
def graph():
    """One GraphRetriever shared by the tests in this module."""
    return GraphRetriever()


@pytest.mark.parametrize("question", ["When did Melanie go camping?",
                                      "Did Melanie actually go camping, or was it only planned?"])
def test_camping_question_returns_plan_and_outcome_near_top(graph, question):
    assert CAMPING <= set(graph(question, CONV, 10)[:5])


def test_did_it_happen_puts_outcome_before_plan(graph):
    got = graph("Did Melanie actually go camping, or was it only planned?", CONV, 10)
    assert got.index("D4:6") < got.index("D2:7")
    got = graph("When is Melanie planning on going camping?", CONV, 10)
    assert got[0] == "D2:7"


@pytest.mark.parametrize("k", [1, 3, 10])
@pytest.mark.parametrize("question", QUESTIONS)
def test_results_are_unique_dialogue_ids_at_most_k(graph, question, k):
    got = graph(question, CONV, k)
    assert len(got) <= k
    assert len(got) == len(set(got))
    assert all(re.fullmatch(r"D\d+:\d+", d) for d in got)


def test_month_in_question_ranks_date_matching_event_first(graph):
    assert graph("When did Melanie go camping in July?", CONV, 10)[0] == "D9:1"
    assert graph("When did Caroline attend a pride parade in August?", CONV, 10)[0] == "D11:4"
    no_dates = GraphRetriever(use_dates=False)
    assert no_dates("When did Melanie go camping in July?", CONV, 10)[0] != "D9:1"


def test_noplan_ablation_drops_outcome_first_ordering():
    got = GraphRetriever(use_plan_status=False)("Did Melanie actually go camping, or was it only planned?", CONV, 10)
    assert got.index("D2:7") < got.index("D4:6")  # plain rank order: the s2 plan comes first


def test_question_parsing():
    assert question_dates("When did Melanie go camping in June?", [2023]) == ["2023-06"]
    assert question_dates("What painting did Melanie show to Caroline on October 13, 2023?", [2023]) == ["2023-10-13"]
    assert question_dates("What setback did Melanie face in October 2023?", [2023]) == ["2023-10"]
    assert question_dates("When did Melanie paint a sunrise in 2022?", [2023]) == ["2022"]
    assert question_dates("What may Caroline do next?", [2023]) == []
    assert plan_question("When is Melanie planning on going camping?") == "plan"
    assert plan_question("Did Melanie actually go camping, or was it only planned?") == "happen"
    assert plan_question("What happened to Melanie's son on their road trip?") is None


def test_unknown_conversation_raises_clear_error(graph):
    with pytest.raises(FileNotFoundError, match="no Layer 2 events for conv-99"):
        graph("When did Melanie go camping?", "conv-99", 10)


@needs_tfidf
@pytest.mark.parametrize("system", ["graph_hybrid", "graph_nodates", "graph_noplan"])
def test_hybrid_systems_fill_to_k_without_duplicates(system):
    retrieve = SYSTEMS[system]()
    for question in QUESTIONS:
        got = retrieve(question, CONV, 10)
        assert len(got) == 10 and len(set(got)) == 10
    assert CAMPING <= set(retrieve("Did Melanie actually go camping, or was it only planned?", CONV, 10))
