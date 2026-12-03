"""Tests for graph_systems.gold_style_date and the ev2 systems (no LLM, no Ollama).
Run from flat_rag_baseline/:  python -m pytest test_graph_systems.py"""
import random
import re
from pathlib import Path

import pandas as pd
import pytest

from evaluate import SYSTEMS, load_questions
from generate_answers import build_prompt, context_for, filter_questions
from graph_systems import EventDateOnlySystem, GoldDateEventSystem, gold_style_date, is_resolved_date

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "locomo10.json"
TURNS = HERE / "data" / "locomo_turns_all.csv"
TFIDF = HERE / "results" / "flat_store_tfidf" / "info.json"
EVENTS = HERE.parent / "ingestion" / "out" / "conv-26_events_corrected.json"
needs_data = pytest.mark.skipif(not (TFIDF.exists() and TURNS.exists() and EVENTS.exists()),
                                reason="no TF-IDF store / turn table / conv-26 events")
ISO = re.compile(r"\b\d{4}-\d{2}(-\d{2})?\b")


# ------------------------------------------------- gold_style_date
@pytest.mark.parametrize("value, expected", [
    ("2023-05-07", "7 May 2023"),
    ("2023-10-20", "20 October 2023"),
    ("2023-06-19/2023-06-25", "the week of 19 June 2023"),         # Monday-Sunday
    ("2023-06-26/2023-07-02", "the week of 26 June 2023"),         # week across a month end
    ("2023-06-24/2023-06-25", "the weekend of 24 June 2023"),      # Saturday-Sunday
    ("2023-10-14/2023-10-15", "the weekend of 14 October 2023"),
    ("2023-06-16/2023-06-22", "16-22 June 2023"),                  # 7 days, not from a Monday
    ("2023-06-28/2023-07-02", "28 June-2 July 2023"),
    ("2022-12-28/2023-01-03", "28 December 2022-3 January 2023"),
    ("2023-06-23/2023-06-24", "23-24 June 2023"),                  # 2 days, not a weekend
    ("2023-06-07/2023-06-07", "7 June 2023"),
    ("2023-06", "June 2023"),
    ("2023-06/2023-08", "June-August 2023"),
    ("2022-12/2023-02", "December 2022-February 2023"),
    ("2023-06/2023-06", "June 2023"),
    ("2022", "2022"),
    ("2021/2023", "2021-2023"),
    (" 2023-05-07 ", "7 May 2023"),
])
def test_gold_style_date(value, expected):
    assert gold_style_date(value) == expected


@pytest.mark.parametrize("value", [None, "null", "", "unresolved", "2023-13", "2023-02-30", "2023-06-25/2023-06-19",
                                   "2023-06/2023-06-19", "2023/2023/2023", "last week"])
def test_gold_style_date_leaves_other_values_alone(value):
    assert gold_style_date(value) == value


def test_gold_style_date_matches_locomo_gold_tokens():
    """The written dates share every token with LoCoMo-style gold answers (what F1 counts)."""
    from answer_scoring import f1_score
    assert f1_score(gold_style_date("2023-05-07"), "7 May 2023") == 1.0
    assert f1_score(gold_style_date("2023-06"), "June 2023") == 1.0
    assert f1_score("2023-05-07", "7 May 2023") == 0.0  # why graph_hybrid_ev scored so low


def test_display_rewrites_only_dates():
    ev = {"event_id": "x", "name": "camping", "status": "planned", "date_resolved": "2023-06",
          "date_wording": "next month", "session_date": "2023-05-25", "people": ["Melanie"], "evidence": ["D2:7"]}
    out = GoldDateEventSystem._display(None, ev)
    assert out == {**ev, "date_resolved": "June 2023", "session_date": "25 May 2023"}
    assert ev["date_resolved"] == "2023-06"  # input not changed
    assert GoldDateEventSystem._display(None, {"event_id": "y", "date_resolved": None}) == {"event_id": "y",
                                                                                            "date_resolved": None}


# ------------------------------------------------- ev2 systems on conv-26
def test_ev2_systems_registered():
    for name in ("graph_hybrid_ev", "graph_hybrid_ev_noplan", "graph_hybrid_ev2", "graph_hybrid_ev2_noplan"):
        assert name in SYSTEMS


@needs_data
def test_ev2_is_ev_with_only_dates_rewritten():
    """Same turns, same event lines; the only difference is ISO dates -> gold-style dates."""
    qs = filter_questions(load_questions(DATA, conversations=["conv-26"]), "temporal")
    for old, new in [("graph_hybrid_ev", "graph_hybrid_ev2"), ("graph_hybrid_ev_noplan", "graph_hybrid_ev2_noplan")]:
        ev, ev2 = SYSTEMS[old](), SYSTEMS[new]()
        for q in qs.itertuples():
            assert ev(q.question, q.conversation_id, 10) == ev2(q.question, q.conversation_id, 10)
            a = ev.event_context(q.question, q.conversation_id, 10)
            b = ev2.event_context(q.question, q.conversation_id, 10)
            assert a.count("\n") == b.count("\n")
            assert not ISO.search(b.split("\n", 1)[-1]), b
            rewritten = re.sub(r"(?<=date: )[^ |\n(]+|(?<=said: )[^ |\n]+", lambda m: gold_style_date(m[0]), a)
            assert rewritten == b


@needs_data
def test_ev2_prompt_text_identical_outside_event_dates():
    turns = pd.read_csv(TURNS)
    q = next(load_questions(DATA, conversations=["conv-26"]).query("qa_index == 6").itertuples())  # camping plan
    ev, ev2 = SYSTEMS["graph_hybrid_ev"](), SYSTEMS["graph_hybrid_ev2"]()
    ids = ev(q.question, q.conversation_id, 10)
    p1 = build_prompt(q, context_for(ev, turns, q, ids, 10), random.Random(0))[0]
    p2 = build_prompt(q, context_for(ev2, turns, q, ids, 10), random.Random(0))[0]
    e1, e2 = ev.event_context(q.question, q.conversation_id, 10), ev2.event_context(q.question, q.conversation_id, 10)
    assert p2 == p1.replace(e1, e2)
    assert "status: planned" in e2 and "date: June 2023" in e2 and "said: 25 May 2023" in e2
    assert "OutcomeOf [conv-26_s2_e2]" in e2


# ------------------------------------------------- ev3: event date only
def _fields_without_dates(line: str) -> list[str]:
    """An event line's ' | ' fields with the session-date field dropped and the date value blanked (wording kept)."""
    out = []
    for f in line.split(" | "):
        if f.startswith(("said: ", "mentioned in the session of ")):
            continue
        out.append(re.sub(r"^date: .*?(?= \(\"|$)", "date: D", f))
    return out


@pytest.mark.parametrize("value, expected", [
    ("2023-06-19/2023-06-25", "the week of 19-25 June 2023"),
    ("2023-06-26/2023-07-02", "the week of 26 June-2 July 2023"),
    ("2023-06-24/2023-06-25", "the weekend of 24 June 2023"),      # everything else as in ev2
    ("2023-05-07", "7 May 2023"),
    ("2023-06", "June 2023"),
    ("2022", "2022"),
])
def test_gold_style_date_week_range(value, expected):
    assert gold_style_date(value, week_range=True) == expected


def test_week_range_wording_is_what_date_match_reads_as_the_week():
    from datetime import date
    from answer_scoring import date_match
    gold, said = "The week before 27 June 2023", date(2023, 6, 27)
    assert date_match(gold_style_date("2023-06-19/2023-06-25", week_range=True), gold, said)
    assert not date_match(gold_style_date("2023-06-19/2023-06-25"), gold, said)  # ev2's wording


@pytest.mark.parametrize("value, resolved", [("2023-05-07", True), ("2023-06", True), ("2022", True),
                                             ("2023-06-19/2023-06-25", True), ("2023-06/2023-08", True),
                                             (None, False), ("null", False), ("", False), ("as a kid", False)])
def test_is_resolved_date(value, resolved):
    assert is_resolved_date(value) is resolved


def test_ev3_display_drops_session_date_only_when_event_is_dated():
    ev = {"event_id": "x", "name": "camping", "date_resolved": "2023-06-19/2023-06-25", "session_date": "2023-06-27"}
    assert EventDateOnlySystem._display(None, ev) == {**ev, "date_resolved": "the week of 19-25 June 2023",
                                                      "session_date": None}
    undated = {"event_id": "y", "name": "book", "date_resolved": None, "date_wording": "as a kid",
               "session_date": "2023-07-06"}
    assert EventDateOnlySystem._display(None, undated)["session_date"] == "6 July 2023"
    assert EventDateOnlySystem._display(None, {**undated, "date_resolved": "null"})["session_date"] == "6 July 2023"


@needs_data
def test_ev3_same_turns_and_events_only_event_dates():
    qs = filter_questions(load_questions(DATA, conversations=["conv-26"]), "temporal")
    for old, new in [("graph_hybrid_ev2", "graph_hybrid_ev3"), ("graph_hybrid_ev2_noplan", "graph_hybrid_ev3_noplan")]:
        ev2, ev3 = SYSTEMS[old](), SYSTEMS[new]()
        for q in qs.itertuples():
            assert ev2(q.question, q.conversation_id, 10) == ev3(q.question, q.conversation_id, 10)
            a = ev2.event_context(q.question, q.conversation_id, 10).splitlines()
            b = ev3.event_context(q.question, q.conversation_id, 10).splitlines()
            assert len(a) == len(b)
            for la, lb in zip(a[1:], b[1:], strict=False):
                assert "said:" not in lb and not ISO.search(lb), lb
                assert ("date: " in lb and "unresolved" not in lb) != ("mentioned in the session of" in lb), lb
                assert _fields_without_dates(la) == _fields_without_dates(lb)


@needs_data
def test_ev3_prompt_text_identical_outside_event_block():
    turns = pd.read_csv(TURNS)
    q = next(load_questions(DATA, conversations=["conv-26"]).query("qa_index == 6").itertuples())
    ev, ev3 = SYSTEMS["graph_hybrid_ev"](), SYSTEMS["graph_hybrid_ev3"]()
    ids = ev(q.question, q.conversation_id, 10)
    p1 = build_prompt(q, context_for(ev, turns, q, ids, 10), random.Random(0))[0]
    p3 = build_prompt(q, context_for(ev3, turns, q, ids, 10), random.Random(0))[0]
    e1, e3 = ev.event_context(q.question, q.conversation_id, 10), ev3.event_context(q.question, q.conversation_id, 10)
    assert p3 == p1.replace(e1, e3)
    assert "date: June 2023 (\"next month\") | people:" in e3
    assert "date: the week of 19-25 June 2023" in e3 and "OutcomeOf [conv-26_s2_e2]" in e3
