"""Tests for the date_match / session_date_copy columns in answer_scoring.py.
Run from flat_rag_baseline/:  python -m pytest test_date_metrics.py"""
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from answer_scoring import (date_match, date_spans, date_summary, evidence_days, gold_date, normalize_dates, score,
                            session_date_copy)
from evaluate import load_questions

DATA = Path(__file__).resolve().parent / "data" / "locomo10.json"
SAID = date(2023, 5, 25)


# -------------------------------------------------------- normalizing
@pytest.mark.parametrize("text", [
    "7 May 2023", "7 May, 2023", "May 7, 2023", "May 7th 2023", "2023-05-07", "7th of May 2023",
    "1:56 pm on 7 May, 2023", "Sunday, May 7, 2023", "7May,2023", "7 may 2023.",
])
def test_day_formats(text):
    assert date_spans(text) == [(date(2023, 5, 7), date(2023, 5, 7))]


def test_month_and_year_formats():
    may = (date(2023, 5, 1), date(2023, 5, 31))
    assert date_spans("May 2023") == date_spans("May, 2023") == date_spans("2023-05") == [may]
    assert date_spans("in 2022") == [(date(2022, 1, 1), date(2022, 12, 31))]


def test_normalize_dates():
    assert normalize_dates("The weekend after 17June, 2023.") == "the weekend after 17 june 2023."
    assert normalize_dates("November 5-6, 2022") == "5 november 2022 to 6 november 2022"


def test_may_the_verb_is_not_a_date():
    assert date_spans("She may go camping") == []


# ---------------------------------------------------------- gold dates
@pytest.mark.parametrize("gold,expected", [
    ("The sunday before 25 May 2023", (date(2023, 5, 21), date(2023, 5, 21))),
    ("The week before 9 June 2023", (date(2023, 6, 2), date(2023, 6, 8))),
    ("two weekends before 17 July 2023", (date(2023, 7, 8), date(2023, 7, 9))),
    ("The week of 23 August 2023", (date(2023, 8, 21), date(2023, 8, 27))),
    ("a week before 24 August,2023", (date(2023, 8, 17), date(2023, 8, 23))),
    ("13 August", (date(2023, 8, 13), date(2023, 8, 13))),   # year from the evidence session
    ("10 years ago", (date(2013, 1, 1), date(2013, 12, 31))),
    ("Since 2016", (date(2016, 1, 1), date(2016, 12, 31))),
    ("between 26 March and 20 April 2023", (date(2023, 3, 26), date(2023, 4, 20))),
    ("November 5-6, 2022", (date(2022, 11, 5), date(2022, 11, 6))),
])
def test_gold_date(gold, expected):
    assert gold_date(gold, SAID) == expected


@pytest.mark.parametrize("gold", ["Seattle", "four months", "painting", ""])
def test_gold_without_date_is_none(gold):
    assert gold_date(gold, SAID) is None
    assert date_match("7 May 2023", gold, SAID) is None
    assert session_date_copy("25 May 2023", gold, [SAID], SAID) is None


def test_every_dated_gold_matches_itself():
    qs = load_questions(DATA)
    dated = 0
    for r in qs[qs.category == "temporal"].itertuples():
        days = evidence_days(r.conversation_id, r.evidence, DATA)
        said = days[0] if days else None
        if gold_date(r.answer, said) is not None:
            dated += 1
            assert date_match(r.answer, r.answer, said), r.answer
    assert dated >= 250  # 261 of 321 when written; the rest are durations, places, names


def test_all_conv26_temporal_golds_have_a_date():
    qs = load_questions(DATA, conversations=["conv-26"])
    t = qs[qs.category == "temporal"]
    assert len(t) == 37
    assert all(gold_date(r.answer, evidence_days(r.conversation_id, r.evidence, DATA)[0]) for r in t.itertuples())


# ------------------------------------------------------------ date_match
@pytest.mark.parametrize("pred,gold,expected", [
    ("7 May 2023", "7 May 2023", True),
    ("On May 7, 2023.", "7 May 2023", True),
    ("8 May 2023", "7 May 2023", False),
    ("May 2023", "7 May 2023", False),          # coarser than a day gold
    ("7 May 2023", "May 2023", True),           # month gold: any day in it
    ("May, 2023", "May 2023", True),
    ("2023", "May 2023", False),
    ("June 2022", "2022", True),                # year gold: anything in that year
    ("21 May 2023", "The sunday before 25 May 2023", True),
    ("the Sunday before 25 May 2023", "The sunday before 25 May 2023", True),
    ("25 May 2023", "The sunday before 25 May 2023", False),
    ("June 5, 2023", "The week before 9 June 2023", True),
    ("June 2023", "The week before 9 June 2023", False),
    ("Not mentioned", "7 May 2023", False),
    ("", "7 May 2023", False),
])
def test_date_match(pred, gold, expected):
    assert date_match(pred, gold, SAID) is expected


# ----------------------------------------------------- session_date_copy
def test_session_date_copy():
    s = [date(2023, 5, 8)]
    assert session_date_copy("1:56 pm on 8 May, 2023", "7 May 2023", s) is True
    assert session_date_copy("7 May 2023", "7 May 2023", s) is False
    assert session_date_copy("May 2023", "7 May 2023", s) is False     # a month is not a copied day
    assert session_date_copy("8 May 2023", "May 2023", s) is False     # the session day is inside the gold
    assert session_date_copy("8 May 2023", "7 May 2023", []) is None


def test_relative_answer_is_not_a_session_copy():
    s = [date(2023, 5, 25)]
    assert session_date_copy("The sunday before 25 May 2023", "The sunday before 25 May 2023", s) is False
    assert session_date_copy("25 May 2023", "The sunday before 25 May 2023", s) is True


def test_evidence_days():
    assert evidence_days("conv-26", ["D2:7", "D4:6"], DATA) == [date(2023, 5, 25), date(2023, 6, 27)]
    assert evidence_days("conv-26", [], DATA) == []
    assert evidence_days("no-such-conv", ["D1:1"], DATA) == []


# ------------------------------------------------- columns in score()
def test_score_adds_columns_and_keeps_f1_bleu():
    qs = load_questions(DATA, conversations=["conv-26"])
    preds = pd.DataFrame([
        {"conversation_id": "conv-26", "qa_index": 0, "prediction": "1:56 pm on 8 May, 2023"},  # gold 7 May 2023
        {"conversation_id": "conv-26", "qa_index": 6, "prediction": "June 2023"},              # gold June 2023
        {"conversation_id": "conv-26", "qa_index": 2, "prediction": "Psychology, counseling"},  # multi-hop
    ])
    scored = score(preds, qs)
    assert list(scored.columns[-2:]) == ["date_match", "session_date_copy"]
    r0, r6, r2 = (scored.set_index("qa_index").loc[i] for i in (0, 6, 2))
    assert r0.date_match is False and r0.session_date_copy is True
    assert r6.date_match is True and r6.session_date_copy is False
    assert r2.date_match is None and r2.session_date_copy is None
    assert r0.f1 == pytest.approx(0.444, abs=1e-3)  # same F1 as before the new columns
    s = date_summary(scored)
    assert s.loc["temporal", "questions"] == 37 and s.loc["temporal", "gold_dated"] == 37
    assert s.loc["temporal", "date_match"] == 1 and s.loc["temporal", "session_date_copy"] == 1


def test_score_without_evidence_column():
    """Callers that pass their own questions (like test_answer_scoring.py) still work; copy needs evidence."""
    qs = pd.DataFrame([{"conversation_id": "c1", "qa_index": 0, "category": "temporal", "question": "Q?",
                        "answer": "May 2023"}])
    scored = score(pd.DataFrame([{"conversation_id": "c1", "qa_index": 0, "prediction": "7 May 2023"}]), qs)
    assert scored.date_match.iloc[0] is True and scored.session_date_copy.iloc[0] is None
