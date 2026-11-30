"""Tests for the additions to evaluate.SYSTEMS and generate_answers.py (no LLM, no Ollama).
Run from flat_rag_baseline/:  python -m pytest test_generate_answers.py"""
import hashlib
import random
import zlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from evaluate import SYSTEMS, load_questions
from generate_answers import (build_context, build_prompt, context_for, filter_questions, filter_tag,
                              parse_question_ids)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "locomo10.json"
TURNS = HERE / "data" / "locomo_turns_all.csv"
TFIDF = HERE / "results" / "flat_store_tfidf" / "info.json"
EVENTS = HERE.parent / "ingestion" / "out" / "conv-26_events_corrected.json"
needs_tfidf = pytest.mark.skipif(not (TFIDF.exists() and TURNS.exists()), reason="no TF-IDF store / turn table")
needs_events = pytest.mark.skipif(not EVENTS.exists(), reason="no conv-26 Layer 2 events")

# sha256 of all 199 conv-26 flat_tfidf prompts (k=10, joined by NUL), computed with generate_answers.py
# as of commit ad629ad, before graph systems / --category / --question-ids were added.
FLAT_TFIDF_CONV26_PROMPTS_SHA256 = "dd89ad1742a8001526a1cf86db47eb47980056f26fb790d2d22d3e05a9f23ddb"


def _prompts(system: str, qs: pd.DataFrame, turns: pd.DataFrame, k: int = 10) -> list[str]:
    retrieve = SYSTEMS[system]()
    out = []
    for q in qs.itertuples():
        rng = random.Random(zlib.crc32(f"{q.conversation_id}:{q.qa_index}".encode()))
        ids = retrieve(q.question, q.conversation_id, k)
        out.append(build_prompt(q, context_for(retrieve, turns, q, ids, k), rng)[0])
    return out


# ------------------------------------------------- flat_tfidf is unchanged
def test_prompt_string_unchanged():
    """The exact prompt text for a fixed context (temporal and plain)."""
    q = SimpleNamespace(question="When did Melanie go camping?", category="temporal", answer="June 2023")
    context = 'DATE: 1:14 pm on 25 May, 2023\nCONVERSATION:\nMelanie said, "Thinking about going camping next month."'
    prompt, options = build_prompt(q, context, random.Random(0))
    assert options is None
    assert prompt == (
        "Below are parts of a conversation between two people. The date of each part is written above it.\n\n"
        'DATE: 1:14 pm on 25 May, 2023\nCONVERSATION:\nMelanie said, "Thinking about going camping next month."'
        "\n\nBased on the above context, write an answer in the form of a short phrase for the following question. "
        "Answer with exact words from the context whenever possible.\n\n"
        "Question: When did Melanie go camping? Use DATE of CONVERSATION to answer with an approximate date. "
        "Short answer:")


@needs_tfidf
def test_flat_tfidf_prompts_unchanged_on_conv26():
    qs = load_questions(DATA, conversations=["conv-26"])
    prompts = _prompts("flat_tfidf", qs, pd.read_csv(TURNS))
    h = hashlib.sha256()
    for p in prompts:
        h.update(p.encode("utf-8"))
        h.update(b"\0")
    assert len(prompts) == 199
    assert h.hexdigest() == FLAT_TFIDF_CONV26_PROMPTS_SHA256


@needs_tfidf
def test_flat_tfidf_context_is_build_context():
    turns = pd.read_csv(TURNS)
    retrieve = SYSTEMS["flat_tfidf"]()
    assert not hasattr(retrieve, "event_context")
    q = load_questions(DATA, conversations=["conv-26"]).iloc[0]
    q = SimpleNamespace(**q.to_dict())
    ids = retrieve(q.question, q.conversation_id, 10)
    assert context_for(retrieve, turns, q, ids, 10) == build_context(turns, q.conversation_id, ids)


def test_existing_systems_still_registered():
    assert {"flat_tfidf", "flat_openai"} <= set(SYSTEMS)
    assert {"graph", "graph_hybrid", "graph_noplan", "graph_hybrid_ev", "graph_hybrid_ev_noplan"} <= set(SYSTEMS)


# ------------------------------------------- flat_tfidf_gd (gold-style session dates)
def test_gold_style_session_date():
    from generate_answers import gold_style_session_date
    assert gold_style_session_date("1:56 pm on 8 May, 2023") == "8 May 2023"
    assert gold_style_session_date("10:37 am on 27 June, 2023") == "27 June 2023"


def test_build_context_gold_dates_change_only_the_date_lines():
    turns = pd.DataFrame([
        {"conversation_id": "c", "dialogue_id": "D1:1", "session": 1, "turn_in_session": 1, "speaker": "Ann",
         "text": "Hi", "session_timestamp_raw": "1:56 pm on 8 May, 2023", "image_caption": None},
        {"conversation_id": "c", "dialogue_id": "D2:1", "session": 2, "turn_in_session": 1, "speaker": "Bob",
         "text": "Look", "session_timestamp_raw": "1:14 pm on 25 May, 2023", "image_caption": "a dog"},
    ])
    raw = build_context(turns, "c", ["D2:1", "D1:1"])
    gold = build_context(turns, "c", ["D2:1", "D1:1"], date_style="gold")
    assert raw == build_context(turns, "c", ["D2:1", "D1:1"], date_style="raw")
    assert gold == (raw.replace("1:56 pm on 8 May, 2023", "8 May 2023")
                       .replace("1:14 pm on 25 May, 2023", "25 May 2023"))
    with pytest.raises(ValueError):
        build_context(turns, "c", ["D1:1"], date_style="iso")
    # "none" drops every DATE line, undated_sessions only the listed sessions; turns are untouched
    assert build_context(turns, "c", ["D2:1", "D1:1"], date_style="none") == (
        raw.replace("DATE: 1:56 pm on 8 May, 2023\n", "").replace("DATE: 1:14 pm on 25 May, 2023\n", ""))
    assert build_context(turns, "c", ["D2:1", "D1:1"], undated_sessions={2}) == (
        raw.replace("DATE: 1:14 pm on 25 May, 2023\n", ""))


@needs_tfidf
@needs_events
def test_ev3_turn_date_variants():
    """ev3_nd: no DATE lines; ev3_ndr: DATE lines only for sessions not fully covered by resolved events.
    Retrieval and event lines are ev3's."""
    turns = pd.read_csv(TURNS)
    qs = load_questions(DATA, conversations=["conv-26"])
    ev3, nd, ndr = (SYSTEMS[n]() for n in ("graph_hybrid_ev3", "graph_hybrid_ev3_nd", "graph_hybrid_ev3_ndr"))
    q0 = SimpleNamespace(**qs.iloc[0].to_dict())   # LGBTQ support group: all turns from a "yesterday" event
    q1 = SimpleNamespace(**qs.iloc[1].to_dict())   # sunrise painting: some turns from events with no resolved date
    for q in (q0, q1):
        ids = ev3(q.question, q.conversation_id, 10)
        assert nd(q.question, q.conversation_id, 10) == ids == ndr(q.question, q.conversation_id, 10)
        base = context_for(ev3, turns, q, ids, 10)
        assert "DATE:" in base
        assert "DATE:" not in context_for(nd, turns, q, ids, 10)
        assert context_for(nd, turns, q, ids, 10).split("EVENTS")[1] == base.split("EVENTS")[1]
    assert "DATE:" not in context_for(ndr, turns, q0, ev3(q0.question, "conv-26", 10), 10)
    q1_ndr = context_for(ndr, turns, q1, ev3(q1.question, "conv-26", 10), 10)
    assert "DATE: 1:56 pm on 8 May, 2023" not in q1_ndr and "DATE: 2:24 pm on 14 August, 2023" in q1_ndr


@needs_tfidf
@needs_events
def test_ev3_nd_emb_is_ev2_emb_retrieval_with_ev3_nd_context():
    """ev3_nd_emb: turns and events of ev2_emb (embedding match), event lines written as ev3's, no DATE lines."""
    from graph_systems import EventDateOnlyNoTurnDates, EventDateOnlySystem, with_events

    turns = pd.read_csv(TURNS)
    qs = filter_questions(load_questions(DATA, conversations=["conv-26"]), "temporal").head(5)
    emb, nd_emb = SYSTEMS["graph_hybrid_ev2_emb"](), SYSTEMS["graph_hybrid_ev3_nd_emb"]()
    ev3_lines = EventDateOnlySystem(use_plan_status=True, graph=emb.graph)   # ev3 event lines on the emb graph
    assert type(nd_emb) is EventDateOnlyNoTurnDates and type(nd_emb.graph) is type(emb.graph)
    assert nd_emb.use_plan_status and nd_emb.session_date_style == "none"
    for q in (SimpleNamespace(**r._asdict()) for r in qs.itertuples()):
        ids = nd_emb(q.question, q.conversation_id, 10)
        assert ids == emb(q.question, q.conversation_id, 10)
        got = [(e["event_id"], [o["event_id"] for o in os]) for e, os in
               nd_emb.retrieved_events(q.question, q.conversation_id, 10)]
        assert got == [(e["event_id"], [o["event_id"] for o in os]) for e, os in
                       emb.retrieved_events(q.question, q.conversation_id, 10)]
        context = context_for(nd_emb, turns, q, ids, 10)
        assert "DATE:" not in context and " said: " not in context
        events = nd_emb.event_context(q.question, q.conversation_id, 10)
        assert context == with_events(build_context(turns, q.conversation_id, ids, date_style="none"), events)
        assert events == ev3_lines.event_context(q.question, q.conversation_id, 10)


@needs_tfidf
def test_flat_tfidf_gd_same_turns_gold_dates():
    turns = pd.read_csv(TURNS)
    flat, gd = SYSTEMS["flat_tfidf"](), SYSTEMS["flat_tfidf_gd"]()
    q = SimpleNamespace(**load_questions(DATA, conversations=["conv-26"]).iloc[0].to_dict())
    ids = flat(q.question, q.conversation_id, 10)
    assert gd(q.question, q.conversation_id, 10) == ids
    context = context_for(gd, turns, q, ids, 10)
    assert context == build_context(turns, q.conversation_id, ids, date_style="gold")
    assert "DATE: 8 May 2023" in context and " pm on " not in context


# ------------------------------------------------------- graph systems
@needs_tfidf
@needs_events
def test_turn_systems_return_dialogue_ids_only():
    qs = load_questions(DATA, conversations=["conv-26"]).head(20)
    for name in ("graph", "graph_hybrid", "graph_noplan"):
        retrieve = SYSTEMS[name]()
        assert not hasattr(retrieve, "event_context")
        for q in qs.itertuples():
            ids = retrieve(q.question, q.conversation_id, 10)
            assert len(ids) <= 10 and all(d.startswith("D") for d in ids)


@needs_tfidf
@needs_events
def test_event_systems_use_the_same_turns_as_their_turn_systems():
    qs = filter_questions(load_questions(DATA, conversations=["conv-26"]), "temporal")
    pairs = [("graph_hybrid_ev", "graph_hybrid"), ("graph_hybrid_ev_noplan", "graph_noplan")]
    for ev_name, turn_name in pairs:
        ev, turn = SYSTEMS[ev_name](), SYSTEMS[turn_name]()
        for q in qs.itertuples():
            assert ev(q.question, q.conversation_id, 10) == turn(q.question, q.conversation_id, 10)


@needs_tfidf
@needs_events
def test_event_context_adds_events_after_the_same_prompt():
    turns = pd.read_csv(TURNS)
    q = next(load_questions(DATA, conversations=["conv-26"]).query("qa_index == 6").itertuples())  # camping plan
    ev, flat = SYSTEMS["graph_hybrid_ev"](), SYSTEMS["graph_hybrid"]()
    ids = ev(q.question, q.conversation_id, 10)
    with_ev = build_prompt(q, context_for(ev, turns, q, ids, 10), random.Random(0))[0]
    without = build_prompt(q, context_for(flat, turns, q, ids, 10), random.Random(0))[0]
    events = ev.event_context(q.question, q.conversation_id, 10)
    assert events.startswith("EVENTS")
    assert with_ev == without.replace("\n\nBased on the above context", "\n\n" + events + "\n\nBased on the above context")
    assert "status: planned" in events and "date: 2023-06" in events
    assert "OutcomeOf [conv-26_s2_e2]" in events  # camping plan (s2) -> camping trip (s4)


@needs_tfidf
@needs_events
def test_event_context_noplan_hides_status_and_links():
    q = next(load_questions(DATA, conversations=["conv-26"]).query("qa_index == 6").itertuples())
    events = SYSTEMS["graph_hybrid_ev_noplan"]().event_context(q.question, q.conversation_id, 10)
    assert events and "date: 2023-06" in events
    assert "status:" not in events and "OutcomeOf" not in events


# ------------------------------------------------- question filters
QS = pd.DataFrame([
    {"conversation_id": "conv-26", "qa_index": 0, "category": "temporal"},
    {"conversation_id": "conv-26", "qa_index": 1, "category": "single-hop"},
    {"conversation_id": "conv-30", "qa_index": 0, "category": "temporal"},
])


def test_no_filter_keeps_everything():
    assert filter_questions(QS).equals(QS)
    assert filter_tag() == ""


def test_category_filter():
    assert list(filter_questions(QS, "temporal").qa_index) == [0, 0]
    assert filter_tag("temporal") == "_temporal"


def test_question_id_filter():
    assert parse_question_ids(["conv-26:1", "conv-30:0,conv-26:0"]) == {("conv-26", 1), ("conv-30", 0), ("conv-26", 0)}
    kept = filter_questions(QS, question_ids=["conv-26:1"])
    assert list(zip(kept.conversation_id, kept.qa_index)) == [("conv-26", 1)]
    assert filter_questions(QS, "temporal", ["conv-26:1"]).empty
    assert filter_tag(None, ["conv-26:1"]) == "_qconv-26.1"
    many = [f"conv-26:{i}" for i in range(6)]
    assert filter_tag(None, many) == filter_tag(None, list(reversed(many)))  # order doesn't change the file name


@pytest.mark.parametrize("bad", ["conv-26", "conv-26:x", ":3"])
def test_bad_question_id_rejected(bad):
    with pytest.raises(ValueError):
        parse_question_ids([bad])
