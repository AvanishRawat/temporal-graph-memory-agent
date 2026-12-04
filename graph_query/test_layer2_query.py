"""pytest graph_query/  (conv-26 only; reads repo files, no model calls, no Neo4j)

Event ids checked against ingestion/out/conv-26_events_corrected.json and conv-26_outcome_links.csv:
    camping   plan conv-26_s2_e2 (s2, "next month") -> conv-26_s4_e3 (s4, 2023-06-19/2023-06-25)
    adoption  plan conv-26_s2_e3 (s2, undated)      -> s8_e3, s13_e1, s13_e2, s17_e1, s19_e1 (latest: s19_e1, 2023-10-20)
    pottery   plan conv-26_s5_e2 (s5)               -> conv-26_s8_e1 (s8, 2023-07-14) and conv-26_s12_e2
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_query import Layer2Memory  # noqa: E402

CONV = "conv-26"


@pytest.fixture(scope="module")
def mem():
    """Layer2Memory for CONV, shared by the tests in this module."""
    return Layer2Memory(CONV)


def ids(events):
    """The event_id of each event, in order."""
    return [e["event_id"] for e in events]


def test_camping_plan_links_to_session4_outcome(mem):
    result = mem.plan_outcomes("conv-26_s2_e2")
    assert result["plan"]["status"] == "planned"
    assert result["plan"]["session_id"] == "conv-26_s2"
    assert ids(result["outcomes"]) == ["conv-26_s4_e3"]
    assert result["outcomes"][0]["session_id"] == "conv-26_s4"
    assert result["current_stage"]["event_id"] == "conv-26_s4_e3"


def test_adoption_plan_has_several_outcomes_and_latest_is_current_stage(mem):
    result = mem.plan_outcomes("conv-26_s2_e3")
    outcome_ids = ids(result["outcomes"])
    assert set(outcome_ids) == {"conv-26_s8_e3", "conv-26_s13_e1", "conv-26_s13_e2", "conv-26_s17_e1", "conv-26_s19_e1"}
    assert outcome_ids[0] == "conv-26_s8_e3"
    assert result["current_stage"]["event_id"] == "conv-26_s19_e1"
    assert result["current_stage"]["date_resolved"] == "2023-10-20"


def test_pottery_plan_links_to_session8_outcome(mem):
    result = mem.plan_outcomes("conv-26_s5_e2")
    assert "conv-26_s8_e1" in ids(result["outcomes"])
    assert result["outcomes"][0]["event_id"] == "conv-26_s8_e1"  # earliest outcome
    assert "conv-26_s17_e2" not in ids(result["outcomes"])  # labeled n in the links CSV


def test_find_events_camping(mem):
    found = mem.find_events(text="camping")
    assert {"conv-26_s2_e2", "conv-26_s4_e3"} <= set(ids(found))
    assert all("camp" in e["name"].lower() for e in found)
    assert all(0 < e["score"] <= 1 for e in found)


def test_find_events_month_only_date_filter(mem):
    june = mem.find_events(text="camping", date_from="2023-06", date_to="2023-06")
    assert set(ids(june)) == {"conv-26_s2_e2", "conv-26_s4_e3"}  # "2023-06" and "2023-06-19/2023-06-25"
    assert "conv-26_s4_e3" in ids(mem.find_events(date_from="2023-06-20", date_to="2023-06-20", k=100))  # day inside range


def test_find_events_person_and_status(mem):
    planned = mem.find_events(text="camping", person="melanie", status="planned")
    assert ids(planned)[0] == "conv-26_s2_e2"
    assert all(e["status"] == "planned" for e in planned)


def test_evidence_turns_confirm_camping_plan(mem):
    turns = mem.evidence_turns("conv-26_s2_e2")
    assert [t["turn_id"] for t in turns] == ["D2:7"]
    assert turns[0]["speaker"] == "Melanie"
    assert "camping next month" in turns[0]["text"]
    assert turns[0]["session_date"] == "2023-05-25"


def test_open_plans(mem):
    open_ids = ids(mem.open_plans())
    assert "conv-26_s9_e4" in open_ids  # LGBTQ art show, no outcome
    assert "conv-26_s2_e2" not in open_ids and "conv-26_s2_e3" not in open_ids


def test_plan_states_file_closes_a_plan(mem, tmp_path):
    states = tmp_path / "plan_states.csv"
    states.write_text("plan_id,plan_name,plan_state,outcome_ids,evidence,reason\n"
                      "conv-26_s9_e4,LGBTQ art show,cancelled,,D9:3,test row\n", encoding="utf-8")
    with_states = Layer2Memory(CONV, plan_states_path=states)
    assert with_states.get_event("conv-26_s9_e4")["plan_state"] == "cancelled"
    assert "conv-26_s9_e4" not in ids(with_states.open_plans())


def test_use_dates_false_hides_dates():
    mem = Layer2Memory(CONV, use_dates=False)
    events = mem.find_events(text="camping") + mem.events_for_person("Melanie") + [mem.get_event("conv-26_s4_e3")]
    events += mem.plan_outcomes("conv-26_s2_e3")["outcomes"]
    assert events
    for e in events:
        assert e["date_wording"] is None and e["date_resolved"] is None and e["date_source"] is None
    # date filters are ignored rather than leaking dates
    assert ids(mem.find_events(text="camping", date_from="2023-06", date_to="2023-06")) == ids(mem.find_events(text="camping"))
    assert "next month" not in mem.format_context(events) and "2023-06-19" not in json.dumps(events)


def test_use_plan_status_false_hides_status_and_links():
    mem = Layer2Memory(CONV, use_plan_status=False)
    events = mem.find_events(text="camping") + [mem.get_event("conv-26_s2_e2")]
    for e in events:
        assert e["status"] is None and e["plan_state"] is None
    result = mem.plan_outcomes("conv-26_s2_e3")
    assert result["outcomes"] == [] and result["current_stage"] is None and result["plan_state"] is None
    assert mem.open_plans() == []
    assert "planned" not in mem.format_context(events)
    assert mem.get_event("conv-26_s2_e2")["date_resolved"] == "2023-06"  # dates untouched


def test_results_are_json_serializable(mem):
    json.dumps([mem.find_events(text="adoption"), mem.plan_outcomes("conv-26_s2_e3"), mem.open_plans(),
                mem.evidence_turns("conv-26_s19_e1"), mem.get_event("nope"), mem.plan_outcomes("nope")])


# ---- OutcomeOf labels: per-row rule (load_layer2.usable_links, used by read_links and the loader) ----
LINK_COLUMNS = "plan_id,outcome_id,outcome_note,correct\n"


def test_partial_labels_keep_unlabeled_links(tmp_path):
    from graph_query.layer2_query import read_links
    path = tmp_path / "links.csv"
    path.write_text(LINK_COLUMNS + "p1,o1,right,y\np2,o2,wrong,n\np3,o3,unchecked,\np4,,no outcome,\np5,o5,caps, Y \n",
                    encoding="utf-8")
    assert [r["plan_id"] for r in read_links(path)] == ["p1", "p3", "p5"]


def test_all_wrong_labels_drop_everything_and_unknown_label_fails(tmp_path):
    from graph_query.layer2_query import read_links
    path = tmp_path / "links.csv"
    path.write_text(LINK_COLUMNS + "p1,o1,a,n\np2,o2,b,N\n", encoding="utf-8")
    assert read_links(path) == []
    path.write_text(LINK_COLUMNS + "p1,o1,a,maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown correct label"):
        read_links(path)


def test_partly_labeled_conversation_keeps_unchecked_links():
    """conv-41 has only 'n' labels (2) and 12 unchecked links: the old rule kept 0 links, the per-row rule keeps 12.
    Uses links="original" because cascade is now the default and this test checks the original link file."""
    import csv
    from graph_query.layer2_query import OUT_DIR
    path = OUT_DIR / "conv-41_outcome_links.csv"
    if not path.exists():
        pytest.skip("no conv-41 links")
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r["outcome_id"]]
    expected = sum(1 for r in rows if r["correct"].strip().lower() != "n")
    mem = Layer2Memory("conv-41", links="original")
    assert expected > 0
    assert sum(len(v) for v in mem._outcomes.values()) == expected