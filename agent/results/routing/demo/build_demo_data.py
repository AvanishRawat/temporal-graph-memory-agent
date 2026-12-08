"""Export the real data behind the architecture walkthrough page to demo_data.json, and build demo.html from
demo_template.html with that data inlined (so the page works offline).

For each demo question: the router's decision and which rule fired, both systems' saved answers and F1, the turns
each system retrieved, the exact context each system built (team context_for), and the prompt the chosen system
sent. Retrieval is re-run with the team's code and checked against the saved predictions. No LLM call.

    <eval-venv>/python agent/results/routing/demo/build_demo_data.py
"""
from __future__ import annotations

import json
import random
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "flat_rag_baseline")]

import pandas as pd  # noqa: E402

import agent.question_router as qr  # noqa: E402
from agent.generate_predictions import (BASELINE, FLAT_SYSTEM, GRAPH_SYSTEM, K, build_prompt, context_for,  # noqa: E402
                                        load_questions, make_retrievers)
from agent.routed_replay import frozen_route, load_answers  # noqa: E402

DEMO = [("conv-42", 86), ("conv-48", 22), ("conv-48", 80), ("conv-41", 78), ("conv-30", 11)]
FINAL = BASELINE / "results" / "final"
OUT = Path(__file__).with_name("demo_data.json")

STAGES = [("raw_dialogue", "Exact wording or a dated turn", qr.RAW_DIALOGUE_PATTERNS),
          ("plan_outcome", "Plan, intention or did-it-happen", qr.PLAN_OUTCOME_PATTERNS),
          ("change_detection", "Change over time", qr.CHANGE_PATTERNS),
          ("current_state", "Current or latest state", qr.CURRENT_PATTERNS),
          ("historical", "Asks a time, or refers to one", qr.PRECISE_DATE_PATTERNS + qr.HISTORICAL_PATTERNS),
          ("general_fact", "Anything else", [])]


def first_match(text, patterns):
    for p in patterns:
        if m := re.search(p, text, re.IGNORECASE):
            return m.group(0)
    return None


def saved(system):
    with open(FINAL / f"predictions_{system}_all.jsonl", encoding="utf-8") as f:
        return {(r["conversation_id"], r["qa_index"]): r for r in map(json.loads, f)}


def build_memory_example(conv, event_id, turns):
    """One event through the build-memory steps: the turn holding its time phrase -> LLM extraction -> date rule
    -> status check -> stored Layer 2 event."""
    sessions = json.load(open(ROOT / "ingestion" / "out" / f"{conv}_events_corrected.json", encoding="utf-8"))
    sessions = sessions.values() if isinstance(sessions, dict) else sessions   # {"1": {date, events}, ...}
    ev = next(e for s in sessions for e in s["events"] if e.get("event_id") == event_id)
    session = int(re.search(r"_s(\d+)_", event_id)[1])
    t = turns[(turns.conversation_id == conv) & (turns.session == session)]
    phrase = (ev.get("date_wording") or "").lower()
    has = t[t.text.str.lower().str.contains(re.escape(phrase))] if phrase else t.iloc[0:0]
    pick = has[has.dialogue_id.isin(ev["evidence"])] if not has.empty else has
    row = (pick if not pick.empty else has if not has.empty else t[t.dialogue_id == ev["evidence"][0]]).iloc[0]
    return {"turn_id": row.dialogue_id, "speaker": row.speaker, "text": row.text,
            "session_date": row.session_timestamp_raw, "event": ev}


def main():
    turns = pd.read_csv(BASELINE / "data" / "locomo_turns_all.csv")
    questions = load_questions(str(BASELINE / "data" / "locomo10.json"))
    scores = load_answers().set_index(["conversation_id", "qa_index"])
    gold = pd.read_csv(FINAL / f"answers_scored_{FLAT_SYSTEM}_all.csv").set_index(["conversation_id", "qa_index"])
    preds = {FLAT_SYSTEM: saved(FLAT_SYSTEM), GRAPH_SYSTEM: saved(GRAPH_SYSTEM)}
    graph, flat = make_retrievers()
    systems = {FLAT_SYSTEM: flat, GRAPH_SYSTEM: graph}

    out = []
    for conv, idx in DEMO:
        q = next(questions[(questions.conversation_id == conv) & (questions.qa_index == idx)].itertuples())
        route = qr.route_question(q.question)
        chosen = GRAPH_SYSTEM if frozen_route(q.question) else FLAT_SYSTEM
        item = {"conversation_id": conv, "qa_index": idx, "question": q.question, "category": q.category,
                "gold": str(gold.loc[(conv, idx), "answer"]), "chosen": chosen,
                "route": {"query_type": route.query_type, "reason": route.reason,
                          "strategy": route.retrieval_strategy, "time_reference": route.time_reference,
                          "stages": [{"id": s, "label": lab, "match": first_match(q.question, pats)}
                                     for s, lab, pats in STAGES]},
                "systems": {}}
        for name, retrieve in systems.items():
            ids = retrieve(q.question, conv, K)
            p = preds[name][(conv, idx)]
            if ids != p["retrieved"]:
                raise SystemExit(f"{conv}#{idx} {name}: retrieval differs from the saved run")
            rows = turns[(turns.conversation_id == conv) & turns.dialogue_id.isin(ids)].set_index("dialogue_id")
            context = context_for(retrieve, turns, q, ids, K)
            events = context.split("\n\nEVENTS", 1)
            item["systems"][name] = {
                "answer": p["prediction"], "f1": round(float(scores.loc[(conv, idx), "f1_graph" if name == GRAPH_SYSTEM
                                                                       else "f1_flat"]), 3),
                "turns": [{"id": d, "speaker": rows.loc[d, "speaker"], "text": rows.loc[d, "text"],
                           "session_date": rows.loc[d, "session_timestamp_raw"]} for d in ids],
                "events": ("EVENTS" + events[1]).splitlines()[1:] if len(events) > 1 else [],
                "context": context}
            if name == chosen:
                rng = random.Random(zlib.crc32(f"{conv}:{idx}".encode()))
                item["prompt"] = build_prompt(q, context, rng)[0]
        top = re.search(r"\[([^\]]+)\]", (item["systems"][GRAPH_SYSTEM]["events"] or [""])[0])
        item["build"] = build_memory_example(conv, top[1], turns) if top else None
        out.append(item)

    data = {"systems": {"flat": FLAT_SYSTEM, "graph": GRAPH_SYSTEM}, "k": K, "questions": out}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    page = OUT.with_name("demo_template.html").read_text(encoding="utf-8")
    inline = json.dumps(data, ensure_ascii=False, default=str).replace("</", r"<\/")
    OUT.with_name("demo.html").write_text(page.replace("__DEMO_DATA__", inline), encoding="utf-8")
    print(f"wrote {OUT} and demo.html")


if __name__ == "__main__":
    main()
