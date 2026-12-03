"""Load one LoCoMo conversation's Layer 1 (sessions, turns) and Layer 2 (events, people, OutcomeOf) into Neo4j Aura.
Plain Cypher, no Graphiti. <conv> is the --conv value (default conv-26).

Inputs
    flat_rag_baseline/data/locomo10.json        turns and session dates
    ingestion/out/<conv>_events_corrected.json  events (falls back to <conv>_events_resolved.json if missing)
    ingestion/out/<conv>_outcome_links.csv      OutcomeOf edges: rows with an outcome_id, except rows whose `correct`
                                                label says wrong ("n"); "y" and unlabeled rows are kept (usable_links)
    ingestion/out/<conv>_plan_states.csv        optional (--plan-states to override): plan_id, plan_name, plan_state,
                                                outcome_ids, evidence, reason; sets Event.plan_state (fulfilled | open |
                                                cancelled) and Event.plan_state_reason. Never creates OutcomeOf edges.

Graph (every node AND relationship has group_id = 'Avanish_<conv without dash>_layer2', e.g. 'Avanish_conv26_layer2')
    (:Session {session_id: "conv-26_s2", session_date})
    (:Turn {turn_id: "conv-26_D2:7", dia_id, speaker, text, session_date})
    (:Event {event_id, name, status, date_wording, date_resolved, date_source, plan_state, plan_state_reason})
    (:Person {name})
    (Session)-[:HAS_TURN]->(Turn)
    (Event)-[:IN_SESSION]->(Session)
    (Event)-[:EVIDENCED_BY]->(Turn)
    (Person)-[:INVOLVED_IN]->(Event)
    (plan:Event)-[:OutcomeOf {outcome_note}]->(outcome:Event)     direction: plan -> outcome

Everything is MERGEd on its key plus group_id, so re-running does not duplicate anything.
Cleanup (removes one conversation's group only; never use Graphiti clear_data on the shared database):
    MATCH (n {group_id:'Avanish_conv26_layer2'}) DETACH DELETE n      # conv-30: 'Avanish_conv30_layer2', etc.

    python ingestion/load_layer2.py --conv conv-26            # --dry-run (default): planned counts, no connection
    python ingestion/load_layer2.py --conv conv-26 --write    # write to Aura
    python ingestion/load_layer2.py --conv conv-26 --counts   # read-only: counts by label / relationship type for this group
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from date_resolver import session_day

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "ingestion" / "out"
DATA_PATH = ROOT / "flat_rag_baseline" / "data" / "locomo10.json"
PLAN_STATES = {"fulfilled", "open", "cancelled"}


def group_id(conv_id: str) -> str:
    """conv-26 -> Avanish_conv26_layer2"""
    return f"Avanish_{conv_id.replace('-', '')}_layer2"


# Each query MERGEs on key + group_id, then SETs the other properties.
QUERIES = {
    "sessions": """
        UNWIND $rows AS row
        MERGE (s:Session {session_id: row.session_id, group_id: $g})
        SET s.session_date = row.session_date, s.session_date_text = row.session_date_text""",
    "turns": """
        UNWIND $rows AS row
        MATCH (s:Session {session_id: row.session_id, group_id: $g})
        MERGE (t:Turn {turn_id: row.turn_id, group_id: $g})
        SET t.dia_id = row.dia_id, t.speaker = row.speaker, t.text = row.text, t.session_date = row.session_date
        MERGE (s)-[:HAS_TURN {group_id: $g}]->(t)""",
    "events": """
        UNWIND $rows AS row
        MATCH (s:Session {session_id: row.session_id, group_id: $g})
        MERGE (e:Event {event_id: row.event_id, group_id: $g})
        SET e.name = row.name, e.status = row.status, e.date_wording = row.date_wording,
            e.date_resolved = row.date_resolved, e.date_source = row.date_source
        MERGE (e)-[:IN_SESSION {group_id: $g}]->(s)""",
    "evidence": """
        UNWIND $rows AS row
        MATCH (e:Event {event_id: row.event_id, group_id: $g})
        MATCH (t:Turn {turn_id: row.turn_id, group_id: $g})
        MERGE (e)-[:EVIDENCED_BY {group_id: $g}]->(t)""",
    "people": """
        UNWIND $rows AS row
        MATCH (e:Event {event_id: row.event_id, group_id: $g})
        MERGE (p:Person {name: row.name, group_id: $g})
        MERGE (p)-[:INVOLVED_IN {group_id: $g}]->(e)""",
    "outcomes": """
        UNWIND $rows AS row
        MATCH (plan:Event {event_id: row.plan_id, group_id: $g})
        MATCH (outcome:Event {event_id: row.outcome_id, group_id: $g})
        MERGE (plan)-[r:OutcomeOf {group_id: $g}]->(outcome)
        SET r.outcome_note = row.outcome_note""",
    "plan_states": """
        UNWIND $rows AS row
        MATCH (e:Event {event_id: row.plan_id, group_id: $g})
        SET e.plan_state = row.plan_state, e.plan_state_reason = row.reason""",
}
COUNT_NODES = "MATCH (n {group_id: $g}) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label"
COUNT_RELS = "MATCH ()-[r {group_id: $g}]->() RETURN type(r) AS type, count(*) AS n ORDER BY type"


def input_paths(conv_id: str) -> tuple[Path, Path]:
    """(events JSON, outcome links CSV); exits with a message if either is missing."""
    events_path = OUT_DIR / f"{conv_id}_events_corrected.json"
    if not events_path.exists():
        events_path = OUT_DIR / f"{conv_id}_events_resolved.json"
    links_path = OUT_DIR / f"{conv_id}_outcome_links.csv"
    missing = []
    if not events_path.exists():
        missing.append(f"{conv_id}_events_corrected.json or {conv_id}_events_resolved.json")
    if not links_path.exists():
        missing.append(links_path.name)
    if missing:
        sys.exit(f"Missing input files for {conv_id} in {OUT_DIR}: {', '.join(missing)}. "
                 f"Run date_resolver.py --rescore and outcome_linker.py --conv {conv_id} first.")
    return events_path, links_path


def read_plan_states(path: Path, events: list[dict]) -> list[dict]:
    """Valid rows of a plan-states CSV; warns about and skips unknown plan_ids, bad states and non-planned events."""
    if not path.exists():
        print(f"Plan states skipped: {path} not found")
        return []
    status = {e["event_id"]: e["status"] for e in events}
    with path.open(encoding="utf-8-sig") as f:  # -sig: Excel-saved CSVs start with a BOM
        reader = csv.DictReader(f)
        rows = list(reader)
    absent = {"plan_id", "plan_state", "reason"} - set(reader.fieldnames or [])
    if absent:
        print(f"  WARNING plan states: {path.name} has no column(s) {sorted(absent)}; plan states skipped")
        return []
    kept = []
    for r in rows:
        plan_id, state = r["plan_id"].strip(), r["plan_state"].strip().lower()
        if plan_id not in status:
            print(f"  WARNING plan states: unknown plan_id {plan_id!r}, skipped")
        elif state not in PLAN_STATES:
            print(f"  WARNING plan states: {plan_id} has invalid plan_state {r['plan_state']!r}, skipped")
        elif status[plan_id] != "planned":
            print(f"  WARNING plan states: {plan_id} has status {status[plan_id]!r}, not 'planned', skipped")
        else:
            kept.append({"plan_id": plan_id, "plan_state": state, "reason": r.get("reason", "").strip()})
    print(f"Plan states from {path.name}: {len(kept)} of {len(rows)} rows kept")
    return kept


RIGHT_LABELS = {"y", "yes", "correct"}
WRONG_LABELS = {"n", "no", "wrong"}


def usable_links(rows: list[dict]) -> list[dict]:
    """OutcomeOf rows to use: rows with an outcome_id whose `correct` label is right (y) or empty (an unchecked
    candidate); rows labeled wrong (n) are dropped. Labels are per row, so a partly labeled file keeps its unchecked
    links. (Before 2026-11-19 any filled label in a file dropped every unlabeled row of that file.)"""
    out = []
    for r in rows:
        if not r["outcome_id"]:
            continue
        label = (r.get("correct") or "").strip().lower()
        if label in WRONG_LABELS:
            continue
        if label and label not in RIGHT_LABELS:
            raise ValueError(f"OutcomeOf {r['plan_id']} -> {r['outcome_id']}: unknown correct label {r['correct']!r}; "
                             f"use y, n or leave it empty")
        out.append(r)
    return out


def build_rows(conv_id: str, plan_states_path: Path) -> dict[str, list[dict]]:
    """Build the row lists (sessions, turns, events, evidence, people, outcomes, plan states) for one conversation."""
    events_path, links_path = input_paths(conv_id)
    match = [c for c in json.loads(DATA_PATH.read_text(encoding="utf-8")) if c["sample_id"] == conv_id]
    if not match:
        sys.exit(f"{conv_id} is not in {DATA_PATH.name}")
    conv = match[0]["conversation"]
    sessions, turns = [], []
    n = 1
    while f"session_{n}" in conv:
        sid, text = f"{conv_id}_s{n}", conv[f"session_{n}_date_time"]
        day = session_day(text).isoformat()
        sessions.append({"session_id": sid, "session_date": day, "session_date_text": text})
        for t in conv[f"session_{n}"]:
            turns.append({"session_id": sid, "turn_id": f"{conv_id}_{t['dia_id']}", "dia_id": t["dia_id"],
                          "speaker": t["speaker"], "text": t["text"], "session_date": day})
        n += 1

    payload = json.loads(events_path.read_text(encoding="utf-8"))
    events, evidence, people = [], set(), set()
    for n, session in payload.items():
        for ev in session["events"]:
            events.append({"session_id": f"{conv_id}_s{n}", **{k: ev[k] for k in (
                "event_id", "name", "status", "date_wording", "date_resolved", "date_source")}})
            evidence |= {(ev["event_id"], f"{conv_id}_{d.strip()}") for d in ev["evidence"]}
            people |= {(ev["event_id"], p.strip()) for p in ev["people"] if p.strip()}

    with links_path.open(encoding="utf-8") as f:
        links = usable_links(list(csv.DictReader(f)))

    return {
        "sessions": sessions,
        "turns": turns,
        "events": events,
        "evidence": [{"event_id": e, "turn_id": t} for e, t in sorted(evidence)],
        "people": [{"event_id": e, "name": p} for e, p in sorted(people)],
        "outcomes": [{k: r[k] for k in ("plan_id", "outcome_id", "outcome_note")} for r in links],
        "plan_states": read_plan_states(plan_states_path, events),
    }


def dry_run(rows: dict[str, list[dict]], g: str) -> None:
    """Print the node, relationship and property counts that --write would create, without connecting."""
    turn_ids = {t["turn_id"] for t in rows["turns"]}
    missing = [r for r in rows["evidence"] if r["turn_id"] not in turn_ids]
    print(f"\nDry run (no connection), group_id={g}\n")
    print("Nodes")
    print(f"  Session  {len(rows['sessions']):5}")
    print(f"  Turn     {len(rows['turns']):5}")
    print(f"  Event    {len(rows['events']):5}  {dict(Counter(e['status'] for e in rows['events']))}")
    print(f"  Person   {len({p['name'] for p in rows['people']}):5}  {sorted({p['name'] for p in rows['people']})}")
    print("Relationships")
    print(f"  HAS_TURN     {len(rows['turns']):5}")
    print(f"  IN_SESSION   {len(rows['events']):5}")
    print(f"  EVIDENCED_BY {len(rows['evidence']) - len(missing):5}" + (f"  ({len(missing)} evidence turns not in LoCoMo, skipped: "
                                                                   f"{[r['turn_id'] for r in missing]})" if missing else ""))
    print(f"  INVOLVED_IN  {len(rows['people']):5}")
    print(f"  OutcomeOf    {len(rows['outcomes']):5}")
    for r in rows["outcomes"]:
        print(f"    {r['plan_id']} -> {r['outcome_id']}  ({r['outcome_note']})")
    print("Event properties")
    print(f"  plan_state   {len(rows['plan_states']):5}  {dict(Counter(r['plan_state'] for r in rows['plan_states']))}")


def connect():
    """Open a Neo4j driver from .env and check connectivity; return (driver, database). Exits if unreachable."""
    from neo4j import GraphDatabase

    load_dotenv(ROOT / ".env")
    database = os.environ.get("NEO4J_DATABASE")
    if not database:
        sys.exit("NEO4J_DATABASE is not set in .env (this Aura instance has no 'neo4j' database)")
    driver = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    try:
        driver.verify_connectivity()
    except Exception as exc:  # DNS failure / ServiceUnavailable usually means the Aura instance is paused
        driver.close()
        sys.exit(f"Could not reach Aura ({type(exc).__name__}). It may be paused: resume it in the Aura console.")
    return driver, database


def write(rows: dict[str, list[dict]], g: str) -> None:
    """MERGE every row list into Neo4j with its query from QUERIES and print the write counters."""
    driver, database = connect()
    with driver, driver.session(database=database) as session:
        for step, query in QUERIES.items():
            summary = session.execute_write(lambda tx: tx.run(query, rows=rows[step], g=g).consume())
            c = summary.counters
            print(f"  {step:9} {len(rows[step]):4} rows  nodes+{c.nodes_created} rels+{c.relationships_created} "
                  f"props set {c.properties_set}")


def counts(g: str) -> None:
    """Print read-only node and relationship counts for one group_id."""
    driver, database = connect()
    with driver, driver.session(database=database) as session:
        nodes = session.execute_read(lambda tx: [r.data() for r in tx.run(COUNT_NODES, g=g)])
        rels = session.execute_read(lambda tx: [r.data() for r in tx.run(COUNT_RELS, g=g)])
    print(f"Counts for group_id={g}")
    print("Nodes")
    for r in nodes:
        print(f"  {r['label']:12} {r['n']:5}")
    print("Relationships")
    for r in rels:
        print(f"  {r['type']:12} {r['n']:5}")


def main() -> None:
    """Command line: dry run (default), --write, or --counts for one conversation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default="conv-26")
    ap.add_argument("--plan-states", help="plan-states CSV (default: out/<conv>_plan_states.csv; skipped if absent)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="default: print planned counts without connecting")
    mode.add_argument("--write", action="store_true", help="MERGE everything into Aura")
    mode.add_argument("--counts", action="store_true", help="read-only counts for this group_id")
    args = ap.parse_args()

    g = group_id(args.conv)
    plan_states = Path(args.plan_states) if args.plan_states else OUT_DIR / f"{args.conv}_plan_states.csv"
    if args.counts:
        counts(g)
    elif args.write:
        write(build_rows(args.conv, plan_states), g)
    else:
        dry_run(build_rows(args.conv, plan_states), g)


if __name__ == "__main__":
    main()
