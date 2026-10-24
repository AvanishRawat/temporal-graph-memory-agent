"""Load conv-26 Layer 1 (sessions, turns) and Layer 2 (events, people, OutcomeOf) into Neo4j Aura. Plain Cypher, no Graphiti.

Inputs
    flat_rag_baseline/data/locomo10.json      turns and session dates
    ingestion/out/conv-26_events_corrected.json events (falls back to conv-26_events_resolved.json if missing)
    ingestion/out/conv-26_outcome_links.csv    OutcomeOf edges: rows with an outcome_id; if any row has the
                                               `correct` column filled, only rows marked "y"

Graph (every node AND relationship has group_id = 'Avanish_conv26_layer2')
    (:Session {session_id: "conv-26_s2", session_date})
    (:Turn {turn_id: "conv-26_D2:7", dia_id, speaker, text, session_date})
    (:Event {event_id, name, status, date_wording, date_resolved, date_source})
    (:Person {name})
    (Session)-[:HAS_TURN]->(Turn)
    (Event)-[:IN_SESSION]->(Session)
    (Event)-[:EVIDENCED_BY]->(Turn)
    (Person)-[:INVOLVED_IN]->(Event)
    (plan:Event)-[:OutcomeOf {outcome_note}]->(outcome:Event)     direction: plan -> outcome

Everything is MERGEd on its key plus group_id, so re-running does not duplicate anything.
Cleanup (removes this group only; never use Graphiti clear_data on the shared database):
    MATCH (n {group_id:'Avanish_conv26_layer2'}) DETACH DELETE n

    python ingestion/load_layer2.py            # --dry-run (default): planned counts, no connection
    python ingestion/load_layer2.py --write    # write to Aura
    python ingestion/load_layer2.py --counts   # read-only: counts by label / relationship type for this group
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
GROUP_ID = "Avanish_conv26_layer2"
CONV_ID = "conv-26"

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
}
COUNT_NODES = "MATCH (n {group_id: $g}) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label"
COUNT_RELS = "MATCH ()-[r {group_id: $g}]->() RETURN type(r) AS type, count(*) AS n ORDER BY type"


def build_rows() -> dict[str, list[dict]]:
    conv = next(c for c in json.loads(DATA_PATH.read_text(encoding="utf-8")) if c["sample_id"] == CONV_ID)["conversation"]
    sessions, turns = [], []
    n = 1
    while f"session_{n}" in conv:
        sid, text = f"{CONV_ID}_s{n}", conv[f"session_{n}_date_time"]
        day = session_day(text).isoformat()
        sessions.append({"session_id": sid, "session_date": day, "session_date_text": text})
        for t in conv[f"session_{n}"]:
            turns.append({"session_id": sid, "turn_id": f"{CONV_ID}_{t['dia_id']}", "dia_id": t["dia_id"],
                          "speaker": t["speaker"], "text": t["text"], "session_date": day})
        n += 1

    events_path = OUT_DIR / f"{CONV_ID}_events_corrected.json"
    if not events_path.exists():
        events_path = OUT_DIR / f"{CONV_ID}_events_resolved.json"
    payload = json.loads(events_path.read_text(encoding="utf-8"))
    events, evidence, people = [], set(), set()
    for n, session in payload.items():
        for ev in session["events"]:
            events.append({"session_id": f"{CONV_ID}_s{n}", **{k: ev[k] for k in (
                "event_id", "name", "status", "date_wording", "date_resolved", "date_source")}})
            evidence |= {(ev["event_id"], f"{CONV_ID}_{d.strip()}") for d in ev["evidence"]}
            people |= {(ev["event_id"], p.strip()) for p in ev["people"] if p.strip()}

    with (OUT_DIR / f"{CONV_ID}_outcome_links.csv").open(encoding="utf-8") as f:
        links = [r for r in csv.DictReader(f) if r["outcome_id"]]
    if any(r["correct"].strip() for r in links):
        links = [r for r in links if r["correct"].strip().lower() == "y"]

    return {
        "sessions": sessions,
        "turns": turns,
        "events": events,
        "evidence": [{"event_id": e, "turn_id": t} for e, t in sorted(evidence)],
        "people": [{"event_id": e, "name": p} for e, p in sorted(people)],
        "outcomes": [{k: r[k] for k in ("plan_id", "outcome_id", "outcome_note")} for r in links],
    }


def dry_run(rows: dict[str, list[dict]]) -> None:
    turn_ids = {t["turn_id"] for t in rows["turns"]}
    missing = [r for r in rows["evidence"] if r["turn_id"] not in turn_ids]
    print(f"Dry run (no connection), group_id={GROUP_ID}\n")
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


def connect():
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


def write(rows: dict[str, list[dict]]) -> None:
    driver, database = connect()
    with driver, driver.session(database=database) as session:
        for step, query in QUERIES.items():
            summary = session.execute_write(lambda tx: tx.run(query, rows=rows[step], g=GROUP_ID).consume())
            c = summary.counters
            print(f"  {step:9} {len(rows[step]):4} rows  nodes+{c.nodes_created} rels+{c.relationships_created} "
                  f"props set {c.properties_set}")


def counts() -> None:
    driver, database = connect()
    with driver, driver.session(database=database) as session:
        nodes = session.execute_read(lambda tx: [r.data() for r in tx.run(COUNT_NODES, g=GROUP_ID)])
        rels = session.execute_read(lambda tx: [r.data() for r in tx.run(COUNT_RELS, g=GROUP_ID)])
    print(f"Counts for group_id={GROUP_ID}")
    print("Nodes")
    for r in nodes:
        print(f"  {r['label']:12} {r['n']:5}")
    print("Relationships")
    for r in rels:
        print(f"  {r['type']:12} {r['n']:5}")


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="default: print planned counts without connecting")
    mode.add_argument("--write", action="store_true", help="MERGE everything into Aura")
    mode.add_argument("--counts", action="store_true", help="read-only counts for this group_id")
    args = ap.parse_args()

    if args.counts:
        counts()
    elif args.write:
        write(build_rows())
    else:
        dry_run(build_rows())


if __name__ == "__main__":
    main()
