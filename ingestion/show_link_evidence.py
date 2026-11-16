import sys
sys.stdout.reconfigure(encoding="utf-8")
import csv
import json

with open("flat_rag_baseline/data/locomo10.json", "r", encoding="utf-8") as f:
    all_convs = json.load(f)

def load(conv_id):
    """Return (event ID -> event, turn ID -> 'speaker: text') for one conversation."""
    with open(f"ingestion/out/{conv_id}_events_corrected.json", "r", encoding="utf-8") as f:
        sessions = json.load(f)
    events = {e["event_id"]: e for s in sessions.values() for e in s["events"]}

    conv = next(c for c in all_convs if c["sample_id"] == conv_id)["conversation"]
    turns = {}
    for key, value in conv.items():
        if key.startswith("session_") and not key.endswith("date_time"):
            for t in value:
                turns[t["dia_id"]] = f'{t["speaker"]}: {t["text"]}'
    return events, turns

# Only the rows you haven't labeled yet
with open("ingestion/out/fresh_link_sample_3.csv", "r", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if not r["correct"]]

for r in rows:
    conv_id = r["plan_id"].rsplit("_", 2)[0]   # "conv-30_s1_e1" -> "conv-30"
    events, turns = load(conv_id)
    print("=" * 80)
    for label, eid in (("PLAN", r["plan_id"]), ("OUTCOME", r["outcome_id"])):
        e = events[eid]
        print(f"{label}: {eid} - {e['name']}  (date: {e.get('date_resolved')})")
        for tid in e["evidence"]:
            print("     ", tid, turns.get(tid, "?"))
    print()