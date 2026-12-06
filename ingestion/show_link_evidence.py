"""Print the evidence turns for every unlabeled link in a sample, to help label it by hand.

For each link in the sample whose "correct" column is still empty, prints the plan event and the
outcome event (ID, name, resolved date) and the text of each event's evidence turns. Reading
both sides is how each link was judged y (the outcome really fulfills the plan) or n (it doesn't);
the labels were then written by fill_fresh_labels*.py.

This file was edited for each fresh sample (fresh_link_sample.csv, _2, _3); the printed output
was saved to ingestion/out/fresh_evidence*.txt. It only reads files and never changes them.
Once every row in the sample is labeled, it prints nothing.

Run from the repo root (save the output to a file to read it more easily):
    .venv\\Scripts\\python.exe ingestion/show_link_evidence.py > ingestion/out/fresh_evidence_3.txt
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")   # so turns with special characters print on Windows
import csv
import json

# Raw LoCoMo conversations, used to look up the text of each evidence turn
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
        # session_1, session_2, ... hold the turns; session_1_date_time etc. hold the dates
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
    # Show the plan first, then the outcome it was linked to
    for label, eid in (("PLAN", r["plan_id"]), ("OUTCOME", r["outcome_id"])):
        e = events[eid]
        print(f"{label}: {eid} - {e['name']}  (date: {e.get('date_resolved')})")
        for tid in e["evidence"]:
            print("     ", tid, turns.get(tid, "?"))   # "?" if a turn ID isn't found
    print()