"""Apply the hand status fixes for conv-26 and write conv-26_events_corrected.json.

All 26 events labeled "planned" in conv-26 were checked by hand against the conversation, and
the ones that had already happened (9 of them) were recorded in status_corrections.csv. This
script copies those fixes into the events:
   ingestion/out/conv-26_events_resolved.json  +  status_corrections.csv
       ->  ingestion/out/conv-26_events_corrected.json
Every event also gets a "status_original" field with its label before any fix, so the change
can always be traced. The input file is not changed.

This is the conv-26 file used everywhere downstream. The other nine conversations get their
_events_corrected.json from the rule-based status_check.py instead; for conv-26 that script
only writes a test copy and scores itself against these same hand fixes (9 of 9 caught).

Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/apply_status_corrections.py
Note: re-running overwrites conv-26_events_corrected.json.
"""
import json
import csv

# Load the original events file
with open("ingestion/out/conv-26_events_resolved.json", "r", encoding="utf-8") as f:
    sessions = json.load(f)

print("Number of sessions:", len(sessions))


# Load the corrections into a dictionary: event_id -> new_status
corrections = {}
with open("ingestion/out/status_corrections.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        corrections[row["event_id"]] = row["new_status"]

print("Number of corrections:", len(corrections))

changed = 0          # events whose status actually changed
found_ids = set()    # correction IDs that were found in the events file

for session_num, session in sessions.items():
    for event in session["events"]:
        # Keep the original status, as Avanish asked
        event["status_original"] = event["status"]

        # If this event is in the corrections, apply the new status
        if event["event_id"] in corrections:
            found_ids.add(event["event_id"])
            new_status = corrections[event["event_id"]]
            if new_status != event["status"]:
                event["status"] = new_status
                changed += 1

print("Statuses changed:", changed)

# Check for any IDs in the CSV that weren't found in the JSON (typos)
missing = set(corrections) - found_ids
print("Corrections not found in JSON:", missing if missing else "none")

# Save the corrected events as a NEW file (the original is not touched)
output_path = "ingestion/out/conv-26_events_corrected.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(sessions, f, indent=2, ensure_ascii=False)   # ensure_ascii=False keeps special characters readable

print("Saved corrected file to:", output_path)