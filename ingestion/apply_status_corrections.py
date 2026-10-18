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

changed = 0
found_ids = set()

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
    json.dump(sessions, f, indent=2, ensure_ascii=False)

print("Saved corrected file to:", output_path)