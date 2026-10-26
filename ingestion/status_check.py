import json
import re
import csv
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--conv", default="conv-26")
CONV = parser.parse_args().conv

# 1. Load the events (the original, uncorrected file)
with open(f"ingestion/out/{CONV}_events_resolved.json", "r", encoding="utf-8") as f:
    sessions = json.load(f)

# 2. Load the original conversations and build a lookup: turn ID -> text
with open("flat_rag_baseline/data/locomo10.json", "r", encoding="utf-8") as f:
    all_convs = json.load(f)

conv = next(c for c in all_convs if c["sample_id"] == CONV)["conversation"]

turn_text = {}      # turn ID -> what was said
turn_speaker = {}   # turn ID -> who said it
turn_photo = {}     # turn ID -> True if a photo was shared
session_turns = {}  # session number -> list of turn IDs in that session

for key, value in conv.items():
    if key.startswith("session_") and not key.endswith("date_time"):
        session_num = int(key.split("_")[1])
        session_turns[session_num] = []
        for turn in value:
            tid = turn["dia_id"]
            turn_text[tid] = turn["text"]
            turn_speaker[tid] = turn["speaker"]
            turn_photo[tid] = "img_url" in turn
            session_turns[session_num].append(tid)

print("Turns loaded:", len(turn_text))
print("Sessions loaded:", len(session_turns))

SKIP_WORDS = {"with", "the", "and", "for", "from", "that", "this", "have", "about"}

def get_keywords(name):
    """'pottery project' -> ['potte', 'proje']"""
    words = re.findall(r"[a-z]+", name.lower())
    return [w[:5] for w in words if len(w) >= 4 and w not in SKIP_WORDS]

def find_sentences(event, turn_ids):
    """Sentences in these turns, said by the event's people, that mention its keywords."""
    keywords = get_keywords(event["name"])
    found = []
    for tid in turn_ids:
        if turn_speaker.get(tid) not in event["people"]:
            continue  # skip sentences said by someone else
        for sentence in re.split(r"(?<=[.!?])\s+|\s+-\s+", turn_text.get(tid, "")):
            hits = sum(1 for k in keywords if k in sentence.lower())
            if hits > 0:
                found.append((hits, sentence, tid))
    return found

# Words that mean "this hasn't happened yet"
FUTURE = (r"\b(gonna|going to|plan|planning|thinking (about|of)|next (week|month|year|summer)"
          r"|wanna|want to|hope to|look forward|looking forward|can't wait|will|ready to"
          r"|when i have|could|let's|signed up|looking into|researching"
          r"|to (open|start|launch|expand|build|grow)|(now )?i can|we can"
          r"|consider|considering|hoping to|aiming|dying to|getting ready|coming up|soon|heading to"
          r"|this (weekend|week)|tomorrow|tonight|weekends? later|planned|decided to)\b")
          
# Words that mean "this already happened"
PAST = (r"\b(i|we) (just |finally |recently )?((?!need\b)\w+ed|went|took|had|made|did|got|ran|saw|met|found|began|bought)\b"
        r"|\b(yesterday|last (week|weekend|month|year|night|friday|saturday|sunday)|recently|ago)\b")


# Words that mean "this is happening now"
ONGOING = r"\b(i'm|i am|we're|we are|i've been|we've been|been) (still |just |now |really )?\w+ing\b"

def decide(found):
    """Return (new_status, reason, why) from the best-matching sentences."""
    if not found:
        return "planned", "no matching sentence", ""
    best_hits = max(hits for hits, _, _ in found)
    best = [(sentence.lower(), tid) for hits, sentence, tid in found if hits == best_hits]

    for s, tid in best:
        if re.search(FUTURE, s):
            return "planned", "future words", ""
    for s, tid in best:
        if re.search(PAST, s) or re.search(ONGOING, s):
            return "occurred", "past or ongoing words", f"{tid}: {s}"
    for s, tid in best:
        if turn_photo[tid]:
            return "occurred", "shared a photo", f"{tid}: {s}"
    return "planned", "no signal", ""

# Load your hand-checked answers to compare against
hand = {}
if CONV == "conv-26":
    with open("ingestion/out/status_corrections.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hand[row["event_id"]] = row["new_status"]

caught = missed = wrong_flags = 0
planned_total = changed_total = 0

# 3. For each planned event, show the sentences the rules will look at
for session_key, session in sessions.items():
    for event in session["events"]:
        event["status_original"] = event["status"]   # every event gets this field
        if event["status"] != "planned":
            continue
        found = find_sentences(event, event["evidence"])
        if not found:  # nothing in the evidence: search the whole session
            found = find_sentences(event, session_turns[int(session_key)])
        new_status, reason, why = decide(found)
        event["status"] = new_status
        planned_total += 1
        if new_status == "occurred":
            changed_total += 1
        print(event["event_id"], "-", event["name"], "->", new_status, f"({reason})")
        if new_status == "occurred":
            print("      ", why)
        right_answer = hand.get(event["event_id"], "planned")
        if right_answer == "occurred" and new_status == "occurred":
            caught += 1
        elif right_answer == "occurred":
            missed += 1
        elif new_status == "occurred":
            wrong_flags += 1

if hand:
    print(f"\nCaught {caught} of {caught + missed} hand fixes; wrongly flagged {wrong_flags} correct 'planned' events")

# Save. conv-26's corrected file is frozen until Oct 29, so use a test name for it
if CONV == "conv-26":
    output_path = f"ingestion/out/{CONV}_events_corrected_test.json"
else:
    output_path = f"ingestion/out/{CONV}_events_corrected.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(sessions, f, indent=2, ensure_ascii=False)

print(f"{CONV}: changed {changed_total} of {planned_total} planned events to occurred")
print("Saved:", output_path)