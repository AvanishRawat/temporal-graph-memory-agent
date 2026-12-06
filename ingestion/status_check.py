"""Status checker: re-decide every 'planned' event from what was actually said.

The extractor often labels events that are finished or ongoing as planned, because it tags
what a session is about, not its tense. For every planned event this script finds the
sentences that mention the event (said by the event's own people), then decides:
   1. future words in the best-matching sentence ("plan", "next week", "this weekend")  -> stays planned
   2. otherwise past or ongoing words ("I made... last Friday", "I've been...")         -> occurred
   3. otherwise a shared photo in that turn                                             -> occurred
   4. otherwise                                                                         -> stays planned
It only ever changes planned -> occurred, never the reverse, and keeps the original label in
a new "status_original" field on every event.

Input:  ingestion/out/<conv>_events_resolved.json   (events with resolved dates)
Output: ingestion/out/<conv>_events_corrected.json  (used by everything downstream)
For conv-26 it writes <conv>_events_corrected_test.json instead and compares against the hand
fixes in status_corrections.csv; the real conv-26 file comes from apply_status_corrections.py.

Results: on conv-26 it catches all 9 hand fixes with 0 false flags; on the other nine
conversations it changed 168 of 429 planned events. Rule changes and remaining errors are
logged in ingestion/status_rule_changes.md and ingestion/out/status_rule_errors.csv.

Run from the repo root, one conversation at a time:
    .venv\\Scripts\\python.exe ingestion/status_check.py --conv conv-30
Note: re-running overwrites that conversation's _events_corrected.json.
"""
import json
import re
import csv
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--conv", default="conv-26")   # which conversation to check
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
    # session_1, session_2, ... hold the turns; session_1_date_time etc. hold the dates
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

# Common words that say nothing about the event, so they are never used as keywords
SKIP_WORDS = {"with", "the", "and", "for", "from", "that", "this", "have", "about"}

def get_keywords(name):
    """'pottery project' -> ['potte', 'proje']

    Keeps words of 4+ letters and cuts each to its first 5 letters, so different forms of a
    word still match (e.g. 'painting' and 'painted' both contain 'paint').
    """
    words = re.findall(r"[a-z]+", name.lower())
    return [w[:5] for w in words if len(w) >= 4 and w not in SKIP_WORDS]

def find_sentences(event, turn_ids):
    """Sentences in these turns, said by the event's people, that mention its keywords.

    Returns a list of (number of keywords matched, sentence, turn ID).
    """
    keywords = get_keywords(event["name"])
    found = []
    for tid in turn_ids:
        if turn_speaker.get(tid) not in event["people"]:
            continue  # skip sentences said by someone else
        # split the turn into sentences at . ! ? or at " - "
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

# Words that mean "this already happened":
# "I/we (just/finally/recently) <past verb>" (any -ed verb except "needed", or a common irregular one),
# or a past time word like "yesterday" or "last week"
PAST = (r"\b(i|we) (just |finally |recently )?((?!need\b)\w+ed|went|took|had|made|did|got|ran|saw|met|found|began|bought)\b"
        r"|\b(yesterday|last (week|weekend|month|year|night|friday|saturday|sunday)|recently|ago)\b")


# Words that mean "this is happening now": "I'm / we're / I've been ... <verb>ing"
ONGOING = r"\b(i'm|i am|we're|we are|i've been|we've been|been) (still |just |now |really )?\w+ing\b"

def decide(found):
    """Return (new_status, reason, why) from the best-matching sentences.

    Only the sentences with the most keyword matches are used. The checks run in order, so
    future words win: if any best sentence sounds like a plan, the event stays planned.
    `why` is the turn ID and sentence that caused a change (empty if nothing changed).
    """
    if not found:
        return "planned", "no matching sentence", ""
    best_hits = max(hits for hits, _, _ in found)
    best = [(sentence.lower(), tid) for hits, sentence, tid in found if hits == best_hits]

    for s, tid in best:
        if re.search(FUTURE, s):                       # rule 1: future words -> stays planned
            return "planned", "future words", ""
    for s, tid in best:
        if re.search(PAST, s) or re.search(ONGOING, s):   # rule 2: past or ongoing words -> occurred
            return "occurred", "past or ongoing words", f"{tid}: {s}"
    for s, tid in best:
        if turn_photo[tid]:                            # rule 3: a shared photo -> occurred
            return "occurred", "shared a photo", f"{tid}: {s}"
    return "planned", "no signal", ""                  # rule 4: nothing found -> stays planned

# Load your hand-checked answers to compare against (only conv-26 has them)
hand = {}
if CONV == "conv-26":
    with open("ingestion/out/status_corrections.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hand[row["event_id"]] = row["new_status"]

caught = missed = wrong_flags = 0        # scores against the hand fixes (conv-26 only)
planned_total = changed_total = 0        # how many planned events, and how many were changed

# 3. Check every planned event and print the decision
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
        # Compare with the hand label (events not in the hand file should stay planned)
        right_answer = hand.get(event["event_id"], "planned")
        if right_answer == "occurred" and new_status == "occurred":
            caught += 1          # correctly changed
        elif right_answer == "occurred":
            missed += 1          # should have changed but didn't
        elif new_status == "occurred":
            wrong_flags += 1     # changed when it should have stayed planned

if hand:
    print(f"\nCaught {caught} of {caught + missed} hand fixes; wrongly flagged {wrong_flags} correct 'planned' events")

# Save. conv-26's real corrected file comes from the hand fixes (apply_status_corrections.py),
# so this script writes a test copy for conv-26 and never overwrites it
if CONV == "conv-26":
    output_path = f"ingestion/out/{CONV}_events_corrected_test.json"
else:
    output_path = f"ingestion/out/{CONV}_events_corrected.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(sessions, f, indent=2, ensure_ascii=False)   # ensure_ascii=False keeps special characters readable

print(f"{CONV}: changed {changed_total} of {planned_total} planned events to occurred")
print("Saved:", output_path)