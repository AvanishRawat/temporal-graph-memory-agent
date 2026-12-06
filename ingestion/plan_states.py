"""Give every plan a state: fulfilled, open, or cancelled.

For each event with status 'planned' in <conv>_events_corrected.json:
   Rule 1  fulfilled  it has at least one trusted OutcomeOf link: every link in the cascade-filtered
                      file (<conv>_outcome_links_cascade.csv), except links hand-labeled 'n'.
                      (cancelled instead if a linked outcome event itself has status 'cancelled')
   Rule 2  cancelled  no link, but a later turn by the same person has a cancel word ("called off",
                      "fell through", ...) and mentions at least 2 of the plan's keywords
   Rule 3  open       nothing found
Hand decisions in plan_state_overrides.csv always win over the rules.

Output: ingestion/out/<conv>_plan_states.csv (plan, state, linked outcomes, evidence turns, reason).
Result on all 10 conversations: 295 plans -> 34 fulfilled, 261 open, 0 cancelled. None are
cancelled because in LoCoMo plans that fall through are usually just never mentioned again.

Run from the repo root (all conversations; no models):
    .venv\\Scripts\\python.exe ingestion/plan_states.py
Note: re-running overwrites every <conv>_plan_states.csv.
"""
import csv
import json
import os
import re
import sys
sys.stdout.reconfigure(encoding="utf-8")   # so event names with special characters print on Windows

CONVS = ["conv-26", "conv-30", "conv-41", "conv-42", "conv-43",
         "conv-44", "conv-47", "conv-48", "conv-49", "conv-50"]
OUT = "ingestion/out"

# Raw LoCoMo conversations, used to search later turns for cancel words
with open("flat_rag_baseline/data/locomo10.json", "r", encoding="utf-8") as f:
    all_convs = {c["sample_id"]: c["conversation"] for c in json.load(f)}

# Common words that say nothing about the plan, so they are never used as keywords
SKIP_WORDS = {"with", "the", "and", "for", "from", "that", "this", "have", "about"}

def get_keywords(name):
    """'pottery project' -> ['potte', 'proje'] (words of 4+ letters, cut to 5 letters; same as status_check.py)."""
    words = re.findall(r"[a-z]+", name.lower())
    return [w[:5] for w in words if len(w) >= 4 and w not in SKIP_WORDS]

def session_of(event_id):
    """'conv-30_s12_e3' -> 12"""
    return int(event_id.split("_")[1][1:])

# Words that mean "this plan fell through"
CANCEL = (r"\b(cancel|cancell?ed|called off|call(ed)? it off|fell through|couldn't make it"
          r"|could not make it|didn't happen|never happened|gave up on)\b")

# Hand decisions (B6 and fixes from review) win over the rules.
# File columns: plan_id, plan_state, reason, evidence
overrides = {}
override_path = f"{OUT}/plan_state_overrides.csv"
if os.path.exists(override_path):
    with open(override_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            overrides[row["plan_id"]] = row

for conv_id in CONVS:
    # Events (the corrected file; for conv-26 this is the hand-fixed file from apply_status_corrections.py)
    with open(f"{OUT}/{conv_id}_events_corrected.json", "r", encoding="utf-8") as f:
        sessions = json.load(f)
    events = {e["event_id"]: e for s in sessions.values() for e in s["events"]}

    # Links: the cascade-filtered file (embedding >= 0.4, then NLI >= 0.306), same as the retriever's default
    links_path = f"{OUT}/{conv_id}_outcome_links_cascade.csv"
    if not os.path.exists(links_path):
        links_path = f"{OUT}/{conv_id}_outcome_links.csv"   # fall back to the unfiltered links
    links = {}   # plan ID -> list of its link rows
    with open(links_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["outcome_id"]:   # skip rows with no outcome
                links.setdefault(row["plan_id"], []).append(row)

    # All turns in order: (session, turn ID, speaker, text)
    turns = []
    for key, value in all_convs[conv_id].items():
        # session_1, session_2, ... hold the turns; session_1_date_time etc. hold the dates
        if key.startswith("session_") and not key.endswith("date_time"):
            for t in value:
                turns.append((int(key.split("_")[1]), t["dia_id"], t["speaker"], t["text"]))

    rows = []
    counts = {"fulfilled": 0, "open": 0, "cancelled": 0}

    for e in events.values():
        if e["status"] != "planned":
            continue   # only plans get a plan state
        pid = e["event_id"]
        evidence = list(e["evidence"])

        # Rule 1: outcomes we trust = every cascade link, except ones hand-labeled wrong
        good = []
        for link in links.get(pid, []):
            if link["correct"].strip().lower() != "n" and link["outcome_id"] in events:
                good.append(link["outcome_id"])

        if good:
            outcome_events = [events[o] for o in good if o in events]
            for o in outcome_events:
                evidence += o["evidence"]   # the plan's evidence plus each outcome's evidence
            if any(o["status"] == "cancelled" for o in outcome_events):
                state, reason = "cancelled", f"Linked outcome {good[0]} says it was cancelled."
            else:
                state, reason = "fulfilled", f"Linked outcome {good[0]} ({events[good[0]]['name']}) shows it happened."
        else:
            # Rule 2: a later turn by the same person mentions it with a cancel word
            keywords = get_keywords(e["name"])
            hit = None
            for s, tid, speaker, text in turns:
                if s <= session_of(pid) or speaker not in e["people"]:
                    continue   # only later sessions, and only the plan's own people
                for sentence in re.split(r"(?<=[.!?])\s+", text.lower()):
                    hits = sum(1 for k in keywords if k in sentence)
                    # needs a cancel word AND 2 of the plan's keywords (or all of them if it has fewer than 2)
                    if re.search(CANCEL, sentence) and hits >= min(2, len(keywords)):
                        hit = tid
                        break
                if hit:
                    break
            if hit:
                state, reason = "cancelled", f"Later turn {hit} says it was called off."
                evidence.append(hit)
            else:
                # Rule 3: nothing found
                state, reason = "open", "No outcome found later in the conversation."

        # Hand decision wins
        if pid in overrides:
            o = overrides[pid]
            state, reason = o["plan_state"], o["reason"]
            if o.get("evidence"):
                evidence = o["evidence"].split(";")

        counts[state] += 1
        rows.append({
            "plan_id": pid,
            "plan_name": e["name"],
            "plan_state": state,
            "outcome_ids": ";".join(good),
            "evidence": ";".join(dict.fromkeys(evidence)),  # remove repeats, keep order
            "reason": reason,
        })

    out_path = f"{OUT}/{conv_id}_plan_states.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["plan_id", "plan_name", "plan_state",
                                               "outcome_ids", "evidence", "reason"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"{conv_id}: {len(rows)} plans -> {counts['fulfilled']} fulfilled, "
          f"{counts['open']} open, {counts['cancelled']} cancelled")