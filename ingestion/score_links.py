"""Score each of the 150 labeled links three ways and save to labeled_links_150_scored.csv."""
import csv
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
from sentence_transformers import CrossEncoder, SentenceTransformer, util

IN = "ingestion/out/labeled_links_150.csv"
OUT = "ingestion/out/labeled_links_150_scored.csv"

with open("flat_rag_baseline/data/locomo10.json", "r", encoding="utf-8") as f:
    all_convs = json.load(f)

_cache = {}

def load(conv_id):
    """Same as show_link_evidence.py: (event ID -> event, turn ID -> 'speaker: text'), cached."""
    if conv_id not in _cache:
        with open(f"ingestion/out/{conv_id}_events_corrected.json", "r", encoding="utf-8") as f:
            sessions = json.load(f)
        events = {e["event_id"]: e for s in sessions.values() for e in s["events"]}
        conv = next(c for c in all_convs if c["sample_id"] == conv_id)["conversation"]
        turns = {}
        for key, value in conv.items():
            if key.startswith("session_") and not key.endswith("date_time"):
                for t in value:
                    turns[t["dia_id"]] = f'{t["speaker"]}: {t["text"]}'
        _cache[conv_id] = (events, turns)
    return _cache[conv_id]

def sentences(event_id):
    """All evidence turns of an event joined into one string."""
    conv_id = event_id.rsplit("_", 2)[0]
    events, turns = load(conv_id)
    return " ".join(turns.get(t, "") for t in events[event_id]["evidence"])

with open(IN, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

plan_names = [r["plan_name"] for r in rows]
outcome_names = [r["outcome_name"] for r in rows]
plan_sents = [sentences(r["plan_id"]) for r in rows]
outcome_sents = [sentences(r["outcome_id"]) for r in rows]

# 1 and 2: embedding similarity on names and on full sentences
emb = SentenceTransformer("all-MiniLM-L6-v2")

def pair_scores(a, b):
    ea, eb = emb.encode(a), emb.encode(b)
    return [util.cos_sim(x, y).item() for x, y in zip(ea, eb)]

name_scores = pair_scores(plan_names, outcome_names)
sent_scores = pair_scores(plan_sents, outcome_sents)

# 3: NLI - does the outcome's text support the plan? (labels: contradiction, entailment, neutral)
nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768")
probs = nli.predict(list(zip(outcome_sents, plan_names)), apply_softmax=True)
nli_scores = [float(p[1]) for p in probs]   # probability of "entailment"

for r, a, b, c in zip(rows, name_scores, sent_scores, nli_scores):
    r["name_score"], r["sent_score"], r["nli_score"] = round(a, 3), round(b, 3), round(c, 3)

fields = list(rows[0].keys())
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

print(f"Scored {len(rows)} links -> {OUT}")