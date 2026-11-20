"""Score every outcome link and write two filtered copies per conversation (originals are not touched):
   <conv>_outcome_links_06.csv       names >= 0.6
   <conv>_outcome_links_cascade.csv  names >= 0.4, then NLI >= 0.306
Rows hand-labeled 'y' are always kept; rows with no outcome are kept as they are."""
import csv
import glob
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
from sentence_transformers import CrossEncoder, SentenceTransformer, util

NAME_06, NAME_LOW, NLI_CUT = 0.6, 0.4, 0.306

with open("flat_rag_baseline/data/locomo10.json", "r", encoding="utf-8") as f:
    all_convs = json.load(f)

def load(conv_id):
    """(event ID -> event, turn ID -> 'speaker: text') for one conversation."""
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

emb = SentenceTransformer("all-MiniLM-L6-v2")
nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768")

for path in sorted(glob.glob("ingestion/out/conv-*_outcome_links.csv")):
    conv_id = path.replace("\\", "/").split("/")[-1].replace("_outcome_links.csv", "")
    events, turns = load(conv_id)
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    links = [r for r in rows if r["outcome_id"]]
    names_p = emb.encode([r["plan_name"] for r in links])
    names_o = emb.encode([r["outcome_name"] for r in links])
    outcome_text = [" ".join(turns.get(t, "") for t in events[r["outcome_id"]]["evidence"]) for r in links]
    probs = nli.predict(list(zip(outcome_text, [r["plan_name"] for r in links])), apply_softmax=True)

    for r, a, b, p in zip(links, names_p, names_o, probs):
        r["_name"] = util.cos_sim(a, b).item()
        r["_nli"] = float(p[1])

    def keep_06(r):
        return not r["outcome_id"] or r.get("correct") == "y" or r["_name"] >= NAME_06

    def keep_cascade(r):
        return not r["outcome_id"] or r.get("correct") == "y" or (r["_name"] >= NAME_LOW and r["_nli"] >= NLI_CUT)

    for suffix, keep in (("06", keep_06), ("cascade", keep_cascade)):
        kept = [r for r in rows if keep(r)]
        out = path.replace("_outcome_links.csv", f"_outcome_links_{suffix}.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(kept)
        n_links = sum(1 for r in kept if r["outcome_id"])
        print(f"{conv_id}: {suffix:8} kept {n_links:3} of {len(links)} links")