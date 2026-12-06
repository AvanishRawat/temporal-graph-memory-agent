"""Filter the plan -> outcome links with the cascade filter (and the names >= 0.6 filter).

For every conversation this script scores each link from outcome_linker.py and writes two
filtered copies next to the original file (the original <conv>_outcome_links.csv is not touched):
   <conv>_outcome_links_06.csv       keeps links whose plan and outcome names are similar (>= 0.6)
   <conv>_outcome_links_cascade.csv  keeps links whose names are similar (>= 0.4) AND whose
                                     outcome evidence supports the plan (NLI >= 0.306)

The cascade file is the default link file used by every graph system (see links_path() in
graph_query/layer2_query.py). Rows hand-labeled 'y' are always kept, and rows with no outcome
(plans that were never linked) are kept as they are so the plan list stays complete.

Cutoffs were picked on the tuning half of 150 hand-labeled links and measured once on the
75-link test half (ingestion/eval_links.py): the cascade reached 89% precision vs. 33% unfiltered.

Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/write_filtered_links.py
The two models download on first use and run on CPU in a few minutes.
"""
import csv
import glob
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")  # so event names with special characters print on Windows
from sentence_transformers import CrossEncoder, SentenceTransformer, util

# Cutoffs chosen on the tuning half of the labeled links (eval_links.py)
NAME_06 = 0.6    # names-only filter: cosine similarity of plan name vs. outcome name
NAME_LOW = 0.4   # cascade step 1: names must be at least this similar
NLI_CUT = 0.306  # cascade step 2: entailment probability that the outcome evidence supports the plan

# Raw LoCoMo conversations, used to look up the text of each evidence turn
with open("flat_rag_baseline/data/locomo10.json", "r", encoding="utf-8") as f:
    all_convs = json.load(f)


def load(conv_id):
    """Load one conversation's events and turns.

    Returns two dicts:
        events: event ID -> event (from <conv>_events_corrected.json)
        turns:  turn ID (e.g. 'D2:7') -> 'speaker: text' (from locomo10.json)
    """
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


# Step 1 model: sentence embeddings for comparing event names
emb = SentenceTransformer("all-MiniLM-L6-v2")
# Step 2 model: NLI cross-encoder; its output labels are [contradiction, entailment, neutral]
nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768")

for path in sorted(glob.glob("ingestion/out/conv-*_outcome_links.csv")):
    # e.g. "ingestion/out/conv-30_outcome_links.csv" -> "conv-30"
    conv_id = path.replace("\\", "/").split("/")[-1].replace("_outcome_links.csv", "")
    events, turns = load(conv_id)
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    # Only rows with an outcome are real links; rows without one are open plans
    links = [r for r in rows if r["outcome_id"]]

    # Step 1 inputs: embed the plan names and the outcome names
    names_p = emb.encode([r["plan_name"] for r in links])
    names_o = emb.encode([r["outcome_name"] for r in links])

    # Step 2 inputs: premise = the outcome's evidence turns joined together, hypothesis = the plan name
    outcome_text = [" ".join(turns.get(t, "") for t in events[r["outcome_id"]]["evidence"]) for r in links]
    probs = nli.predict(list(zip(outcome_text, [r["plan_name"] for r in links])), apply_softmax=True)

    # Store both scores on each link (temporary columns; not written to the output files)
    for r, a, b, p in zip(links, names_p, names_o, probs):
        r["_name"] = util.cos_sim(a, b).item()  # name similarity, -1 to 1
        r["_nli"] = float(p[1])                 # p[1] = entailment probability

    def keep_06(r):
        """Names-only filter: keep open plans, hand-labeled 'y' links, and links with name similarity >= 0.6."""
        return not r["outcome_id"] or r.get("correct") == "y" or r["_name"] >= NAME_06

    def keep_cascade(r):
        """Cascade filter: keep open plans, hand-labeled 'y' links, and links that pass BOTH steps
        (name similarity >= 0.4 and NLI entailment >= 0.306)."""
        return not r["outcome_id"] or r.get("correct") == "y" or (r["_name"] >= NAME_LOW and r["_nli"] >= NLI_CUT)

    # Write one filtered file per filter, with the same columns as the original
    for suffix, keep in (("06", keep_06), ("cascade", keep_cascade)):
        kept = [r for r in rows if keep(r)]
        out = path.replace("_outcome_links.csv", f"_outcome_links_{suffix}.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            # extrasaction="ignore" drops the temporary _name and _nli columns
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(kept)
        n_links = sum(1 for r in kept if r["outcome_id"])
        print(f"{conv_id}: {suffix:8} kept {n_links:3} of {len(links)} links")