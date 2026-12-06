"""Single-hop error analysis: questions where flat_tfidf_gd beat graph_hybrid_ev3_nd_emb on F1.
Writes all of them to single_hop_losses.csv and a random 20 to single_hop_sample.csv (label column to fill in).

Uses the final run (flat_rag_baseline/results/final/, all 10 conversations): the scored answers for
both systems plus the turns each system retrieved. A "loss" is a single-hop question where the flat
baseline's F1 is higher than the graph system's.

For each loss it checks whether each system's 10 retrieved turns include a gold evidence turn,
and prints the crosstab. Result: 279 losses; the gold turn was retrieved by flat only in 168 (60%),
by both in 69 (25%), by neither in 40 (14%), and by the graph only in 2. So most of the loss comes
from retrieval: the graph's event turns push out the turn that answers the question.

Next steps: single_hop_review.py (readable review file), fill_single_hop_labels.py (hand labels).

Run from the repo root (no models):
    .venv\\Scripts\\python.exe ingestion/single_hop_sample.py
Note: re-running rewrites single_hop_sample.csv with empty labels; run fill_single_hop_labels.py
again afterwards to put the labels back.
"""
import ast
import json

import pandas as pd

FINAL = "flat_rag_baseline/results/final"                  # the final evaluation run
FLAT, GRAPH = "flat_tfidf_gd", "graph_hybrid_ev3_nd_emb"   # fair baseline vs. main system
KEY = ["conversation_id", "qa_index"]                      # identifies one question

def load(system):
    """Scored answers for one system, plus the turn IDs it retrieved for each question."""
    scored = pd.read_csv(f"{FINAL}/answers_scored_{system}_all.csv", keep_default_na=False)
    with open(f"{FINAL}/predictions_{system}_all.jsonl", encoding="utf-8") as f:
        preds = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    return scored.merge(preds[KEY + ["retrieved"]], on=KEY, how="left")

# One row per question with both systems side by side (columns ending in _flat / _graph)
flat, graph = load(FLAT), load(GRAPH)
df = flat[KEY + ["category", "question", "answer", "evidence", "prediction", "f1", "retrieved"]].merge(
    graph[KEY + ["prediction", "f1", "retrieved"]], on=KEY, suffixes=("_flat", "_graph"))

# evidence is saved as text like "['D1:3', 'D2:5']"; turn it back into a list
df["evidence"] = df["evidence"].apply(lambda e: ast.literal_eval(e) if isinstance(e, str) and e.startswith("[") else [])

def found(row, side):
    """Did this system retrieve at least one evidence turn?"""
    got = row[f"retrieved_{side}"]
    return bool(set(row["evidence"]) & set(got)) if isinstance(got, list) else False

# Losses: single-hop questions where flat scored higher F1 than the graph system
losses = df[(df.category == "single-hop") & (df.f1_flat > df.f1_graph)].copy()
losses["gold_in_flat"] = losses.apply(found, axis=1, side="flat")
losses["gold_in_graph"] = losses.apply(found, axis=1, side="graph")
print(f"{len(losses)} single-hop questions where flat beat the graph system")
print(pd.crosstab(losses.gold_in_flat, losses.gold_in_graph, rownames=["gold in flat"], colnames=["gold in graph"]))

losses.to_csv("ingestion/out/single_hop_losses.csv", index=False)
sample = losses.sample(20, random_state=492).copy()   # random 20 to read by hand (seed 492, same every run)
sample["label"] = ""   # filled in by fill_single_hop_labels.py
sample["note"] = ""
sample.to_csv("ingestion/out/single_hop_sample.csv", index=False)
print("Wrote ingestion/out/single_hop_losses.csv and ingestion/out/single_hop_sample.csv (20 rows)")