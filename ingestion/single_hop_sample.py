"""Single-hop error analysis: questions where flat_tfidf_gd beat graph_hybrid_ev3_nd_emb on F1.
Writes all of them to single_hop_losses.csv and a random 20 to single_hop_sample.csv (label column to fill in)."""
import ast
import json

import pandas as pd

FINAL = "flat_rag_baseline/results/final"
FLAT, GRAPH = "flat_tfidf_gd", "graph_hybrid_ev3_nd_emb"
KEY = ["conversation_id", "qa_index"]

def load(system):
    scored = pd.read_csv(f"{FINAL}/answers_scored_{system}_all.csv", keep_default_na=False)
    with open(f"{FINAL}/predictions_{system}_all.jsonl", encoding="utf-8") as f:
        preds = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    return scored.merge(preds[KEY + ["retrieved"]], on=KEY, how="left")

flat, graph = load(FLAT), load(GRAPH)
df = flat[KEY + ["category", "question", "answer", "evidence", "prediction", "f1", "retrieved"]].merge(
    graph[KEY + ["prediction", "f1", "retrieved"]], on=KEY, suffixes=("_flat", "_graph"))

# evidence is saved as text like "['D1:3', 'D2:5']"; turn it back into a list
df["evidence"] = df["evidence"].apply(lambda e: ast.literal_eval(e) if isinstance(e, str) and e.startswith("[") else [])

def found(row, side):
    """Did this system retrieve at least one evidence turn?"""
    got = row[f"retrieved_{side}"]
    return bool(set(row["evidence"]) & set(got)) if isinstance(got, list) else False

losses = df[(df.category == "single-hop") & (df.f1_flat > df.f1_graph)].copy()
losses["gold_in_flat"] = losses.apply(found, axis=1, side="flat")
losses["gold_in_graph"] = losses.apply(found, axis=1, side="graph")
print(f"{len(losses)} single-hop questions where flat beat the graph system")
print(pd.crosstab(losses.gold_in_flat, losses.gold_in_graph, rownames=["gold in flat"], colnames=["gold in graph"]))

losses.to_csv("ingestion/out/single_hop_losses.csv", index=False)
sample = losses.sample(20, random_state=492).copy()
sample["label"] = ""
sample["note"] = ""
sample.to_csv("ingestion/out/single_hop_sample.csv", index=False)
print("Wrote ingestion/out/single_hop_losses.csv and ingestion/out/single_hop_sample.csv (20 rows)")