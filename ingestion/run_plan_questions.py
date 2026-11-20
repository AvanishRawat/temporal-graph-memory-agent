"""Task 2: the 40 plan questions through flat_tfidf, graph_noplan, and graph_hybrid
with three versions of the outcome links: original, names >= 0.6, and the cascade.
Reuses Avanish's graph_query code and Sebastian's evaluate.py without editing them."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import graph_query.graph_retriever as gr
import graph_query.layer2_query as l2
from graph_query.run_eval import load_harness
from graph_query.graph_retriever import SYSTEMS, TFIDF_STORE

QUESTIONS = ROOT / "ingestion" / "out" / "plan_questions.csv"
OUT = ROOT / "ingestion" / "out"
KS = [5, 10]

harness = load_harness()

# 1. Load the 40 plan questions in the same format load_questions() makes
pq = pd.read_csv(QUESTIONS)
qs = pd.DataFrame({
    "conversation_id": pq["conv"],
    "qa_index": pq["question_id"],
    "category": pq["question_type"],
    "question": pq["question"],
    "answer": pq["gold_answer"],
    "evidence": [harness.clean_evidence([e]) for e in pq["evidence"]],
})
print(f"{len(qs)} questions from {qs.conversation_id.nunique()} conversations")

cols = [f"{m}@{k}" for k in KS for m in ("hit", "recall")]
tables = []

def run(name, retrieve):
    """Score one system, save its per-question results, keep its summary."""
    res = harness.evaluate(retrieve, qs, ks=KS)
    res.to_csv(OUT / f"plan_q_per_question_{name}.csv", index=False)
    res[cols] = res[cols].astype(float)
    by_type = res.groupby("category")[cols].mean()
    by_type.loc["ALL"] = res[cols].mean()
    by_type.insert(0, "system", name)
    tables.append(by_type)

# 2. Point the retriever at a link file version, without touching the originals
original_read_links = l2.read_links

def use_links(suffix):
    """suffix None = original <conv>_outcome_links.csv, else <conv>_outcome_links_<suffix>.csv"""
    def read(path):
        p = Path(path)
        if suffix and p.name.endswith("_outcome_links.csv"):
            p = p.with_name(p.name.replace("_outcome_links.csv", f"_outcome_links_{suffix}.csv"))
        return original_read_links(p)
    l2.read_links = read
    gr.GraphRetriever._cache.clear()   # rebuild memories so the new links are loaded

# 3. Run everything
run("flat_tfidf", harness.flat_retriever(TFIDF_STORE))

use_links(None)
run("graph_noplan", SYSTEMS["graph_noplan"]())
run("graph_hybrid", SYSTEMS["graph_hybrid"]())

use_links("06")
run("graph_hybrid_links06", SYSTEMS["graph_hybrid"]())

use_links("cascade")
run("graph_hybrid_cascade", SYSTEMS["graph_hybrid"]())

use_links(None)   # back to the originals

summary = pd.concat(tables).round(3)
summary.to_csv(OUT / "plan_q_summary.csv")
print(summary.to_string())