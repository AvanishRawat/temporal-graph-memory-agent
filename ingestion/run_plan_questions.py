"""Task 2: the 40 plan questions through flat_tfidf, graph_noplan, and graph_hybrid
with three versions of the outcome links: original, names >= 0.6, and the cascade.
Reuses Avanish's graph_query code and Sebastian's evaluate.py without editing them.

Retrieval only (no LLM): for each system it scores hit@k and recall@k (k = 5, 10) on the 40
hand-written plan questions (15 "did it happen", 15 "only planned", 10 "current stage"), by
question type and overall. This tests whether plan status and OutcomeOf links help retrieval,
and whether that depends on link quality (original vs. filtered links).

Outputs (ingestion/out/):
   plan_q_per_question_<system>.csv   one row per question
   plan_q_summary.csv                 hit@k / recall@k by question type, one block per system

IMPORTANT: this was written before the cascade links became the retriever's default.
use_links() swaps the link file by renaming paths that end in "_outcome_links.csv". Since
cascade became the default, the retriever asks for "_outcome_links_cascade.csv" instead, so the
swap no longer happens and every graph_hybrid row would use the cascade links. The saved results
in plan_q_summary.csv are from before that change and are correct. To re-run correctly, build the
systems with GraphRetriever(links="original") / links="06" / links="cascade" instead of use_links().

Run from the repo root (no LLM; see the note above before re-running):
    .venv\\Scripts\\python.exe ingestion/run_plan_questions.py
"""
import sys
from pathlib import Path

import pandas as pd

# Make the repo root importable so graph_query can be found
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import graph_query.graph_retriever as gr
import graph_query.layer2_query as l2
from graph_query.run_eval import load_harness
from graph_query.graph_retriever import SYSTEMS, TFIDF_STORE

QUESTIONS = ROOT / "ingestion" / "out" / "plan_questions.csv"   # the 40 hand-written plan questions
OUT = ROOT / "ingestion" / "out"
KS = [5, 10]   # score the top 5 and top 10 retrieved turns

harness = load_harness()   # Sebastian's evaluation harness (evaluate.py)

# 1. Load the 40 plan questions in the same format load_questions() makes
pq = pd.read_csv(QUESTIONS)
qs = pd.DataFrame({
    "conversation_id": pq["conv"],
    "qa_index": pq["question_id"],
    "category": pq["question_type"],   # question type is used as the "category" for grouping
    "question": pq["question"],
    "answer": pq["gold_answer"],
    "evidence": [harness.clean_evidence([e]) for e in pq["evidence"]],
})
print(f"{len(qs)} questions from {qs.conversation_id.nunique()} conversations")

cols = [f"{m}@{k}" for k in KS for m in ("hit", "recall")]   # hit@5, recall@5, hit@10, recall@10
tables = []   # one summary table per system

def run(name, retrieve):
    """Score one system, save its per-question results, keep its summary."""
    res = harness.evaluate(retrieve, qs, ks=KS)
    res.to_csv(OUT / f"plan_q_per_question_{name}.csv", index=False)
    res[cols] = res[cols].astype(float)
    by_type = res.groupby("category")[cols].mean()   # average per question type
    by_type.loc["ALL"] = res[cols].mean()             # plus an overall row
    by_type.insert(0, "system", name)
    tables.append(by_type)

# 2. Point the retriever at a link file version, without touching the originals
original_read_links = l2.read_links

def use_links(suffix):
    """suffix None = original <conv>_outcome_links.csv, else <conv>_outcome_links_<suffix>.csv

    Works by temporarily replacing layer2_query.read_links with a version that swaps the file
    name. Only paths ending in "_outcome_links.csv" are swapped (see the note in the docstring).
    """
    def read(path):
        p = Path(path)
        if suffix and p.name.endswith("_outcome_links.csv"):
            p = p.with_name(p.name.replace("_outcome_links.csv", f"_outcome_links_{suffix}.csv"))
        return original_read_links(p)
    l2.read_links = read
    gr.GraphRetriever._cache.clear()   # rebuild memories so the new links are loaded

# 3. Run everything
run("flat_tfidf", harness.flat_retriever(TFIDF_STORE))   # baseline: keyword search only

use_links(None)
run("graph_noplan", SYSTEMS["graph_noplan"]())     # graph without plan status / links
run("graph_hybrid", SYSTEMS["graph_hybrid"]())     # graph with the original links

use_links("06")
run("graph_hybrid_links06", SYSTEMS["graph_hybrid"]())   # graph with names >= 0.6 links

use_links("cascade")
run("graph_hybrid_cascade", SYSTEMS["graph_hybrid"]())   # graph with cascade links

use_links(None)   # back to the originals

summary = pd.concat(tables).round(3)
summary.to_csv(OUT / "plan_q_summary.csv")
print(summary.to_string())