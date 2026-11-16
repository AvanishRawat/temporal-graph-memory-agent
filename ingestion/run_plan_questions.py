"""Task 2: run the 40 plan questions through flat_tfidf, graph_hybrid and graph_noplan.
Reuses Avanish's graph_query code and Sebastian's evaluate.py without editing them."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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
    "category": pq["question_type"],      # group results by your question types
    "question": pq["question"],
    "answer": pq["gold_answer"],
    "evidence": [harness.clean_evidence([e]) for e in pq["evidence"]],  # "D2:7;D4:6" -> ["D2:7", "D4:6"]
})
print(f"{len(qs)} questions from {qs.conversation_id.nunique()} conversations")

# 2. The three systems
systems = {
    "flat_tfidf": harness.flat_retriever(TFIDF_STORE),
    "graph_hybrid": SYSTEMS["graph_hybrid"](),
    "graph_noplan": SYSTEMS["graph_noplan"](),
}

# 3. Run each system and summarize by question type
cols = [f"{m}@{k}" for k in KS for m in ("hit", "recall")]
tables = []
for name, retrieve in systems.items():
    res = harness.evaluate(retrieve, qs, ks=KS)
    res.to_csv(OUT / f"plan_q_per_question_{name}.csv", index=False)
    res[cols] = res[cols].astype(float)
    by_type = res.groupby("category")[cols].mean()
    by_type.loc["ALL"] = res[cols].mean()
    by_type.insert(0, "system", name)
    tables.append(by_type)

summary = pd.concat(tables).round(3)
summary.to_csv(OUT / "plan_q_summary.csv")
print(summary.to_string())