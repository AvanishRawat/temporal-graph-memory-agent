"""Task 2: run the 40 plan questions through flat_tfidf, graph_hybrid and graph_noplan,
plus an extra test (graph_hybrid_broad) with a wider plan-question detector.
Reuses Avanish's graph_query code and Sebastian's evaluate.py without editing them."""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import graph_query.graph_retriever as gr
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

# 2. The three systems Avanish asked for
run("flat_tfidf", harness.flat_retriever(TFIDF_STORE))
run("graph_hybrid", SYSTEMS["graph_hybrid"]())
run("graph_noplan", SYSTEMS["graph_noplan"]())

# 3. Extra test: graph_hybrid with a wider plan-question detector
original_detector = gr.plan_question
STAGE_RE = re.compile(r"\b(as of|what stage|how far|latest|next step|where was)\b|^(in|by) \w+ \d{4},", re.I)
DID_RE = re.compile(r"(^|,\s*)(did|has|have|was|were)\b", re.I)

def broad_plan_question(question):
    mode = original_detector(question)   # keep everything Avanish's detector already catches
    if mode:
        return mode
    if STAGE_RE.search(question):        # "As of June 2023, what stage...", "By October 2022, where was..."
        return "plan"
    if DID_RE.search(question):          # "Did X...?", "Has X...?", "Was X...?"
        return "happen"
    return None

print("Original detector:", qs.question.map(original_detector).value_counts(dropna=False).to_dict())
print("Broad detector:   ", qs.question.map(broad_plan_question).value_counts(dropna=False).to_dict())

gr.plan_question = broad_plan_question       # swap in, only inside this script
run("graph_hybrid_broad", SYSTEMS["graph_hybrid"]())
gr.plan_question = original_detector         # put Avanish's back

summary = pd.concat(tables).round(3)
summary.to_csv(OUT / "plan_q_summary.csv")
print(summary.to_string())