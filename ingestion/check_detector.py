"""How often does plan_question() fire on the regular LoCoMo questions? Original vs. broad detector.

plan_question() (graph_query/graph_retriever.py) decides whether a question is about a plan,
which turns on the plan-status and OutcomeOf logic during retrieval. The original detector only
fired on 10 of our 40 plan questions, so a broader version was tested: it adds "stage" questions
("as of", "what stage", "how far", ...) and "did/has/was ..." questions.

This script checks that the broad version does not fire on too many regular LoCoMo questions
(adversarial excluded): it prints how often each detector fires, by category, plus 15 questions
that only the broad detector catches, to check by eye.

Note: this was written before the broad rules were merged into plan_question(). Since then,
plan_question() already includes them, so the "original" and "broad" columns now come out
nearly the same.

Read-only (prints only, writes no files). Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/check_detector.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

# Make the repo root importable so graph_query can be found
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from graph_query.run_eval import load_harness
from graph_query.graph_retriever import DATA_PATH, plan_question

# Same broad detector as run_plan_questions.py
STAGE_RE = re.compile(r"\b(as of|what stage|how far|latest|next step|where was)\b|^(in|by) \w+ \d{4},", re.I)   # "where is the plan now" questions
DID_RE = re.compile(r"(^|,\s*)(did|has|have|was|were)\b", re.I)   # "did it happen" questions

def broad_plan_question(question):
    """plan_question() plus the broad rules: 'plan' for stage questions, 'happen' for did/has/was questions, else None."""
    mode = plan_question(question)
    if mode:
        return mode
    if STAGE_RE.search(question):
        return "plan"
    if DID_RE.search(question):
        return "happen"
    return None

# Load every LoCoMo question with the shared evaluation harness, minus adversarial ones
harness = load_harness()
qs = harness.load_questions(DATA_PATH)
qs = qs[qs.category != "adversarial"].copy()
print(f"{len(qs)} regular LoCoMo questions\n")

# What each detector says for every question ("none" = not a plan question)
qs["original"] = qs.question.map(plan_question).fillna("none")
qs["broad"] = qs.question.map(broad_plan_question).fillna("none")

print("ORIGINAL detector, by category:")
print(pd.crosstab(qs.category, qs.original, margins=True), "\n")
print("BROAD detector, by category:")
print(pd.crosstab(qs.category, qs.broad, margins=True), "\n")

# A sample of questions only the broad detector catches, to eyeball
new = qs[(qs.original == "none") & (qs.broad != "none")]
print(f"{len(new)} questions newly caught by the broad detector. Sample:")
print(new.sample(min(15, len(new)), random_state=1)[["category", "broad", "question"]].to_string())   # random_state=1: same sample every run