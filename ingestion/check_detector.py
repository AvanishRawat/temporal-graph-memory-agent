"""How often does plan_question() fire on the regular LoCoMo questions? Original vs. broad detector."""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from graph_query.run_eval import load_harness
from graph_query.graph_retriever import DATA_PATH, plan_question

# Same broad detector as run_plan_questions.py
STAGE_RE = re.compile(r"\b(as of|what stage|how far|latest|next step|where was)\b|^(in|by) \w+ \d{4},", re.I)
DID_RE = re.compile(r"(^|,\s*)(did|has|have|was|were)\b", re.I)

def broad_plan_question(question):
    mode = plan_question(question)
    if mode:
        return mode
    if STAGE_RE.search(question):
        return "plan"
    if DID_RE.search(question):
        return "happen"
    return None

harness = load_harness()
qs = harness.load_questions(DATA_PATH)
qs = qs[qs.category != "adversarial"].copy()
print(f"{len(qs)} regular LoCoMo questions\n")

qs["original"] = qs.question.map(plan_question).fillna("none")
qs["broad"] = qs.question.map(broad_plan_question).fillna("none")

print("ORIGINAL detector, by category:")
print(pd.crosstab(qs.category, qs.original, margins=True), "\n")
print("BROAD detector, by category:")
print(pd.crosstab(qs.category, qs.broad, margins=True), "\n")

# A sample of questions only the broad detector catches, to eyeball
new = qs[(qs.original == "none") & (qs.broad != "none")]
print(f"{len(new)} questions newly caught by the broad detector. Sample:")
print(new.sample(min(15, len(new)), random_state=1)[["category", "broad", "question"]].to_string())