"""Early check: precision of the names-only embedding filter at a few cutoffs, on one labeled sample.

Scores each labeled link by the cosine similarity of the plan name vs. the outcome name
(all-MiniLM-L6-v2), then prints every link (highest score first), precision at cutoffs
0.3-0.7, and the 2-word rule on the same links for comparison.

This was the first step toward the cascade filter. It has no tune/test split, so a cutoff that
looks good here can be overfit: 0.5 looked like 80% precision on the first 30 links but fell to
57% on fresh ones. That is why the final cutoffs come from eval_links.py (tune half -> test half).
Results for each sample are saved in ingestion/out/embed_links_*results*.txt.

Run from the repo root (default: the first 30-link sample):
    .venv\\Scripts\\python.exe ingestion/embed_links.py
    .venv\\Scripts\\python.exe ingestion/embed_links.py ingestion/out/fresh_link_sample_3.csv
"""
import csv
from sentence_transformers import SentenceTransformer, util

import sys
# Which labeled sample to score: the file given on the command line, or the first 30-link sample
SAMPLE = sys.argv[1] if len(sys.argv) > 1 else "ingestion/out/b4_link_sample.csv"

# 1. Read the labeled links
with open(SAMPLE, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# 2. Score each plan/outcome pair (1.0 = same meaning, 0 = unrelated)
model = SentenceTransformer("all-MiniLM-L6-v2")
plans = model.encode([r["plan_name"] for r in rows])
outcomes = model.encode([r["outcome_name"] for r in rows])
for i, r in enumerate(rows):
    r["score"] = util.cos_sim(plans[i], outcomes[i]).item()
    r["is_y"] = r["correct"].strip().lower() == "y"   # True if hand-labeled correct

# Print every link, highest score first
rows.sort(key=lambda r: r["score"], reverse=True)
print("score  label | plan | outcome")
for r in rows:
    print(f"{r['score']:.3f}  {r['correct']:>5} | {r['plan_name']} | {r['outcome_name']}")

# 3. Precision at different cutoffs (correct_lost = correct links the cutoff would throw away)
total_y = sum(r["is_y"] for r in rows)
print(f"\nBefore (all links kept): {total_y}/{len(rows)} correct = {total_y/len(rows):.0%}")
print("cutoff  kept  correct  precision  correct_lost")
for cutoff in [0.3, 0.4, 0.5, 0.6, 0.7]:
    kept = [r for r in rows if r["score"] >= cutoff]
    y = sum(r["is_y"] for r in kept)
    prec = y / len(kept) if kept else 0
    print(f"{cutoff:.1f}    {len(kept):4}  {y:7}  {prec:9.0%}  {total_y - y:12}")

# 2-word rule on the same links, for comparison (keep a link only if it shares 2+ words)
two = [r for r in rows if len(r["shared_words"].split(";")) >= 2]
y2 = sum(r["is_y"] for r in two)
print(f"\n2-word rule: kept {len(two)}, correct {y2}, precision {y2/len(two):.0%}, correct_lost {total_y - y2}")