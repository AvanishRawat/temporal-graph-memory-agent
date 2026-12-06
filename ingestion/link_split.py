"""Combine the 150 hand-labeled links and split them into tune / test halves.

The 150 links come from four hand-labeled samples of linker output (the nine conversations
other than conv-26): the first 30-link sample plus three fresh samples (30, 30 and 60 links)
drawn by sample_fresh_links.py so no link was labeled twice.

The split is stratified: correct (y) and wrong (n) links are shuffled and halved separately, so
the tune and test halves have the same mix of correct links. The seed is fixed (150), so the
split is the same every run.

Pipeline: link_split.py -> score_links.py -> eval_links.py

Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/link_split.py
"""
import csv
import random

# The four hand-labeled samples (30 + 30 + 30 + 60 = 150 links)
FILES = [
    "ingestion/out/b4_link_sample.csv",      # first sample (30 links)
    "ingestion/out/fresh_link_sample.csv",   # fresh sample 1 (30 links, seed 2026)
    "ingestion/out/fresh_link_sample_2.csv", # fresh sample 2 (30 links, seed 2027)
    "ingestion/out/fresh_link_sample_3.csv", # fresh sample 3 (60 links, seed 2028)
]
OUT = "ingestion/out/labeled_links_150.csv"

rows = []
for path in FILES:
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["source"] = path.split("/")[-1]   # remember which sample each link came from
            rows.append(r)

ys = [r for r in rows if r["correct"] == "y"]   # links labeled correct
ns = [r for r in rows if r["correct"] != "y"]   # everything else counts as wrong
print(f"{len(rows)} labeled links: {len(ys)} correct, {len(ns)} wrong")

# Split the y's and n's separately so each half gets the same mix
random.seed(150)
for group in (ys, ns):
    random.shuffle(group)
    for i, r in enumerate(group):
        r["split"] = "tune" if i < len(group) // 2 else "test"   # first half -> tune, rest -> test

fields = ["plan_id", "plan_name", "outcome_id", "outcome_name", "shared_words", "correct", "reason", "source", "split"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")   # drop any extra columns from the samples
    w.writeheader()
    w.writerows(rows)

# Check: both halves should have 75 links and about the same number of correct ones
for half in ("tune", "test"):
    part = [r for r in rows if r["split"] == half]
    print(f"{half}: {len(part)} links, {sum(r['correct'] == 'y' for r in part)} correct")
print(f"Wrote {OUT}")