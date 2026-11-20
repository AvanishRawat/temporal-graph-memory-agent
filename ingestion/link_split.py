"""Combine the 150 hand-labeled links and split them into tune / test halves."""
import csv
import random

FILES = [
    "ingestion/out/b4_link_sample.csv",
    "ingestion/out/fresh_link_sample.csv",
    "ingestion/out/fresh_link_sample_2.csv",
    "ingestion/out/fresh_link_sample_3.csv",
]
OUT = "ingestion/out/labeled_links_150.csv"

rows = []
for path in FILES:
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["source"] = path.split("/")[-1]
            rows.append(r)

ys = [r for r in rows if r["correct"] == "y"]
ns = [r for r in rows if r["correct"] != "y"]
print(f"{len(rows)} labeled links: {len(ys)} correct, {len(ns)} wrong")

# Split the y's and n's separately so each half gets the same mix
random.seed(150)
for group in (ys, ns):
    random.shuffle(group)
    for i, r in enumerate(group):
        r["split"] = "tune" if i < len(group) // 2 else "test"

fields = ["plan_id", "plan_name", "outcome_id", "outcome_name", "shared_words", "correct", "reason", "source", "split"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

for half in ("tune", "test"):
    part = [r for r in rows if r["split"] == half]
    print(f"{half}: {len(part)} links, {sum(r['correct'] == 'y' for r in part)} correct")
print(f"Wrote {OUT}")