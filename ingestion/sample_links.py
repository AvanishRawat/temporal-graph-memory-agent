"""Draw the first random sample of 30 linker links for hand-labeling (the "B4" sample).

Collects every proposed plan -> outcome link from outcome_linker.py in the nine conversations
other than conv-26, picks 30 at random (fixed seed, so the same 30 come out every run), and
writes them to ingestion/out/b4_link_sample.csv with empty "correct" and "reason" columns to
fill in by hand (y = correct link, n = wrong link).

This sample gave the first linker precision estimate (43%) and is the first of the four
samples combined into the 150 labeled links (see link_split.py). Later samples were drawn by
sample_fresh_links.py, which skips links already in this file.

Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/sample_links.py
Note: re-running overwrites b4_link_sample.csv, including any hand labels in it.
"""
import csv
import glob
import random

random.seed(492)  # fixed seed so the same 30 come out every time

links = []
for path in sorted(glob.glob("ingestion/out/conv-*_outcome_links.csv")):
    if "conv-26" in path:
        continue  # skip conv-26: it was the tuning conversation and its links were checked separately
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["outcome_id"]:  # skip duplicate-flag rows, which have no outcome
                links.append(row)

print("Total links:", len(links))

sample = random.sample(links, 30)                               # 30 links, no repeats
sample.sort(key=lambda r: (r["plan_id"], r["outcome_id"]))      # sort so links from the same plan sit together

with open("ingestion/out/b4_link_sample.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["plan_id", "plan_name", "outcome_id", "outcome_name", "shared_words", "correct", "reason"])
    for r in sample:
        # "correct" and "reason" are left blank to be filled in by hand
        w.writerow([r["plan_id"], r["plan_name"], r["outcome_id"], r["outcome_name"], r["shared_words"], "", ""])

print("Saved ingestion/out/b4_link_sample.csv")