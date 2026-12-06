"""Draw a fresh random sample of linker links that were never labeled before.

Collects every proposed plan -> outcome link in the nine conversations other than conv-26,
removes every link already in an earlier labeled sample (so no link is labeled twice), and
writes a random sample with empty "correct" and "reason" columns to fill in by hand.

This file was edited and re-run once per fresh sample:
   fresh_link_sample.csv    seed 2026, 30 links  (OLD = b4 sample)
   fresh_link_sample_2.csv  seed 2027, 30 links  (OLD = b4 + fresh 1)
   fresh_link_sample_3.csv  seed 2028, 60 links  (OLD = b4 + fresh 1 + fresh 2)  <- current settings
Together with the first 30-link sample (sample_links.py) these make the 150 labeled links used
to tune and test the cascade filter (see link_split.py).

Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/sample_fresh_links.py
Note: re-running overwrites OUT, including any hand labels already in it.
"""
import csv, glob, random

# Earlier samples whose links must not be drawn again, and the file to write
OLD = ["ingestion/out/b4_link_sample.csv", "ingestion/out/fresh_link_sample.csv", "ingestion/out/fresh_link_sample_2.csv"]
OUT = "ingestion/out/fresh_link_sample_3.csv"

# Links already checked in the earlier samples, as (plan ID, outcome ID) pairs
used = set()
for path in OLD:
    with open(path, encoding="utf-8") as f:
        used |= {(r["plan_id"], r["outcome_id"]) for r in csv.DictReader(f)}

# Every link from the other 9 conversations, minus the ones already used
pool = []
for path in sorted(glob.glob("ingestion/out/conv-*_outcome_links.csv")):
    if "conv-26" in path:      # same as the first sample: other 9 conversations only
        continue
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # skip rows with no outcome (open plans / duplicate flags) and links labeled before
            if r["outcome_id"] and (r["plan_id"], r["outcome_id"]) not in used:
                pool.append(r)

print(f"{len(pool)} links left to sample from")

random.seed(2028)              # fixed seed so the same sample comes out every run
sample = random.sample(pool, 60)   # 60 links, no repeats

# Same columns as the first sample, with empty correct/reason to fill in
fields = ["plan_id", "plan_name", "outcome_id", "outcome_name", "shared_words", "correct", "reason"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")   # drop the linker's other columns
    w.writeheader()
    for r in sample:
        r["correct"] = ""
        r["reason"] = ""
        w.writerow(r)

print(f"Wrote {len(sample)} links to {OUT}")