import csv, glob, random

OLD = ["ingestion/out/b4_link_sample.csv", "ingestion/out/fresh_link_sample.csv", "ingestion/out/fresh_link_sample_2.csv"]
OUT = "ingestion/out/fresh_link_sample_3.csv"

# Links already checked in the earlier samples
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
            if r["outcome_id"] and (r["plan_id"], r["outcome_id"]) not in used:
                pool.append(r)

print(f"{len(pool)} links left to sample from")

random.seed(2028)              
sample = random.sample(pool, 60)

# Same columns as the first sample, with empty correct/reason to fill in
fields = ["plan_id", "plan_name", "outcome_id", "outcome_name", "shared_words", "correct", "reason"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in sample:
        r["correct"] = ""
        r["reason"] = ""
        w.writerow(r)

print(f"Wrote {len(sample)} links to {OUT}")