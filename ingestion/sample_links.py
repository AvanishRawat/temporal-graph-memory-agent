import csv
import glob
import random

random.seed(492)  # fixed seed so the same 30 come out every time

links = []
for path in sorted(glob.glob("ingestion/out/conv-*_outcome_links.csv")):
    if "conv-26" in path:
        continue  # conv-26 is frozen until Oct 29
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["outcome_id"]:  # skip duplicate-flag rows, which have no outcome
                links.append(row)

print("Total links:", len(links))

sample = random.sample(links, 30)
sample.sort(key=lambda r: (r["plan_id"], r["outcome_id"]))

with open("ingestion/out/b4_link_sample.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["plan_id", "plan_name", "outcome_id", "outcome_name", "shared_words", "correct", "reason"])
    for r in sample:
        w.writerow([r["plan_id"], r["plan_name"], r["outcome_id"], r["outcome_name"], r["shared_words"], "", ""])

print("Saved ingestion/out/b4_link_sample.csv")