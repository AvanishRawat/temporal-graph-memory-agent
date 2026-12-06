"""Copy the hand labels from the first 30-link sample into per-conversation link files.

Reads the y/n labels from ingestion/out/b4_link_sample.csv and, for every conversation that
has at least one labeled link, writes a copy of its links file with the "correct" column filled
in for the labeled rows:
   ingestion/out/<conv>_outcome_links.csv  ->  ingestion/out/<conv>_outcome_links_checked.csv
The original <conv>_outcome_links.csv is not changed. Unlabeled rows keep their "correct" value.

Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/apply_link_labels.py
Note: re-running rewrites every <conv>_outcome_links_checked.csv from the current links file,
so any edits made by hand in a _checked file would be lost.
"""
import csv

# 1. Read your 30 labels: (plan_id, outcome_id) -> y/n
labels = {}
with open("ingestion/out/b4_link_sample.csv", "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        labels[(row["plan_id"], row["outcome_id"])] = row["correct"]

# 2. Which conversations have labels ("conv-30_s5_e2" -> "conv-30")
convs = sorted({plan_id.rsplit("_", 2)[0] for plan_id, _ in labels})

# 3. For each one, copy its links file and fill in `correct` for the labeled rows
for conv in convs:
    with open(f"ingestion/out/{conv}_outcome_links.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        rows = list(reader)

    filled = 0
    for row in rows:
        key = (row["plan_id"], row["outcome_id"])
        if key in labels:                  # this link was in the labeled sample
            row["correct"] = labels[key]   # y = correct link, n = wrong link
            filled += 1

    # Write the labeled copy next to the original (same columns)
    out_path = f"ingestion/out/{conv}_outcome_links_checked.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{conv}: labeled {filled} links -> {out_path}")

print("Total labels:", len(labels))