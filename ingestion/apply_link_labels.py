import csv

# 1. Read your 30 labels: (plan_id, outcome_id) -> y/n
labels = {}
with open("ingestion/out/b4_link_sample.csv", "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        labels[(row["plan_id"], row["outcome_id"])] = row["correct"]

# 2. Which conversations have labels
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
        if key in labels:
            row["correct"] = labels[key]
            filled += 1

    out_path = f"ingestion/out/{conv}_outcome_links_checked.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{conv}: labeled {filled} links -> {out_path}")

print("Total labels:", len(labels))