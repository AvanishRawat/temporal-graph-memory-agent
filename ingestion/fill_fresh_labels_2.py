"""Write the hand labels for the second fresh sample into fresh_link_sample_2.csv.

Each label says whether a plan -> outcome link from the linker is correct (y) or wrong (n), with
a short reason for the wrong ones. Labels were decided after reading each link's evidence turns
(printed by show_link_evidence.py). Rows are matched by (plan_id, outcome_id); the file is
updated in place, and rows not listed here keep whatever label they had.

Safe to re-run: it writes the same labels into the same rows every time.
fill_fresh_labels.py and fill_fresh_labels_3.py do the same for the other two fresh samples.

Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/fill_fresh_labels_2.py
"""
import csv

FILE = "ingestion/out/fresh_link_sample_2.csv"   # sample drawn by sample_fresh_links.py (seed 2027)

# (plan_id, outcome_id, correct, reason)   y = correct link, n = wrong link
LABELS = [
    ("conv-30_s3_e10", "conv-30_s5_e2",  "n", "new fashion piece, not the store opening"),
    ("conv-47_s1_e7",  "conv-47_s24_e6", "n", "streaming games, not building his own game"),
    ("conv-30_s3_e5",  "conv-30_s14_e2", "n", "online store, not designing the physical space"),
    ("conv-30_s1_e1",  "conv-30_s9_e2",  "n", "childhood dance classes, not starting the studio"),
    ("conv-49_s22_e3", "conv-49_s23_e1", "y", "same marriage announcement plan"),
    ("conv-43_s2_e3",  "conv-43_s6_e3",  "n", "attending a game, not a brand collaboration"),
    ("conv-44_s9_e5",  "conv-44_s10_e2", "n", "doggy playdate, not visiting the daycare"),
    ("conv-48_s26_e6", "conv-48_s29_e6", "n", "reading a book, not sorting books"),
    ("conv-41_s15_e1", "conv-41_s27_e4", "n", "memorial visit, not the veterans project"),
    ("conv-44_s2_e3",  "conv-44_s11_e3", "n", "planning a hike, not finding the apartment"),
    ("conv-50_s5_e3",  "conv-50_s19_e3", "n", "restoring a car, not building a custom one"),
    ("conv-43_s15_e2", "conv-43_s16_e1", "y", "progress on the same novel"),
    ("conv-48_s1_e7",  "conv-48_s22_e3", "n", "her own yoga session, not sharing yoga"),
    ("conv-41_s15_e1", "conv-41_s27_e1", "n", "different veterans activity, not the petition project"),
    ("conv-42_s8_e6",  "conv-42_s22_e1", "n", "a newer recipe, not the ice cream"),
    ("conv-42_s18_e2", "conv-42_s20_e6", "n", "baking tips, not sharing the recipe"),
    ("conv-48_s8_e5",  "conv-48_s19_e2", "n", "different gift by a different person"),
    ("conv-30_s3_e5",  "conv-30_s10_e2", "n", "online store, not designing the physical space"),
    ("conv-49_s3_e3",  "conv-49_s8_e1",  "y", "same diet-change goal"),
    ("conv-50_s1_e5",  "conv-50_s21_e1", "y", ""),
    ("conv-43_s8_e4",  "conv-43_s21_e3", "n", "violin, not piano"),
    ("conv-42_s19_e5", "conv-42_s27_e6", "n", "a later park day, not that weekend off"),
    ("conv-30_s3_e5",  "conv-30_s5_e2",  "n", "new fashion piece, not designing the space"),
    ("conv-42_s8_e6",  "conv-42_s20_e3", "n", "cupcakes, not the ice cream"),
    ("conv-49_s9_e4",  "conv-49_s22_e2", "n", "Evan's mountain drive, not Sam's lake visit"),
    ("conv-47_s1_e1",  "conv-47_s20_e1", "n", "online group, not the class he signed up for"),
    ("conv-48_s1_e6",  "conv-48_s2_e4",  "n", "visiting her old home, not teaching"),
    ("conv-42_s6_e3",  "conv-42_s17_e4", "n", "Joanna's book, not Nate's writing"),
    ("conv-41_s7_e5",  "conv-41_s25_e3", "y", "he now goes to a yoga studio regularly"),
    ("conv-43_s3_e7",  "conv-43_s6_e3",  "n", "general comment on stadium games, not the Seattle game"),
]

# Look-up table: (plan_id, outcome_id) -> (correct, reason)
labels = {(p, o): (c, why) for p, o, c, why in LABELS}

with open(FILE, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)

# Fill in correct/reason for every row that has a label
matched = 0
for r in rows:
    key = (r["plan_id"], r["outcome_id"])
    if key in labels:
        r["correct"], r["reason"] = labels[key]
        matched += 1

# Overwrite the sample file with the labels filled in (same columns)
with open(FILE, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

print(f"Labeled {matched} of {len(rows)} rows")   # should be 30 of 30