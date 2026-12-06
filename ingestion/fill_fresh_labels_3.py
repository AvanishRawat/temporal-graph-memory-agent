"""Write the hand labels for the third fresh sample into fresh_link_sample_3.csv.

Each label says whether a plan -> outcome link from the linker is correct (y) or wrong (n), with
a short reason for the wrong ones. Labels were decided after reading each link's evidence turns
(printed by show_link_evidence.py). Rows are matched by (plan_id, outcome_id); the file is
updated in place, and rows not listed here keep whatever label they had.

Safe to re-run: it writes the same labels into the same rows every time.
fill_fresh_labels.py and fill_fresh_labels_2.py do the same for the other two fresh samples.

Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/fill_fresh_labels_3.py
"""
import csv

FILE = "ingestion/out/fresh_link_sample_3.csv"   # sample drawn by sample_fresh_links.py (seed 2028, 60 links)

# (plan_id, outcome_id, correct, reason)   y = correct link, n = wrong link
LABELS = [
    ("conv-47_s1_e5",  "conv-47_s2_e5",  "n", "training dogs, not the app"),
    ("conv-42_s2_e3",  "conv-42_s22_e2", "n", "winning a tournament, not hanging out"),
    ("conv-30_s3_e2",  "conv-30_s6_e3",  "y", "store expansion became the online store"),
    ("conv-47_s1_e7",  "conv-47_s2_e1",  "n", "joining a platform, not building his game"),
    ("conv-47_s1_e5",  "conv-47_s9_e4",  "n", "time with pets, not the app"),
    ("conv-42_s20_e5", "conv-42_s28_e2", "n", "cooking alone, not together"),
    ("conv-42_s2_e2",  "conv-42_s14_e1", "y", "rejection is the result of submitting"),
    ("conv-30_s1_e1",  "conv-30_s9_e1",  "y", ""),
    ("conv-42_s6_e3",  "conv-42_s7_e2",  "n", "Joanna's writing, not Nate's"),
    ("conv-44_s1_e3",  "conv-44_s14_e3", "n", "a trail hike, not clearly Fox Hollow"),
    ("conv-47_s1_e5",  "conv-47_s6_e4",  "n", "walking dogs, not the app"),
    ("conv-48_s22_e2", "conv-48_s23_e3", "n", "local meditation spot, not the retreat"),
    ("conv-30_s1_e1",  "conv-30_s5_e6",  "y", "running the business; progress on same plan"),
    ("conv-50_s5_e3",  "conv-50_s7_e2",  "n", "repairing an engine, not building a custom car"),
    ("conv-48_s13_e5", "conv-48_s17_e3", "n", "Jolene's meditation, not the breathing practice"),
    ("conv-50_s3_e3",  "conv-50_s14_e2", "y", ""),
    ("conv-30_s3_e4",  "conv-30_s10_e2", "y", "store expansion became the online store"),
    ("conv-42_s6_e3",  "conv-42_s22_e5", "n", "making a bookmark, not Nate's writing"),
    ("conv-30_s1_e1",  "conv-30_s10_e1", "y", ""),
    ("conv-50_s5_e3",  "conv-50_s12_e2", "n", "childhood memory, not building a custom car"),
    ("conv-44_s1_e3",  "conv-44_s2_e4",  "n", "talking about hiking with dogs, not Fox Hollow"),
    ("conv-48_s1_e7",  "conv-48_s11_e3", "n", "her own practice, not sharing yoga"),
    ("conv-41_s5_e2",  "conv-41_s26_e4", "n", "fire-fighting, not school funding"),
    ("conv-43_s16_e4", "conv-43_s17_e1", "y", ""),
    ("conv-42_s8_e6",  "conv-42_s21_e7", "n", "a tart, not the ice cream"),
    ("conv-47_s21_e3", "conv-47_s23_e4", "n", "James and Samantha at the bar, not the planned meetup"),
    ("conv-48_s1_e7",  "conv-48_s19_e5", "n", "her own yoga at the park, not sharing"),
    ("conv-48_s1_e7",  "conv-48_s4_e2",  "y", "she teaches a yoga class"),
    ("conv-30_s3_e10", "conv-30_s5_e3",  "n", "artist collaboration, not the store opening"),
    ("conv-48_s1_e7",  "conv-48_s11_e2", "y", "props for the class she teaches"),
    ("conv-50_s5_e3",  "conv-50_s27_e3", "n", "restoring a car, not building a custom one"),
    ("conv-47_s19_e4", "conv-47_s23_e1", "y", "progress on the same plan"),
    ("conv-47_s1_e7",  "conv-47_s8_e7",  "n", "playing a game, not building his own"),
    ("conv-42_s2_e3",  "conv-42_s14_e2", "n", "winning a tournament, not hanging out"),
    ("conv-47_s1_e7",  "conv-47_s25_e6", "n", "a magazine, not building his own game"),
    ("conv-44_s1_e5",  "conv-44_s14_e4", "n", "local trail with Toby, not Fox Hollow"),
    ("conv-30_s5_e4",  "conv-30_s14_e3", "y", "progress on the same business"),
    ("conv-42_s2_e3",  "conv-42_s17_e1", "n", "winning a tournament, not hanging out"),
    ("conv-43_s8_e4",  "conv-43_s27_e3", "n", "German, not piano"),
    ("conv-30_s3_e10", "conv-30_s10_e2", "y", ""),
    ("conv-43_s3_e5",  "conv-43_s29_e1", "y", "likely the Gatorade talks from the plan turn"),
    ("conv-30_s3_e8",  "conv-30_s14_e2", "y", ""),
    ("conv-42_s2_e3",  "conv-42_s27_e1", "n", "winning a tournament, not hanging out"),
    ("conv-30_s10_e5", "conv-30_s13_e6", "y", "they keep supporting each other"),
    ("conv-41_s13_e1", "conv-41_s18_e6", "n", "evidence doesn't show it's the boot camp"),
    ("conv-48_s1_e6",  "conv-48_s16_e5", "n", "her own routine, not teaching"),
    ("conv-50_s5_e3",  "conv-50_s22_e2", "n", "restored and modified, not built from scratch"),
    ("conv-50_s6_e2",  "conv-50_s9_e2",  "y", ""),
    ("conv-42_s8_e8",  "conv-42_s21_e4", "n", "a different recipe"),
    ("conv-44_s22_e4", "conv-44_s26_e1", "n", "behaviorist visit, not donating"),
    ("conv-50_s5_e3",  "conv-50_s7_e5",  "n", "repairing an engine, not building a custom car"),
    ("conv-50_s5_e3",  "conv-50_s28_e2", "n", "a blog, not building a custom car"),
    ("conv-48_s1_e6",  "conv-48_s14_e5", "n", "trying a pose, not teaching"),
    ("conv-41_s15_e1", "conv-41_s21_e4", "n", "a march, not the petition project"),
    ("conv-30_s5_e4",  "conv-30_s14_e1", "y", "progress on the same business"),
    ("conv-50_s10_e6", "conv-50_s27_e4", "n", "still hasn't shared the clips"),
    ("conv-50_s27_e2", "conv-50_s30_e3", "y", "continuing the same photography"),
    ("conv-47_s5_e3",  "conv-47_s21_e1", "n", "game with siblings, not sending the link"),
    ("conv-42_s18_e2", "conv-42_s21_e2", "n", "teaching on a show, not sharing the recipe with Joanna"),
    ("conv-48_s3_e3",  "conv-48_s7_e3",  "n", "yoga, not the console"),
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

print(f"Labeled {matched} of {len(rows)} rows")   # should be 60 of 60