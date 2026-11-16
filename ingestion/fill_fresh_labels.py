import csv

FILE = "ingestion/out/fresh_link_sample.csv"

# (plan_id, outcome_id, correct, reason)
LABELS = [
    ("conv-30_s3_e8", "conv-30_s6_e3",  "y", ""),
    ("conv-42_s8_e8", "conv-42_s16_e4", "n", "new recipe plan, not the session 8 one happening"),
    ("conv-47_s1_e5", "conv-47_s15_e1", "n", "introducing pets, not the app"),
    ("conv-47_s1_e7", "conv-47_s3_e7",  "n", "playing other games, not building his own"),
    ("conv-48_s1_e7", "conv-48_s9_e1",  "y", ""),
    ("conv-30_s3_e6", "conv-30_s10_e2", "y", ""),
    ("conv-42_s2_e2", "conv-42_s16_e1", "y", ""),
    ("conv-48_s1_e6", "conv-48_s14_e4", "n", "trying a pose, not teaching"),
    ("conv-48_s1_e6", "conv-48_s21_e1", "n", "attending a retreat, not teaching"),
    ("conv-47_s5_e3", "conv-47_s25_e5", "n", "game design book, not sending the link"),
    ("conv-44_s1_e3", "conv-44_s23_e7", "n", "general hiking memory, not Fox Hollow trail"),
    ("conv-50_s3_e3", "conv-50_s15_e2", "n", "recording a song with Frank Ocean, not the tour"),
    ("conv-47_s22_e3", "conv-47_s25_e4", "n", "John's own game, not the siblings' programs"),
    ("conv-47_s5_e3", "conv-47_s24_e1", "n", "board game, not sending the link"),
    ("conv-49_s3_e2", "conv-49_s9_e1",  "y", "same diet-change goal; seltzer not mentioned"),
    ("conv-50_s3_e3", "conv-50_s9_e3",  "y", ""),
    ("conv-50_s1_e5", "conv-50_s26_e1", "y", ""),
    ("conv-47_s1_e5", "conv-47_s7_e1",  "n", "hiking with dogs, not the app"),
    ("conv-49_s9_e4", "conv-49_s25_e4", "n", "Evan's past kayaking, not Sam's lake visit"),
    ("conv-50_s1_e5", "conv-50_s30_e1", "y", ""),
    ("conv-48_s1_e6", "conv-48_s11_e2", "y", ""),
    ("conv-44_s2_e3", "conv-44_s7_e3",  "y", "still searching; progress on same plan"),
    ("conv-42_s2_e3", "conv-42_s24_e5", "n", "practicing for a new tournament, not hanging out"),
    ("conv-30_s1_e1", "conv-30_s5_e1",  "n", "dance performance, not starting the studio"),
    ("conv-48_s1_e6", "conv-48_s19_e1", "y", ""),
    ("conv-30_s3_e5", "conv-30_s6_e3",  "n", "online store opening, not designing the physical space"),
    ("conv-30_s3_e6", "conv-30_s14_e5", "y", ""),
    ("conv-42_s8_e6", "conv-42_s20_e2", "n", "unclear which recipe; not clearly the ice cream"),
    ("conv-30_s3_e6", "conv-30_s6_e3",  "y", ""),
    ("conv-44_s2_e3", "conv-44_s24_e2", "n", "adopting a dog, not finding the apartment"),
]

labels = {(p, o): (c, why) for p, o, c, why in LABELS}

with open(FILE, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)

matched = 0
for r in rows:
    key = (r["plan_id"], r["outcome_id"])
    if key in labels:
        r["correct"], r["reason"] = labels[key]
        matched += 1

with open(FILE, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

print(f"Labeled {matched} of {len(rows)} rows")