"""Hand labels for the 20 sampled single-hop losses (see single_hop_review.txt). Writes them into
single_hop_sample.csv and prints the label counts.

Each of the 20 questions (sampled by single_hop_sample.py from the 279 single-hop questions where
flat_tfidf_gd beat graph_hybrid_ev3_nd_emb) was read in single_hop_review.txt: the question, gold
answer, both answers, both retrieved turn lists and the graph's event lines. It was then given one
of four labels:
   crowded_out     the gold turn is not in the graph's 10 turns; event evidence turns took the slots
   wrong_event     a similar but wrong event was retrieved and the answer followed it
   answer_ignored  the gold turn was retrieved but the model answered from something else
   scoring_quirk   the F1 gap is not a real error: a correct answer worded differently from the
                   gold answer (6), or both systems about equally right or wrong (2)
Result: 8 scoring_quirk, 5 crowded_out, 5 wrong_event, 2 answer_ignored.

Safe to re-run: it writes the same labels into the same rows every time.
Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/fill_single_hop_labels.py
"""
import pandas as pd

FILE = "ingestion/out/single_hop_sample.csv"   # the 20 sampled losses (from single_hop_sample.py)

# (conversation_id, qa_index, label, note)
LABELS = [
    ("conv-41", 136, "crowded_out", "veteran events fill all 10 slots; gold D27:13 in no event; graph abstained"),
    ("conv-47", 85, "crowded_out", "dog events fill the slots; Labrador turn D9:12 in no event"),
    ("conv-47", 76, "crowded_out", "gaming events fill the slots; voice chat turn D4:14 in no event"),
    ("conv-47", 99, "wrong_event", "2 of 3 events are John's volunteering, not James's"),
    ("conv-44", 79, "wrong_event", "event line 'sharing Roasted Chicken recipe' misled the answer"),
    ("conv-47", 127, "wrong_event", "events matched only on 'James'"),
    ("conv-49", 155, "scoring_quirk", "graph answer contains 'peaceful' but is longer"),
    ("conv-44", 121, "scoring_quirk", "correct, worded differently"),
    ("conv-30", 54, "scoring_quirk", "'open and doing well' is correct"),
    ("conv-49", 152, "scoring_quirk", "'Evan's yoga practice' is correct"),
    ("conv-42", 144, "crowded_out", "writing events fill the slots; gold D18:7 in no event"),
    ("conv-30", 4, "scoring_quirk", "both half-right, same F1"),
    ("conv-44", 68, "answer_ignored", "gold D6:2 ranked 1st but answered from another turn"),
    ("conv-50", 133, "wrong_event", "answered from the 10-turn car shop opening event"),
    ("conv-47", 69, "scoring_quirk", "both wrong, near tie"),
    ("conv-47", 131, "wrong_event", "'playing' matched video game events; answered CS:GO"),
    ("conv-41", 69, "scoring_quirk", "correct (old car, Dec 2022), longer"),
    ("conv-48", 64, "answer_ignored", "gold D15:25 retrieved but misread as No"),
    ("conv-50", 155, "scoring_quirk", "correct, longer"),
    ("conv-41", 121, "crowded_out", "21-turn 'chat with Maria' event takes 5 slots; gold D23:1 in no event"),
]

# Look-up table: (conversation, question number) -> (label, note)
labels = {(c, q): (lab, note) for c, q, lab, note in LABELS}
df = pd.read_csv(FILE, keep_default_na=False)   # keep_default_na=False: empty cells stay "" instead of NaN
# Fill the label and note columns; rows without a label get ""
df["label"] = [labels.get((c, int(q)), ("", ""))[0] for c, q in zip(df.conversation_id, df.qa_index)]
df["note"] = [labels.get((c, int(q)), ("", ""))[1] for c, q in zip(df.conversation_id, df.qa_index)]
df.to_csv(FILE, index=False)   # overwrite the sample file with the labels added

print(f"labeled {(df.label != '').sum()} of {len(df)}")   # should be 20 of 20
print(df.label.value_counts().to_string())