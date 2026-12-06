"""Print each of the 40 plan questions with its gold answer and evidence turns, to check them by hand.

For every question in ingestion/out/plan_questions.csv it prints the question ID, type
(happened / only planned / current stage), conversation, question, gold answer, and the
text of each evidence turn from locomo10.json. Used to confirm that every gold answer is
supported by what was actually said before using the questions to evaluate the systems.

Read-only (prints only, writes no files). Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/show_question_evidence.py
"""
import sys
import csv
import json
sys.stdout.reconfigure(encoding="utf-8")   # so turns with special characters print on Windows

# Raw LoCoMo conversations: conversation ID -> conversation
with open("flat_rag_baseline/data/locomo10.json", "r", encoding="utf-8") as f:
    all_convs = {c["sample_id"]: c["conversation"] for c in json.load(f)}

# turn ID -> "speaker: text", one lookup per conversation
turns = {}
for conv_id, conv in all_convs.items():
    turns[conv_id] = {}
    for key, value in conv.items():
        # session_1, session_2, ... hold the turns; session_1_date_time etc. hold the dates
        if key.startswith("session_") and not key.endswith("date_time"):
            for t in value:
                turns[conv_id][t["dia_id"]] = f'{t["speaker"]}: {t["text"]}'

# Print every plan question with its evidence
with open("ingestion/out/plan_questions.csv", "r", encoding="utf-8") as f:
    for q in csv.DictReader(f):
        print("=" * 80)
        print(f'{q["question_id"]} [{q["question_type"]}] {q["conv"]}')
        print("Q:", q["question"])
        print("A:", q["gold_answer"])
        for tid in q["evidence"].split(";"):   # evidence turns are stored as "D2:7;D4:6"
            print("   ", tid, turns[q["conv"]].get(tid, "?? turn not found"))   # flags a typo in a turn ID
        print()