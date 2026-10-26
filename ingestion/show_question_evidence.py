import sys
import csv
import json
sys.stdout.reconfigure(encoding="utf-8")

with open("flat_rag_baseline/data/locomo10.json", "r", encoding="utf-8") as f:
    all_convs = {c["sample_id"]: c["conversation"] for c in json.load(f)}

# turn ID -> "speaker: text", one lookup per conversation
turns = {}
for conv_id, conv in all_convs.items():
    turns[conv_id] = {}
    for key, value in conv.items():
        if key.startswith("session_") and not key.endswith("date_time"):
            for t in value:
                turns[conv_id][t["dia_id"]] = f'{t["speaker"]}: {t["text"]}'

with open("ingestion/out/plan_questions.csv", "r", encoding="utf-8") as f:
    for q in csv.DictReader(f):
        print("=" * 80)
        print(f'{q["question_id"]} [{q["question_type"]}] {q["conv"]}')
        print("Q:", q["question"])
        print("A:", q["gold_answer"])
        for tid in q["evidence"].split(";"):
            print("   ", tid, turns[q["conv"]].get(tid, "?? turn not found"))
        print()