"""Score the plan-question answers: accuracy (LLM judge) by question type, plus LoCoMo F1 and BLEU-1.
Reads ingestion/out/plan_answers_<system>.csv; writes plan_answers_scored_<system>.csv and plan_answers_summary.csv."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FLAT_DIR = ROOT / "flat_rag_baseline"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FLAT_DIR))

import generate_answers as ga
from answer_scoring import bleu1, f1_score

OUT = ROOT / "ingestion" / "out"
SYSTEMS = ["flat_tfidf", "ev2_emb_noplan", "ev2_emb", "ev2_emb_cascade"]

HAPPEN_PROMPT = (
    "Question: {q}\nAnswer: {a}\n\n"
    "Does the answer say that the event in the question actually happened?\n"
    "Reply with exactly one word: HAPPENED (it did happen), NOT (it did not happen, was only planned, "
    "or is not confirmed / not mentioned), or UNCLEAR (the answer does not say).")
STAGE_PROMPT = (
    "Question: {q}\nCorrect answer: {g}\nAnswer to check: {a}\n\n"
    "Does the answer to check describe the same situation as the correct answer? "
    "Small wording differences are fine. Reply with exactly one word: YES or NO.")

ask, model = ga.make_llm()
print(f"judge model: {model}")

OVERRIDES = OUT / "plan_answer_overrides.csv"
overrides = pd.read_csv(OVERRIDES) if OVERRIDES.exists() else pd.DataFrame(columns=["system", "question_id", "correct", "reason"])

def first_word(reply):
    words = reply.strip().split()
    return words[0].strip(".,:;!*").upper() if words else ""

def judge(r):
    """(verdict, correct) for one answer."""
    if r.question_type == "current_stage":
        verdict = first_word(ask(STAGE_PROMPT.format(q=r.question, g=r.gold_answer, a=r.prediction)))
        return verdict, verdict == "YES"
    verdict = first_word(ask(HAPPEN_PROMPT.format(q=r.question, a=r.prediction)))
    if r.question_type == "happened":
        return verdict, verdict == "HAPPENED"
    return verdict, verdict == "NOT"          # only_planned: right answer is "didn't happen / not confirmed"

rows = []
for name in SYSTEMS:
    path = OUT / f"plan_answers_{name}.csv"
    if not path.exists():
        print(f"{name}: no answers yet, skipping")
        continue
    df = pd.read_csv(path, keep_default_na=False)
    judged = [judge(r) for r in df.itertuples()]
    df["verdict"] = [v for v, _ in judged]
    df["correct_judge"] = [c for _, c in judged]
    # hand corrections from plan_answer_overrides.csv (judge mistakes checked by hand)
    fix = overrides[overrides.system == name].set_index("question_id")
    df["hand_fix"] = df.question_id.map(fix["reason"]).fillna("")
    df["correct"] = [bool(fix.loc[q, "correct"]) if q in fix.index else c
                     for q, c in zip(df.question_id, df.correct_judge)]
    df["f1"] = [f1_score(p, g) for p, g in zip(df.prediction, df.gold_answer)]
    df["bleu1"] = [bleu1(p, g) for p, g in zip(df.prediction, df.gold_answer)]
    df.drop(columns="prompt").to_csv(OUT / f"plan_answers_scored_{name}.csv", index=False)

    row = {"system": name}
    for t in ("happened", "only_planned", "current_stage"):
        part = df[df.question_type == t]
        row[f"acc_{t}"] = f"{part.correct.sum()}/{len(part)}"
    row["acc_all_judge"] = f"{df.correct_judge.sum()}/{len(df)}"
    row["acc_all"] = f"{df.correct.sum()}/{len(df)} ({df.correct.mean():.0%})"
    row["f1"] = round(100 * df.f1.mean(), 1)
    row["bleu1"] = round(100 * df.bleu1.mean(), 1)
    rows.append(row)
    print(f"{name}: done")

summary = pd.DataFrame(rows).set_index("system")
summary.to_csv(OUT / "plan_answers_summary.csv")
print(summary.to_string())