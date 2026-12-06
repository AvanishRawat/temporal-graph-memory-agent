"""Score the plan-question answers: accuracy (LLM judge) by question type, plus LoCoMo F1 and BLEU-1.
Reads ingestion/out/plan_answers_<system>.csv; writes plan_answers_scored_<system>.csv and plan_answers_summary.csv.

The 40 plan questions have three types:
   happened       (15)  the plan happened  -> correct if the judge says the answer says HAPPENED
   only_planned   (15)  it was only planned -> correct if the judge says NOT (didn't happen / not confirmed)
   current_stage  (10)  where a plan stood at a date -> correct if the judge says it matches the gold answer
F1 and BLEU-1 alone can't score these (a correct "No, it didn't happen" shares few words with the gold
answer), so an LLM judge (the same local Qwen model as answer generation) decides correctness.
Judge mistakes were checked by hand and fixed in plan_answer_overrides.csv; those fixes are applied
on top of the judge's verdicts.

Final accuracy (with hand fixes): flat_tfidf 29/40, ev2_emb_noplan 29/40, ev2_emb 32/40,
ev2_emb_cascade 33/40.

Needs Ollama running (one judge call per answer). Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/score_plan_answers.py
"""
import sys
from pathlib import Path

import pandas as pd

# Make the repo root and flat_rag_baseline importable
ROOT = Path(__file__).resolve().parent.parent
FLAT_DIR = ROOT / "flat_rag_baseline"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FLAT_DIR))

import generate_answers as ga                  # shared LLM setup (make_llm)
from answer_scoring import bleu1, f1_score     # LoCoMo's official F1 / BLEU-1

OUT = ROOT / "ingestion" / "out"
SYSTEMS = ["flat_tfidf", "ev2_emb_noplan", "ev2_emb", "ev2_emb_cascade"]   # same order as answer_plan_questions.py

# Judge prompt for "happened" and "only_planned" questions: did the answer say it happened?
HAPPEN_PROMPT = (
    "Question: {q}\nAnswer: {a}\n\n"
    "Does the answer say that the event in the question actually happened?\n"
    "Reply with exactly one word: HAPPENED (it did happen), NOT (it did not happen, was only planned, "
    "or is not confirmed / not mentioned), or UNCLEAR (the answer does not say).")
# Judge prompt for "current_stage" questions: does the answer match the gold answer?
STAGE_PROMPT = (
    "Question: {q}\nCorrect answer: {g}\nAnswer to check: {a}\n\n"
    "Does the answer to check describe the same situation as the correct answer? "
    "Small wording differences are fine. Reply with exactly one word: YES or NO.")

ask, model = ga.make_llm()
print(f"judge model: {model}")

# Hand corrections of judge mistakes (columns: system, question_id, correct, reason)
OVERRIDES = OUT / "plan_answer_overrides.csv"
overrides = pd.read_csv(OVERRIDES) if OVERRIDES.exists() else pd.DataFrame(columns=["system", "question_id", "correct", "reason"])

def first_word(reply):
    """First word of the judge's reply, uppercased and without punctuation ('Happened.' -> 'HAPPENED')."""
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
    df["correct_judge"] = [c for _, c in judged]      # the judge's decision alone
    # hand corrections from plan_answer_overrides.csv (judge mistakes checked by hand)
    fix = overrides[overrides.system == name].set_index("question_id")
    df["hand_fix"] = df.question_id.map(fix["reason"]).fillna("")
    df["correct"] = [bool(fix.loc[q, "correct"]) if q in fix.index else c   # final decision: hand fix if there is one
                     for q, c in zip(df.question_id, df.correct_judge)]
    df["f1"] = [f1_score(p, g) for p, g in zip(df.prediction, df.gold_answer)]
    df["bleu1"] = [bleu1(p, g) for p, g in zip(df.prediction, df.gold_answer)]
    df.drop(columns="prompt").to_csv(OUT / f"plan_answers_scored_{name}.csv", index=False)   # drop the long prompt text

    # One summary row per system (per-type and overall accuracy use the final, hand-fixed decision)
    row = {"system": name}
    for t in ("happened", "only_planned", "current_stage"):
        part = df[df.question_type == t]
        row[f"acc_{t}"] = f"{part.correct.sum()}/{len(part)}"
    row["acc_all_judge"] = f"{df.correct_judge.sum()}/{len(df)}"            # judge only, before hand fixes
    row["acc_all"] = f"{df.correct.sum()}/{len(df)} ({df.correct.mean():.0%})"   # with hand fixes
    row["f1"] = round(100 * df.f1.mean(), 1)
    row["bleu1"] = round(100 * df.bleu1.mean(), 1)
    rows.append(row)
    print(f"{name}: done")

summary = pd.DataFrame(rows).set_index("system")
summary.to_csv(OUT / "plan_answers_summary.csv")
print(summary.to_string())