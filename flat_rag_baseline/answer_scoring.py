"""Answer-level scoring: F1 and BLEU-1 per LoCoMo question category.

F1 follows LoCoMo's official evaluation code (snap-research/locomo,
task_eval/evaluation.py) so our numbers are comparable with GAM and Mem0:
  - lowercase, strip punctuation, drop a/an/the/and, Porter-stem each token
  - single-hop, temporal, open-domain: token F1 against the gold answer
    (open-domain gold answers are cut at the first ';', as in LoCoMo)
  - multi-hop: split both answers on ',' and average the best match per gold part
  - adversarial: 1 if the prediction says "not mentioned" / "no information
    available", else 0 (the system should abstain)

BLEU-1 is unigram BLEU with smoothing, the way Mem0 and GAM report it. It is
not defined for adversarial questions (no gold answer), so those rows are blank.

Input: a predictions file (CSV or JSONL) with columns
    conversation_id, qa_index, prediction
where qa_index is the question's position in that conversation's "qa" list.
An optional "question" column is checked against the dataset to catch
misaligned qa_index values. Questions with no prediction score 0.

Run:
    python answer_scoring.py results/predictions_flat_tfidf_conv-26.jsonl

From Python:
    score_answer("Caroline", "Caroline", "single-hop")   # {"f1": 1.0, "bleu1": 1.0}
    evaluate_answers("results/predictions_flat_tfidf_conv-26.jsonl")  # per-category table
"""
from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from evaluate import CATEGORY_NAMES, load_questions

_ps = PorterStemmer()
_smooth = SmoothingFunction().method1
ABSTAIN_PHRASES = ("no information available", "not mentioned")


# ------------------------------------------------- LoCoMo's F1 (verbatim logic)
def normalize_answer(s: str) -> str:
    s = str(s).replace(",", "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    pred = [_ps.stem(w) for w in normalize_answer(prediction).split()]
    gold = [_ps.stem(w) for w in normalize_answer(ground_truth).split()]
    same = sum((Counter(pred) & Counter(gold)).values())
    if same == 0:
        return 0.0
    p, r = same / len(pred), same / len(gold)
    return 2 * p * r / (p + r)


def f1_multi(prediction: str, ground_truth: str) -> float:
    preds = [p.strip() for p in str(prediction).split(",")]
    golds = [g.strip() for g in str(ground_truth).split(",")]
    return float(np.mean([max(f1_score(p, g) for p in preds) for g in golds]))


def is_abstention(prediction: str) -> bool:
    return any(x in str(prediction).lower() for x in ABSTAIN_PHRASES)


def locomo_f1(prediction: str, answer, category: str) -> float:
    if category == "adversarial":
        return 1.0 if is_abstention(prediction) else 0.0
    answer = str(answer)
    if category == "open-domain":
        answer = answer.split(";")[0].strip()
    if category == "multi-hop":
        return f1_multi(prediction, answer)
    return f1_score(prediction, answer)


# ------------------------------------------------------------------ BLEU-1
def bleu1(prediction: str, answer) -> float:
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(answer).split()
    if not pred or not gold:
        return 0.0
    return float(sentence_bleu([gold], pred, weights=(1, 0, 0, 0), smoothing_function=_smooth))


def score_answer(prediction: str, gold, category: str = "single-hop") -> dict:
    """F1 and BLEU-1 (0-1) for one answer. BLEU-1 is None for adversarial questions."""
    if category not in CATEGORY_NAMES.values():
        raise ValueError(f"unknown category {category!r}; expected one of {list(CATEGORY_NAMES.values())}")
    return {"f1": locomo_f1(prediction, gold, category),
            "bleu1": None if category == "adversarial" else bleu1(prediction, gold)}


# ---------------------------------------------------------------- scoring
def score(predictions: pd.DataFrame, questions: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per question in the predicted conversations. A question with no
    prediction is kept with an empty prediction (scores 0), so a system can't
    raise its average by skipping hard questions."""
    questions = questions if questions is not None else load_questions()
    questions = questions[questions.conversation_id.isin(predictions.conversation_id.unique())]
    cols = ["conversation_id", "qa_index", "prediction"]
    pred = predictions[cols + (["question"] if "question" in predictions else [])]
    if pred.duplicated(["conversation_id", "qa_index"]).any():
        raise ValueError("predictions have duplicate (conversation_id, qa_index) rows")
    df = questions.merge(pred, on=["conversation_id", "qa_index"], how="left",
                         suffixes=("", "_pred"), indicator=True)
    if "question_pred" in df:
        wrong = df[(df._merge == "both") & (df.question_pred.str.strip() != df.question.str.strip())]
        if len(wrong):
            r = wrong.iloc[0]
            raise ValueError(f"{len(wrong)} predictions don't match the dataset question, e.g. "
                             f"{r.conversation_id} qa_index {r.qa_index}: {r.question_pred!r} vs {r.question!r}")
        df = df.drop(columns="question_pred")
    missing = int((df._merge == "left_only").sum())
    if missing:
        print(f"warning: {missing} questions have no prediction; scored as empty answers")
    df = df.drop(columns="_merge")
    df["prediction"] = df["prediction"].fillna("").astype(str)
    df["f1"] = [locomo_f1(p, a, c) for p, a, c in zip(df.prediction, df.answer, df.category)]
    df["bleu1"] = [None if c == "adversarial" else bleu1(p, a)
                   for p, a, c in zip(df.prediction, df.answer, df.category)]
    return df


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    order = ["single-hop", "multi-hop", "temporal", "open-domain", "adversarial"]
    s = scored.assign(bleu1=scored.bleu1.astype(float)).groupby("category").agg(
        questions=("question", "size"), f1=("f1", "mean"), bleu1=("bleu1", "mean"))
    s = s.reindex([c for c in order if c in s.index])
    non_adv = scored[scored.category != "adversarial"]
    s.loc["ALL (excl. adversarial)"] = [len(non_adv), non_adv.f1.mean(), non_adv.bleu1.astype(float).mean()]
    s["f1"] = (s["f1"] * 100).round(2)          # LoCoMo/GAM report 0-100
    s["bleu1"] = (s["bleu1"] * 100).round(2)
    s["questions"] = s["questions"].astype(int)
    return s


def read_predictions(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".jsonl":
        df = pd.DataFrame([json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()])
    else:
        df = pd.read_csv(path, keep_default_na=False)  # keep an answer like "None" as text
    missing = {"conversation_id", "qa_index", "prediction"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df["qa_index"] = df["qa_index"].astype(int)
    return df


def evaluate_answers(path, questions: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score a predictions file from any system. Returns (per-question scores, per-category summary)."""
    scored = score(read_predictions(path), questions)
    return scored, summarize(scored)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", help="CSV or JSONL with conversation_id, qa_index, prediction")
    a = ap.parse_args()

    scored, summary = evaluate_answers(a.predictions)
    stem = Path(a.predictions).stem.replace("predictions_", "")
    scored.to_csv(f"results/answers_scored_{stem}.csv", index=False)
    summary.to_csv(f"results/answer_summary_{stem}.csv")
    print(f"{len(scored)} answers scored\n")
    print(summary.to_string())
