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
import calendar
import json
import re
import string
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from evaluate import CATEGORY_NAMES, load_questions

_ps = PorterStemmer()
_smooth = SmoothingFunction().method1
ABSTAIN_PHRASES = ("no information available", "not mentioned")
DATA_PATH = Path(__file__).resolve().parent / "data" / "locomo10.json"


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


# ------------------------------------------------------- date metrics
# Extra columns for temporal questions, on top of F1/BLEU-1 (which they don't change):
#   date_match         the answer names a date inside the gold date, read at the gold's precision: a day gold needs
#                      that day, a month gold any day of that month or the month itself, a year gold anything in that
#                      year. Relative golds ("The sunday before 25 May 2023", "The week before 9 June 2023") are
#                      resolved with ingestion/date_scorer.gold_span first, so they need the actual day / week.
#   session_date_copy  the answer names the session date of the question's evidence turn as a day, and that day is
#                      not in the gold (the model copied the conversation's DATE line instead of reasoning from it).
# Both are None when the gold has no date that can be read (and for non-temporal questions).
_MONTH_NAMES = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTH_NAMES.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MONTH_NAMES["sept"] = 9
_MON = r"(january|february|march|april|may|june|july|august|september|october|november|december|" \
       r"jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\.?"
_ORD = r"(?:st|nd|rd|th)?"
_YR = r"((?:19|20)\d{2})"
_WEEKDAY = r"(mon|tue|wed|thu|fri|sat|sun)[a-z]*"
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
              "ten": 10, "eleven": 11, "twelve": 12, "a": 1, "an": 1}
_NUM = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)"
_DAY = r"(\d{1,2} [a-z]+ \d{4})"  # a day after normalize_dates


def _month_name(token: str) -> str:
    return calendar.month_name[_MONTH_NAMES[token.lower().rstrip(".")]].lower()


def normalize_dates(text) -> str:
    """Lowercase, one space, and every written-out date as 'd month yyyy' / 'month yyyy' / 'd month':
    '7 May, 2023', 'May 7th, 2023', '2023-05-07', '1:56 pm on 7 May, 2023', '17June, 2023.' -> '7 may 2023'."""
    s = " ".join(str(text).lower().split())
    s = re.sub(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b",
               lambda m: f"{int(m[3])} {calendar.month_name[int(m[2])].lower()} {m[1]}" if 1 <= int(m[2]) <= 12
               else m[0], s)
    s = re.sub(r"\b((?:19|20)\d{2})-(\d{2})\b",
               lambda m: f"{calendar.month_name[int(m[2])].lower()} {m[1]}" if 1 <= int(m[2]) <= 12 else m[0], s)
    s = re.sub(rf"\b{_MON}\s+(\d{{1,2}}){_ORD}\s*(?:-|–|to|and)\s*(\d{{1,2}}){_ORD}(?:,\s*|\s+){_YR}\b",
               lambda m: f"{int(m[2])} {_month_name(m[1])} {m[4]} to {int(m[3])} {_month_name(m[1])} {m[4]}", s)
    s = re.sub(rf"\b(\d{{1,2}}){_ORD}\s*(?:-|–|to|and)\s*(\d{{1,2}}){_ORD}\s+(?:of\s+)?{_MON}(?:,\s*|\s+){_YR}\b",
               lambda m: f"{int(m[1])} {_month_name(m[3])} {m[4]} to {int(m[2])} {_month_name(m[3])} {m[4]}", s)
    s = re.sub(rf"\b{_MON}\s+(\d{{1,2}}){_ORD}\b(?:,\s*|\s+){_YR}\b", lambda m: f"{int(m[2])} {_month_name(m[1])} {m[3]}", s)
    s = re.sub(rf"\b(\d{{1,2}}){_ORD}\s*(?:of\s+)?{_MON}(?:,\s*|\s+){_YR}\b",
               lambda m: f"{int(m[1])} {_month_name(m[2])} {m[3]}", s)
    s = re.sub(rf"\b{_MON}(?:,\s*|\s+)(?:of\s+)?{_YR}\b", lambda m: f"{_month_name(m[1])} {m[2]}", s)
    s = re.sub(rf"\b{_MON}\s+(\d{{1,2}}){_ORD}\b(?!,?\s*\d)", lambda m: f"{int(m[2])} {_month_name(m[1])}", s)
    s = re.sub(rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?{_MON}(?![a-z])(?!,?\s*\d)",
               lambda m: f"{int(m[1])} {_month_name(m[2])}", s)
    return s


def _ingestion():
    """ingestion/date_scorer.gold_span and date_resolver helpers, imported on first use (not changed)."""
    ingestion = str(Path(__file__).resolve().parents[1] / "ingestion")
    if ingestion not in sys.path:
        sys.path.append(ingestion)
    import date_resolver
    import date_scorer
    return date_scorer, date_resolver


def _to_int(word: str) -> int:
    return int(word) if word.isdigit() else _NUM_WORDS[word]


def _relative_span(m: re.Match, said_on):
    """One _RELATIVE_RE match -> (start, end), or None. 'before' / 'of' phrases go through date_scorer.gold_span;
    'week after', 'weekend after' and 'N weeks before', which it doesn't read, are handled here."""
    date_scorer, _ = _ingestion()
    rel, anchor_text = m["rel"], m["anchor"]
    anchor = datetime.strptime(anchor_text, "%d %B %Y").date()
    if m["kind_n"]:  # "two weeks before", "two weekends before"
        if rel != "before":
            return None
        if m["kind_n"] == "weeks":
            k = _to_int(m["n"])
            return anchor - timedelta(days=7 * k), anchor - timedelta(days=7 * (k - 1) + 1)
        return date_scorer.gold_span(f"{m['n']} weekends before {anchor_text}", said_on)
    kind = m["kind"]
    if rel == "after":
        if kind == "week":
            return anchor + timedelta(days=1), anchor + timedelta(days=7)
        if kind == "weekend":
            sat = anchor + timedelta(days=(5 - anchor.weekday()) % 7 or 7)
            return sat, sat + timedelta(days=1)
        return None
    return date_scorer.gold_span(f"the {kind} {rel} {anchor_text}", said_on)


_RELATIVE_RE = re.compile(
    rf"\b(?:on\s+)?(?:the\s+|a\s+)?(?:(?P<n>{_NUM})\s+(?P<kind_n>weekends|weeks)|(?P<kind>{_WEEKDAY}|weekend|week))"
    rf"\s+(?P<rel>before|of|after)\s+(?P<anchor>{_DAY})\b")
_DAY_RE = re.compile(r"\b(\d{1,2}) ([a-z]+) (\d{4})\b")
_DAY_NO_YEAR_RE = re.compile(r"\b(\d{1,2}) ([a-z]+)\b(?! \d)")
_MONTH_YEAR_RE = re.compile(r"\b([a-z]+) (\d{4})\b")
_YEAR_RE = re.compile(rf"\b{_YR}\b")
_YEARS_AGO_RE = re.compile(rf"\b(?:for\s+)?{_NUM}\s+years?(?:\s+ago)?\b")


def date_spans(text, said_on=None) -> list[tuple]:
    """Every date named in a text as (start, end) dates, most specific reading first, no overlapping matches.
    said_on (a date) gives the year for 'd month' with no year and the base for 'N years (ago)'."""
    s = normalize_dates(text)
    spans, used = [], []

    def take(m: re.Match) -> bool:
        if any(m.start() < e and b < m.end() for b, e in used):
            return False
        used.append(m.span())
        return True

    month_no = _MONTH_NAMES.get  # names are full and lowercase after normalize_dates

    for m in _RELATIVE_RE.finditer(s):
        try:
            span = _relative_span(m, said_on)
        except (KeyError, ValueError):  # unknown number word, bad anchor day
            span = None
        if span and take(m):
            spans.append(tuple(span))
    for m in _DAY_RE.finditer(s):
        if month_no(m[2]) and take(m):
            try:
                d = date(int(m[3]), month_no(m[2]), int(m[1]))
            except ValueError:
                continue
            spans.append((d, d))
    for m in _MONTH_YEAR_RE.finditer(s):
        if month_no(m[1]) and take(m):
            y, mo = int(m[2]), month_no(m[1])
            spans.append((date(y, mo, 1), date(y, mo, calendar.monthrange(y, mo)[1])))
    if said_on:
        for m in _DAY_NO_YEAR_RE.finditer(s):
            if month_no(m[2]) and take(m):
                try:
                    d = date(said_on.year, month_no(m[2]), int(m[1]))
                except ValueError:
                    continue
                spans.append((d, d))
        for m in _YEARS_AGO_RE.finditer(s):
            if take(m):
                y = said_on.year - _to_int(m[1])
                spans.append((date(y, 1, 1), date(y, 12, 31)))
    for m in _YEAR_RE.finditer(s):
        if take(m):
            y = int(m[1])
            spans.append((date(y, 1, 1), date(y, 12, 31)))
    bare_month = re.fullmatch(rf"(?:in\s+)?{_MON}\W*", s)  # the whole text is a month: "August", "in May."
    if not spans and bare_month and said_on:
        y, mo = said_on.year, _MONTH_NAMES[bare_month[1]]
        spans.append((date(y, mo, 1), date(y, mo, calendar.monthrange(y, mo)[1])))
    return list(dict.fromkeys(spans))


def gold_date(gold, said_on=None):
    """The gold answer as one (start, end) span: its only date, or the whole range for 'between X and Y' /
    'X to Y' / 'X-Y'. None when it names no date, or several that aren't a range."""
    spans = date_spans(gold, said_on)
    if len(spans) == 1:
        return spans[0]
    if len(spans) == 2 and re.search(r"\b(?:between|to|and)\b|-|–", normalize_dates(gold)):
        return min(a for a, _ in spans), max(b for _, b in spans)
    return None


def date_match(prediction, gold, said_on=None):
    """True if a date in the prediction lies inside the gold date (see the comment above); None if gold has no date."""
    g = gold_date(gold, said_on)
    if g is None:
        return None
    return any(g[0] <= a and b <= g[1] for a, b in date_spans(prediction, said_on))


def session_date_copy(prediction, gold, session_days, said_on=None):
    """True if the prediction names one of session_days (the evidence turns' session dates) as a day and that day
    is not in the gold date. None if the gold has no date or there are no session days."""
    g = gold_date(gold, said_on)
    if g is None or not session_days:
        return None
    named = {a for a, b in date_spans(prediction, said_on) if a == b}
    return any(d in named and not (g[0] <= d <= g[1]) for d in session_days)


@lru_cache(maxsize=None)
def _session_days(data_path: str) -> dict:
    """{conversation_id: {session number: date}} from locomo10.json."""
    _, date_resolver = _ingestion()
    out = {}
    for conv in json.loads(Path(data_path).read_text(encoding="utf-8")):
        c = conv["conversation"]
        out[conv["sample_id"]] = {int(k.split("_")[1]): date_resolver.session_day(v)
                                  for k, v in c.items() if re.fullmatch(r"session_\d+_date_time", k)}
    return out


def evidence_days(conversation_id, evidence, data_path=None) -> list:
    """Session dates of the evidence turns ('D4:6' -> date of session 4), earliest first; [] if unknown."""
    days = _session_days(str(data_path or DATA_PATH)).get(conversation_id, {})
    found = {days[int(s)] for s in re.findall(r"D(\d+):\d+", " ".join(map(str, evidence or []))) if int(s) in days}
    return sorted(found)


def add_date_metrics(scored: pd.DataFrame, data_path=None) -> pd.DataFrame:
    """scored with date_match and session_date_copy columns (temporal rows only; None elsewhere)."""
    dm, sc = [], []
    has_evidence = "evidence" in scored
    for r in scored.itertuples():
        if r.category != "temporal":
            dm.append(None)
            sc.append(None)
            continue
        days = evidence_days(r.conversation_id, r.evidence, data_path) if has_evidence else []
        said_on = days[0] if days else None
        dm.append(date_match(r.prediction, r.answer, said_on))
        sc.append(session_date_copy(r.prediction, r.answer, days, said_on))
    return scored.assign(date_match=pd.Series(dm, index=scored.index, dtype=object),
                         session_date_copy=pd.Series(sc, index=scored.index, dtype=object))


def date_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Temporal questions: how many have a readable gold date, date_match and session_date_copy counts and rates."""
    t = scored[scored.category == "temporal"]
    if "date_match" not in t:
        t = add_date_metrics(t)
    dated = t[t.date_match.notna()]
    n = len(dated)
    row = {"questions": len(t), "gold_dated": n,
           "date_match": int(dated.date_match.astype(bool).sum()),
           "date_match_pct": round(100 * dated.date_match.astype(bool).mean(), 2) if n else None,
           "session_date_copy": int(dated.session_date_copy.fillna(False).astype(bool).sum()),
           "session_date_copy_pct": round(100 * dated.session_date_copy.fillna(False).astype(bool).mean(), 2)
           if n else None}
    return pd.DataFrame([row], index=["temporal"])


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
    return add_date_metrics(df)  # date_match, session_date_copy: extra columns, temporal rows only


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
    ap.add_argument("--category", default=None, choices=sorted(set(CATEGORY_NAMES.values())),
                    help="score only this category (for files from generate_answers.py --category)")
    ap.add_argument("--question-ids", nargs="+", default=None,
                    help="score only these questions, conversation_id:qa_index (as in generate_answers.py)")
    a = ap.parse_args()

    questions = None
    if a.category or a.question_ids:
        from generate_answers import filter_questions
        questions = filter_questions(load_questions(DATA_PATH), a.category, a.question_ids)
    scored, summary = evaluate_answers(a.predictions, questions)
    stem = Path(a.predictions).stem.replace("predictions_", "")
    scored.to_csv(f"results/answers_scored_{stem}.csv", index=False)
    summary.to_csv(f"results/answer_summary_{stem}.csv")
    print(f"{len(scored)} answers scored\n")
    print(summary.to_string())
    if (scored.category == "temporal").any():
        dates = date_summary(scored)
        dates.to_csv(f"results/date_summary_{stem}.csv")
        print("\ntemporal dates (date_match / session_date_copy, of questions with a readable gold date)")
        print(dates.to_string())
