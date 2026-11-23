"""Table 4: temporal questions only, every system scored the same way.

Columns (scores from answer_scoring, date metrics from answer_scoring.add_date_metrics):
  F1, BLEU-1           LoCoMo F1 and smoothed BLEU-1, 0-100
  F1 vs <baseline>     mean paired F1 difference against the first system listed, with a two-sided p from
                       a paired bootstrap (10,000 resamples, as in run_full_eval.py)
  dates right          date_match: the answer gives the gold date (of questions with a readable gold date)
  session-date copies  session_date_copy: the answer names an evidence turn's session date that is not the
                       gold date, i.e. it copied the conversation date instead of working out the event date

Run (after generate_answers.py --category temporal for each system):
    python temporal_table.py flat_tfidf flat_tfidf_gd graph_hybrid graph_hybrid_ev2 graph_hybrid_ev3 \
        --conversations conv-26

Writes results/temporal_comparison_<convs>.csv and .md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from answer_scoring import add_date_metrics, evaluate_answers, read_predictions
from evaluate import load_questions
from run_full_eval import SEED, fmt_p, paired_bootstrap


def score_temporal(system: str, tag: str) -> pd.DataFrame:
    path = Path(f"results/predictions_{system}_{tag}_temporal.jsonl")
    if not path.exists():
        raise SystemExit(f"no predictions for {system}: {path}")
    preds = read_predictions(path)
    questions = load_questions(conversations=sorted(preds.conversation_id.unique()))
    scored, _ = evaluate_answers(path, questions[questions.category == "temporal"])
    return add_date_metrics(scored)


def table(systems: list[str], tag: str) -> tuple[pd.DataFrame, set]:
    scored = {s: score_temporal(s, tag) for s in systems}
    base_name = systems[0]
    base = scored[base_name][["conversation_id", "qa_index", "f1"]].rename(columns={"f1": "f1_base"})
    rows, models = [], set()
    for s, df in scored.items():
        dated = df[df.date_match.notna()]
        m = df.merge(base, on=["conversation_id", "qa_index"])
        diff = ((m.f1 - m.f1_base) * 100).to_numpy()
        p = paired_bootstrap(diff, np.random.default_rng(SEED))[2]
        rows.append({
            "system": s,
            "questions": len(df),
            "F1": round(df.f1.mean() * 100, 2),
            "BLEU-1": round(df.bleu1.astype(float).mean() * 100, 2),
            f"F1 vs {base_name}": "-" if s == base_name else f"{diff.mean():+.2f} (p={fmt_p(p)})",
            "dates right": f"{int(dated.date_match.astype(bool).sum())}/{len(dated)}",
            "session-date copies": int(dated.session_date_copy.fillna(False).astype(bool).sum()),
        })
        models |= set(read_predictions(f"results/predictions_{s}_{tag}_temporal.jsonl").get("model", []))
    return pd.DataFrame(rows), models


def to_markdown(t: pd.DataFrame, tag: str, models: set) -> str:
    cols = list(t.columns)
    lines = ["| " + " | ".join(cols) + " |", "|---|" + "---:|" * (len(cols) - 1)]
    for r in t.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines) + f"""

{tag} temporal questions only; {", ".join(sorted(models)) or "unknown model"}, temperature 0, top-10 retrieval,
LoCoMo QA prompt. flat_tfidf_gd = flat_tfidf with session dates written like LoCoMo gold answers ("8 May 2023"),
the style the ev2/ev3 event lines use. Dates right / session-date copies: answer_scoring.add_date_metrics, of
the questions with a readable gold date. F1 vs baseline: paired bootstrap, 10,000 resamples.
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+", help="first one is the baseline for the paired test")
    ap.add_argument("--conversations", nargs="+", default=["conv-26"])
    a = ap.parse_args()

    tag = "_".join(a.conversations)
    t, models = table(a.systems, tag)
    out = Path(f"results/temporal_comparison_{tag}")
    t.to_csv(out.with_suffix(".csv"), index=False)
    md = to_markdown(t, tag, models)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
