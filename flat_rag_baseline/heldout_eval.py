"""Held-out significance for the final results: the 9 LoCoMo conversations other than conv-26.

conv-26 was the development conversation (prompts, date rules, embedding-match settings were tuned on it), so the
headline comparison is repeated without it. Nothing is regenerated: this rescores the existing predictions in
results/final/ with the same scoring and tests as run_full_eval.py (imported, not reimplemented):
    - answer_scoring.evaluate_answers: LoCoMo F1 and BLEU-1 per question
    - answer_scoring.add_date_metrics / date_summary: temporal dates right and session-date copies
    - run_full_eval.significance: paired bootstrap (10,000 resamples, seed 492) + Wilcoxon, per category and
      overall (excl. adversarial)
graph_hybrid_ev3_nd_emb is compared with flat_tfidf_gd and with flat_tfidf. Holm correction is applied across
these two overall comparisons (F1 and BLEU-1 each corrected separately). The all-10 difference is shown next to
the held-out one for reference.

    python heldout_eval.py          # writes results/final/significance_heldout.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from answer_scoring import add_date_metrics, date_summary, evaluate_answers
from compare_answers import CATEGORIES
from evaluate import load_questions
from run_full_eval import N_BOOT, OVERALL, SEED, fmt_p, holm, significance

FINAL = Path("results") / "final"
SYSTEM = "graph_hybrid_ev3_nd_emb"
BASELINES = ["flat_tfidf_gd", "flat_tfidf"]
TUNING = "conv-26"
OUT = FINAL / "significance_heldout.md"


def score_all(questions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Score the final all-10 prediction files of SYSTEM and each baseline on the given questions."""
    scored = {}
    for s in [SYSTEM, *BASELINES]:
        path = FINAL / f"predictions_{s}_all.jsonl"
        if not path.exists():
            raise SystemExit(f"no predictions for {s} at {path}")
        scored[s], _ = evaluate_answers(path, questions)
    return scored


def compare(scored: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """SYSTEM vs each baseline (run_full_eval.significance), Holm across the baselines on the overall rows."""
    sig = pd.concat([significance({b: scored[b], SYSTEM: scored[SYSTEM]}, b).assign(baseline=b) for b in BASELINES],
                    ignore_index=True).drop(columns="p_holm_overall_f1")
    sig["p_holm_overall"] = np.nan
    for metric in ("f1", "bleu1"):
        main = (sig.category == OVERALL) & (sig.metric == metric)
        sig.loc[main, "p_holm_overall"] = holm(sig.loc[main, "p_bootstrap"].tolist())
    return sig


def table(held: pd.DataFrame, full: pd.DataFrame, metric: str) -> list[str]:
    """Markdown table rows of held-out significance results for one metric ('f1' or 'bleu1')."""
    name = {"f1": "F1", "bleu1": "BLEU-1"}[metric]
    ref = full[full.metric == metric].set_index(["baseline", "category"])["diff"]
    lines = [f"| Baseline | Category | Questions | {SYSTEM} {name} | Baseline {name} | Diff | 95% CI | p (bootstrap) "
             f"| p (Wilcoxon) | p (Holm, overall) | better / worse | Diff, all 10 |",
             "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|"]
    order = {c: i for i, c in enumerate(CATEGORIES)}
    rows = held[held.metric == metric].sort_values(["baseline", "category"], key=lambda s: s.map(
        {b: i for i, b in enumerate(BASELINES)} if s.name == "baseline" else order))
    for r in rows.itertuples():
        star = " *" if r.p_bootstrap < 0.05 else ""
        holm_p = fmt_p(r.p_holm_overall) if r.category == OVERALL else ""
        lines.append(f"| {r.baseline} | {r.category} | {r.questions} | {r.system_score:.2f} | {r.baseline_score:.2f} | "
                     f"{r.diff:+.2f}{star} | [{r.ci_low:+.2f}, {r.ci_high:+.2f}] | {fmt_p(r.p_bootstrap)} | "
                     f"{fmt_p(r.p_wilcoxon)} | {holm_p} | {r.better} / {r.worse} | "
                     f"{ref.get((r.baseline, r.category), np.nan):+.2f} |")
    return lines


def dates_table(scored: dict[str, pd.DataFrame], full: dict[str, pd.DataFrame]) -> list[str]:
    """Markdown table rows of temporal date metrics (dates right, session-date copies), held-out and all 10."""
    lines = ["| System | Temporal questions | Gold dated | Dates right | % | Session-date copies | % "
             "| Dates right %, all 10 | Copies %, all 10 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in [SYSTEM, *BASELINES]:
        d = date_summary(add_date_metrics(scored[s])).iloc[0]
        f = date_summary(add_date_metrics(full[s])).iloc[0]
        lines.append(f"| {s} | {d.questions:.0f} | {d.gold_dated:.0f} | {d.date_match:.0f} | {d.date_match_pct:.2f} | "
                     f"{d.session_date_copy:.0f} | {d.session_date_copy_pct:.2f} | {f.date_match_pct:.2f} | "
                     f"{f.session_date_copy_pct:.2f} |")
    return lines


if __name__ == "__main__":
    all_q = load_questions()
    held_q = all_q[all_q.conversation_id != TUNING]
    convs = sorted(held_q.conversation_id.unique())

    full_scored = score_all(all_q)
    held_scored = score_all(held_q)
    for s, d in held_scored.items():
        assert TUNING not in set(d.conversation_id) and len(d) == len(held_q), s
    held, full = compare(held_scored), compare(full_scored)

    counts = held_q.category.value_counts()
    md = [f"# Held-out significance: {SYSTEM} vs {' and '.join(BASELINES)}", "",
          f"Questions from the {len(convs)} conversations other than {TUNING} (the tuning conversation): "
          f"{', '.join(convs)}. Existing predictions in {FINAL.as_posix()}/ rescored, nothing regenerated.", "",
          "Held-out questions per category: " + ", ".join(
              f"{c} {counts.get(c, 0)}" for c in CATEGORIES if c != OVERALL)
          + f"; {OVERALL} {int((held_q.category != 'adversarial').sum())}; total {len(held_q)}.", "",
          "## F1 (system minus baseline, 0-100, paired by question)", "", *table(held, full, "f1"), "",
          "## BLEU-1", "", *table(held, full, "bleu1"), "",
          "## Temporal dates (held-out)", "", *dates_table(held_scored, full_scored), "",
          f"* p < 0.05 (bootstrap, uncorrected). Bootstrap: {N_BOOT:,} resamples, seed {SEED}; Wilcoxon signed-rank "
          "drops ties. Holm: across the two overall comparisons (vs flat_tfidf_gd, vs flat_tfidf), F1 and BLEU-1 "
          "separately. 'Diff, all 10' is the same comparison on all 10 conversations.", ""]
    text = "\n".join(md)
    OUT.write_text(text.replace("\n", "\r\n"), encoding="utf-8", newline="")
    held.to_csv(FINAL / "significance_heldout.csv", index=False)
    print(text)
    print(f"wrote {OUT} and {FINAL / 'significance_heldout.csv'}")
