"""Full evaluation in one command: every system on all 10 LoCoMo conversations, F1/BLEU-1 by category,
and a paired significance test of each system against flat_tfidf.

    python run_full_eval.py                                   # main systems, all conversations
    python run_full_eval.py --systems all                     # every system registered in evaluate.SYSTEMS
    python run_full_eval.py --conversations conv-26 --limit 5 # quick smoke test
    python run_full_eval.py --score-only                      # rescore existing predictions, no LLM calls
    python run_full_eval.py --run-name qwen14b                # separate output folder, e.g. for another model

Steps
  1. Answers: generate_answers.py for each system, run as its own process exactly as from the command line
     (same prompt, model and settings for all; the LLM comes from .env / the environment). Resumes where it
     stopped, so it is safe to rerun.
  2. Scores: answer_scoring (LoCoMo F1, BLEU-1) per question, then per category; on temporal questions
     also answer_scoring.date_summary (dates right, session-date copies).
  3. Significance vs the baseline, per category and overall (excl. adversarial), on per-question F1 and
     BLEU-1, paired by question:
       - paired bootstrap of the mean difference (10,000 resamples, fixed seed): 95% CI and two-sided p
       - Wilcoxon signed-rank test (scipy; questions where both systems score the same are dropped)
       - Holm correction of the overall-F1 p-values across the compared systems

Outputs in results/<run-name>/ (default results/full_eval/):
    predictions_<system>_<convs>.jsonl, answers_scored_<system>_<convs>.csv
    scores.csv/.md/.png      F1 and BLEU-1 per category, one column pair per system (chart: up to 5 systems)
    dates.csv                temporal questions: dates right and session-date copies per system
    significance.csv/.md     difference vs the baseline, CI, p-values
    run_info.json            model, systems, conversations, k, date
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from answer_scoring import add_date_metrics, date_summary, evaluate_answers
from compare_answers import CATEGORIES, plot, to_markdown
from evaluate import load_questions

# The main comparison: flat (both date styles), graph turns, and the event systems with and without plan status.
# --systems all runs every system in evaluate.SYSTEMS (ablations included).
SYSTEMS = ["flat_tfidf", "flat_tfidf_gd", "graph", "graph_hybrid", "graph_noplan", "graph_hybrid_ev2",
           "graph_hybrid_ev2_noplan", "graph_hybrid_ev3", "graph_hybrid_ev2_emb", "graph_hybrid_ev2_emb_noplan"]
BASELINE = "flat_tfidf"
OVERALL = "ALL (excl. adversarial)"
N_BOOT, SEED = 10_000, 492


def paired_bootstrap(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """95% CI of the mean difference and a two-sided p-value (share of resampled means on the
    other side of zero, doubled)."""
    means = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return float(lo), float(hi), float(p)


def wilcoxon_p(diff: np.ndarray) -> float:
    nonzero = diff[diff != 0]
    if len(nonzero) < 2:
        return float("nan")
    return float(wilcoxon(nonzero).pvalue)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaN stays NaN)."""
    p = np.array(pvalues, float)
    ok = ~np.isnan(p)
    order = np.argsort(p[ok])
    adj = np.minimum(1, np.maximum.accumulate(p[ok][order] * (ok.sum() - np.arange(ok.sum()))))
    out = np.full(len(p), np.nan)
    out[np.flatnonzero(ok)[order]] = adj
    return out.tolist()


def significance(scored: dict[str, pd.DataFrame], baseline: str) -> pd.DataFrame:
    key = ["conversation_id", "qa_index"]
    base = scored[baseline][key + ["f1", "bleu1"]].rename(columns={"f1": "f1_base", "bleu1": "bleu1_base"})
    rows = []
    for name, df in scored.items():
        if name == baseline:
            continue
        both = df.merge(base, on=key, how="inner")
        groups = [(c, both[both.category == c]) for c in CATEGORIES if c != OVERALL]
        groups.append((OVERALL, both[both.category != "adversarial"]))
        for cat, g in groups:
            if g.empty:
                continue
            for metric in ("f1", "bleu1"):
                if metric == "bleu1" and cat == "adversarial":
                    continue  # BLEU-1 is not defined there
                diff = (g[metric].astype(float) - g[f"{metric}_base"].astype(float)).to_numpy() * 100
                lo, hi, p_boot = paired_bootstrap(diff, np.random.default_rng(SEED))
                rows.append({"system": name, "category": cat, "metric": metric, "questions": len(g),
                             "system_score": round(g[metric].astype(float).mean() * 100, 2),
                             "baseline_score": round(g[f"{metric}_base"].astype(float).mean() * 100, 2),
                             "diff": round(diff.mean(), 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                             "p_bootstrap": p_boot, "p_wilcoxon": wilcoxon_p(diff),
                             "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())})
    sig = pd.DataFrame(rows)
    main = (sig.category == OVERALL) & (sig.metric == "f1")
    sig["p_holm_overall_f1"] = np.nan
    sig.loc[main, "p_holm_overall_f1"] = holm(sig.loc[main, "p_bootstrap"].tolist())
    return sig


def fmt_p(p: float) -> str:
    """The bootstrap cannot resolve p below 1 / N_BOOT."""
    return "nan" if np.isnan(p) else (f"<{1 / N_BOOT:.4f}" if p < 1 / N_BOOT else f"{p:.4f}")


def significance_markdown(sig: pd.DataFrame, baseline: str) -> str:
    f1 = sig[sig.metric == "f1"]
    lines = [f"Difference in F1 vs {baseline} (system minus baseline, 0-100), paired by question.",
             "", "| System | Category | Questions | System F1 | Baseline F1 | Diff | 95% CI | p (bootstrap) | p (Wilcoxon) | better / worse |",
             "|---|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for r in f1.itertuples():
        star = " *" if r.p_bootstrap < 0.05 else ""
        lines.append(f"| {r.system} | {r.category} | {r.questions} | {r.system_score:.2f} | {r.baseline_score:.2f} | "
                     f"{r.diff:+.2f}{star} | [{r.ci_low:+.2f}, {r.ci_high:+.2f}] | {fmt_p(r.p_bootstrap)} | "
                     f"{fmt_p(r.p_wilcoxon)} | {r.better} / {r.worse} |")
    overall = f1[f1.category == OVERALL]
    lines += ["", "Overall F1, Holm-corrected across systems: " + ", ".join(
        f"{r.system} p = {fmt_p(r.p_holm_overall_f1)}" for r in overall.itertuples()),
        "", f"* p < 0.05 (bootstrap, uncorrected). Bootstrap: {N_BOOT:,} resamples, seed {SEED}. "
            "BLEU-1 differences are in significance.csv."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", default=SYSTEMS)
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--conversations", nargs="*", default=None, help="default: all 10")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="first N questions per run (smoke test)")
    ap.add_argument("--run-name", default="full_eval")
    ap.add_argument("--score-only", action="store_true", help="score existing predictions, no LLM calls")
    a = ap.parse_args()

    if a.systems == ["all"]:
        from evaluate import SYSTEMS as REGISTERED
        a.systems = [s for s in REGISTERED if s != "flat_openai"]  # flat_openai needs an OpenAI key and store
    systems = list(dict.fromkeys([a.baseline] + a.systems))
    out_dir = Path("results") / a.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(a.conversations) if a.conversations else "all"

    paths = {}
    for s in systems:
        paths[s] = out_dir / f"predictions_{s}_{tag}.jsonl"
        if not a.score_only:
            cmd = [sys.executable, "generate_answers.py", "--system", s, "--k", str(a.k), "--out", str(paths[s])]
            cmd += ["--conversations", *a.conversations] if a.conversations else []
            cmd += ["--limit", str(a.limit)] if a.limit else []
            print(f"== {s}: answers -> {paths[s]}", flush=True)
            subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parent)

    for s, path in paths.items():
        if not path.exists():
            raise SystemExit(f"no predictions for {s} at {path}; run without --score-only first")
    questions = load_questions(conversations=a.conversations)
    if a.limit:  # smoke test: score only the questions that were answered (else the rest count as 0)
        answered = pd.read_json(paths[a.baseline], lines=True)
        questions = questions.merge(answered[["conversation_id", "qa_index"]], on=["conversation_id", "qa_index"])
    scored, summaries = {}, {}
    for s, path in paths.items():
        df, summary = evaluate_answers(path, questions)
        df.to_csv(out_dir / f"answers_scored_{s}_{tag}.csv", index=False)
        scored[s], summaries[s] = df, summary

    table = pd.concat(summaries, axis=1)
    table = table.reindex([c for c in CATEGORIES if c in table.index])
    table.to_csv(out_dir / "scores.csv")
    (out_dir / "scores.md").write_text(to_markdown(table), encoding="utf-8")
    if len(systems) <= 5:
        plot(table, out_dir / "scores.png")
    if any((d.category == "temporal").any() for d in scored.values()):
        dates = pd.concat({s: date_summary(add_date_metrics(d)) for s, d in scored.items()
                           if (d.category == "temporal").any()}).droplevel(1)
        dates.to_csv(out_dir / "dates.csv", index_label="system")

    sig = significance(scored, a.baseline)
    sig.to_csv(out_dir / "significance.csv", index=False)
    (out_dir / "significance.md").write_text(significance_markdown(sig, a.baseline), encoding="utf-8")

    models = sorted({m for p in paths.values() for m in pd.read_json(p, lines=True).get("model", pd.Series()).dropna()})
    (out_dir / "run_info.json").write_text(json.dumps({
        "date": datetime.now().isoformat(timespec="seconds"), "systems": systems, "baseline": a.baseline,
        "conversations": a.conversations or "all", "k": a.k, "limit": a.limit, "models": models,
        "ollama_model_env": os.getenv("OLLAMA_MODEL"), "questions_scored": {s: len(d) for s, d in scored.items()},
    }, indent=2), encoding="utf-8")
    print(to_markdown(table))
    print(significance_markdown(sig, a.baseline))
    print(f"wrote {out_dir}/")
