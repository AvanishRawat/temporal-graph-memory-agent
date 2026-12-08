"""Routed replay: score the question router by choosing, per question, one of the team's saved final answers.

    flat  = flat_tfidf_gd            (fair, date-formatted flat baseline)
    graph = graph_hybrid_ev3_nd_emb  (final graph system)

The router (question text only) picks graph or flat, and the replay takes that system's saved, already-scored
answer from flat_rag_baseline/results/final/answers_scored_<system>_all.csv. No answer is regenerated and no gold
answer, evidence or category is used to choose a route; categories are used only to report per-category F1.
The oracle upper bound picks the answer with the higher gold-scored F1, so it is a ceiling, not a router.

    python agent/routed_replay.py --split heldout   # the nine conversations other than conv-26
    python agent/routed_replay.py --split conv-26   # the conversation the router was developed on
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.question_router import route_question  # noqa: E402

FINAL = ROOT / "flat_rag_baseline" / "results" / "final"
FLAT, GRAPH = "flat_tfidf_gd", "graph_hybrid_ev3_nd_emb"
OUT_DIR = ROOT / "agent" / "results" / "routing"
DEV_CONV = "conv-26"

# Must equal agent/generate_predictions.py (checked in test_routed_replay.py).
GRAPH_ROUTES = {"historical", "current_state", "change_detection", "plan_outcome"}
FLAT_ROUTES = {"raw_dialogue", "general_fact"}

KEY = ["conversation_id", "qa_index"]
REPORT = [("overall (excl. adversarial)", None), ("temporal", "temporal"), ("single-hop", "single-hop"),
          ("multi-hop", "multi-hop"), ("open-domain", "open-domain")]


def load_answers() -> pd.DataFrame:
    """One row per question: question, category, and each system's prediction and F1 (0-1)."""
    flat = pd.read_csv(FINAL / f"answers_scored_{FLAT}_all.csv", usecols=KEY + ["category", "question",
                                                                              "prediction", "f1"])
    graph = pd.read_csv(FINAL / f"answers_scored_{GRAPH}_all.csv", usecols=KEY + ["prediction", "f1"])
    df = flat.merge(graph, on=KEY, suffixes=("_flat", "_graph"), validate="one_to_one")
    if len(df) != len(flat) or len(df) != len(graph):
        raise ValueError("flat and graph score files cover different questions")
    return df


def frozen_route(question: str) -> bool:
    """True when the router sends the question to graph retrieval."""
    kind = route_question(question).query_type
    if kind not in GRAPH_ROUTES | FLAT_ROUTES:
        raise ValueError(f"unknown route {kind!r}")
    return kind in GRAPH_ROUTES


def routed_f1(df: pd.DataFrame, use_graph: pd.Series) -> pd.Series:
    return pd.Series(np.where(use_graph, df.f1_graph, df.f1_flat), index=df.index)


def metrics(df: pd.DataFrame, f1: pd.Series) -> dict[str, str]:
    out = {}
    for label, cat in REPORT:
        mask = df.category != "adversarial" if cat is None else df.category == cat
        out[label] = f"{100 * f1[mask].mean():.2f}"
    return out


def paired_ci(a: pd.Series, b: pd.Series, mask: pd.Series, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) over `mask` questions with a paired-question percentile bootstrap 95% CI (0-100 scale)."""
    d = 100 * (a[mask] - b[mask]).to_numpy()
    means = d[np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return d.mean(), *np.percentile(means, [2.5, 97.5])


def run(split: str) -> tuple[str, pd.DataFrame]:
    df = load_answers()
    df = df[(df.conversation_id == DEV_CONV) == (split == "conv-26")].reset_index(drop=True)
    use_graph = df.question.map(frozen_route)
    oracle = df.f1_graph > df.f1_flat   # graph only where it strictly wins
    f1s = {f"flat ({FLAT})": (df.f1_flat, ""), f"graph ({GRAPH})": (df.f1_graph, ""),
           "router": (routed_f1(df, use_graph), int(use_graph.sum())),
           "oracle upper bound (uses gold F1)": (routed_f1(df, oracle), int(oracle.sum()))}

    cols = ["system", *(label for label, _ in REPORT), "graph selections"]
    non_adv, temporal = df.category != "adversarial", df.category == "temporal"
    lines = [f"# Routed replay: {split} ({len(df)} questions, {int(non_adv.sum())} non-adversarial)", "",
             "F1 on a 0-100 scale. Answers are the team's saved final predictions; only the route is chosen here.", "",
             "| " + " | ".join(cols) + " |", "|---" + "|---:" * (len(cols) - 1) + "|"]
    for name, (f1, n) in f1s.items():
        lines.append("| " + " | ".join([name, *metrics(df, f1).values(), str(n)]) + " |")
    lines += ["", "## Paired-question bootstrap (10,000 resamples, 95% CI)", "",
              "| comparison | metric | delta | 95% CI |", "|---|---|---:|---|"]
    for ref in (f"flat ({FLAT})", f"graph ({GRAPH})"):
        for label, mask in (("overall", non_adv), ("temporal", temporal)):
            d, lo, hi = paired_ci(f1s["router"][0], f1s[ref][0], mask)
            lines.append(f"| router vs {ref} | {label} | {d:+.2f} | {lo:+.2f} to {hi:+.2f} |")

    decisions = df[KEY + ["category", "question"]].assign(route_graph=use_graph)
    return "\n".join(lines) + "\n", decisions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="heldout", choices=["conv-26", "heldout"])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    report, decisions = run(args.split)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"replay_{args.split}.md").write_text(report, encoding="utf-8")
    decisions.to_csv(args.out_dir / f"decisions_{args.split}.csv", index=False)
    print(report)


if __name__ == "__main__":
    main()
