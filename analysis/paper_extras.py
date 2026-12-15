"""Three extra analyses cited in the final paper, computed from saved predictions only (no model calls).

    python analysis/paper_extras.py

Inputs: flat_rag_baseline/results/final/predictions_{flat_tfidf_gd,graph_hybrid_ev3_nd_emb}_all.jsonl, scored with
the same code as the final evaluation (answer_scoring.evaluate_answers: LoCoMo F1 per question). Bootstraps use
run_full_eval's settings (10,000 resamples, seed 492); the paired bootstrap is run_full_eval.significance itself.

1. Conversation-level (cluster) bootstrap of the EV3-ND minus Flat-GD temporal F1 difference on the 9 held-out
   conversations: conversations are resampled with replacement and the difference is the question-weighted mean
   over the temporal questions of the resampled conversations (so the point estimate equals the per-question one).
   Also: in how many held-out conversations EV3-ND's temporal F1 is higher.
2. Mean prediction length in words (whitespace tokens of the saved 'prediction') on held-out questions: main
   number on non-adversarial questions (the paper's convention), all questions printed for reference.
3. October router replay: the regex router as of commit 322ed34 (read with `git show`, not the working copy) picks
   a system per question, using the route-to-system mapping of agent/generate_predictions.py (historical,
   current_state, change_detection, plan_outcome -> graph; raw_dialogue, general_fact -> flat), with EV3-ND as the
   graph system and Flat-GD as the flat one. The saved prediction of the chosen system is taken; nothing is rerun.
"""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "flat_rag_baseline"
sys.path.insert(0, str(BASELINE_DIR))

from answer_scoring import evaluate_answers  # noqa: E402
from evaluate import load_questions  # noqa: E402
from run_full_eval import N_BOOT, OVERALL, SEED, fmt_p, significance  # noqa: E402

FINAL = BASELINE_DIR / "results" / "final"
DATA = BASELINE_DIR / "data" / "locomo10.json"
EV3, FLAT = "graph_hybrid_ev3_nd_emb", "flat_tfidf_gd"
ROUTED = "router_oct_322ed34"
TUNING = "conv-26"
ROUTER_COMMIT, ROUTER_PATH = "322ed34", "agent/question_router.py"
# agent/generate_predictions.py: route types sent to the graph system; everything else goes to the flat system
GRAPH_ROUTES = {"historical", "current_state", "change_detection", "plan_outcome"}
KEY = ["conversation_id", "qa_index"]


def header(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def predictions(system: str) -> pd.DataFrame:
    rows = [json.loads(line) for line in open(FINAL / f"predictions_{system}_all.jsonl", encoding="utf-8")]
    return pd.DataFrame(rows)[KEY + ["prediction"]]


def cluster_bootstrap(questions: pd.DataFrame, scored: dict[str, pd.DataFrame]) -> None:
    header("1. Conversation-level (cluster) bootstrap: temporal F1, EV3-ND minus Flat-GD, held-out")
    held = questions[questions.conversation_id != TUNING]
    t = scored[EV3].merge(scored[FLAT][KEY + ["f1"]], on=KEY, suffixes=("_ev3", "_flat"))
    t = t[(t.category == "temporal") & (t.conversation_id != TUNING)]
    assert len(t) == (held.category == "temporal").sum()
    t = t.assign(diff=(t.f1_ev3 - t.f1_flat) * 100)
    per = t.groupby("conversation_id").agg(n=("diff", "size"), diff_sum=("diff", "sum"),
                                           ev3=("f1_ev3", "mean"), flat=("f1_flat", "mean"))
    convs = per.index.to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(convs), size=(N_BOOT, len(convs)))
    boot = per.diff_sum.to_numpy()[idx].sum(axis=1) / per.n.to_numpy()[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    point = per.diff_sum.sum() / per.n.sum()
    wins = int((per.ev3 > per.flat).sum())
    print(f"Conversations: {len(convs)} ({', '.join(convs)}); temporal questions: {int(per.n.sum())}")
    print(f"Resamples: {N_BOOT:,}, seed {SEED}; statistic: question-weighted mean difference (F1 x 100)")
    print(f"Difference: {point:+.2f}   95% CI [{lo:+.2f}, {hi:+.2f}]   p (two-sided) {fmt_p(p)}")
    print(f"EV3-ND temporal F1 higher than Flat-GD in {wins} of {len(convs)} held-out conversations")
    print("Note: with only 9 conversations the upper bound varies about 14.7-14.9 across seeds; "
          "the paper reports [4.3, 14.7].")
    print("\nPer conversation (temporal F1 x 100):")
    print(f"  {'conversation':<13}{'n':>4}{'EV3-ND':>9}{'Flat-GD':>9}{'diff':>8}")
    for c, r in per.iterrows():
        print(f"  {c:<13}{r.n:>4.0f}{r.ev3 * 100:>9.2f}{r.flat * 100:>9.2f}{(r.ev3 - r.flat) * 100:>+8.2f}")


def answer_length(questions: pd.DataFrame) -> None:
    header("2. Mean prediction length in words, held-out questions")
    held = questions[questions.conversation_id != TUNING][KEY + ["category"]]
    words = {}
    for name, s in (("EV3-ND", EV3), ("Flat-GD", FLAT)):
        p = held.merge(predictions(s), on=KEY, how="left")
        assert p.prediction.notna().all(), s
        words[f"{name:<8} ({s})"] = p.prediction.astype(str).str.split().str.len()
    non_adv = (held.category != "adversarial").to_numpy()
    print("Words = whitespace tokens of the saved prediction.")
    for title, mask in ((f"Main: held-out, non-adversarial ({non_adv.sum()} questions)", non_adv),
                        (f"All held-out questions, adversarial included ({len(held)} questions)", None)):
        print(title)
        for label, w in words.items():
            w = w if mask is None else w[mask]
            print(f"  {label}: {w.mean():.2f} words (median {w.median():.0f})")


def load_october_router():
    src = subprocess.run(["git", "show", f"{ROUTER_COMMIT}:{ROUTER_PATH}"], cwd=ROOT, check=True,
                         capture_output=True, text=True, encoding="utf-8").stdout
    mod = types.ModuleType("question_router_322ed34")
    sys.modules[mod.__name__] = mod  # dataclasses needs the module registered
    exec(compile(src, f"{ROUTER_COMMIT}:{ROUTER_PATH}", "exec"), mod.__dict__)
    return mod.route_question


def router_replay(questions: pd.DataFrame, scored: dict[str, pd.DataFrame]) -> None:
    header(f"3. October router replay (agent/question_router.py at {ROUTER_COMMIT}) vs Flat-GD")
    route = load_october_router()
    types_ = questions.assign(route=questions.question.map(lambda q: route(q).query_type))[KEY + ["route"]]
    ev3, flat = scored[EV3].merge(types_, on=KEY), scored[FLAT].merge(types_, on=KEY)
    assert (ev3[KEY].to_numpy() == flat[KEY].to_numpy()).all()
    use_graph = ev3.route.isin(GRAPH_ROUTES).to_numpy()
    routed = flat.copy()
    for col in ("f1", "bleu1"):
        routed[col] = np.where(use_graph, ev3[col], flat[col])
    print("Routes (all 1,986 questions):",
          ", ".join(f"{k} {v}" for k, v in types_.route.value_counts().items()))
    print(f"Graph (EV3-ND) answers used for {use_graph.sum()} questions, Flat-GD for {(~use_graph).sum()}")
    print(f"Paired bootstrap: {N_BOOT:,} resamples, seed {SEED} (run_full_eval.significance); "
          f"overall = {OVERALL}\n")

    def overall(df: pd.DataFrame) -> float:
        return df[df.category != "adversarial"].f1.mean() * 100

    for label, keep in (("held-out (9 conversations)", lambda d: d.conversation_id != TUNING),
                        ("all 10 conversations", lambda d: d.conversation_id == d.conversation_id),
                        (f"{TUNING} only", lambda d: d.conversation_id == TUNING)):
        sub = {s: d[keep(d)] for s, d in ((FLAT, flat), (ROUTED, routed), (EV3, ev3))}
        sig = significance({FLAT: sub[FLAT], ROUTED: sub[ROUTED]}, FLAT)
        r = sig[(sig.category == OVERALL) & (sig.metric == "f1")].iloc[0]
        print(f"{label}: {r.questions} questions (excl. adversarial)")
        print(f"  F1  router {r.system_score:.2f}   Flat-GD {r.baseline_score:.2f}   EV3-ND {overall(sub[EV3]):.2f}")
        print(f"  router minus Flat-GD {r['diff']:+.2f}   95% CI [{r.ci_low:+.2f}, {r.ci_high:+.2f}]   "
              f"p (bootstrap) {fmt_p(r.p_bootstrap)}   better / worse {r.better} / {r.worse}")
    print("\nNote: the paper reports the held-out comparison as CI [+0.37, +2.64], p = 0.010, from an earlier run of "
          "the same bootstrap; the point estimate (+1.52) reproduces exactly.")


if __name__ == "__main__":
    questions = load_questions(str(DATA))
    scored = {s: evaluate_answers(FINAL / f"predictions_{s}_all.jsonl", questions)[0] for s in (EV3, FLAT)}
    for s, d in scored.items():
        assert len(d) == len(questions), s
    print(f"Saved predictions: {FINAL.relative_to(ROOT).as_posix()}/predictions_<system>_all.jsonl; "
          f"EV3-ND = {EV3}, Flat-GD = {FLAT}; tuning conversation {TUNING}")
    cluster_bootstrap(questions, scored)
    answer_length(questions)
    router_replay(questions, scored)
