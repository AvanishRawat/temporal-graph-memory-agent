"""Tests for the significance part of run_full_eval (no LLM calls)."""
import math

import numpy as np
import pandas as pd
import pytest

from run_full_eval import OVERALL, holm, paired_bootstrap, significance


def test_holm_matches_hand_computation():
    # sorted p: 0.01*3=0.03, 0.02*2=0.04, 0.04*1=0.04 (kept monotone); back in input order
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    adj = holm([0.5, float("nan")])
    assert adj[0] == pytest.approx(0.5) and math.isnan(adj[1])


def test_bootstrap_separates_clear_and_null_differences():
    rng = np.random.default_rng(0)
    lo, hi, p = paired_bootstrap(np.full(200, 5.0) + rng.normal(0, 1, 200), np.random.default_rng(1))
    assert lo > 0 and p < 0.001
    lo, hi, p = paired_bootstrap(rng.normal(0, 1, 200), np.random.default_rng(1))
    assert lo < 0 < hi and p > 0.05


def _scored(f1s, cats):
    return pd.DataFrame({"conversation_id": "c", "qa_index": range(len(f1s)), "category": cats,
                         "f1": f1s, "bleu1": [None if c == "adversarial" else f for f, c in zip(f1s, cats)]})


def test_significance_is_paired_and_skips_adversarial_in_overall():
    cats = ["temporal"] * 4 + ["adversarial"] * 2
    base = _scored([0, 0, 0.5, 1, 1, 0], cats)
    better = _scored([1, 1, 0.5, 1, 0, 0], cats)   # +2 on temporal, -1 on adversarial
    sig = significance({"flat_tfidf": base, "graph": better}, "flat_tfidf")
    overall = sig[(sig.category == OVERALL) & (sig.metric == "f1")].iloc[0]
    assert overall.questions == 4 and overall["diff"] == pytest.approx(50.0)
    assert (overall.better, overall.worse) == (2, 0)
    adv = sig[sig.category == "adversarial"]
    assert list(adv.metric) == ["f1"] and adv.iloc[0]["diff"] == pytest.approx(-50.0)
