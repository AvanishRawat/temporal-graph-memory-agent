"""Tests for agent/routed_replay.py (synthetic data; no saved results, model or retriever needed)."""
import ast
from pathlib import Path

import pandas as pd
import pytest

from agent import routed_replay as rr

AGENT = Path(__file__).resolve().parent


def test_route_sets_match_live_runner():
    tree = ast.parse((AGENT / "generate_predictions.py").read_text(encoding="utf-8"))
    live = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name) and t.id in ("GRAPH_ROUTES", "FLAT_ROUTES")}
    assert live == {"GRAPH_ROUTES": rr.GRAPH_ROUTES, "FLAT_ROUTES": rr.FLAT_ROUTES}


def test_routed_f1_metrics_and_paired_ci():
    df = pd.DataFrame({
        "category": ["temporal", "temporal", "single-hop", "adversarial"],
        "question": ["When did Ann move to Paris?", "When did Ann adopt a dog?",
                     "What is Ann's favourite food?", "How long has Ann lived in Paris?"],
        "f1_flat": [0.0, 1.0, 1.0, 0.0],
        "f1_graph": [1.0, 0.0, 0.0, 1.0],
    })
    use_graph = df.question.map(rr.frozen_route)
    assert use_graph.tolist() == [True, True, False, True]
    f1 = rr.routed_f1(df, use_graph)
    assert f1.tolist() == [1.0, 0.0, 1.0, 1.0]
    m = rr.metrics(df, f1)
    assert m["overall (excl. adversarial)"] == "66.67" and m["temporal"] == "50.00"
    d, lo, hi = rr.paired_ci(f1, df.f1_graph, df.category != "adversarial", n=200)
    assert d == pytest.approx(100 / 3) and lo <= d <= hi   # routed beats graph-only on the flat-routed question
