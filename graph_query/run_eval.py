"""Score the graph systems (and flat_tfidf) with Sebastian's harness; results go to graph_query/results/.

Uses load_questions, evaluate, summarize and flat_retriever from flat_rag_baseline/evaluate.py unchanged. That file
uses paths relative to flat_rag_baseline/, so this runner passes absolute paths instead.

    python graph_query/run_eval.py --systems flat_tfidf graph graph_hybrid graph_nodates graph_noplan \
        --conversations conv-26 --k 5 10

Outputs per system: results/summary_<system>_<convs>.csv and results/per_question_<system>_<convs>.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from graph_query.graph_retriever import DATA_PATH, FLAT_DIR, SYSTEMS as GRAPH_SYSTEMS, TFIDF_STORE  # noqa: E402

RESULTS = HERE / "results"


def load_harness():
    """flat_rag_baseline/evaluate.py as a module (loaded by path: a pip package called `evaluate` may exist)."""
    if str(FLAT_DIR) not in sys.path:
        sys.path.insert(0, str(FLAT_DIR))  # evaluate.flat_retriever imports flat_store by bare name
    spec = importlib.util.spec_from_file_location("flat_evaluate", FLAT_DIR / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    """Score the chosen systems with the retrieval harness and write per-question and summary CSVs to RESULTS."""
    systems = {"flat_tfidf": None, **GRAPH_SYSTEMS}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", default=list(systems), choices=list(systems))
    ap.add_argument("--conversations", nargs="+", default=["conv-26"])
    ap.add_argument("--k", nargs="+", type=int, default=[5, 10])
    a = ap.parse_args()

    harness = load_harness()
    qs = harness.load_questions(DATA_PATH, conversations=a.conversations)
    RESULTS.mkdir(exist_ok=True)
    tag = "_".join(a.conversations)
    for name in a.systems:
        retrieve = harness.flat_retriever(TFIDF_STORE) if name == "flat_tfidf" else systems[name]()
        res = harness.evaluate(retrieve, qs, ks=a.k)
        summary = harness.summarize(res, ks=a.k)
        res.to_csv(RESULTS / f"per_question_{name}_{tag}.csv", index=False)
        summary.to_csv(RESULTS / f"summary_{name}_{tag}.csv")
        print(f"\n{name} on {qs.conversation_id.nunique()} conversation(s), {len(qs)} questions")
        print(summary.to_string())


if __name__ == "__main__":
    main()
