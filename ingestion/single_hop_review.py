"""Readable review file for the 20 sampled single-hop losses: question, gold, evidence text, both answers,
what each system retrieved (* = evidence turn), and the graph's event lines. No model calls."""
import ast
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FLAT_DIR = ROOT / "flat_rag_baseline"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FLAT_DIR))

import evaluate as ev

sample = pd.read_csv(ROOT / "ingestion/out/single_hop_sample.csv", keep_default_na=False)
turns = pd.read_csv(FLAT_DIR / "data/locomo_turns_all.csv")
text = {(r.conversation_id, r.dialogue_id): f"{r.speaker}: {r.text}" for r in turns.itertuples()}
graph = ev.SYSTEMS["graph_hybrid_ev3_nd_emb"]()

def as_list(x):
    return ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else []

def marked(ids, evidence):
    """Retrieved ids in rank order, with * on the evidence turns."""
    return ", ".join(f"*{d}" if d in evidence else d for d in ids)

out = []
for i, r in enumerate(sample.itertuples(), 1):
    evidence = as_list(r.evidence)
    events = graph.event_context(r.question, r.conversation_id, 10) if hasattr(graph, "event_context") else ""
    out += ["=" * 90,
            f"#{i}  {r.conversation_id} q{r.qa_index}   gold in flat: {r.gold_in_flat}   gold in graph: {r.gold_in_graph}",
            f"QUESTION: {r.question}",
            f"GOLD:     {r.answer}",
            f"FLAT  (F1 {float(r.f1_flat):.2f}): {r.prediction_flat}",
            f"GRAPH (F1 {float(r.f1_graph):.2f}): {r.prediction_graph}",
            "EVIDENCE TURNS:"]
    out += [f"   {d}  {text.get((r.conversation_id, d), '?')}" for d in evidence]
    out += [f"FLAT RETRIEVED:  {marked(as_list(r.retrieved_flat), evidence)}",
            f"GRAPH RETRIEVED: {marked(as_list(r.retrieved_graph), evidence)}",
            "GRAPH EVENT LINES:", events or "   (none)", ""]

(ROOT / "ingestion/out/single_hop_review.txt").write_text("\n".join(out), encoding="utf-8")
print("Wrote ingestion/out/single_hop_review.txt")