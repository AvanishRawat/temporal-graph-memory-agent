"""Readable review file for the 20 sampled single-hop losses: question, gold, evidence text, both answers,
what each system retrieved (* = evidence turn), and the graph's event lines. No model calls.

Input:  ingestion/out/single_hop_sample.csv (the 20 losses from single_hop_sample.py, with both
        systems' answers, F1 scores and retrieved turn IDs)
Output: ingestion/out/single_hop_review.txt, one block per question:
        - whether the gold evidence turn was in each system's top 10
        - question, gold answer, flat_tfidf_gd answer and graph_hybrid_ev3_nd_emb answer with their F1
        - the text of each gold evidence turn
        - each system's 10 retrieved turn IDs in rank order (* marks a gold evidence turn)
        - the event lines the graph system put in its prompt
Each block was read by hand to give the question one of four labels (fill_single_hop_labels.py).

Run from the repo root (loads the embedding model for the graph system; no LLM calls):
    .venv\\Scripts\\python.exe ingestion/single_hop_review.py
Note: re-running rewrites single_hop_review.txt.
"""
import ast
import sys
from pathlib import Path

import pandas as pd

# Make the repo root and flat_rag_baseline importable
ROOT = Path(__file__).resolve().parent.parent
FLAT_DIR = ROOT / "flat_rag_baseline"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FLAT_DIR))

import evaluate as ev   # the SYSTEMS registry (to rebuild the graph system's event lines)

sample = pd.read_csv(ROOT / "ingestion/out/single_hop_sample.csv", keep_default_na=False)
# Turn text lookup: (conversation, turn ID) -> "speaker: text"
turns = pd.read_csv(FLAT_DIR / "data/locomo_turns_all.csv")
text = {(r.conversation_id, r.dialogue_id): f"{r.speaker}: {r.text}" for r in turns.itertuples()}
graph = ev.SYSTEMS["graph_hybrid_ev3_nd_emb"]()   # the main system, used only to print its event lines

def as_list(x):
    """Turn a list saved as text in the CSV ("['D2:7', 'D4:6']") back into a list; [] if empty."""
    return ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else []

def marked(ids, evidence):
    """Retrieved ids in rank order, with * on the evidence turns."""
    return ", ".join(f"*{d}" if d in evidence else d for d in ids)

out = []   # lines of the review file
for i, r in enumerate(sample.itertuples(), 1):
    evidence = as_list(r.evidence)
    # The event lines the graph system would add to the prompt for this question (top 10 events)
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