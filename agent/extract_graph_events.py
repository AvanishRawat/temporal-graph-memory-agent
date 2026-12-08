"""Recover the exact EVENTS block graph_hybrid_ev3_nd_emb showed the model (demo evidence), without regenerating answers.

The saved team predictions keep only retrieved dialogue IDs. This re-runs the team's retrieval, unchanged, through
its public interface (graph_systems.turns_only -> event_context) for each question the router sends to graph, checks
the retrieved IDs against the saved run, and caches one JSONL record per question. Reruns skip cached questions.
No LLM call; no gold answer, evidence or category is read. Needs sentence-transformers, as the graph system does.

    python agent/extract_graph_events.py --conversations conv-42,conv-48
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "flat_rag_baseline")]

from graph_systems import turns_only  # noqa: E402
from agent.routed_replay import frozen_route  # noqa: E402

SYSTEM, K = "graph_hybrid_ev3_nd_emb", 10
SAVED = ROOT / "flat_rag_baseline" / "results" / "final" / f"predictions_{SYSTEM}_all.jsonl"
OUT = ROOT / "agent" / "results" / "routing" / f"events_{SYSTEM}.jsonl"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conversations", default="all", help="'all' or comma-separated IDs")
    args = ap.parse_args(argv)
    wanted = None if args.conversations == "all" else set(args.conversations.split(","))

    done = set()
    if OUT.exists():
        with OUT.open(encoding="utf-8") as f:
            done = {(r["conversation_id"], r["qa_index"]) for r in map(json.loads, f)}
    with SAVED.open(encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if (wanted is None or r["conversation_id"] in wanted)
                and (r["conversation_id"], r["qa_index"]) not in done and frozen_route(r["question"])]

    system = turns_only(SYSTEM)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    mismatches = 0
    with OUT.open("a", encoding="utf-8") as out:
        for r in rows:
            q, conv = r["question"], r["conversation_id"]
            same = system(q, conv, K) == r["retrieved"]   # confirms this is the retrieval behind the saved answer
            mismatches += not same
            out.write(json.dumps({"conversation_id": conv, "qa_index": r["qa_index"], "question": q,
                                  "matches_saved_retrieval": same,
                                  "event_context": system.event_context(q, conv, K)}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} records to {OUT}; {mismatches} differ from the saved retrieval")


if __name__ == "__main__":
    main()
