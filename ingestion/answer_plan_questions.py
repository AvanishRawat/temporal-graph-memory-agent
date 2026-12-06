"""Item 3: answer the 40 plan questions with graph_hybrid_ev2_emb, with and without plan status,
and with the cascade links, plus flat TF-IDF for reference.
Uses Sebastian's generate_answers.py and Avanish's graph_systems.py without editing them.
Answers -> ingestion/out/plan_answers_<system>.csv

The four systems (same prompt and model for all; only the retrieved context changes):
   flat_tfidf        keyword retrieval only (baseline)
   ev2_emb_noplan    embedding-matched event system without plan status / OutcomeOf links
   ev2_emb           the same with plan status, original (unfiltered) links
   ev2_emb_cascade   the same with plan status, cascade-filtered links
The answers are scored by score_plan_answers.py (LLM judge + hand fixes):
29/40, 29/40, 32/40 and 33/40.

Each system is skipped if its answer file already exists, so nothing is overwritten by accident.

IMPORTANT: written before the cascade links became the retriever's default. use_links() swaps
paths ending in "_outcome_links.csv" (same as run_plan_questions.py), but the retriever now asks
for "_outcome_links_cascade.csv", so if ev2_emb's answers were regenerated now it would use the
cascade links instead of the original ones. The saved answer files are from before that change.
To regenerate correctly, set graph.links = "original" on the retriever instead (see
graph_hybrid_ev2_emb_origlinks in flat_rag_baseline/graph_systems.py).

Needs Ollama running (one LLM call per question per system). Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/answer_plan_questions.py
"""
import random
import sys
import zlib
from pathlib import Path

import pandas as pd

# Make the repo root and flat_rag_baseline importable
ROOT = Path(__file__).resolve().parent.parent
FLAT_DIR = ROOT / "flat_rag_baseline"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FLAT_DIR))   # generate_answers.py imports evaluate.py and graph_systems.py by bare name

import generate_answers as ga                      # shared prompt building and LLM calls
import graph_systems as gs                         # the event systems (ev2_emb etc.)
import graph_query.graph_retriever as gr
import graph_query.layer2_query as l2
from graph_query.embed_match import EmbGraphRetriever

K = 10   # turns retrieved per question
OUT = ROOT / "ingestion" / "out"

turns = pd.read_csv(FLAT_DIR / "data" / "locomo_turns_all.csv")   # Layer 1 turn table
pq = pd.read_csv(OUT / "plan_questions.csv")                       # the 40 plan questions
# Same column names generate_answers.py expects for LoCoMo questions
qs = pd.DataFrame({
    "conversation_id": pq["conv"],
    "qa_index": pq["question_id"],
    "category": pq["question_type"],
    "question": pq["question"],
    "answer": pq["gold_answer"],
})

# Point the retriever at a link file version without touching the originals (same as run_plan_questions.py)
original_read_links = l2.read_links

def use_links(suffix):
    """suffix None = original links file, else <conv>_outcome_links_<suffix>.csv (see the note in the docstring)."""
    def read(path):
        p = Path(path)
        if suffix and p.name.endswith("_outcome_links.csv"):
            p = p.with_name(p.name.replace("_outcome_links.csv", f"_outcome_links_{suffix}.csv"))
        return original_read_links(p)
    l2.read_links = read
    gr.GraphRetriever._cache.clear()   # rebuild memories so the new links are loaded

ask, model = ga.make_llm()
print(f"model: {model}")

def answer_all(name, system):
    """Ask the LLM all 40 questions with one system and save the answers (skips if already done)."""
    out = OUT / f"plan_answers_{name}.csv"
    if out.exists():
        print(f"{name}: already done, skipping (delete {out.name} to redo)")
        return
    rows = []
    for i, q in enumerate(qs.itertuples(), 1):
        # Random generator seeded by the question, so any shuffling in the prompt is the same every run
        rng = random.Random(zlib.crc32(f"{q.conversation_id}:{q.qa_index}".encode()))
        ids = system(q.question, q.conversation_id, K)                                   # retrieve 10 turns
        prompt, options = ga.build_prompt(q, ga.context_for(system, turns, q, ids, K), rng)   # LoCoMo-style prompt
        prediction = ga.resolve_choice(ask(prompt), options)                             # ask the LLM
        rows.append({"question_id": q.qa_index, "conv": q.conversation_id, "question_type": q.category,
                     "question": q.question, "gold_answer": q.answer, "prediction": prediction, "prompt": prompt})
        print(f"{name} {i}/{len(qs)}: {prediction[:70]}")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved {out.name}")

use_links(None)
answer_all("flat_tfidf", gr.tfidf_retriever())
answer_all("ev2_emb_noplan", gs.GoldDateEventSystem(use_plan_status=False,
                                                    graph=EmbGraphRetriever(use_plan_status=False)))
answer_all("ev2_emb", gs.turns_only("graph_hybrid_ev2_emb"))

use_links("cascade")
answer_all("ev2_emb_cascade", gs.GoldDateEventSystem(use_plan_status=True,
                                                     graph=EmbGraphRetriever(use_plan_status=True)))
use_links(None)