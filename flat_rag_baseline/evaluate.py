"""Evaluation harness: score any memory system on LoCoMo's QA evidence.

Every LoCoMo question lists the dialogue IDs (e.g. "D1:3") that contain its
answer. A memory system passes a question at k if those turns show up in its
top-k retrieved results. This needs no LLM, so every system is scored the same
way.

To add another system (the graph system, the third system), write a function
with this signature and register it in SYSTEMS:

    def retrieve(question: str, conversation_id: str, k: int) -> list[str]:
        return [...]  # dialogue IDs of the retrieved turns, best first

For the graph system that means mapping each retrieved fact/edge back to the
dialogue turn(s) it came from (Graphiti keeps the source episode for each edge).

Run:
    python evaluate.py --system flat_tfidf --conversations conv-26 --k 5 10
    python evaluate.py --system flat_tfidf --k 5 10          # all 10 conversations
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}
# Numeric->name mapping was confirmed from the data: category 1 evidence spans
# several sessions 95% of the time (multi-hop), category 4 is 100% single-session
# (single-hop), category 2 questions ask "when", category 5 answers are all None.

_EVIDENCE_RE = re.compile(r"D:?(\d+):(\d+)")


def clean_evidence(raw) -> list[str]:
    """Normalize LoCoMo evidence IDs. A few are malformed, e.g. 'D8:6; D9:17'
    or 'D:11:26'; this pulls every valid ID out of them."""
    ids = []
    for item in raw or []:
        ids += [f"D{s}:{t}" for s, t in _EVIDENCE_RE.findall(str(item))]
    return list(dict.fromkeys(ids))


def load_questions(path="data/locomo10.json", conversations=None) -> pd.DataFrame:
    rows = []
    for conv in json.load(open(path)):
        cid = conv["sample_id"]
        if conversations and cid not in conversations:
            continue
        for i, qa in enumerate(conv["qa"]):
            rows.append({
                "conversation_id": cid,
                "qa_index": i,
                "category": CATEGORY_NAMES.get(qa.get("category"), str(qa.get("category"))),
                "question": qa["question"],
                "answer": qa.get("answer", qa.get("adversarial_answer")),
                "evidence": clean_evidence(qa.get("evidence")),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ systems
def flat_retriever(store_path):
    from flat_store import FlatVectorStore

    store = FlatVectorStore.load(store_path)

    def retrieve(question, conversation_id, k):
        return [h["dialogue_id"] for h in store.search(question, k=k, conversation_id=conversation_id)]

    return retrieve


def flat_gold_dates(store_path):
    """flat retrieval, unchanged; generate_answers writes its session dates like LoCoMo gold answers
    ("8 May 2023"), the date style the ev2 graph systems give their event dates."""
    retrieve = flat_retriever(store_path)
    retrieve.session_date_style = "gold"
    return retrieve


SYSTEMS = {
    "flat_tfidf": lambda: flat_retriever("results/flat_store_tfidf"),
    "flat_tfidf_gd": lambda: flat_gold_dates("results/flat_store_tfidf"),
    "flat_openai": lambda: flat_retriever("results/flat_store_openai"),
    # "graph":  lambda: graph_retriever(...),   # System 2 - plain Graphiti
    # "full":   lambda: full_retriever(...),    # System 3 - full system
}



# Graph systems (graph_systems.py; imported on use, so the flat systems never load graph_query/).
def graph_system(name: str):
    import graph_systems

    if name == "graph_hybrid_ev":       # graph_hybrid's turns + event lines (date, status, OutcomeOf)
        return graph_systems.EventSystem(use_plan_status=True)
    if name == "graph_hybrid_ev_noplan":  # graph_noplan's turns + event lines without status/OutcomeOf
        return graph_systems.EventSystem(use_plan_status=False)
    return graph_systems.turns_only(name)  # turns only, like flat_tfidf


for _name in ("graph", "graph_hybrid", "graph_noplan", "graph_hybrid_ev", "graph_hybrid_ev_noplan",
              "graph_hybrid_ev2", "graph_hybrid_ev2_noplan", "graph_hybrid_ev3", "graph_hybrid_ev3_noplan",
              "graph_hybrid_emb", "graph_hybrid_ev2_emb", "graph_hybrid_ev2_emb_noplan",
              "graph_hybrid_ev2_emb_origlinks", "graph_hybrid_origlinks", "graph_hybrid_ev3_nd", "graph_hybrid_ev3_ndr",
              "graph_hybrid_ev3_nd_emb"):
    SYSTEMS[_name] = lambda _name=_name: graph_system(_name)


# --------------------------------------------------------------- evaluation
def evaluate(retrieve, questions: pd.DataFrame, ks=(5, 10)) -> pd.DataFrame:
    max_k = max(ks)
    out = []
    for q in questions.itertuples():
        got = retrieve(q.question, q.conversation_id, max_k)
        gold = set(q.evidence)
        row = q._asdict()
        row.pop("Index")
        row["retrieved"] = got
        for k in ks:
            top = set(got[:k])
            found = gold & top
            row[f"hit@{k}"] = bool(found) if gold else None          # any evidence turn found
            row[f"recall@{k}"] = len(found) / len(gold) if gold else None  # share of evidence found
            row[f"missing@{k}"] = sorted(gold - top)
        out.append(row)
    return pd.DataFrame(out)


def summarize(results: pd.DataFrame, ks=(5, 10)) -> pd.DataFrame:
    r = results[results.evidence.map(len) > 0].copy()
    for c in r.columns:
        if c.startswith(("hit@", "recall@")):
            r[c] = r[c].astype(float)
    agg = {"questions": ("question", "size")}
    for k in ks:
        agg[f"hit@{k}"] = (f"hit@{k}", "mean")
        agg[f"recall@{k}"] = (f"recall@{k}", "mean")
    by_cat = r.groupby("category").agg(**agg)
    overall = r.agg({c: "mean" for c in by_cat.columns if c != "questions"}).to_frame().T
    overall.insert(0, "questions", len(r))
    overall.index = ["ALL (excl. adversarial)"]
    non_adv = r[r.category != "adversarial"]
    for c in overall.columns[1:]:
        overall[c] = non_adv[c].mean()
    overall["questions"] = len(non_adv)
    order = ["single-hop", "multi-hop", "temporal", "open-domain", "adversarial"]
    by_cat = by_cat.reindex([c for c in order if c in by_cat.index])
    return pd.concat([by_cat, overall]).round(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="flat_tfidf", choices=list(SYSTEMS))
    ap.add_argument("--conversations", nargs="*", default=None)
    ap.add_argument("--k", nargs="+", type=int, default=[5, 10])
    a = ap.parse_args()

    qs = load_questions(conversations=a.conversations)
    res = evaluate(SYSTEMS[a.system](), qs, ks=a.k)
    summary = summarize(res, ks=a.k)

    tag = a.system + ("_" + "_".join(a.conversations) if a.conversations else "_all")
    Path("results").mkdir(exist_ok=True)
    res.to_csv(f"results/per_question_{tag}.csv", index=False)
    summary.to_csv(f"results/summary_{tag}.csv")
    print(f"{a.system} on {qs.conversation_id.nunique()} conversation(s), {len(qs)} questions\n")
    print(summary.to_string())
