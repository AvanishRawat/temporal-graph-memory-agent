"""Per-conversation breakdown: does the graph help in every conversation, or only some?

Part 1, retrieval: hit@10 per conversation for flat_tfidf vs. graph_hybrid vs. graph_hybrid_emb
on the regular LoCoMo questions (adversarial excluded). hit@10 = share of questions where a gold
evidence turn is in the top 10 retrieved turns. Read from the per-question files written by
graph_query/run_eval.py.

Part 2, answers: temporal-question F1 per conversation for flat_tfidf vs. graph_hybrid_ev2_emb,
read from Avanish's scored answer files in flat_rag_baseline/results/.

This check showed that keyword-matched graph_hybrid trails flat retrieval in most conversations
(not only conv-30), while graph_hybrid_ev2_emb beats flat on temporal answers in all ten.

Read-only (prints two tables, writes no files). Run from the repo root:
    .venv\\Scripts\\python.exe ingestion/conv_breakdown.py
"""
import pandas as pd

# Suffix of the results files for runs on all 10 conversations
TAG = "conv-26_conv-30_conv-41_conv-42_conv-43_conv-44_conv-47_conv-48_conv-49_conv-50"

# Part 1: retrieval hit@10, one column per system, one row per conversation
cols = {}
for s in ["flat_tfidf", "graph_hybrid", "graph_hybrid_emb"]:
    df = pd.read_csv(f"graph_query/results/per_question_{s}_{TAG}.csv")
    df = df[df.category != "adversarial"]   # adversarial questions have no evidence turn to find
    cols[s] = df.groupby("conversation_id")["hit@10"].apply(lambda x: x.astype(float).mean())   # True/False -> share of hits

t = pd.DataFrame(cols).round(3)
# Positive = the graph system beats flat in that conversation, negative = it loses
t["hybrid - flat"] = (t.graph_hybrid - t.flat_tfidf).round(3)
t["emb - flat"] = (t.graph_hybrid_emb - t.flat_tfidf).round(3)
print(t.to_string())

# Part 2: answer level, temporal questions: flat vs graph_hybrid_ev2_emb (Avanish's runs)
print("\nTemporal answers, F1 by conversation:")
ans = {}
for s in ["flat_tfidf", "graph_hybrid_ev2_emb"]:
    df = pd.read_csv(f"flat_rag_baseline/results/answers_scored_{s}_all_temporal.csv")
    df = df[df.category == "temporal"]
    ans[s] = df.groupby("conversation_id")["f1"].mean() * 100   # F1 on a 0-100 scale
a = pd.DataFrame(ans).round(1)
a["ev2_emb - flat"] = (a.graph_hybrid_ev2_emb - a.flat_tfidf).round(1)   # positive = ev2_emb wins
print(a.to_string())