"""hit@10 per conversation for flat vs graph_hybrid vs graph_hybrid_emb (regular LoCoMo questions)."""
import pandas as pd

TAG = "conv-26_conv-30_conv-41_conv-42_conv-43_conv-44_conv-47_conv-48_conv-49_conv-50"
cols = {}
for s in ["flat_tfidf", "graph_hybrid", "graph_hybrid_emb"]:
    df = pd.read_csv(f"graph_query/results/per_question_{s}_{TAG}.csv")
    df = df[df.category != "adversarial"]
    cols[s] = df.groupby("conversation_id")["hit@10"].apply(lambda x: x.astype(float).mean())

t = pd.DataFrame(cols).round(3)
t["hybrid - flat"] = (t.graph_hybrid - t.flat_tfidf).round(3)
t["emb - flat"] = (t.graph_hybrid_emb - t.flat_tfidf).round(3)
print(t.to_string())

# Answer level, temporal questions: flat vs graph_hybrid_ev2_emb (Avanish's runs)
print("\nTemporal answers, F1 by conversation:")
ans = {}
for s in ["flat_tfidf", "graph_hybrid_ev2_emb"]:
    df = pd.read_csv(f"flat_rag_baseline/results/answers_scored_{s}_all_temporal.csv")
    df = df[df.category == "temporal"]
    ans[s] = df.groupby("conversation_id")["f1"].mean() * 100
a = pd.DataFrame(ans).round(1)
a["ev2_emb - flat"] = (a.graph_hybrid_ev2_emb - a.flat_tfidf).round(1)
print(a.to_string())