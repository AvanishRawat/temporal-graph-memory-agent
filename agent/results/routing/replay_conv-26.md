# Routed replay: conv-26 (199 questions, 152 non-adversarial)

F1 on a 0-100 scale. Answers are the team's saved final predictions; only the route is chosen here.

| system | overall (excl. adversarial) | temporal | single-hop | multi-hop | open-domain | graph selections |
|---|---:|---:|---:|---:|---:|---:|
| flat (flat_tfidf_gd) | 38.43 | 52.06 | 45.66 | 15.12 | 18.02 |  |
| graph (graph_hybrid_ev3_nd_emb) | 45.03 | 58.91 | 50.16 | 25.50 | 26.02 |  |
| router | 39.24 | 58.91 | 43.45 | 15.90 | 18.02 | 53 |
| oracle upper bound (uses gold F1) | 52.60 | 68.35 | 59.00 | 31.04 | 26.39 | 57 |

## Paired-question bootstrap (10,000 resamples, 95% CI)

| comparison | metric | delta | 95% CI |
|---|---|---:|---|
| router vs flat (flat_tfidf_gd) | overall | +0.81 | -2.49 to +4.12 |
| router vs flat (flat_tfidf_gd) | temporal | +6.85 | -3.36 to +17.92 |
| router vs graph (graph_hybrid_ev3_nd_emb) | overall | -5.79 | -10.45 to -1.29 |
| router vs graph (graph_hybrid_ev3_nd_emb) | temporal | +0.00 | +0.00 to +0.00 |
