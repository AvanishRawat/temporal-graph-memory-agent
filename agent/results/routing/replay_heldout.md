# Routed replay: heldout (1787 questions, 1388 non-adversarial)

F1 on a 0-100 scale. Answers are the team's saved final predictions; only the route is chosen here.

| system | overall (excl. adversarial) | temporal | single-hop | multi-hop | open-domain | graph selections |
|---|---:|---:|---:|---:|---:|---:|
| flat (flat_tfidf_gd) | 38.63 | 37.80 | 47.01 | 22.34 | 12.58 |  |
| graph (graph_hybrid_ev3_nd_emb) | 38.22 | 47.34 | 41.19 | 27.12 | 12.86 |  |
| router | 40.42 | 46.27 | 46.94 | 22.69 | 13.31 | 530 |
| oracle upper bound (uses gold F1) | 51.21 | 54.76 | 59.32 | 33.49 | 17.08 | 496 |

## Paired-question bootstrap (10,000 resamples, 95% CI)

| comparison | metric | delta | 95% CI |
|---|---|---:|---|
| router vs flat (flat_tfidf_gd) | overall | +1.80 | +0.62 to +2.97 |
| router vs flat (flat_tfidf_gd) | temporal | +8.47 | +4.82 to +12.11 |
| router vs graph (graph_hybrid_ev3_nd_emb) | overall | +2.20 | +0.41 to +3.96 |
| router vs graph (graph_hybrid_ev3_nd_emb) | temporal | -1.06 | -2.75 to +0.53 |
