Difference in F1 vs flat_tfidf_gd (system minus baseline, 0-100), paired by question.

| System | Category | Questions | System F1 | Baseline F1 | Diff | 95% CI | p (bootstrap) | p (Wilcoxon) | better / worse |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| graph_hybrid_ev3_nd_emb | single-hop | 841 | 41.94 | 46.90 | -4.96 * | [-7.95, -1.90] | 0.0006 | 0.0024 | 240 / 279 |
| graph_hybrid_ev3_nd_emb | multi-hop | 282 | 26.94 | 21.52 | +5.42 * | [+1.93, +9.02] | 0.0022 | 0.0014 | 106 / 66 |
| graph_hybrid_ev3_nd_emb | temporal | 321 | 48.67 | 39.45 | +9.22 * | [+5.32, +13.02] | <0.0001 | <0.0001 | 137 / 79 |
| graph_hybrid_ev3_nd_emb | open-domain | 96 | 14.64 | 13.32 | +1.32 | [-2.85, +5.64] | 0.5584 | 0.9166 | 17 / 22 |
| graph_hybrid_ev3_nd_emb | adversarial | 446 | 75.11 | 74.22 | +0.90 | [-3.59, +5.16] | 0.7360 | 0.6921 | 53 / 49 |
| graph_hybrid_ev3_nd_emb | ALL (excl. adversarial) | 1540 | 38.89 | 38.61 | +0.29 | [-1.77, +2.28] | 0.7772 | 0.4036 | 500 / 446 |

Overall F1, Holm-corrected across systems: graph_hybrid_ev3_nd_emb p = 0.7772

* p < 0.05 (bootstrap, uncorrected). Bootstrap: 10,000 resamples, seed 492. BLEU-1 differences are in significance.csv.
