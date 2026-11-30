Difference in F1 vs flat_tfidf (system minus baseline, 0-100), paired by question.

| System | Category | Questions | System F1 | Baseline F1 | Diff | 95% CI | p (bootstrap) | p (Wilcoxon) | better / worse |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| flat_tfidf_gd | single-hop | 841 | 46.90 | 46.55 | +0.35 | [-0.35, +1.06] | 0.3334 | 0.5500 | 46 / 48 |
| flat_tfidf_gd | multi-hop | 282 | 21.52 | 21.33 | +0.19 | [-1.34, +1.66] | 0.7910 | 0.4602 | 25 / 23 |
| flat_tfidf_gd | temporal | 321 | 39.45 | 33.19 | +6.26 * | [+4.59, +7.91] | <0.0001 | <0.0001 | 129 / 24 |
| flat_tfidf_gd | open-domain | 96 | 13.32 | 12.92 | +0.39 | [-2.48, +2.76] | 0.7146 | 0.1289 | 16 / 6 |
| flat_tfidf_gd | adversarial | 446 | 74.22 | 74.66 | -0.45 | [-2.47, +1.57] | 0.7424 | 0.6547 | 9 / 11 |
| flat_tfidf_gd | ALL (excl. adversarial) | 1540 | 38.61 | 37.05 | +1.56 * | [+0.93, +2.18] | <0.0001 | <0.0001 | 216 / 101 |
| graph_hybrid_ev3_nd_emb | single-hop | 841 | 41.94 | 46.55 | -4.61 * | [-7.64, -1.56] | 0.0014 | 0.0042 | 242 / 276 |
| graph_hybrid_ev3_nd_emb | multi-hop | 282 | 26.94 | 21.33 | +5.61 * | [+2.17, +9.14] | 0.0018 | 0.0011 | 106 / 68 |
| graph_hybrid_ev3_nd_emb | temporal | 321 | 48.67 | 33.19 | +15.48 * | [+11.62, +19.30] | <0.0001 | <0.0001 | 174 / 61 |
| graph_hybrid_ev3_nd_emb | open-domain | 96 | 14.64 | 12.92 | +1.71 | [-3.22, +6.56] | 0.4896 | 0.4239 | 19 / 18 |
| graph_hybrid_ev3_nd_emb | adversarial | 446 | 75.11 | 74.66 | +0.45 | [-4.26, +4.93] | 0.8888 | 0.8460 | 54 / 52 |
| graph_hybrid_ev3_nd_emb | ALL (excl. adversarial) | 1540 | 38.89 | 37.05 | +1.84 | [-0.22, +3.82] | 0.0782 | 0.0141 | 541 / 423 |
| graph_hybrid_ev2_emb | single-hop | 841 | 41.90 | 46.55 | -4.64 * | [-7.68, -1.66] | 0.0014 | 0.0033 | 240 / 278 |
| graph_hybrid_ev2_emb | multi-hop | 282 | 26.94 | 21.33 | +5.61 * | [+2.24, +8.95] | 0.0010 | 0.0004 | 105 / 67 |
| graph_hybrid_ev2_emb | temporal | 321 | 43.71 | 33.19 | +10.53 * | [+7.13, +13.80] | <0.0001 | <0.0001 | 140 / 46 |
| graph_hybrid_ev2_emb | open-domain | 96 | 16.22 | 12.92 | +3.30 | [-1.12, +8.22] | 0.1566 | 0.1373 | 22 / 15 |
| graph_hybrid_ev2_emb | adversarial | 446 | 76.23 | 74.66 | +1.57 | [-3.14, +6.05] | 0.5372 | 0.5064 | 59 / 52 |
| graph_hybrid_ev2_emb | ALL (excl. adversarial) | 1540 | 37.94 | 37.05 | +0.89 | [-1.07, +2.80] | 0.3598 | 0.1060 | 507 / 406 |

Overall F1, Holm-corrected across systems: flat_tfidf_gd p = <0.0001, graph_hybrid_ev3_nd_emb p = 0.1564, graph_hybrid_ev2_emb p = 0.3598

* p < 0.05 (bootstrap, uncorrected). Bootstrap: 10,000 resamples, seed 492. BLEU-1 differences are in significance.csv.
