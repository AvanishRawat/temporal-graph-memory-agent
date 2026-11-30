# Held-out significance: graph_hybrid_ev3_nd_emb vs flat_tfidf_gd and flat_tfidf

Questions from the 9 conversations other than conv-26 (the tuning conversation): conv-30, conv-41, conv-42, conv-43, conv-44, conv-47, conv-48, conv-49, conv-50. Existing predictions in results/final/ rescored, nothing regenerated.

Held-out questions per category: single-hop 771, multi-hop 250, temporal 284, open-domain 83, adversarial 399; ALL (excl. adversarial) 1388; total 1787.

## F1 (system minus baseline, 0-100, paired by question)

| Baseline | Category | Questions | graph_hybrid_ev3_nd_emb F1 | Baseline F1 | Diff | 95% CI | p (bootstrap) | p (Wilcoxon) | p (Holm, overall) | better / worse | Diff, all 10 |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| flat_tfidf_gd | single-hop | 771 | 41.19 | 47.01 | -5.82 * | [-9.03, -2.55] | 0.0006 | 0.0006 |  | 217 / 267 | -4.96 |
| flat_tfidf_gd | multi-hop | 250 | 27.12 | 22.34 | +4.78 * | [+1.03, +8.59] | 0.0104 | 0.0081 |  | 93 / 62 | +5.42 |
| flat_tfidf_gd | temporal | 284 | 47.34 | 37.80 | +9.53 * | [+5.45, +13.63] | <0.0001 | <0.0001 |  | 123 / 64 | +9.22 |
| flat_tfidf_gd | open-domain | 83 | 12.86 | 12.58 | +0.27 | [-4.09, +4.86] | 0.9276 | 0.6321 |  | 13 / 21 | +1.32 |
| flat_tfidf_gd | adversarial | 399 | 75.94 | 74.69 | +1.25 | [-3.51, +6.02] | 0.6446 | 0.6080 |  | 50 / 45 | +0.90 |
| flat_tfidf_gd | ALL (excl. adversarial) | 1388 | 38.22 | 38.63 | -0.41 | [-2.54, +1.75] | 0.7014 | 0.8959 | 0.7014 | 446 / 414 | +0.29 |
| flat_tfidf | single-hop | 771 | 41.19 | 46.62 | -5.43 * | [-8.62, -2.17] | 0.0014 | 0.0011 |  | 219 / 265 | -4.61 |
| flat_tfidf | multi-hop | 250 | 27.12 | 22.09 | +5.03 * | [+1.34, +8.81] | 0.0060 | 0.0046 |  | 93 / 62 | +5.61 |
| flat_tfidf | temporal | 284 | 47.34 | 31.79 | +15.54 * | [+11.47, +19.70] | <0.0001 | <0.0001 |  | 157 / 50 | +15.48 |
| flat_tfidf | open-domain | 83 | 12.86 | 12.16 | +0.70 | [-4.71, +5.92] | 0.7960 | 0.7577 |  | 15 / 17 | +1.71 |
| flat_tfidf | adversarial | 399 | 75.94 | 74.69 | +1.25 | [-3.51, +6.27] | 0.6530 | 0.6153 |  | 52 / 47 | +0.45 |
| flat_tfidf | ALL (excl. adversarial) | 1388 | 38.22 | 37.11 | +1.11 | [-0.99, +3.26] | 0.3078 | 0.1074 | 0.6156 | 484 / 394 | +1.84 |

## BLEU-1

| Baseline | Category | Questions | graph_hybrid_ev3_nd_emb BLEU-1 | Baseline BLEU-1 | Diff | 95% CI | p (bootstrap) | p (Wilcoxon) | p (Holm, overall) | better / worse | Diff, all 10 |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| flat_tfidf_gd | single-hop | 771 | 35.34 | 41.07 | -5.73 * | [-8.87, -2.56] | 0.0004 | 0.0005 |  | 209 / 264 | -4.94 |
| flat_tfidf_gd | multi-hop | 250 | 19.77 | 15.52 | +4.24 * | [+1.03, +7.56] | 0.0094 | 0.0086 |  | 93 / 64 | +4.92 |
| flat_tfidf_gd | temporal | 284 | 42.27 | 31.85 | +10.42 * | [+6.64, +14.26] | <0.0001 | <0.0001 |  | 124 / 63 | +10.66 |
| flat_tfidf_gd | open-domain | 83 | 10.05 | 9.46 | +0.59 | [-3.46, +4.80] | 0.7912 | 0.9812 |  | 19 / 17 | +0.67 |
| flat_tfidf_gd | ALL (excl. adversarial) | 1388 | 32.44 | 32.69 | -0.25 | [-2.27, +1.79] | 0.7970 | 0.6453 | 0.7970 | 445 / 408 | +0.47 |
| flat_tfidf | single-hop | 771 | 35.34 | 40.46 | -5.12 * | [-8.21, -2.03] | 0.0018 | 0.0013 |  | 208 / 262 | -4.39 |
| flat_tfidf | multi-hop | 250 | 19.77 | 15.67 | +4.10 * | [+1.04, +7.23] | 0.0078 | 0.0134 |  | 93 / 64 | +4.66 |
| flat_tfidf | temporal | 284 | 42.27 | 26.17 | +16.10 * | [+12.22, +20.08] | <0.0001 | <0.0001 |  | 156 / 45 | +16.37 |
| flat_tfidf | open-domain | 83 | 10.05 | 9.81 | +0.24 | [-4.73, +4.99] | 0.9258 | 0.4894 |  | 21 / 15 | +0.40 |
| flat_tfidf | ALL (excl. adversarial) | 1388 | 32.44 | 31.24 | +1.20 | [-0.83, +3.25] | 0.2502 | 0.0682 | 0.5004 | 478 / 386 | +1.89 |

## Temporal dates (held-out)

| System | Temporal questions | Gold dated | Dates right | % | Session-date copies | % | Dates right %, all 10 | Copies %, all 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| graph_hybrid_ev3_nd_emb | 284 | 224 | 136 | 60.71 | 18 | 8.04 | 62.07 | 7.66 |
| flat_tfidf_gd | 284 | 224 | 47 | 20.98 | 101 | 45.09 | 19.16 | 47.51 |
| flat_tfidf | 284 | 224 | 50 | 22.32 | 96 | 42.86 | 20.31 | 45.21 |

* p < 0.05 (bootstrap, uncorrected). Bootstrap: 10,000 resamples, seed 492; Wilcoxon signed-rank drops ties. Holm: across the two overall comparisons (vs flat_tfidf_gd, vs flat_tfidf), F1 and BLEU-1 separately. 'Diff, all 10' is the same comparison on all 10 conversations.
