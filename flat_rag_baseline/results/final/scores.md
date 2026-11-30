| Category | Questions | flat_tfidf F1 | flat_tfidf BLEU-1 | flat_tfidf_gd F1 | flat_tfidf_gd BLEU-1 | graph_hybrid_ev3_nd_emb F1 | graph_hybrid_ev3_nd_emb BLEU-1 | graph_hybrid_ev2_emb F1 | graph_hybrid_ev2_emb BLEU-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single-hop | 841 | 46.55 | 40.37 | 46.90 | 40.91 | 41.94 | 35.97 | 41.90 | 36.05 |
| multi-hop | 282 | 21.33 | 14.92 | 21.52 | 14.65 | 26.94 | 19.58 | 26.94 | 19.18 |
| temporal | 321 | 33.19 | 27.13 | 39.45 | 32.84 | 48.67 | 43.51 | 43.71 | 38.27 |
| open-domain | 96 | 12.92 | 9.68 | 13.32 | 9.41 | 14.64 | 10.08 | 16.22 | 11.50 |
| adversarial | 446 | 74.66 | - | 74.22 | - | 75.11 | - | 76.23 | - |
| ALL (excl. adversarial) | 1540 | 37.05 | 31.04 | 38.61 | 32.46 | 38.89 | 32.93 | 37.94 | 31.89 |

F1 and BLEU-1 on a 0-100 scale. Adversarial F1 = share of questions where the system abstained.
