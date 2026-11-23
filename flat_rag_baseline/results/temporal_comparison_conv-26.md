| system | questions | F1 | BLEU-1 | F1 vs flat_tfidf | dates right | session-date copies |
|---|---:|---:|---:|---:|---:|---:|
| flat_tfidf | 37 | 44.30 | 34.96 | - | 3/37 | 23 |
| flat_tfidf_gd | 37 | 52.06 | 40.42 | +7.76 (p=0.0066) | 3/37 | 23 |
| graph_hybrid | 37 | 42.74 | 34.05 | -1.56 (p=0.4654) | 3/37 | 23 |
| graph_hybrid_ev | 37 | 7.26 | 6.00 | -37.04 (p=<0.0001) | 15/37 | 11 |
| graph_hybrid_ev_noplan | 37 | 14.28 | 12.43 | -30.02 (p=<0.0001) | 17/37 | 9 |
| graph_hybrid_ev2 | 37 | 50.00 | 41.71 | +5.70 (p=0.0642) | 12/37 | 14 |
| graph_hybrid_ev2_noplan | 37 | 48.08 | 40.59 | +3.78 (p=0.2518) | 11/37 | 16 |
| graph_hybrid_ev3 | 37 | 47.42 | 39.84 | +3.12 (p=0.3502) | 14/37 | 14 |
| graph_hybrid_ev3_noplan | 37 | 48.79 | 40.72 | +4.49 (p=0.1756) | 12/37 | 14 |
| graph_hybrid_ev3_nd | 37 | 50.09 | 44.32 | +5.79 (p=0.2518) | 23/37 | 2 |
| graph_hybrid_ev3_ndr | 37 | 49.49 | 41.62 | +5.19 (p=0.2082) | 17/37 | 9 |

conv-26 temporal questions only; qwen2.5-7b-16k, temperature 0, top-10 retrieval,
LoCoMo QA prompt. flat_tfidf_gd = flat_tfidf with session dates written like LoCoMo gold answers ("8 May 2023"),
the style the ev2/ev3 event lines use. Dates right / session-date copies: answer_scoring.add_date_metrics, of
the questions with a readable gold date. F1 vs baseline: paired bootstrap, 10,000 resamples.
