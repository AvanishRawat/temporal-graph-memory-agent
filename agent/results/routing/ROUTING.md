# Question routing: secondary analysis (Khushi)

The team's main result is `graph_hybrid_ev3_nd_emb` vs. the fair baseline `flat_tfidf_gd`
(`flat_rag_baseline/results/final/`). Routing is a secondary analysis on top of those saved answers.

## Method

`agent/question_router.py` classifies each question **from its text alone** (regex rules, no LLM, no gold labels).
`historical`, `current_state`, `change_detection` and `plan_outcome` go to the graph system; `raw_dialogue` and
`general_fact` go to flat (same sets as `agent/generate_predictions.py`).

**Routed replay:** for each question the router picks a system, and the replay takes that system's saved,
already-scored answer. No answers are regenerated; gold answers/categories are used only to report F1.
The **oracle upper bound** is different: it picks whichever saved answer has the higher gold-scored F1, so it is
not a router and is shown only as a ceiling.

## Results: nine held-out conversations (1,787 questions, 1,388 non-adversarial)

F1 on a 0-100 scale. Source: `replay_heldout.md`.

| system | overall (excl. adv.) | temporal | single-hop | graph selections |
|---|---:|---:|---:|---:|
| flat_tfidf_gd (fair baseline) | 38.63 | 37.80 | 47.01 | |
| graph_hybrid_ev3_nd_emb (final graph) | 38.22 | 47.34 | 41.19 | |
| **router** | **40.42** | 46.27 | 46.94 | 530 (30%) |
| router before the "Did/Has" rule | 40.34 | 46.27 | 46.94 | 519 |
| oracle upper bound (uses gold F1) | 51.21 | 54.76 | 59.32 | 496 |

Paired-question bootstrap (10,000 resamples, seed 0), overall F1: router vs. flat +1.80 (95% CI +0.62 to +2.97);
router vs. graph +2.20 (+0.41 to +3.96). Temporal: router vs. graph −1.06 (−2.75 to +0.53).
Reading: the router keeps most of the graph's temporal gain and most of flat's single-hop score.

## Results: conv-26 (development conversation, 199 questions, 152 non-adversarial)

| system | overall (excl. adv.) | temporal | single-hop | graph selections |
|---|---:|---:|---:|---:|
| flat_tfidf_gd | 38.43 | 52.06 | 45.66 | |
| graph_hybrid_ev3_nd_emb | 45.03 | 58.91 | 50.16 | |
| router | 39.24 | 58.91 | 43.45 | 53 |
| oracle upper bound | 52.60 | 68.35 | 59.00 | 57 |

On conv-26 the graph system is also better on single-hop, so the router is **below** graph overall
(−5.79, CI −10.45 to −1.29). The held-out gain is therefore not uniform across conversations.

## Router change: plain "Did/Has/Was ...?" questions → event layer (adopted)

"Did James visit Vancouver?" and "Has Caroline adopted a child?" ask whether something happened, but contain no
plan word, so they were routed `general_fact` → flat. They now route `plan_outcome` → graph, which is how the
team's graph retriever already reads them (`DID_RE` in `graph_query/graph_retriever.py`).

| test set | before | after |
|---|---|---|
| Abraam's 40 plan-and-outcome questions (`ingestion/out`, judge-scored; flat_tfidf / ev2_emb_cascade answers) | 31/40 correct | 33/40 correct |
| held-out LoCoMo, overall / temporal F1 | 40.34 / 46.27 | 40.42 / 46.27 |
| conv-26, overall / temporal F1 | 39.24 / 58.91 | 39.24 / 58.91 |

13 LoCoMo questions change route (6 multi-hop: flat 16.7 → graph 33.3 F1); one is an adversarial question flat
correctly declined and graph does not. The plan-question set uses older systems and the effect is a few questions,
so this is a principled design choice consistent with the team's retriever, not a statistically confirmed gain.

## Fallback experiment (not adopted)

Compared against the router before the "Did/Has" rule.

Question: should a graph-routed "When ...?" question fall back to flat when the graph system's own event evidence
has no resolved date? The graph's event evidence was recovered by re-running the team retrieval unchanged (all 570
graph-routed questions reproduced the saved retrieval exactly). Results below are a record of that run; the
fallback code was removed after the result, so these rows are not reproduced by the scripts.

| rule (counts as "has a date") | conv-26 overall / temporal Δ vs. router | held-out overall / temporal Δ | moved to flat (conv-26 / held-out) |
|---|---|---|---|
| fb_any: any shown event or outcome | 0.00 / 0.00 | −0.02 / −0.09 | 0 / 19 |
| fb_name: resolved event whose name shares a question word | −0.24 / −0.99 | +0.11 / +0.38 | 3 / 30 |
| fb_top: first shown event | −0.07 / −0.27 | −0.07 / −0.54 | 9 / 87 |

All paired CIs for these changes include zero, and no rule improves both splits. **The frozen router is kept.**
The nine held-out conversations have now been inspected repeatedly, so a fresh split or another dataset is needed
before any router change could be confirmed.

## Learned opener rules (not adopted)

Compared against the router before the "Did/Has" rule (all 10 conversations: 40.24 overall).

Idea: within each route type, send a question opener (first two words, e.g. "what are", "where did") to the
other system when training conversations favour it. Tested with leave-one-conversation-out cross-validation on
all 10 conversations (rules learned on 9, applied to the 10th), with the rule settings (minimum questions per
opener, minimum F1 gap) also chosen inside each training fold:
overall 40.62 vs. 40.24 for the frozen router, +0.38 (95% CI −0.22 to +1.00); temporal 47.39 vs. 47.73;
adversarial abstention 74.44 vs. 73.77. Six of ten folds picked the loosest setting, a sign of fitting noise.

Per-trigger check of the `historical` route (all 10 conversations, non-adversarial): only "When ...?" questions
favour the graph consistently (+8.6 F1, 8 of 10 conversations, 229 questions). Month/date, year and before/after
triggers are small and split across conversations, so no rule was narrowed.

Conclusion: with question text alone, the remaining gap to the oracle (about 11 F1) is per-question, not a pattern
a text rule captures on this data. The frozen router is kept.

## Demo (held-out temporal questions)

Both answers below were also reproduced live with `agent/memory_agent.py` (same route, context and answer as the
saved run).

Examples were picked for illustration using gold answers; this does not affect routing results.

**conv-42 #86: "When did Nate take his turtles to the beach?"** Router → graph (`historical`)
- Gold: 10 November, 2022
- Fair baseline (`flat_tfidf_gd`): **25 October 2022** (F1 0.33, credit for the year only). It retrieved the right turn, D29:6, but got the date wrong.
- Final graph (`ev3_nd_emb`): **10 November 2022** (F1 1)
- Source turn D29:6 (session of 11 November 2022), Nate: "...I took my turtles to the beach in Tampa yesterday!"
- Event line shown to the model:
  `- [conv-42_s29_e3] Nate taking turtles to the beach in Tampa | status: occurred | date: 10 November 2022 ("yesterday") | people: Nate | turns: D29:6`

**conv-48 #22: "When did Deborah meet Anna?"** Router → graph (`historical`)
- Gold: 31 January, 2023
- Fair baseline: **1 February 2023** (the session date, copied; F1 0.33)
- Final graph: **31 January 2023** (F1 1)
- Event line shown to the model:
  `- [conv-48_s3_e2] meeting new neighbor Anna | status: occurred | date: 31 January 2023 ("yesterday") | people: Deborah, Anna | turns: D3:6, D3:8`

## Architecture walkthrough page

`agent/results/routing/demo/demo.html` (offline, data inlined) walks five held-out questions through the
architecture: router rule, retrieved turns, event lines, prompt, answer vs. gold, plus how one event gets its date.
Rebuild with `python agent/results/routing/demo/build_demo_data.py` (needs sentence-transformers; re-runs the team
retrieval and checks it against the saved run). `python agent/memory_agent.py "<question>" --conv <id> --trace`
prints the same steps live.

## Reproduce

```
python agent/routed_replay.py --split heldout
python agent/routed_replay.py --split conv-26
```
`routed_replay.py` needs only pandas/numpy.

Live routed system (router → `graph_hybrid_ev3_nd_emb` or `flat_tfidf_gd`, the team's prompt and Qwen config):
```
python agent/generate_predictions.py 10 --conversations conv-26        # smoke test
python agent/memory_agent.py "When did Nate take his turtles to the beach?" --conv conv-42   # one question
python agent/memory_agent.py "When did Deborah meet Anna?" --conv conv-48 --no-llm           # context only
```
In a 10-question conv-26 smoke run, retrieval matched the saved team run for all 10 questions and 8 of 10 answers
were identical; the other 2 differed only in wording (Ollama is not fully deterministic at temperature 0). That is
why the reported numbers use the saved answers.

The demo event lines come from
`python agent/extract_graph_events.py`, which needs sentence-transformers (the same dependency as the final graph
system) and checks each question's retrieval against the saved team run.

The older live conv-26 run (`flat_tfidf` / `graph_hybrid_ev3`, local Ollama, before the pull to 98878bb) used
different systems and is not comparable to these numbers.
