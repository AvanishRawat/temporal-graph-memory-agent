# Time-Aware Event Memory for Conversational Agents

Long-term conversational memory is usually a flat store of past turns with no sense of when things happened,
what is no longer true, or whether something was only planned. This project adds a time-aware event layer on top
of the raw dialogue: each extracted event carries a status (`planned` / `occurred` / `cancelled`), a date resolved
by rules from the spoken time phrase and the session date, and `OutcomeOf` links from a plan to what later came of
it. We evaluate it on the LoCoMo benchmark against a flat TF-IDF retrieval baseline, as part of the DS492 Data
Science Capstone at NJIT (Fall 2026), Project 4: Temporal Graph Agent / Persistent Memory (Prof. Mengjia Xu).

## 1. How it works

```
                 question
                    |
             question router  (agent/question_router.py)
           /        |                  \
  raw dialogue   when / did it happen /   how has X changed?
  questions      current state / plan     (Layer 3: future work)
       |            |
       |     Layer 2: events + links         status, resolved date, date wording,
       |     (ingestion/out/*.json, *.csv)   people, evidence turns, OutcomeOf plan -> outcome
       |            |  evidence turns
       v            v
     Layer 1: raw turns (speaker, text, dialogue ID, session date)
                    |
   answer step: retrieved turns + one line per retrieved event (date, status, outcome) -> LLM -> answer
```

- **Layer 1, raw turns.** Every LoCoMo turn with speaker, text, dialogue ID (e.g. `D2:7`) and session date
  (`flat_rag_baseline/data/locomo_turns_all.csv`).
- **Layer 2, events and links.** A focused LLM prompt extracts events per session: name, status, the time phrase as
  spoken, people, evidence turns. Code (not the model) turns the time phrase into a date. A rule-based status check
  fixes plans that already happened, a rule-based linker proposes plan -> outcome links, and an embedding + NLI
  filter ("cascade") removes weak links. Each plan then gets a plan state (`fulfilled` / `open`).
- **Layer 3, topic summaries.** Not built; future work.
- **Question router.** Regex rules classify a question as `raw_dialogue`, `current_state`, `historical`,
  `change_detection`, `plan_outcome` or `general_fact` and name a target layer.
- **Retrieval and answer step.** Graph retrievers find events whose names match the question (keywords, optionally
  plus sentence embeddings), rank events that overlap a date named in the question first, follow `OutcomeOf` links
  for plan questions, and return the events' evidence turns, topped up with flat TF-IDF turns to k = 10. The event
  systems also add one line per retrieved event (resolved date written like LoCoMo gold answers, status, outcomes)
  after the turns in the answer prompt, which follows LoCoMo's official QA prompt. The main system,
  `graph_hybrid_ev3_nd_emb`, matches events with keywords + embeddings, gives each event line only the event's own
  resolved date, and leaves the chat's `DATE:` session headers out of the turns, so the event dates are the only
  dates the model sees.

## 2. Repo layout

```
flat_rag_baseline/            baseline, evaluation harness, answer generation and scoring (run from this folder)
  data/locomo10.json          LoCoMo dataset (unmodified)
  build_turn_table.py         locomo10.json -> data/locomo_turns_all.csv (Layer 1 turn table)
  flat_store.py               builds the flat TF-IDF store (results/flat_store_tfidf/)
  evaluate.py                 retrieval harness (evidence hit@k / recall@k) and the SYSTEMS registry
  graph_systems.py            event systems (ev, ev2, ev3, ev2_emb, ev3_nd_emb ...) for answer generation
  generate_answers.py         retrieve -> prompt -> LLM; writes results/predictions_*.jsonl
  answer_scoring.py           LoCoMo F1, BLEU-1, date match and session-date copies
  compare_answers.py          one F1/BLEU-1 table and chart across prediction files
  run_full_eval.py            full evaluation in one command: answers, scores, paired significance tests
  heldout_eval.py             rescores results/final/ without conv-26 (held-out significance; no model calls)
  results/                    predictions, scored answers, summaries
  results/final/              final run: predictions, scores.md/.csv/.png, dates.csv, significance*.md/.csv
graph_query/                  Layer 2 retrieval (no model calls, no Neo4j)
  layer2_query.py             Layer2Memory: reads events, links, plan states; event lookup and formatting
  graph_retriever.py          GraphRetriever and the graph retrieval systems
  embed_match.py              EmbGraphRetriever: keyword + all-MiniLM-L6-v2 event matching
  run_eval.py                 scores graph systems with the harness -> graph_query/results/
ingestion/                    Layer 2 construction (run from the repo root)
  README.md                   every ingestion script grouped by purpose (pipeline, link labelling, helpers, legacy)
  event_probe.py              LLM event extraction per session -> out/<conv>_events.json
  date_resolver.py            rule-based dates (self-test; --rescore -> out/<conv>_events_resolved.json)
  date_scorer.py              checks extracted dates against LoCoMo temporal questions
  status_check.py             rule-based planned -> occurred fixes -> out/<conv>_events_corrected.json
  apply_status_corrections.py hand status fixes for conv-26 (out/status_corrections.csv)
  outcome_linker.py           rule-based OutcomeOf proposals -> out/<conv>_outcome_links.csv
  write_filtered_links.py     embedding / NLI link filters -> out/<conv>_outcome_links_06.csv, _cascade.csv
  plan_states.py              plan state per plan -> out/<conv>_plan_states.csv
  load_layer2.py              loads Layers 1-2 into Neo4j Aura (plain Cypher)
  run_plan_questions.py       retrieval on the 40 plan questions (out/plan_questions.csv)
  answer_plan_questions.py    answers the 40 plan questions with the LLM
  score_plan_answers.py       LLM-judge accuracy + F1/BLEU-1 for the plan answers
  link_split.py, eval_links.py, embed_links.py, sample_*links.py, score_links.py   link labelling and tuning
  second_pass.py              second extraction pass (in progress, not part of the results)
  test_conv26.py, smoke_test.py   Graphiti pilot (negative result) and Neo4j connection test
  out/                        all Layer 2 outputs, hand labels and plan-question results
agent/                        question_router.py, memory_agent.py (CLI demo), generate_predictions.py (routed runner),
                              routed_replay.py, results/routing/ (routing results, demo, explainer)
analysis/paper_extras.py      extra paper analyses from saved predictions (cluster bootstrap, answer length, router replay)
graph_schema/entities.py      Graphiti entity/edge types from the pilot (not used by the current pipeline)
docs/layer2_queries.md        guide to the read-only Layer 2 query functions (graph_query) for the agent
eval/                         empty placeholder from the initial layout; evaluation lives in flat_rag_baseline/ and graph_query/
results/improvement_log.csv   dated log of answer-level results
Modelfile                     builds qwen2.5-7b-16k (qwen2.5:7b with num_ctx 16384)
```

## 3. Setup (Windows PowerShell)

Python 3.11. Always run Python as `.venv\Scripts\python.exe` (paths below assume the repo root unless a step
says otherwise).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r flat_rag_baseline/requirements.txt   # numpy, scipy, scikit-learn, matplotlib, openai, pytest
```

**Ollama.** Port 11434 is blocked on the development machine, so Ollama runs on 11500. Set the host in every
terminal that runs `ollama`:

```powershell
$env:OLLAMA_HOST="127.0.0.1:11500"
ollama serve                                   # leave running in its own terminal
```

In a second terminal (set `$env:OLLAMA_HOST` again):

```powershell
ollama pull qwen2.5:7b
ollama create qwen2.5-7b-16k -f Modelfile      # 16k context window
ollama pull nomic-embed-text                   # only used by the Graphiti pilot
```

**.env.** Copy `.env.example` to `.env` and fill it in. The model settings (`LLM_PROVIDER=ollama`,
`OLLAMA_BASE_URL=http://127.0.0.1:11500/v1`, `OLLAMA_MODEL=qwen2.5-7b-16k`) are read by `event_probe.py`,
`generate_answers.py` and the agent. Leave `OPENAI_API_KEY` unset.

**Neo4j Aura (optional).** Only needed for `ingestion/load_layer2.py` and the graph demo. Set `NEO4J_URI`,
`NEO4J_USER`, `NEO4J_PASSWORD` and `NEO4J_DATABASE` (the Aura instance has no database called `neo4j`; use the
name from Aura's credentials file). On a shared database, delete only your own group, e.g.
`MATCH (n {group_id:'Avanish_conv26_layer2'}) DETACH DELETE n`; never use Graphiti's `clear_data`.

**Flat store** (needed by every retrieval and answer step; the turn table is committed, the store is not):

```powershell
cd flat_rag_baseline
..\.venv\Scripts\python.exe build_turn_table.py
..\.venv\Scripts\python.exe flat_store.py --embedder tfidf
cd ..
```

Tests (no model calls): `.venv\Scripts\python.exe -m pytest graph_query agent` from the repo root, and
`..\.venv\Scripts\python.exe -m pytest` from `flat_rag_baseline/` (its tests use paths relative to that folder).

## 4. Reproducing the pipeline

All Layer 2 outputs for the 10 conversations are committed in `ingestion/out/`, so steps 1-6 are only needed to
rebuild them. Conversation IDs: `conv-26 conv-30 conv-41 conv-42 conv-43 conv-44 conv-47 conv-48 conv-49 conv-50`.

**Caution:** event IDs (`conv-26_s2_e3`) are positions in the extraction output. Re-running step 1 renumbers them,
and the hand labels in `ingestion/out/` (status corrections, link labels, plan-state overrides) no longer line up.

| Step | Command (repo root) | Model? | Time |
|---|---|---|---|
| 1. Event extraction | `.venv\Scripts\python.exe ingestion/event_probe.py --conv conv-30 --all` | Yes (Ollama) | 6-27 min per conversation (340-1644 s in `ingestion/out/conv-*_probe.log`) |
| 2. Date resolver | `.venv\Scripts\python.exe ingestion/date_resolver.py` (27-case self-test), then `... date_resolver.py --rescore --conv conv-30` | No | seconds |
| 2b. Date check (optional) | `.venv\Scripts\python.exe ingestion/date_scorer.py --conv conv-26 -v` | No | seconds |
| 3. Status check | `.venv\Scripts\python.exe ingestion/status_check.py --conv conv-30` | No | seconds |
| 4. Outcome linker | `.venv\Scripts\python.exe ingestion/outcome_linker.py --conv conv-30` | No | seconds |
| 5. Cascade link filter | `.venv\Scripts\python.exe ingestion/write_filtered_links.py` (all conversations) | Small local encoders only | minutes on CPU |
| 6. Plan states | `.venv\Scripts\python.exe ingestion/plan_states.py` (all conversations) | No | seconds |
| 7. Neo4j load (optional) | `.venv\Scripts\python.exe ingestion/load_layer2.py --conv conv-26` (dry run), then `--write`, `--counts` | No | minutes |
| 8. Retrieval evaluation | see below | No (emb systems load MiniLM) | minutes |
| 9. Answers + scoring | see below | Yes, one call per question | several hours for all 4 final systems (laptop RTX 3060 6 GB) |
| 10. Plan questions | see below | Yes (answers and judge) | not logged |

Notes on steps 3 and 5: for `conv-26`, `status_check.py` writes `conv-26_events_corrected_test.json`; the
`conv-26_events_corrected.json` used everywhere comes from `apply_status_corrections.py` (hand fixes in
`status_corrections.csv`). `write_filtered_links.py` downloads `all-MiniLM-L6-v2` and
`cross-encoder/nli-MiniLM2-L6-H768` on first use and always keeps links hand-labelled `y`.

**Step 8, retrieval evaluation** (evidence hit@k / recall@k, no LLM):

```powershell
.venv\Scripts\python.exe graph_query/run_eval.py --systems flat_tfidf graph_hybrid graph_hybrid_emb graph_noplan graph_nodates graph_hybrid_origlinks --conversations conv-26 conv-30 conv-41 conv-42 conv-43 conv-44 conv-47 conv-48 conv-49 conv-50 --k 5 10
cd flat_rag_baseline
..\.venv\Scripts\python.exe evaluate.py --system flat_tfidf --k 5 10      # harness directly; all 10 conversations
```

**Step 9, final evaluation** (the results in section 6). Start Ollama in its own terminal
(model `qwen2.5-7b-16k`; `generate_answers.py` calls it at temperature 0):

```powershell
$env:OLLAMA_HOST="127.0.0.1:11500"; ollama serve
```

Then, from `flat_rag_baseline/`:

```powershell
cd flat_rag_baseline
# 1. answers for all 4 systems (LLM) -> results/final/predictions_*_all.jsonl
..\.venv\Scripts\python.exe run_full_eval.py --systems flat_tfidf flat_tfidf_gd graph_hybrid_ev3_nd_emb graph_hybrid_ev2_emb --run-name final
# 2. main comparison: ev3_nd_emb vs flat_tfidf_gd (no model calls), then keep it as significance_vs_gd.md
..\.venv\Scripts\python.exe run_full_eval.py --systems flat_tfidf_gd graph_hybrid_ev3_nd_emb --run-name final --score-only --baseline flat_tfidf_gd
Copy-Item results\final\significance.md results\final\significance_vs_gd.md
# 3. all 4 systems vs flat_tfidf (no model calls) -> scores.md/.csv/.png, dates.csv, significance.md/.csv
..\.venv\Scripts\python.exe run_full_eval.py --systems flat_tfidf flat_tfidf_gd graph_hybrid_ev3_nd_emb graph_hybrid_ev2_emb --run-name final --score-only
# 4. held-out significance without conv-26 -> significance_heldout.md/.csv (no model calls)
..\.venv\Scripts\python.exe heldout_eval.py
```

`run_full_eval.py` resumes from existing prediction files in `results/final/`, so an interrupted step 1 can simply
be restarted. Answering all 1,986 questions for all 4 systems takes several hours on a laptop RTX 3060 (6 GB);
steps 2-4 take seconds to minutes. Every `run_full_eval.py` run rewrites `scores.*`, `dates.csv`,
`significance.md/.csv` and `run_info.json`, which is why step 3 comes after step 2.

Single systems or categories (omitting `--conversations` means all 10; `--dry-run` writes prompts without calling
the model):

```powershell
..\.venv\Scripts\python.exe generate_answers.py --system graph_hybrid_ev3_nd_emb --category temporal
..\.venv\Scripts\python.exe answer_scoring.py results/predictions_graph_hybrid_ev3_nd_emb_all_temporal.jsonl --category temporal
```

Scoring writes `results/answers_scored_*.csv`, `answer_summary_*.csv` and `date_summary_*.csv`.

**Step 10, plan questions** (40 hand-written questions in `ingestion/out/plan_questions.csv`, repo root):

```powershell
.venv\Scripts\python.exe ingestion/run_plan_questions.py      # retrieval only -> plan_q_summary.csv
.venv\Scripts\python.exe ingestion/answer_plan_questions.py   # LLM answers -> plan_answers_<system>.csv (skips existing files)
.venv\Scripts\python.exe ingestion/score_plan_answers.py      # LLM judge + plan_answer_overrides.csv -> plan_answers_summary.csv
```

**Demo / routed runner:** `.venv\Scripts\python.exe agent/memory_agent.py "When did Melanie go camping?" --conv conv-26`
answers one question through the router; `agent/generate_predictions.py [limit] [--conversations conv-26,...]` runs
the routed system (router -> `graph_hybrid_ev3_nd_emb` or `flat_tfidf_gd`; default conv-26) and writes
`agent/results/predictions_full_<conversations>.jsonl` (`..._smoke<limit>.jsonl` with a limit). Routing results, a
walkthrough of five demo questions and an interactive explainer are in `agent/results/routing/` (`ROUTING.md`,
`demo/demo.html`, `explainer/explainer.html`).

### Reproducing the paper

Every number in the final paper comes from saved files; none of these commands calls the model.

| Paper result | Command | Output |
|---|---|---|
| Main results table (F1 / BLEU-1 by category) | step 9, command 3 (`run_full_eval.py ... --score-only`, from `flat_rag_baseline/`) | `results/final/scores.md` |
| Significance table (EV3-ND vs Flat-GD) | step 9, command 2 (all 10) and command 4 (`heldout_eval.py`, held-out) | `results/final/significance_vs_gd.md`, `significance_heldout.md` |
| Retrieval hit@10 table | step 8 (`graph_query/run_eval.py ...`) | `graph_query/results/summary_<system>_conv-26_..._conv-50.csv` |
| Single-hop error analysis | `ingestion/single_hop_sample.py` (losses + random 20), then `ingestion/single_hop_review.py` (review file; loads the embedding model), then `ingestion/fill_single_hop_labels.py` (hand labels), from the repo root | `ingestion/out/single_hop_losses.csv`, `single_hop_sample.csv` (labels added by the last script), `single_hop_review.txt` |
| Revised router replay (40.42) | `.venv\Scripts\python.exe agent/routed_replay.py --split heldout` (repo root) | `agent/results/routing/replay_heldout.md`, `decisions_heldout.csv`; summarized in `agent/results/routing/ROUTING.md` |
| Conversation-level bootstrap, answer length, October router replay | `.venv\Scripts\python.exe analysis/paper_extras.py` (repo root) | printed |

Bootstrap CIs and p-values can differ from the paper in the last digit because of resampling.

## 5. Systems

Registered in `flat_rag_baseline/evaluate.py` (`SYSTEMS`); graph systems are defined in
`graph_query/graph_retriever.py` and `flat_rag_baseline/graph_systems.py`.

**Systems in the final evaluation**

| System | What it does |
|---|---|
| `flat_tfidf` | Baseline: top-k turns by TF-IDF cosine similarity, session dates as LoCoMo writes them ("1:56 pm on 8 May, 2023") |
| `flat_tfidf_gd` | Fair baseline: the same turns, with session dates written like LoCoMo gold answers ("8 May 2023"), the date style of the graph systems |
| `graph_hybrid_ev2_emb` | Embedding event match; turns with their session `DATE:` headers + event lines (gold-style dates, status, OutcomeOf) |
| `graph_hybrid_ev3_nd_emb` | **Main system.** Embedding event match; event lines carry only the event's resolved date, and the turns have no chat `DATE:` headers |

All graph systems use the cascade-filtered `OutcomeOf` links by default.

**How the main system was chosen.** Before the full run, the rule was fixed in advance: take the variant with the
most temporal dates right on conv-26, the conversation used for tuning. `graph_hybrid_ev3_nd_emb` got 25 of 37
(`results/improvement_log.csv`) and was then run once on all 10 conversations. Section 6 also reports results on
the 9 conversations other than conv-26.

**Ablations** (temporal questions only, all 10 conversations, 321 questions; from `results/improvement_log.csv`,
run 2026-11-29 together with `graph_hybrid_ev2_emb`, which scored 43.67 F1 / 38.20 BLEU-1, 102 dates right,
88 session-date copies in that run):

| System | Change | Temporal F1 | BLEU-1 | Dates right (of 261) | Session-date copies |
|---|---|---:|---:|---:|---:|
| `graph_hybrid_ev2_emb_noplan` | no status / OutcomeOf | 42.75 | 36.86 | 94 | 93 |
| `graph_hybrid_ev2_emb_origlinks` | original, unfiltered links | 43.66 | 38.19 | 101 | 90 |

**Other registered systems** (development steps and retrieval ablations):

| System | What it does |
|---|---|
| `flat_openai` | Same as `flat_tfidf` with OpenAI embeddings (needs a key; not used in our results) |
| `graph` | Evidence turns of matching Layer 2 events only (may return fewer than k) |
| `graph_hybrid` | `graph` first, then TF-IDF turns up to k |
| `graph_nodates` | `graph_hybrid` without date ranking (retrieval ablation; `run_eval.py` only) |
| `graph_noplan` | `graph_hybrid` without plan status / OutcomeOf logic |
| `graph_hybrid_origlinks` | `graph_hybrid` with the original, unfiltered links |
| `graph_emb` | `graph` with keyword + embedding event matching (`run_eval.py` only) |
| `graph_hybrid_emb` | `graph_emb` first, then TF-IDF turns |
| `graph_hybrid_ev` | `graph_hybrid` turns + event lines (ISO dates, status, OutcomeOf) in the prompt |
| `graph_hybrid_ev_noplan` | `graph_noplan` turns + event lines without status / OutcomeOf |
| `graph_hybrid_ev2` | `graph_hybrid_ev` with dates written like LoCoMo gold answers ("7 May 2023") |
| `graph_hybrid_ev2_noplan` | `graph_hybrid_ev2` without status / OutcomeOf |
| `graph_hybrid_ev3` | `graph_hybrid_ev2`, but the event's date is the only date in its line |
| `graph_hybrid_ev3_noplan` | `graph_hybrid_ev3` without status / OutcomeOf |
| `graph_hybrid_ev3_nd` | `graph_hybrid_ev3` with no chat `DATE:` headers (keyword event match) |
| `graph_hybrid_ev3_ndr` | `graph_hybrid_ev3`, `DATE:` headers dropped only for sessions fully covered by dated events |
| `graph_hybrid_ev2_emb_noplan` | `graph_hybrid_ev2_emb` without status / OutcomeOf (ablation) |
| `graph_hybrid_ev2_emb_origlinks` | `graph_hybrid_ev2_emb` with the original, unfiltered links (ablation) |

## 6. Results

All answers are from `qwen2.5-7b-16k` at temperature 0, k = 10 turns, all 1,986 LoCoMo questions (10
conversations). Sources: `flat_rag_baseline/results/final/` (`scores.md`, `significance.md`,
`significance_vs_gd.md`, `significance_heldout.md`, `dates.csv`, `run_info.json`).

**F1 / BLEU-1 by category, all 10 conversations** (0-100; adversarial F1 = share of questions where the system
abstained, BLEU-1 not defined there):

| Category | Questions | `flat_tfidf` F1 | BLEU-1 | `flat_tfidf_gd` F1 | BLEU-1 | `graph_hybrid_ev2_emb` F1 | BLEU-1 | `graph_hybrid_ev3_nd_emb` F1 | BLEU-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single-hop | 841 | 46.55 | 40.37 | **46.90** | **40.91** | 41.90 | 36.05 | 41.94 | 35.97 |
| multi-hop | 282 | 21.33 | 14.92 | 21.52 | 14.65 | **26.94** | 19.18 | **26.94** | **19.58** |
| temporal | 321 | 33.19 | 27.13 | 39.45 | 32.84 | 43.71 | 38.27 | **48.67** | **43.51** |
| open-domain | 96 | 12.92 | 9.68 | 13.32 | 9.41 | **16.22** | **11.50** | 14.64 | 10.08 |
| adversarial | 446 | 74.66 | - | 74.22 | - | **76.23** | - | 75.11 | - |
| ALL (excl. adversarial) | 1540 | 37.05 | 31.04 | 38.61 | 32.46 | 37.94 | 31.89 | **38.89** | **32.93** |

**Main comparison: `graph_hybrid_ev3_nd_emb` minus `flat_tfidf_gd`, F1**, paired by question. Paired bootstrap
(10,000 resamples, seed 492), two-sided p; * = p < 0.05. Held-out = the 9 conversations other than conv-26.

| Category | Questions (all 10) | Diff (all 10) | 95% CI | p | Questions (held-out) | Diff (held-out) | 95% CI | p |
|---|---:|---:|---|---:|---:|---:|---|---:|
| single-hop | 841 | -4.96 * | [-7.95, -1.90] | 0.0006 | 771 | -5.82 * | [-9.03, -2.55] | 0.0006 |
| multi-hop | 282 | +5.42 * | [+1.93, +9.02] | 0.0022 | 250 | +4.78 * | [+1.03, +8.59] | 0.0104 |
| temporal | 321 | +9.22 * | [+5.32, +13.02] | <0.0001 | 284 | +9.53 * | [+5.45, +13.63] | <0.0001 |
| open-domain | 96 | +1.32 | [-2.85, +5.64] | 0.5584 | 83 | +0.27 | [-4.09, +4.86] | 0.9276 |
| adversarial | 446 | +0.90 | [-3.59, +5.16] | 0.7360 | 399 | +1.25 | [-3.51, +6.02] | 0.6446 |
| ALL (excl. adversarial) | 1540 | +0.29 | [-1.77, +2.28] | 0.7772 | 1388 | -0.41 | [-2.54, +1.75] | 0.7014 |

Wilcoxon signed-rank tests agree on every row (`significance_vs_gd.md`, `significance_heldout.md`; BLEU-1 in
`significance_heldout.md` and `significance.csv`). The held-out overall p after Holm correction across the two
baselines is 0.7014. Against plain `flat_tfidf`, `graph_hybrid_ev3_nd_emb` is +15.48 F1 on temporal questions and
+1.84 overall (p = 0.0782, not significant); `flat_tfidf_gd` alone is +6.26 on temporal and +1.56 overall over
`flat_tfidf` (both p < 0.0001), so date formatting by itself accounts for part of the temporal gain
(`significance.md`).

**Temporal dates.** "Dates right" = the answer's date matches the gold date; "session-date copies" = the answer
gives the session date instead. Rates are of the temporal questions with a readable gold date (261 of 321 on all
10; 224 of 284 held-out).

| System | Dates right (all 10) | Session-date copies (all 10) | Dates right (held-out) | Session-date copies (held-out) |
|---|---:|---:|---:|---:|
| `flat_tfidf` | 53 (20.31%) | 118 (45.21%) | 50 (22.32%) | 96 (42.86%) |
| `flat_tfidf_gd` | 50 (19.16%) | 124 (47.51%) | 47 (20.98%) | 101 (45.09%) |
| `graph_hybrid_ev2_emb` | 102 (39.08%) | 88 (33.72%) | not computed | not computed |
| `graph_hybrid_ev3_nd_emb` | **162 (62.07%)** | **20 (7.66%)** | **136 (60.71%)** | **18 (8.04%)** |

**Summary.** The time-aware event layer gives significant gains on temporal questions (+9.2 F1 over the fair
baseline on all 10 conversations, +9.5 on the 9 held-out conversations) and on multi-hop questions (+5.4), and it
roughly triples the number of correct dates (162 vs 50 of 261) while cutting session-date copies from 124 to 20. It also costs about 5 F1
on single-hop questions, which is significant, and there is no significant overall difference from the fair
baseline (+0.29 on all 10, -0.41 held-out, both p > 0.7). The conclusions are the same with and without the tuning
conversation.

**Plan questions (40: 15 "did it happen", 15 "only planned", 10 "current stage").** Accuracy from an LLM judge
with hand corrections.

| System | Happened | Only planned | Current stage | Accuracy | F1 | BLEU-1 |
|---|---|---|---|---|---|---|
| `flat_tfidf` | 15/15 | 10/15 | 4/10 | 29/40 (72%) | 29.2 | 16.8 |
| `ev2_emb_noplan` | 13/15 | 10/15 | 6/10 | 29/40 (72%) | 32.4 | 18.4 |
| `ev2_emb` (original links) | 14/15 | 12/15 | 6/10 | 32/40 (80%) | 29.6 | 16.1 |
| `ev2_emb_cascade` | 14/15 | 13/15 | 6/10 | 33/40 (82%) | 31.1 | 17.6 |

Source: `ingestion/out/plan_answers_summary.csv` (per-type columns are judge-only; Accuracy includes the hand
corrections in `plan_answer_overrides.csv`).

**Link precision.** 150 hand-labelled linker links were split into tune / test halves. On the held-out test half,
25 of 75 original links are correct (33%); the cascade filter (name similarity >= 0.4, then NLI >= 0.306) keeps
18, of which 16 are correct (89%), at the cost of 9 of the 25 correct links.

Source: `ingestion/out/labeled_links_150_scored.csv` (columns `split`, `name_score`, `nli_score`, `correct`;
analysis in `ingestion/eval_links.py`).

**Retrieval (evidence hit@10, all 10 conversations, 1,536 non-adversarial questions).**

| System | Single-hop | Multi-hop | Temporal | Open-domain | All |
|---|---|---|---|---|---|
| `flat_tfidf` | 63.3 | 48.2 | 65.7 | 40.2 | 59.6 |
| `graph_hybrid` | 49.6 | 48.6 | 70.4 | 32.6 | 52.7 |
| `graph_hybrid_emb` | 55.4 | 63.8 | 73.8 | 45.7 | 60.2 |

Source: `graph_query/results/summary_<system>_conv-26_conv-30_..._conv-50.csv`.

Layer 2 size across the 10 conversations (`ingestion/out/conv-*_events_corrected.json`, `conv-*_plan_states.csv`):
1,239 events (937 occurred, 295 planned, 7 cancelled); 295 plans, 34 fulfilled and 261 open.

**Routing (secondary result, held-out).** Sending each question to `graph_hybrid_ev3_nd_emb` or `flat_tfidf_gd` by
the October 22 router (commit 322ed34) and scoring the saved answers gives 40.15 overall F1, +1.52 over
`flat_tfidf_gd` (`analysis/paper_extras.py`). A router revised after the final results reaches 40.42
(`agent/results/routing/ROUTING.md`); because it was tuned with those results in view, the paper reports the October
router as the main routing result.

## 7. Team and contributions

Team "Persistent Pathways" (Team 2):

- **Avanish Rawat** (team manager): event extraction, date resolution, outcome linker, graph retrieval,
  answer-level event systems.
- **Abraam Shehata**: status checker, link filtering, plan states, plan-question evaluation, single-hop error analysis.
- **Sebastian Giraldo**: flat baseline, evaluation harness, answer scoring.
- **Khushi Sharma**: question router, memory agent, routing analysis, demo and explainer.

## 8. Limitations and future work

- **Single-hop trade-off.** The main system loses single-hop F1 (-5.82 held-out, significant). The finished
  analysis, in the final paper's error analysis section, finds the main cause is event evidence turns crowding the
  gold turn out of the top 10: single-hop evidence hit@10 drops from 63.3% (`flat_tfidf`) to 55.4%
  (`graph_hybrid_emb`) on all 10 conversations (retrieval table in section 6).
- **F1 and dates.** Token F1 gives partial credit to an answer that copies the session date (it shares the month and
  year with the gold date) and 0 to a correct date written in another format. That is why we also report dates
  right and session-date copies.
- **One small local model.** Every extraction and answer uses one 7B model (qwen2.5-7b-16k) on a laptop; results
  with larger models (or GPT-4o-mini, as GAM reports) may differ.
- **One benchmark.** Results are on LoCoMo only.
- **Tuning on conv-26.** Prompts, date rules, embedding-match settings and the choice of main system were tuned on
  conv-26; the held-out results (the other 9 conversations) are reported for that reason.
- **Weak baseline.** The flat baseline uses TF-IDF, not dense embeddings, so it is weaker than the vector stores in
  published systems. `flat_tfidf_gd` removes the date-format advantage but not this one.
- **Extraction gaps.** Events with no time phrase stay undated, some events are missed or duplicated, and status is
  sometimes wrong when there is no date.
- **Linker precision.** The rule-based linker is about 33% precise; the cascade filter raises this to 89% on
  held-out links but drops some correct links.
- **Not done yet.** Layer 3 topic summaries and the second extraction pass (`ingestion/second_pass.py`).
- The router is regex-based. Only the 4 systems in section 6 were run on all question types; the other
  answer-level systems were run on temporal and plan questions (`graph_hybrid_ev2` also on all conv-26 questions).

## 9. Use of AI tools

Claude and Claude Code were used to help write and review code and documentation. All design decisions, runs and
results were checked by the team.

## 10. Data and license

This repo includes the LoCoMo dataset (Maharana et al., 2024, "Evaluating Very Long-Term Conversational Memory of
LLM Agents", https://github.com/snap-research/locomo) at `flat_rag_baseline/data/locomo10.json`. LoCoMo is © the
original authors and is used unmodified under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
The repo's MIT license (`LICENSE`) covers our code, not the dataset.
