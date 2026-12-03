# ingestion/: building Layer 2

Scripts that build the Layer 2 event memory (events, dates, statuses, OutcomeOf links, plan states) from LoCoMo.
Run everything from the repo root with `.venv\Scripts\python.exe`. Outputs go to `ingestion/out/`. The commands for
each pipeline step are in the main README, section 4.

## Pipeline (in the order they run; same steps as the main README's pipeline table)

| Step | Script | What it does |
|---|---|---|
| 1 | `event_probe.py` | LLM event extraction per session (name, status, time phrase, people, evidence turns) -> `out/<conv>_events.json` |
| 2 | `date_resolver.py` | Rule-based dates from the time phrase and session date; self-test by default, `--rescore` -> `out/<conv>_events_resolved.json` |
| 2b | `date_scorer.py` | Optional check: extracted dates vs LoCoMo's temporal-question gold answers (prints tallies, writes nothing) |
| 3 | `status_check.py` | Rule-based planned -> occurred fixes -> `out/<conv>_events_corrected.json` (`_corrected_test.json` for conv-26) |
| 3 (conv-26) | `apply_status_corrections.py` | Hand status fixes from `out/status_corrections.csv` -> `out/conv-26_events_corrected.json` |
| 4 | `outcome_linker.py` | Rule-based OutcomeOf proposals (plan -> outcome) -> `out/<conv>_outcome_links.csv` |
| 5 | `write_filtered_links.py` | Embedding / NLI link filters for all conversations -> `out/<conv>_outcome_links_06.csv`, `_cascade.csv` |
| 6 | `plan_states.py` | Plan state per plan (fulfilled / open / cancelled; hand overrides win) -> `out/<conv>_plan_states.csv` |
| 7 | `load_layer2.py` | Optional: loads Layers 1-2 into Neo4j Aura with plain Cypher (dry run by default, `--write`, `--counts`) |
| 10 | `run_plan_questions.py` | Retrieval on the 40 hand-written plan questions (`out/plan_questions.csv`) -> `plan_q_summary.csv` |
| 10 | `answer_plan_questions.py` | LLM answers to the plan questions -> `out/plan_answers_<system>.csv` |
| 10 | `score_plan_answers.py` | LLM-judge accuracy + F1/BLEU-1 for the plan answers -> `out/plan_answers_summary.csv` |

Steps 8-9 (retrieval evaluation, answers and scoring) live in `graph_query/` and `flat_rag_baseline/`.
`status_rule_changes.md` is the change log for the `status_check.py` rules.

## Link labelling and evaluation (one-off)

These scripts were run once to sample outcome links, record hand labels and tune the link filter. They are kept for
transparency: the `fill_fresh_labels*.py` files hold the hand labels themselves (with a reason for each "n"), and
re-running the sampling scripts would overwrite the labelled CSVs in `out/`.

| Script | What it does |
|---|---|
| `sample_links.py` | Samples 30 links from the 9 conversations other than conv-26 -> `out/b4_link_sample.csv` (labelled by hand) |
| `apply_link_labels.py` | Copies the labels in `b4_link_sample.csv` into `out/<conv>_outcome_links_checked.csv` |
| `sample_fresh_links.py` | Samples 60 more unlabelled links -> `out/fresh_link_sample_3.csv` (earlier samples: `fresh_link_sample.csv`, `_2.csv`) |
| `fill_fresh_labels.py`, `_2.py`, `_3.py` | Hand labels (plan_id, outcome_id, y/n, reason) written into `fresh_link_sample.csv`, `_2.csv`, `_3.csv` |
| `show_link_evidence.py` | Prints the plan and outcome evidence turns for the unlabelled rows of `fresh_link_sample_3.csv` (labelling aid) |
| `embed_links.py` | Precision of embedding-similarity cutoffs and the 2-word rule on one labelled sample |
| `link_split.py` | Combines the 150 labelled links and splits them into tune / test halves -> `out/labeled_links_150.csv` |
| `score_links.py` | Name, sentence and NLI scores for the 150 links -> `out/labeled_links_150_scored.csv` |
| `eval_links.py` | Picks each filter's cutoff on the tune half and reports it on the test half (the cascade numbers in the main README) |

## Analysis and inspection helpers

| Script | What it does |
|---|---|
| `check_detector.py` | How often the plan-question detector fires on regular LoCoMo questions (original vs broad detector) |
| `conv_breakdown.py` | Per-conversation hit@10 (flat vs graph systems) and temporal answer F1 (flat vs `graph_hybrid_ev2_emb`) |
| `show_question_evidence.py` | Prints each plan question with its gold answer and evidence turns |

## Legacy Graphiti pilot (not used in the final results)

| Script | What it does |
|---|---|
| `test_conv26.py` | Ingests LoCoMo sessions into Graphiti with the `graph_schema/entities.py` types (the negative pilot result) |
| `smoke_test.py` | Connects Graphiti to Neo4j and builds its indices (connection test) |

Both need `graphiti-core` (listed separately at the end of the root `requirements.txt`).

## Not finished

| Script | What it does |
|---|---|
| `second_pass.py` | Second extraction pass for events the first pass missed (future work; its outputs are not used in the results) |
