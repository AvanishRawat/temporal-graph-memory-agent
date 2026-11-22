# System 1: flat vector memory baseline + evaluation harness

Owner: Sebastian. This is the plain RAG baseline for our 3-system comparison
(flat vector memory vs. plain Graphiti vs. full system), plus the harness that
scores all three the same way.

## Files

| File | What it does |
|---|---|
| `build_turn_table.py` | Cleans `data/locomo10.json` into `data/locomo_turns_all.csv`, one row per dialogue turn |
| `flat_store.py` | The flat vector memory. Every turn is one vector, searched by cosine similarity. No graph, no temporal logic |
| `evaluate.py` | Retrieval scoring: does a system find the evidence turns? (hit@k, recall@k) |
| `generate_answers.py` | Retrieves turns for each question and asks an LLM for a short answer |
| `answer_scoring.py` | Answer scoring: `score_answer` (one answer) and `evaluate_answers` (a predictions file), F1 and BLEU-1 per category, matching LoCoMo's official code |
| `test_answer_scoring.py` | Tests for the scorer |
| `compare_answers.py` | Scores several systems' predictions files into one table (CSV + Markdown) and one F1 chart |
| `temporal_table.py` | Table 4: temporal questions only, F1/BLEU-1, paired test vs the first system, dates right and session-date copies |
| `run_full_eval.py` | One command for the full evaluation: every system on all 10 conversations, F1/BLEU-1 by category, date metrics, paired significance test vs flat (see `../hpc/` to run it on Wulver) |

## Setup

```bash
pip install -r requirements.txt
python build_turn_table.py
python flat_store.py --embedder tfidf      # offline, no API key
python flat_store.py --embedder openai     # dense embeddings, needs OPENAI_API_KEY in .env
```

## Using it from the agent (Khushi)

```python
from flat_store import FlatVectorStore
store = FlatVectorStore.load("results/flat_store_tfidf")
hits = store.search("What did Caroline do at the support group?", k=5, conversation_id="conv-26")
# each hit: conversation_id, session, session_timestamp, dialogue_id, speaker, text, score
```

Always pass `conversation_id`: each LoCoMo conversation is a separate user's memory.

## Evaluating

```bash
python evaluate.py --system flat_tfidf --conversations conv-26
python evaluate.py --system flat_tfidf          # all 10 conversations
```

Each LoCoMo question lists the dialogue IDs that contain its answer. A system
scores a hit at k if one of those turns is in its top k results; recall@k is the
share of all evidence turns found. Outputs go to `results/`:
`summary_*.csv` (per category) and `per_question_*.csv` (what was retrieved and
what was missed, for failure analysis).

To add the graph system or the third system, write
`retrieve(question, conversation_id, k) -> list of dialogue IDs` and register
it in `SYSTEMS` in `evaluate.py`. For Graphiti, map each retrieved edge back to
the dialogue turn(s) of its source episode.

Adversarial questions are meant to be unanswerable, so retrieval scores don't
mean much for them. They need an answer-level check (did the agent abstain?).

## Answer-level scoring (F1, BLEU-1)

```bash
python generate_answers.py --system flat_tfidf --conversations conv-26 --dry-run   # check prompts, no API calls
python generate_answers.py --system flat_tfidf --conversations conv-26             # needs an LLM key in .env
python answer_scoring.py results/predictions_flat_tfidf_conv-26.jsonl
```

LLM settings in `.env`. The team uses a local Ollama model, the same settings
the ingestion scripts read:

```
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5-7b-16k        # built once: ollama create qwen2.5-7b-16k -f ../Modelfile
OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
```

Without `LLM_PROVIDER=ollama` it uses `LLM_API_KEY` (or `OPENAI_API_KEY`),
`LLM_MODEL` (default `gpt-4o-mini`) and `LLM_BASE_URL` for other
OpenAI-compatible providers. Generation resumes if interrupted.

- F1 reproduces LoCoMo's `task_eval/evaluation.py` exactly (checked on 6,000
  answer pairs, 0 mismatches): stemmed token F1, multi-hop split on commas,
  open-domain gold cut at the first `;`, adversarial scored 1 for abstaining.
- BLEU-1 is smoothed unigram BLEU, as Mem0 and GAM report it.
- Prompts follow LoCoMo's official QA prompts, including the date hint on
  temporal questions and the multiple-choice format for adversarial ones.
- Scores are on a 0-100 scale, like the GAM paper.

The graph system can reuse both scripts: register its `retrieve` function in
`SYSTEMS`, then run the same two commands with `--system graph`.

```bash
python -m pytest test_answer_scoring.py     # scorer tests
```

### Shared predictions format (every system)

One file per system and configuration, named
`predictions_<system>_<conversations>.jsonl` (or `.csv`), e.g.
`predictions_full_all.jsonl`, `predictions_full_noplan_conv-26.jsonl`.

| Column | Required | Meaning |
|---|---|---|
| `conversation_id` | yes | e.g. `conv-26` |
| `qa_index` | yes | position of the question in that conversation's `qa` list (0-based, as in `evaluate.load_questions`) |
| `prediction` | yes | the short answer text, exactly what gets scored |
| `question` | recommended | question text; the scorer checks it against the dataset to catch a shifted `qa_index` |
| `category`, `model`, `retrieved` | optional | ignored by the scorer, useful for debugging |

One row per question. Every question in a conversation that appears in the
file gets scored; a missing row counts as an empty answer (score 0), so cover
all of them. Adversarial questions score 1 only if the prediction contains
"Not mentioned in the conversation" (or "no information available").

### Shared answer prompt

To compare memory systems and not prompts, every system answers with the same
prompt and model. Only the context block changes. Reuse `build_prompt` from
`generate_answers.py`:

```python
from generate_answers import build_prompt, resolve_choice
import random, zlib
rng = random.Random(zlib.crc32(f"{q.conversation_id}:{q.qa_index}".encode()))  # same option order as the flat run
prompt, options = build_prompt(q, context_text, rng)   # q: a row of evaluate.load_questions()
prediction = resolve_choice(llm(prompt), options)       # maps a bare "(a)"/"(b)" back to the option text
```

- `context_text`: whatever the system retrieved, as plain text with dates
  (the flat system uses `DATE: ...` / `CONVERSATION:` blocks of turns).
  `flat_tfidf_gd` is flat_tfidf with those dates written like LoCoMo gold answers
  (`DATE: 8 May 2023` instead of `DATE: 1:56 pm on 8 May, 2023`), the style the ev2/ev3
  graph systems use for event dates, so flat and graph can be compared with the same date format.
- Model: the team's Ollama `qwen2.5-7b-16k` (qwen2.5:7b with a 16k context,
  see `../Modelfile`), `temperature=0`, `max_tokens=60`.
- Temporal questions get LoCoMo's date hint; adversarial questions are a
  two-option choice that includes "Not mentioned in the conversation".

### Comparing systems

```bash
python compare_answers.py results/predictions_flat_tfidf_all.jsonl \
    full=path/to/predictions_full_all.jsonl  no_router=path/to/predictions_full_norouter_all.jsonl
```

Writes `results/answer_comparison.{csv,md,png}`: F1 and BLEU-1 per category
for each system, and a grouped bar chart of F1 (up to 5 systems). It warns if
the systems were scored on different question sets.

## Retrieval results (TF-IDF, top 10, all 10 conversations)

| Category | Questions | Hit@10 | Recall@10 |
|---|---|---|---|
| single-hop | 841 | 63% | 62% |
| temporal | 321 | 66% | 63% |
| open-domain | 92 | 40% | 29% |
| multi-hop | 282 | 48% | 25% |
| all except adversarial | 1,536 | 60% | 54% |

## Answer results (TF-IDF top 10 + qwen2.5-7b-16k, conv-26)

| Category | Questions | F1 | BLEU-1 |
|---|---|---|---|
| single-hop | 70 | 45.7 | 39.3 |
| multi-hop | 32 | 14.8 | 8.6 |
| temporal | 37 | 44.3 | 35.0 |
| open-domain | 13 | 21.2 | 9.0 |
| adversarial (abstained) | 47 | 72.3 | - |
| all except adversarial | 152 | 36.7 | 29.2 |

Retrieval drives most errors: F1 is 53.6 when an evidence turn is in the top 10
(88 questions) and 13.1 when none is (62 questions). Temporal answers often give
the session date instead of resolving "the day before" / "last year", and
multi-hop answers usually list only one of the gold items.
