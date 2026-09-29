# System 1: flat vector memory baseline + evaluation harness

Owner: Sebastian. This is the plain RAG baseline for our 3-system comparison
(flat vector memory vs. plain Graphiti vs. full system), plus the harness that
scores all three the same way.

## Files

| File | What it does |
|---|---|
| `build_turn_table.py` | Cleans `data/locomo10.json` into `data/locomo_turns_all.csv`, one row per dialogue turn |
| `flat_store.py` | The flat vector memory. Every turn is one vector, searched by cosine similarity. No graph, no temporal logic |
| `evaluate.py` | Scores any system on LoCoMo's QA evidence, per question category |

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

## Baseline results (TF-IDF, top 10, all 10 conversations)

| Category | Questions | Hit@10 | Recall@10 |
|---|---|---|---|
| single-hop | 841 | 63% | 62% |
| temporal | 321 | 66% | 63% |
| open-domain | 92 | 40% | 29% |
| multi-hop | 282 | 48% | 25% |
| all except adversarial | 1,536 | 60% | 54% |
