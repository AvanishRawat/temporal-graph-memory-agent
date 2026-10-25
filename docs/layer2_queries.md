# Layer 2 queries (`graph_query`) — for the agent

Read-only Python functions over the Layer 2 memory: events, plan -> outcome links, plan states, and the turns they cite.
They read the repo files directly: no Neo4j, no model calls, no embeddings. Every method returns plain dicts/lists.

## Quick start

Run from the repo root with the venv active.

```python
from graph_query import Layer2Memory

mem = Layer2Memory("conv-26")      # loads everything once (well under a second)
```

**1. Keyword search** (`text`, `person`, `status`, `date_from`, `date_to`, `k`):

```python
mem.find_events(text="When did Melanie go camping?", k=3)
```
```
[{"event_id": "conv-26_s2_e2", "name": "camping trip", "status": "planned", "plan_state": null,
  "date_wording": "next month", "date_resolved": "2023-06", "date_source": "rule",
  "session_id": "conv-26_s2", "session_date": "2023-05-25",
  "people": ["Melanie", "family"], "evidence": ["D2:7"], "score": 0.75},
 {"event_id": "conv-26_s4_e3", "name": "camping trip with family", ...},
 {"event_id": "conv-26_s6_e6", "name": "family camping at the beach", ...}]
```

Dates can be `YYYY`, `YYYY-MM` or `YYYY-MM-DD`; an event is kept if its `date_resolved` overlaps the range:
`mem.find_events(text="camping", date_from="2023-06", date_to="2023-06")` -> `conv-26_s2_e2`, `conv-26_s4_e3`.

**2. Did a plan happen, and what is its current stage?**

```python
r = mem.plan_outcomes("conv-26_s2_e3")      # Caroline: adoption of children (planned, session 2)
[o["event_id"] for o in r["outcomes"]]       # time order
# ['conv-26_s8_e3', 'conv-26_s13_e1', 'conv-26_s13_e2', 'conv-26_s17_e1', 'conv-26_s19_e1']
r["current_stage"]["name"], r["current_stage"]["date_resolved"]
# ('adoption agency interviews', '2023-10-20')
```

**3. Confirm in the original dialogue (Layer 1), then build the prompt:**

```python
mem.evidence_turns("conv-26_s2_e2")
# [{"turn_id": "D2:7", "speaker": "Melanie", "session_id": "conv-26_s2", "session_date": "2023-05-25",
#   "text": "... We're thinking about going camping next month. Any fun plans for the summer?"}]

print(mem.format_context([r["plan"]] + r["outcomes"][-1:]))
# - [conv-26_s2_e3] adoption of children | status: planned | said: 2023-05-25 | people: Caroline | turns: D2:8, D2:10, D2:12, D2:14
# - [conv-26_s19_e1] adoption agency interviews | status: occurred | date: 2023-10-20 ("last Friday") | said: 2023-10-22 | people: Caroline | turns: D19:1 | outcome: agency interviews
```

### All methods

| Method | Returns |
|---|---|
| `find_events(text=None, person=None, status=None, date_from=None, date_to=None, k=10)` | events, best match first, each with `score` (0–1) |
| `get_event(event_id)` | one event, or `None` |
| `evidence_turns(event_id)` | cited turns: `turn_id`, `speaker`, `text`, `session_id`, `session_date` |
| `events_for_person(name)` | all events for a person, in time order |
| `plan_outcomes(plan_id)` | `{plan, plan_state, plan_state_reason, outcomes, current_stage}`; `None` if unknown id |
| `open_plans()` | planned events with no outcome (and not `fulfilled`/`cancelled` when plan states exist) |
| `format_context(events)` | one line per event for an LLM prompt |

Event dict keys: `event_id, name, status, plan_state, date_wording, date_resolved, date_source, session_id,
session_date, people, evidence`. `status` is `planned` / `occurred` / `cancelled`; `plan_state` is `fulfilled` /
`open` / `cancelled` or `null` (null until Abraam's plan-states file exists for that conversation).
`person` matches a name exactly (case-insensitive): `"Melanie"` does not match `"Melanie's kids"`.

## Ablation flags

```python
Layer2Memory("conv-26", use_dates=False)        # "no time periods"
Layer2Memory("conv-26", use_plan_status=False)  # "no plan status"
```

| Flag | Effect |
|---|---|
| `use_dates=False` | `date_wording`, `date_resolved`, `date_source` are `None` everywhere; `date_from`/`date_to` are ignored; ordering falls back to session date |
| `use_plan_status=False` | `status`, `plan_state` are `None`; `status=` filter ignored; `plan_outcomes` returns no outcomes; `open_plans()` returns `[]` |

`session_date` and `evidence` stay visible in both (they are Layer 1 information).

## Router -> method table

For `agent/question_router.py` (`route_question(...).retrieval_strategy`):

| Route (`query_type` / `retrieval_strategy`) | Call |
|---|---|
| `raw_dialogue` / `retrieve_raw_turns` (Layer 1) | `find_events(text=q)` -> `evidence_turns(id)` for the top hits. There is no free-text turn search here yet. |
| `plan_outcome` / `retrieve_event_and_outcome` | `find_events(text=q, status="planned")` -> `plan_outcomes(plan_id)` (`outcomes` empty = only planned; `current_stage` = where it got to). `open_plans()` for "which plans are still open". Confirm with `evidence_turns`. |
| `change_detection` / `retrieve_all_relevant_facts_ordered_by_time` (Layer 3 off) | `find_events(text=q, person=p, k=20)` sorted by `date_resolved` or `session_date`, or `events_for_person(p)` (already in time order); include `plan_outcomes` for any plan among them. |
| `current_state` / `retrieve_latest_valid_fact` | For a plan: `plan_outcomes(plan_id)["current_stage"]`. Otherwise `find_events(text=q, person=p)` and take the latest-dated hit. |
| `historical` / `retrieve_fact_valid_at_time` | `find_events(text=q, person=p, date_from=..., date_to=...)` with `time_reference` turned into `YYYY[-MM[-DD]]`, then `evidence_turns`. |
| `general_fact` / `retrieve_relevant_fact` | `find_events(text=q)` -> `format_context(...)`, plus `evidence_turns` for the top hit. |

For every route: pass the results to `format_context()` to build the LLM context.

## Data it reads

`ingestion/out/<conv>_events_corrected.json` (else `_resolved.json`), `<conv>_outcome_links.csv` (only rows marked
`y` once any are labeled; missing file = no links), `<conv>_plan_states.csv` if present, and
`flat_rag_baseline/data/locomo10.json`. Tests: `python -m pytest graph_query`.
