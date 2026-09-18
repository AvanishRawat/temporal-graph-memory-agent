# Temporal Graph Memory Agent

DS492 Data Science Capstone I (Fall 2026) — Project #4: Temporal Graph Agent / Persistent Memory
Instructor: Prof. Mengjia Xu

An agentic memory system built on **Neo4j + LangChain + Graphiti**, evaluated against the
**LoCoMo** (snap-research/locomo) long-conversation memory benchmark. The agent ingests
timestamped conversational data, builds a temporal knowledge graph, and answers queries by
deciding whether it needs current-state, historical, or change-detection reasoning.

## Team

| Name | Role |
|---|---|
| Avanish Rawat (Team Leader) | Graph & Data Modeling — entity schema, validity-window model |
| Abraam Shehata | Graph & Data Modeling — confidence/decay, contradiction classification |
| Sebastian Giraldo | Ingestion & Extraction, non-agentic baseline, evaluation harness |
| Khushi Sharma | Agent & Query Layer, evaluation query design, report drafting |

## Project Structure

```
temporal-graph-memory-agent/
├── graph_schema/     # Pydantic entity & edge types, validity-window / confidence-decay logic (Avanish + Abraam)
├── ingestion/        # LoCoMo parsing, episode conversion, non-agentic baseline (Sebastian)
├── agent/            # LangChain/LangGraph agent, query routing, retrieval (Khushi)
├── eval/             # Shared evaluation harness — scoring by category, failure breakdowns (Sebastian, used by all)
├── docs/             # Weekly report decks, project plan, paper notes
├── .env.example       # Template for required environment variables
├── requirements.txt   # Python dependencies
└── .gitignore
```

## Setup

> **Status:** Environment setup not yet finalized — Neo4j hosting and LLM provider are open
> team decisions (see below). This section will be filled in once decided.

1. Clone the repo and create a virtual environment:

```bash
   git clone <repo-url>
   cd temporal-graph-memory-agent
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
```

2. **Open decision — Neo4j hosting:** local via Docker vs. Neo4j AuraDB free tier. TBD.

3. **Open decision — LLM provider for Graphiti extraction + agent reasoning:** local via
   Ollama (free, lower reliability) vs. OpenAI/Anthropic API (costs money, more reliable
   structured extraction). TBD — affects both graph_schema and agent work, so this needs a
   team decision, not an individual one.

4. Download the LoCoMo dataset (see `ingestion/README.md` once added).
