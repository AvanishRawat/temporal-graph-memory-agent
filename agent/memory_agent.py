"""Answer one question through the router and the team's final systems (CLI demo).

Same path as agent/generate_predictions.py: route_question -> graph_hybrid_ev3_nd_emb or flat_tfidf_gd ->
the team's context builder, prompt and shared LLM config (generate_answers.py). If the question is a LoCoMo
question of that conversation, its dataset row is used, so the answer matches the evaluated run.

    python agent/memory_agent.py "When did Nate take his turtles to the beach?" --conv conv-42
    python agent/memory_agent.py "When did Deborah meet Anna?" --conv conv-48 --trace
    python agent/memory_agent.py "Has Jolene tried surfing?" --conv conv-48 --trace --no-llm
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generate_predictions import (BASELINE, K, build_prompt, choose_retriever, context_for,  # noqa: E402
                                        load_questions, make_llm, make_retrievers, resolve_choice)
import agent.question_router as qr  # noqa: E402
from agent.question_router import route_question  # noqa: E402


class MemoryAgent:
    def __init__(self):
        self.turns = pd.read_csv(BASELINE / "data" / "locomo_turns_all.csv")
        self.questions = load_questions(str(BASELINE / "data" / "locomo10.json"))
        self.graph, self.flat = make_retrievers()
        self._llm = None

    def _question_row(self, question, conversation_id):
        """The LoCoMo row for this question, or an unlabelled one (no temporal/adversarial prompt variant)."""
        q = self.questions
        hit = q[(q.conversation_id == conversation_id) & (q.question.str.strip() == question.strip())]
        if not hit.empty:
            return next(hit.itertuples())
        return SimpleNamespace(conversation_id=conversation_id, qa_index=-1, question=question,
                               category=None, answer=None)

    def answer(self, question, conversation_id, k=K, use_llm=True):
        route = route_question(question)
        retrieve, system = choose_retriever(route.query_type, self.graph, self.flat)
        q = self._question_row(question, conversation_id)
        ids = retrieve(question, conversation_id, k)
        context = context_for(retrieve, self.turns, q, ids, k)
        result = {"conversation_id": conversation_id, "question": question, "query_type": route.query_type,
                  "retrieval_strategy": route.retrieval_strategy, "retrieval_system": system,
                  "evidence_ids": ids, "context": context, "answer": None}
        if use_llm:
            if self._llm is None:
                self._llm = make_llm()
            ask, _ = self._llm
            rng = random.Random(zlib.crc32(f"{q.conversation_id}:{q.qa_index}".encode()))
            prompt, options = build_prompt(q, context, rng)
            result["answer"] = resolve_choice(ask(prompt), options)
        return result


_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = MemoryAgent()
    return _agent


def answer_question(question, conversation_id, k=K):
    return get_agent().answer(question, conversation_id, k)


def answer_text(question, conversation_id, k=K):
    return answer_question(question, conversation_id, k)["answer"]


RULES = {"raw_dialogue": qr.RAW_DIALOGUE_PATTERNS, "plan_outcome": qr.PLAN_OUTCOME_PATTERNS,
         "change_detection": qr.CHANGE_PATTERNS, "current_state": qr.CURRENT_PATTERNS,
         "historical": qr.PRECISE_DATE_PATTERNS + qr.HISTORICAL_PATTERNS}


def fired_rule(question, query_type):
    """The words in the question that made the router pick query_type (None for the general_fact default)."""
    for pattern in RULES.get(query_type, []):
        if m := re.search(pattern, question, re.IGNORECASE):
            return m.group(0)
    return None


def print_trace(r):
    """The steps in the order the walkthrough page (agent/results/routing/demo) shows them."""
    rule = fired_rule(r["question"], r["query_type"])
    turns, _, events = r["context"].partition("\n\nEVENTS")
    print(f"\n[1] QUESTION   {r['question']}  ({r['conversation_id']})")
    print(f"[2] ROUTER     {r['query_type']}" + (f'  <- "{rule}"' if rule else "  (no rule fired: default)")
          + f"  ->  {r['retrieval_system']}")
    print(f"[3] RETRIEVE   {len(r['evidence_ids'])} turns: {', '.join(r['evidence_ids'])}")
    print("[4] EVENTS     " + ("\n             ".join(("EVENTS" + events).splitlines()[1:]) if events
                              else "none (flat route: dialogue turns only)"))
    if r["answer"] is not None:
        print(f"[5] ANSWER     {r['answer']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--conv", default="conv-26")
    parser.add_argument("-k", type=int, default=K)
    parser.add_argument("--no-llm", action="store_true", help="show the route and context only")
    parser.add_argument("--trace", action="store_true", help="print each step, as the walkthrough page shows it")
    args = parser.parse_args()

    r = get_agent().answer(args.question, args.conv, args.k, use_llm=not args.no_llm)
    if args.trace:
        print_trace(r)
        return
    print(f"\nROUTE: {r['query_type']} -> {r['retrieval_system']}")
    print(f"\nCONTEXT SHOWN TO THE MODEL:\n{r['context']}")
    if r["answer"] is not None:
        print(f"\nANSWER:\n{r['answer']}")


if __name__ == "__main__":
    main()
