from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.question_router import route_question
from graph_query.graph_retriever import GraphRetriever


TURN_TABLE = ROOT / "flat_rag_baseline" / "data" / "locomo_turns_all.csv"


class MemoryAgent:
    def __init__(self, turn_table=TURN_TABLE):
        load_dotenv(ROOT / ".env")

        self.retriever = GraphRetriever()
        self.turns = pd.read_csv(turn_table)

        self.base_url = os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434/v1",
        ).rstrip("/")

        self.api_key = os.getenv("OLLAMA_API_KEY", "ollama")
        self.model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    def get_turn(self, conversation_id, dialogue_id):
        row = self.turns[
            (self.turns["conversation_id"] == conversation_id)
            & (self.turns["dialogue_id"] == dialogue_id)
        ]

        if row.empty:
            return None

        row = row.iloc[0]

        return {
            "dialogue_id": str(row["dialogue_id"]),
            "speaker": str(row["speaker"]),
            "text": str(row["text"]),
            "session": int(row["session"]),
            "timestamp": str(row["session_timestamp"]),
        }

    def retrieve_evidence(self, question, conversation_id, k=10):
        evidence_ids = self.retriever(
            question,
            conversation_id,
            k,
        )

        evidence = []

        for dialogue_id in evidence_ids:
            turn = self.get_turn(
                conversation_id,
                dialogue_id,
            )

            if turn is not None:
                evidence.append(turn)

        return evidence

    def format_context(self, evidence):
        lines = []

        for turn in evidence:
            lines.append(
                f"[{turn['dialogue_id']}] "
                f"{turn['timestamp']} | "
                f"{turn['speaker']}: "
                f"{turn['text']}"
            )

        return "\n".join(lines)

    def generate_answer(self, question, route, evidence):
        if not evidence:
            return "I don't know based on the available conversation."

        context = self.format_context(evidence)

        system_prompt = """
You answer questions using only the supplied conversation evidence.

Rules:
- Do not use outside knowledge.
- Do not invent missing information.
- Pay close attention to dates and event order.
- A planned event is not the same as an event that actually occurred.
- If a later statement gives the outcome of a plan, use that outcome.
- If evidence is insufficient or contradictory, say you do not know.
- Answer as concisely as possible.
- Usually answer in one sentence.
""".strip()

        user_prompt = f"""
Question type: {route.query_type}
Retrieval strategy: {route.retrieval_strategy}

Question:
{question}

Evidence:
{context}

Answer the question using only the evidence above.
""".strip()

        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                "temperature": 0,
            },
            timeout=120,
        )

        response.raise_for_status()

        data = response.json()

        return data["choices"][0]["message"]["content"].strip()

    def answer(self, question, conversation_id, k=10):
        route = route_question(question)

        evidence = self.retrieve_evidence(
            question,
            conversation_id,
            k,
        )

        answer = self.generate_answer(
            question,
            route,
            evidence,
        )

        return {
            "conversation_id": conversation_id,
            "question": question,
            "query_type": route.query_type,
            "target_layer": route.target_layer,
            "retrieval_strategy": route.retrieval_strategy,
            "evidence_ids": [
                turn["dialogue_id"]
                for turn in evidence
            ],
            "evidence": evidence,
            "answer": answer,
        }


_agent = None


def get_agent():
    global _agent

    if _agent is None:
        _agent = MemoryAgent()

    return _agent


def answer_question(question, conversation_id, k=10):
    return get_agent().answer(
        question,
        conversation_id,
        k,
    )


def answer_text(question, conversation_id, k=10):
    return answer_question(
        question,
        conversation_id,
        k,
    )["answer"]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("question")
    parser.add_argument(
        "--conv",
        default="conv-26",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    result = answer_question(
        args.question,
        args.conv,
        args.k,
    )

    print()
    print("QUERY TYPE:")
    print(result["query_type"])

    print()
    print("RETRIEVAL STRATEGY:")
    print(result["retrieval_strategy"])

    print()
    print("EVIDENCE:")
    for turn in result["evidence"]:
        print(
            f"{turn['dialogue_id']} | "
            f"{turn['timestamp']} | "
            f"{turn['speaker']}: "
            f"{turn['text']}"
        )

    print()
    print("ANSWER:")
    print(result["answer"])


if __name__ == "__main__":
    main()
