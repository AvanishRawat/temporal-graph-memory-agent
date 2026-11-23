"""Generate answers for LoCoMo questions: retrieve turns, then ask an LLM.

Works with any system registered in evaluate.SYSTEMS (anything that returns
dialogue IDs), so the graph system can reuse it. The prompt follows LoCoMo's
official QA prompts (snap-research/locomo, task_eval/gpt_utils.py):
  - short-phrase answers, exact words from the context when possible
  - temporal questions get "Use DATE of CONVERSATION to answer with an
    approximate date."
  - adversarial questions are multiple choice between the distractor answer
    and "Not mentioned in the conversation"

LLM settings come from .env. The team's local model (same settings as ingestion/):
    LLM_PROVIDER=ollama
    OLLAMA_MODEL      e.g. qwen2.5-7b-16k (built from the repo's Modelfile)
    OLLAMA_BASE_URL   default http://localhost:11434/v1
Or any OpenAI-compatible provider:
    LLM_API_KEY   (falls back to OPENAI_API_KEY)
    LLM_MODEL     default gpt-4o-mini, one of the models GAM reports
    LLM_BASE_URL  optional, for non-OpenAI providers

Run:
    python generate_answers.py --system flat_tfidf --conversations conv-26 --dry-run
    python generate_answers.py --system flat_tfidf --conversations conv-26
    python answer_scoring.py results/predictions_flat_tfidf_conv-26.jsonl

Only some questions (output file gets a suffix, e.g. predictions_graph_hybrid_ev_conv-26_temporal.jsonl):
    python generate_answers.py --system graph_hybrid_ev --conversations conv-26 --category temporal
    python generate_answers.py --system flat_tfidf --conversations conv-26 --question-ids conv-26:0 conv-26:5

Systems with an event_context method (graph_hybrid_ev, graph_hybrid_ev_noplan) get their event lines added
after the retrieved turns; everything else in the prompt is the same for every system.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import zlib
from datetime import datetime
from pathlib import Path

import pandas as pd

from evaluate import CATEGORY_NAMES, SYSTEMS, load_questions

QA_PROMPT = ("Based on the above context, write an answer in the form of a short phrase for the "
             "following question. Answer with exact words from the context whenever possible.\n\n"
             "Question: {} Short answer:")
QA_PROMPT_ADV = "Based on the above context, answer the following question.\n\nQuestion: {} Short answer:"
TEMPORAL_SUFFIX = " Use DATE of CONVERSATION to answer with an approximate date."
NOT_MENTIONED = "Not mentioned in the conversation"


def gold_style_session_date(raw: str) -> str:
    """'1:56 pm on 8 May, 2023' -> '8 May 2023': the session date written the way LoCoMo gold answers write
    dates (as graph_systems.gold_style_date writes the ev2 event dates), without the time of day."""
    d = datetime.strptime(raw.strip(), "%I:%M %p on %d %B, %Y")
    return f"{d.day} {d:%B} {d.year}"


def build_context(turns: pd.DataFrame, conversation_id: str, dialogue_ids: list[str],
                  date_style: str = "raw", undated_sessions=()) -> str:
    """Retrieved turns, in chronological order, grouped under their session date.
    date_style "raw" writes the date as the dataset does ("1:56 pm on 8 May, 2023"); "gold" writes it like
    LoCoMo gold answers ("8 May 2023"), used by flat_tfidf_gd; "none" leaves out every DATE line.
    undated_sessions: session numbers whose DATE line is left out (the CONVERSATION: line stays)."""
    if date_style not in ("raw", "gold", "none"):
        raise ValueError(f"date_style must be 'raw', 'gold' or 'none', not {date_style!r}")
    t = turns[(turns.conversation_id == conversation_id) & (turns.dialogue_id.isin(dialogue_ids))]
    t = t.sort_values(["session", "turn_in_session"])
    lines, last = [], None
    for r in t.itertuples():
        if r.session_timestamp_raw != last:
            if date_style == "none" or r.session in undated_sessions:
                lines.append("\nCONVERSATION:")
            else:
                shown = r.session_timestamp_raw if date_style == "raw" else gold_style_session_date(r.session_timestamp_raw)
                lines.append(f"\nDATE: {shown}\nCONVERSATION:")
            last = r.session_timestamp_raw
        line = f'{r.speaker} said, "{r.text}"'
        if isinstance(r.image_caption, str) and r.image_caption:
            line += f" and shared {r.image_caption}."
        lines.append(line)
    return "\n".join(lines).strip()


def build_prompt(q, context: str, rng: random.Random):
    """Returns (prompt, options). options is set only for adversarial questions."""
    header = "Below are parts of a conversation between two people. The date of each part is written above it.\n\n"
    if q.category == "adversarial":
        options = [NOT_MENTIONED, str(q.answer)]
        rng.shuffle(options)
        question = f"{q.question} Select the correct answer: (a) {options[0]} (b) {options[1]}."
        return header + context + "\n\n" + QA_PROMPT_ADV.format(question), options
    question = q.question + (TEMPORAL_SUFFIX if q.category == "temporal" else "")
    return header + context + "\n\n" + QA_PROMPT.format(question), None


_ECHOED_LABEL = re.compile(r"^\s*(?:short answer|answer|date)\s*:\s*", re.I)


def resolve_choice(answer: str, options) -> str:
    """Clean the model's reply: drop a label copied from the prompt ("Short answer:", "DATE:"),
    and if it replied with just a letter, e.g. "(b)", swap in that option's text."""
    answer = _ECHOED_LABEL.sub("", answer.strip())
    m = re.match(r"^\(?([ab])\)?[.:]?(\s|$)", answer.strip().lower())
    if options and m:
        return options["ab".index(m.group(1))]
    return answer


def make_llm():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    from openai import OpenAI

    if os.getenv("LLM_PROVIDER", "openai").lower() == "ollama":  # the team's local model, as in ingestion/
        client = OpenAI(api_key="ollama", base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    else:
        key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key or key == "placeholder":
            raise SystemExit("No LLM key: set LLM_API_KEY or OPENAI_API_KEY in .env, "
                             "or LLM_PROVIDER=ollama (or use --dry-run).")
        client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None)
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    def ask(prompt: str) -> str:
        for attempt in range(5):
            try:
                r = client.chat.completions.create(
                    model=model, temperature=0, max_tokens=60,
                    messages=[{"role": "user", "content": prompt}])
                return (r.choices[0].message.content or "").strip()
            except Exception as e:  # rate limits, timeouts
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    return ask, model


def parse_question_ids(items) -> set[tuple[str, int]]:
    """['conv-26:0', 'conv-26:5,conv-30:2'] -> {('conv-26', 0), ('conv-26', 5), ('conv-30', 2)}."""
    out = set()
    for item in items or []:
        for part in str(item).split(","):
            if part.strip():
                cid, sep, idx = part.strip().rpartition(":")
                if not sep or not cid or not idx.isdigit():
                    raise ValueError(f"bad question id {part!r}; use conversation_id:qa_index, e.g. conv-26:5")
                out.add((cid, int(idx)))
    return out


def filter_questions(qs: pd.DataFrame, category=None, question_ids=None) -> pd.DataFrame:
    """Keep one category and/or the listed (conversation_id, qa_index) pairs; no filters -> qs unchanged."""
    if category:
        qs = qs[qs.category == category]
    if question_ids:
        wanted = parse_question_ids(question_ids)
        qs = qs[[(c, i) in wanted for c, i in zip(qs.conversation_id, qs.qa_index)]]
    return qs


def filter_tag(category=None, question_ids=None) -> str:
    """Suffix for the output file name, so filtered runs never mix with (or resume from) a full run."""
    tag = f"_{category}" if category else ""
    if question_ids:
        ids = sorted(parse_question_ids(question_ids))
        tag += "_q" + "-".join(f"{c}.{i}" for c, i in ids) if len(ids) <= 5 else f"_q{len(ids)}ids{zlib.crc32(str(ids).encode()):08x}"
    return tag


def context_for(retrieve, turns: pd.DataFrame, q, ids: list[str], k: int) -> str:
    """The turns block from build_context; systems with event_context also get their event lines after it.
    A retriever with a session_date_style attribute ("gold", "none") gets its session dates written that way;
    one with an undated_sessions method has the DATE line left out for the sessions it returns."""
    undated = (retrieve.undated_sessions(q.question, q.conversation_id, k, ids)
               if hasattr(retrieve, "undated_sessions") else ())
    context = build_context(turns, q.conversation_id, ids, getattr(retrieve, "session_date_style", "raw"), undated)
    if hasattr(retrieve, "event_context"):
        from graph_systems import with_events
        context = with_events(context, retrieve.event_context(q.question, q.conversation_id, k))
    return context


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="flat_tfidf", choices=list(SYSTEMS))
    ap.add_argument("--conversations", nargs="*", default=None)
    ap.add_argument("--k", type=int, default=10, help="turns retrieved per question")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (for testing)")
    ap.add_argument("--dry-run", action="store_true", help="write prompts, don't call the LLM")
    ap.add_argument("--category", default=None, choices=sorted(set(CATEGORY_NAMES.values())),
                    help="only questions of this category, e.g. temporal")
    ap.add_argument("--question-ids", nargs="+", default=None,
                    help="only these questions, as conversation_id:qa_index (e.g. conv-26:0 conv-26:5)")
    ap.add_argument("--out", default=None, help="output file (default: results/predictions_<system>_<convs>.jsonl)")
    a = ap.parse_args()

    turns = pd.read_csv("data/locomo_turns_all.csv")
    qs = load_questions(conversations=a.conversations)
    qs = filter_questions(qs, a.category, a.question_ids)
    if a.limit:
        qs = qs.head(a.limit)
    retrieve = SYSTEMS[a.system]()

    tag = a.system + ("_" + "_".join(a.conversations) if a.conversations else "_all")
    tag += filter_tag(a.category, a.question_ids)
    out = Path(a.out) if a.out else Path(f"results/{'prompts' if a.dry_run else 'predictions'}_{tag}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and not a.dry_run:  # resume after an interruption
        lines = out.read_text().splitlines()
        rows = []
        for i, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if i < len(lines) - 1:
                    raise
                print("dropping a half-written last line (interrupted run)")  # power loss mid-write
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        done = {(r["conversation_id"], r["qa_index"]) for r in rows}
    ask, model = (None, None) if a.dry_run else make_llm()

    mode = "w" if a.dry_run else "a"
    with out.open(mode) as f:
        for q in qs.itertuples():
            # stable per-question seed, so adversarial option order is the same on every run
            prompt_rng = random.Random(zlib.crc32(f"{q.conversation_id}:{q.qa_index}".encode()))
            if (q.conversation_id, q.qa_index) in done:
                continue
            ids = retrieve(q.question, q.conversation_id, a.k)
            prompt, options = build_prompt(q, context_for(retrieve, turns, q, ids, a.k), prompt_rng)
            row = {"conversation_id": q.conversation_id, "qa_index": q.qa_index,
                   "question": q.question, "category": q.category, "retrieved": ids}
            if a.dry_run:
                row["prompt"] = prompt
            else:
                row["raw_prediction"] = ask(prompt)
                row["prediction"] = resolve_choice(row["raw_prediction"], options)
                row["model"] = model
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(f"wrote {out}")
