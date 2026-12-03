"""Probe: can the local model extract plan/outcome Events when given ONE focused task (no Graphiti)?
Lines ending in "<-- CHECK" mean the status contradicts the date (a cheap sanity check we could automate).
"""
import argparse
import calendar
import json
from datetime import date, datetime
import os
import re
import sys
import time
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

DATA_PATH = ROOT / "flat_rag_baseline" / "data" / "locomo10.json"


class ProbeEvent(BaseModel):
    name: str = Field(description="Short name of the event, e.g. 'camping trip'")
    status: Literal["planned", "occurred", "cancelled"]
    date_wording: Optional[str] = Field(description="Time phrase exactly as spoken, e.g. 'next month'; null if none")
    date_resolved: Optional[str] = Field(
        description="YYYY-MM-DD, a range YYYY-MM-DD/YYYY-MM-DD, or YYYY-MM, computed from the conversation date; null if unknown"
    )
    people: list[str] = Field(description="Who took part")
    evidence: list[str] = Field(description="Turn ids such as D2:7 that mention the event")


class ProbeResult(BaseModel):
    events: list[ProbeEvent]


SYSTEM = """You extract events from a conversation between two people.
An event is something that happened, is happening, or is planned or intended for a specific time: a trip, race, talk, workshop, meeting, move, purchase or milestone. Do not output opinions, feelings or ongoing states.

Naming: name = a specific short phrase with the key details (what and where or with whom), e.g. "school talk about her transgender journey", not "event".

Status rules:
- occurred: it already happened (past tense: "I went", "we took", "last week", "yesterday").
- planned: it is in the future or only an intention ("thinking about", "going to", "next month").
- cancelled: it was called off.

Date rules:
- date_wording is the time phrase exactly as spoken, or null.
- date_resolved is computed from the conversation date, at the coarsest precision the words support. Never invent a more precise date than the words give:
  "next month" -> YYYY-MM;  "five years ago" -> YYYY;  "last Saturday" -> one YYYY-MM-DD;
  "last week" -> the range YYYY-MM-DD/YYYY-MM-DD from Monday to Sunday of the previous week.
- null if no time is given.

Evidence: list only the 1 to 3 turn ids that explicitly mention the event, never a whole conversation.

Example (invented, for format only). Conversation date: 3 March 2022.
[D1:1] Ann: We're thinking of visiting Lisbon next month.
[D1:2] Ann: My sister gave me this scarf for my 21st birthday five years ago.
[D2:3] Ben: I gave a talk at the library last week.
[D2:5] Ben: I ran a 10k last Saturday.
Output: {"events": [
 {"name": "Lisbon visit", "status": "planned", "date_wording": "next month", "date_resolved": "2022-04", "people": ["Ann"], "evidence": ["D1:1"]},
 {"name": "scarf gift from sister for 21st birthday", "status": "occurred", "date_wording": "five years ago", "date_resolved": "2017", "people": ["Ann"], "evidence": ["D1:2"]},
 {"name": "talk at the library", "status": "occurred", "date_wording": "last week", "date_resolved": "2022-02-21/2022-02-27", "people": ["Ben"], "evidence": ["D2:3"]},
 {"name": "10k run", "status": "occurred", "date_wording": "last Saturday", "date_resolved": "2022-02-26", "people": ["Ben"], "evidence": ["D2:5"]}]}

Answer with JSON only, in the form {"events": [...]}."""


def build_messages(conv: dict, n: int) -> list[dict]:
    """Chat messages for one session: the SYSTEM prompt plus the dated session turns."""
    date_text = conv[f"session_{n}_date_time"]
    lines = [f'[{t["dia_id"]}] {t["speaker"]}: {t["text"]}' for t in conv[f"session_{n}"]]
    user = f"Conversation date: {date_text}\n\n" + "\n".join(lines) + "\n\nList every event in this conversation."
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_result(text: str) -> ProbeResult:
    """Strip Markdown code fences from the model reply and validate it as a ProbeResult."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    return ProbeResult.model_validate_json(text)


MAX_TOKENS = 3000  # normal replies are ~350 tokens; caps a model that loops


def call_model(client, model: str, messages: list[dict]) -> str:
    """Call the chat model at temperature 0 with the ProbeResult JSON schema (plain JSON mode as fallback); return the reply text."""
    from openai import APITimeoutError

    schema = {"name": "events", "schema": ProbeResult.model_json_schema(), "strict": True}
    try:
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0, max_tokens=MAX_TOKENS,
            response_format={"type": "json_schema", "json_schema": schema},
        )
    except APITimeoutError:  # a retry would be the same long call (temperature=0)
        raise
    except Exception as exc:  # noqa: BLE001  (older Ollama: no json_schema support)
        print(f"  (json_schema mode failed: {exc}; retrying in plain JSON mode)")
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0, max_tokens=MAX_TOKENS, response_format={"type": "json_object"},
        )
    if resp.choices[0].finish_reason == "length":
        print(f"  (reply cut off at max_tokens={MAX_TOKENS}; the model probably looped)")
    return resp.choices[0].message.content


def resolved_span(text: Optional[str]) -> Optional[tuple[date, date]]:
    """'2023-06' / '2023-06-20' / '2023-06-19/2023-06-25' -> (start, end) dates, or None if unparseable."""
    if not text:
        return None
    try:
        parts = text.split("/")
        spans = []
        for part in parts:
            if len(part) == 4:
                y = int(part)
                spans.append((date(y, 1, 1), date(y, 12, 31)))
            elif len(part) == 7:
                y, m = int(part[:4]), int(part[5:7])
                spans.append((date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])))
            else:
                d = datetime.strptime(part, "%Y-%m-%d").date()
                spans.append((d, d))
        return spans[0][0], spans[-1][1]
    except ValueError:
        return None


def check_status(ev: ProbeEvent, session_day: date) -> str:
    """Flag a status that disagrees with the date: planned events should not be entirely in the past,
    occurred events should not start in the future."""
    flags = []
    if len(ev.evidence) > 5:
        flags.append("evidence list too broad")
    if ev.date_wording and "week" in ev.date_wording.lower() and ev.date_resolved and "/" not in ev.date_resolved:
        flags.append("a 'week' phrase should resolve to a range")
    if ev.date_resolved and len(ev.date_resolved) == 10 and not ev.date_wording:
        flags.append("exact day but no time phrase (invented?)")
    span = resolved_span(ev.date_resolved)
    if span is None:
        return ("  <-- CHECK: " + "; ".join(flags)) if flags else ""
    if ev.status == "planned" and span[1] < session_day:
        flags.append("marked planned but the date is before the conversation")
    if ev.status == "occurred" and span[0] > session_day:
        flags.append("marked occurred but the date is after the conversation")
    return ("  <-- CHECK: " + "; ".join(flags)) if flags else ""


def temporal_coverage(conv_qa: list[dict], events_by_session: dict[int, list[ProbeEvent]]) -> None:
    """For LoCoMo's temporal questions (category 2): does any extracted event cite one of the gold evidence turns?
    This checks evidence coverage only, not whether the date is right."""
    cited = {
        turn_id
        for events in events_by_session.values()
        for ev in events
        for item in ev.evidence
        for turn_id in re.findall(r"D\d+:\d+", item)
    }
    questions = [q for q in conv_qa if q.get("category") == 2 and q.get("evidence")]
    missed = [
        q["question"] for q in questions
        if not set(re.findall(r"D\d+:\d+", " ".join(q["evidence"]))) & cited
    ]
    print(f"\nTemporal-question evidence coverage: {len(questions) - len(missed)}/{len(questions)}")
    for question in missed[:15]:
        print(f"  not covered: {question}")


def main() -> None:
    """Command line: extract events for the chosen sessions; with --all, save out/<conv>_events.json and print coverage."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default="conv-26")
    ap.add_argument("--sessions", default="2-4", help="e.g. 2-4 or 2,4")
    ap.add_argument("--all", action="store_true", help="every session; saves events and prints coverage")
    ap.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"))
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key="ollama", base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                    max_retries=0, timeout=300)  # one bad session costs at most 5 minutes
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    conv = next(c for c in data if c["sample_id"] == args.conv)["conversation"]

    sessions: list[int] = []
    if args.all:
        sessions = [int(k.split("_")[1]) for k in conv if k.startswith("session_") and not k.endswith("date_time")]
    else:
        for part in args.sessions.split(","):
            a, _, b = part.partition("-")
            sessions.extend(range(int(a), int(b or a) + 1))
    all_events: dict[int, list[ProbeEvent]] = {}

    print(f"Model: {args.model}")
    for n in sorted(set(sessions)):
        print(f"\n=== session {n} ({conv[f'session_{n}_date_time']}) ===")
        start = time.time()
        try:
            raw = call_model(client, args.model, build_messages(conv, n))
        except Exception as exc:  # noqa: BLE001  timeout or server error: skip the session, keep the rest
            print(f"  could not parse the model output (model call failed: {exc})")
            continue
        try:
            result = parse_result(raw)
        except Exception as exc:  # noqa: BLE001
            print(f"  could not parse the model output ({exc}). Raw output:\n{raw[:800]}")
            continue
        all_events[n] = result.events
        session_day = datetime.strptime(conv[f"session_{n}_date_time"], "%I:%M %p on %d %B, %Y").date()
        print(f"  {len(result.events)} events in {time.time() - start:.0f}s")
        for ev in result.events:
            print(f"  - {ev.name} | {ev.status} | said: {ev.date_wording} | resolved: {ev.date_resolved} | "
                  f"people: {', '.join(ev.people) or '-'} | evidence: {', '.join(ev.evidence) or '-'}"
                  f"{check_status(ev, session_day)}")

    if args.all:
        out_dir = ROOT / "ingestion" / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{args.conv}_events.json"
        payload = {
            str(n): {"date": conv[f"session_{n}_date_time"], "events": [e.model_dump() for e in evs]}
            for n, evs in sorted(all_events.items())
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        total = sum(len(v) for v in all_events.values())
        by_status = {st: sum(e.status == st for v in all_events.values() for e in v) for st in ("planned", "occurred", "cancelled")}
        print(f"\nSaved {total} events to {out_path}  {by_status}")
        qa = next(c for c in data if c["sample_id"] == args.conv)["qa"]
        temporal_coverage(qa, all_events)


if __name__ == "__main__":
    main()