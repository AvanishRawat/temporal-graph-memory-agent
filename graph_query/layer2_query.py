"""Layer 2 queries over one LoCoMo conversation, read straight from repo files (no Neo4j, no model calls).

Inputs (same files and rules as ingestion/load_layer2.py)
    ingestion/out/<conv>_events_corrected.json  events (falls back to <conv>_events_resolved.json)
    ingestion/out/<conv>_outcome_links_cascade.csv  OutcomeOf edges (default; links="original" reads
                                                <conv>_outcome_links.csv): rows with an outcome_id, except rows labeled wrong                                                
                                                (load_layer2.usable_links). Missing file -> no links.
    ingestion/out/<conv>_plan_states.csv        optional; validated by load_layer2.read_plan_states
    flat_rag_baseline/data/locomo10.json        turn text and session dates (Layer 1)

Ablation flags
    use_dates=False        date_wording, date_resolved and date_source are None everywhere; date filters are ignored
    use_plan_status=False  status and plan_state are None, status filters are ignored, no OutcomeOf links

    from graph_query import Layer2Memory
    mem = Layer2Memory("conv-26")
    mem.find_events(text="camping", person="Melanie")
    mem.plan_outcomes("conv-26_s2_e3")

Every method returns plain dicts/lists (JSON-serializable). Event dict keys: event_id, name, status, plan_state,
date_wording, date_resolved, date_source, session_id, session_date, people, evidence (LoCoMo turn ids like "D2:7").
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import re
import sys
from datetime import date
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ingestion"))  # ingestion scripts import each other by bare module name

from date_resolver import session_day  # noqa: E402
from event_probe import resolved_span  # noqa: E402
from load_layer2 import read_plan_states, usable_links  # noqa: E402
from outcome_linker import STOPWORDS, stem  # noqa: E402

OUT_DIR = ROOT / "ingestion" / "out"
DATA_PATH = ROOT / "flat_rag_baseline" / "data" / "locomo10.json"


# Which OutcomeOf links Layer2Memory loads (see ingestion/write_filtered_links.py):
#   "cascade"   <conv>_outcome_links_cascade.csv  embedding >= 0.4, then NLI >= 0.306 (89% precise on held-out links)
#   "original"  <conv>_outcome_links.csv          every linker link (~33% precise), kept for the ablation
DEFAULT_LINKS = "cascade"


def links_path(conv_id: str, links: str = DEFAULT_LINKS) -> Path:
    """The outcome-links file for a link version; falls back to the original file if a filtered copy is missing."""
    original = OUT_DIR / f"{conv_id}_outcome_links.csv"
    if links == "original":
        return original
    filtered = OUT_DIR / f"{conv_id}_outcome_links_{links}.csv"
    if filtered.exists():
        return filtered
    logging.getLogger(__name__).warning("no %s; using the original links", filtered.name)
    return original

log = logging.getLogger(__name__)

# Question words on top of the linker's stopwords, so "When did Melanie go camping?" -> {melanie, camp}.
QUERY_STOPWORDS = STOPWORDS | {
    "when", "what", "who", "whom", "where", "which", "why", "how", "did", "do", "does", "is", "was", "were", "are",
    "be", "been", "go", "went", "going", "get", "got", "has", "have", "had", "ever", "i", "you", "she", "he", "they",
    "it", "that", "this", "there", "x",
}
PEOPLE_WEIGHT = 0.5  # a query word matching a person counts half as much as one matching the event name
DATE_KEYS = ("date_wording", "date_resolved", "date_source")
STATUS_KEYS = ("status", "plan_state")


def tokens(text: str) -> set[str]:
    """Stemmed content words, lowercase."""
    return {stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in QUERY_STOPWORDS}


def events_path(conv_id: str) -> Path:
    corrected = OUT_DIR / f"{conv_id}_events_corrected.json"
    return corrected if corrected.exists() else OUT_DIR / f"{conv_id}_events_resolved.json"


def read_links(path: Path) -> list[dict]:
    """OutcomeOf rows, same rule as the loader; [] if the file is missing."""
    if not path.exists():
        log.warning("no outcome links file %s; running with no OutcomeOf links", path)
        return []
    with path.open(encoding="utf-8") as f:
        return usable_links(list(csv.DictReader(f)))


def date_bounds(date_from: Optional[str], date_to: Optional[str]) -> tuple[date, date]:
    """'2023-06' / '2023-06-19' / '2023' -> (first day of date_from, last day of date_to); open ends are unbounded."""
    lo, hi = date.min, date.max
    if date_from:
        span = resolved_span(date_from)
        if span is None:
            raise ValueError(f"bad date_from {date_from!r}; use YYYY, YYYY-MM or YYYY-MM-DD")
        lo = span[0]
    if date_to:
        span = resolved_span(date_to)
        if span is None:
            raise ValueError(f"bad date_to {date_to!r}; use YYYY, YYYY-MM or YYYY-MM-DD")
        hi = span[1]
    return lo, hi


class Layer2Memory:
    """Events, OutcomeOf links and plan states of one conversation, with keyword search. Loads everything at init."""

    def __init__(self, conv_id: str, use_dates: bool = True, use_plan_status: bool = True, *,
                    plan_states_path: Optional[Path] = None, links: str = DEFAULT_LINKS):
        self.conv_id = conv_id
        self.links = links
        self.use_dates = use_dates
        self.use_plan_status = use_plan_status

        conv = next((c["conversation"] for c in json.loads(DATA_PATH.read_text(encoding="utf-8"))
                     if c["sample_id"] == conv_id), None)
        if conv is None:
            raise ValueError(f"{conv_id} is not in {DATA_PATH.name}")
        path = events_path(conv_id)
        if not path.exists():
            raise FileNotFoundError(f"no events file for {conv_id}: {path.name} or {conv_id}_events_corrected.json")

        # Layer 1: turns by dia_id, session dates by session number
        self._session_dates, self._turns = {}, {}
        n = 1
        while f"session_{n}" in conv:
            day = session_day(conv[f"session_{n}_date_time"]).isoformat()
            self._session_dates[n] = day
            for t in conv[f"session_{n}"]:
                self._turns[t["dia_id"]] = {"turn_id": t["dia_id"], "speaker": t["speaker"], "text": t["text"],
                                            "session_id": f"{conv_id}_s{n}", "session_date": day}
            n += 1

        # Layer 2: events in file order (file order = session, then position)
        self._events: dict[str, dict] = {}
        for n, session in json.loads(path.read_text(encoding="utf-8")).items():
            for ev in session["events"]:
                self._events[ev["event_id"]] = {
                    "event_id": ev["event_id"], "name": ev["name"], "status": ev["status"], "plan_state": None,
                    "plan_state_reason": None,
                    **{k: ev.get(k) for k in DATE_KEYS},
                    "session_id": f"{conv_id}_s{n}", "session_date": self._session_dates.get(int(n)),
                    "people": [p.strip() for p in ev["people"] if p.strip()],
                    "evidence": [d.strip() for d in ev["evidence"]],
                }
        self._order = {eid: i for i, eid in enumerate(self._events)}

        # OutcomeOf: plan_id -> [(outcome_id, outcome_note)]
        self._outcomes: dict[str, list[tuple[str, str]]] = {}
        for r in read_links(links_path(conv_id, links)):
            if r["plan_id"] in self._events and r["outcome_id"] in self._events:
                self._outcomes.setdefault(r["plan_id"], []).append((r["outcome_id"], r["outcome_note"]))
            else:
                log.warning("OutcomeOf %s -> %s: unknown event id, skipped", r["plan_id"], r["outcome_id"])

        # Plan states: reuse the loader's validation; its printed warnings go to logging instead of stdout
        states_path = Path(plan_states_path) if plan_states_path else OUT_DIR / f"{conv_id}_plan_states.csv"
        self.has_plan_states = states_path.exists()
        if self.has_plan_states:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rows = read_plan_states(states_path, list(self._events.values()))
            for line in buf.getvalue().splitlines():
                (log.warning if "WARNING" in line else log.info)(line.strip())
            for r in rows:
                self._events[r["plan_id"]].update(plan_state=r["plan_state"], plan_state_reason=r["reason"] or None)

    # ---- helpers ----

    def _span(self, ev: dict) -> Optional[tuple[date, date]]:
        return resolved_span(ev["date_resolved"]) if self.use_dates else None

    def _sort_key(self, ev: dict) -> tuple:
        """Chronological: resolved start date (when dates are on), else session date; then file order."""
        span = self._span(ev)
        start = span[0].isoformat() if span else (ev["session_date"] or "")
        return start, self._order[ev["event_id"]]

    def _view(self, ev: dict) -> dict:
        """Copy of an event with the ablated fields set to None."""
        out = {k: (list(v) if isinstance(v, list) else v) for k, v in ev.items() if k != "plan_state_reason"}
        if not self.use_dates:
            out.update(dict.fromkeys(DATE_KEYS))
        if not self.use_plan_status:
            out.update(dict.fromkeys(STATUS_KEYS))
        return out

    # ---- queries ----

    def find_events(self, text: Optional[str] = None, person: Optional[str] = None, status: Optional[str] = None,
                    date_from: Optional[str] = None, date_to: Optional[str] = None, k: int = 10) -> list[dict]:
        """Keyword search over event names (and people, at half weight), best first. Each result has a `score`
        (share of query words matched, 0-1; 1.0 when no text is given).
        person: exact name, case-insensitive. status: planned / occurred / cancelled.
        date_from / date_to: keep events whose date_resolved overlaps the range; undated events are dropped."""
        query = tokens(text) if text else set()
        if text and not query:
            return []
        use_date_filter = self.use_dates and (date_from or date_to)
        lo, hi = date_bounds(date_from, date_to) if use_date_filter else (date.min, date.max)

        hits = []
        for ev in self._events.values():
            if person and person.strip().lower() not in {p.lower() for p in ev["people"]}:
                continue
            if status and self.use_plan_status and ev["status"] != status.strip().lower():
                continue
            if use_date_filter:
                span = self._span(ev)
                if span is None or span[1] < lo or span[0] > hi:
                    continue
            if query:
                name_hits = len(query & tokens(ev["name"]))
                people_hits = len(query & tokens(" ".join(ev["people"])) - tokens(ev["name"]))
                score = (name_hits + PEOPLE_WEIGHT * people_hits) / len(query)
                if score == 0:
                    continue
            else:
                score = 1.0
            hits.append((score, ev))
        hits.sort(key=lambda h: (-h[0], self._sort_key(h[1])))
        return [{**self._view(ev), "score": round(score, 3)} for score, ev in hits[:k]]

    def get_event(self, event_id: str) -> Optional[dict]:
        """One event, or None if the id is unknown."""
        ev = self._events.get(event_id)
        return self._view(ev) if ev else None

    def evidence_turns(self, event_id: str) -> list[dict]:
        """The turns an event cites: turn_id, speaker, text, session_id, session_date. [] if the id is unknown."""
        ev = self._events.get(event_id)
        if ev is None:
            return []
        return [dict(self._turns[d]) for d in ev["evidence"] if d in self._turns]

    def events_for_person(self, name: str) -> list[dict]:
        """All events involving a person (exact name, case-insensitive), in time order."""
        name = name.strip().lower()
        evs = [ev for ev in self._events.values() if name in {p.lower() for p in ev["people"]}]
        return [self._view(ev) for ev in sorted(evs, key=self._sort_key)]

    def plan_outcomes(self, plan_id: str) -> Optional[dict]:
        """{"plan", "plan_state", "plan_state_reason", "outcomes", "current_stage"}; outcomes in time order, each with
        outcome_note; current_stage is the latest outcome (None if none). None if the id is unknown.
        With use_plan_status=False, outcomes is [] and current_stage is None."""
        plan = self._events.get(plan_id)
        if plan is None:
            return None
        links = self._outcomes.get(plan_id, []) if self.use_plan_status else []
        notes = dict(links)
        outcomes = sorted((self._events[oid] for oid, _ in links), key=self._sort_key)
        outcomes = [{**self._view(ev), "outcome_note": notes[ev["event_id"]]} for ev in outcomes]
        show = self.use_plan_status
        return {
            "plan": self._view(plan),
            "plan_state": plan["plan_state"] if show else None,
            "plan_state_reason": plan["plan_state_reason"] if show else None,
            "outcomes": outcomes,
            "current_stage": outcomes[-1] if outcomes else None,
        }

    def open_plans(self) -> list[dict]:
        """Planned events with no OutcomeOf link, minus any whose plan_state is fulfilled or cancelled, in time order.
        [] with use_plan_status=False."""
        if not self.use_plan_status:
            return []
        evs = [ev for ev in self._events.values()
               if ev["status"] == "planned" and ev["event_id"] not in self._outcomes
               and ev["plan_state"] in (None, "open")]
        return [self._view(ev) for ev in sorted(evs, key=self._sort_key)]

    def format_context(self, events: list[dict]) -> str:
        """Compact text block for an LLM prompt, one line per event. Fields that are None (hidden or empty) are left out.
        Accepts dicts from any method above (outcome dicts add their note)."""
        lines = []
        for ev in events:
            parts = [f"[{ev['event_id']}] {ev['name']}"]
            if ev.get("status"):
                parts.append(f"status: {ev['status']}" + (f" ({ev['plan_state']})" if ev.get("plan_state") else ""))
            if ev.get("date_resolved") or ev.get("date_wording"):
                wording = f' ("{ev["date_wording"]}")' if ev.get("date_wording") else ""
                parts.append(f"date: {ev.get('date_resolved') or 'unresolved'}{wording}")
            if ev.get("session_date"):
                parts.append(f"said: {ev['session_date']}")
            if ev.get("people"):
                parts.append("people: " + ", ".join(ev["people"]))
            if ev.get("evidence"):
                parts.append("turns: " + ", ".join(ev["evidence"]))
            if ev.get("outcome_note"):
                parts.append(f"outcome: {ev['outcome_note']}")
            lines.append("- " + " | ".join(parts))
        return "\n".join(lines)
