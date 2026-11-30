"""Graph systems for generate_answers.py, built from graph_query/ (imported, not changed).

Turns-only systems return dialogue IDs exactly like flat_tfidf, so the LLM sees only dialogue turns:
    graph, graph_hybrid, graph_noplan, graph_hybrid_emb     -> graph_query.graph_retriever.SYSTEMS[name]

Event systems return the same turns as graph_hybrid / graph_noplan and also have
    event_context(question, conversation_id, k) -> str
which generate_answers.py appends after the turns: one line per retrieved event with its resolved date,
status and OutcomeOf links, in Layer2Memory.format_context's format.
    graph_hybrid_ev          turns of graph_hybrid + events (dates, status, OutcomeOf outcomes)
    graph_hybrid_ev_noplan   turns of graph_noplan + events with status and OutcomeOf hidden (use_plan_status=False)
    graph_hybrid_ev2         graph_hybrid_ev, but event dates written like LoCoMo gold answers (gold_style_date)
    graph_hybrid_ev2_noplan  graph_hybrid_ev_noplan, same date change
The ev2 systems change only how dates are written in the event lines ("7 May 2023", "the week of 19 June 2023",
"the weekend of 24 June 2023", "June 2023", "2022"); turns, events, status, OutcomeOf and the prompt are the same.
graph_hybrid_ev / graph_hybrid_ev_noplan keep ISO dates so old results stay reproducible.
    graph_hybrid_ev3         graph_hybrid_ev2, but the event's own date is the only date in the line, so the model
    graph_hybrid_ev3_noplan  can't copy the session date instead: "said: <session date>" is dropped when the event
                             has a resolved date and written "mentioned in the session of <date>" when it hasn't.
                             A Monday-Sunday week is "the week of 19-25 June 2023" (answer_scoring.date_match reads
                             that as the week; "the week of 19 June 2023" only as 19 June).
    graph_hybrid_ev2_emb     graph_hybrid_ev2 with embedding match on events (graph_query/embed_match.py): turns of
                             graph_hybrid_emb, event lines of the events EmbGraphRetriever found, ev2 dates.
    graph_hybrid_ev2_emb_noplan     graph_hybrid_ev2_emb with status and OutcomeOf hidden (use_plan_status=False)
    graph_hybrid_ev2_emb_origlinks  graph_hybrid_ev2_emb with the original (unfiltered) outcome links (link ablation)
    graph_hybrid_ev3_nd_emb  graph_hybrid_ev3_nd with embedding match on events: turns of graph_hybrid_emb, event
                             lines of the events EmbGraphRetriever found, ev3 dates, no DATE lines on the turns.

"Retrieved events" are the events whose evidence filled the graph part of the top-k turns, walked in the same
order and with the same plan logic as GraphRetriever.__call__. Each planned event is followed by its OutcomeOf
outcomes (plan -> outcome only; graph_query has no public outcome -> plan lookup).
"""
from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graph_query.graph_retriever import SYSTEMS as GRAPH_SYSTEMS  # noqa: E402
from graph_query.graph_retriever import GraphRetriever, hybrid, plan_question, tfidf_retriever  # noqa: E402

EVENTS_HEADER = "EVENTS (from memory; each line: event, status, resolved date, date it was said, people, turns):"
TURNS_ONLY = ("graph", "graph_hybrid", "graph_noplan", "graph_hybrid_emb", "graph_hybrid_origlinks")
EV2 = {"graph_hybrid_ev2": True, "graph_hybrid_ev2_noplan": False}  # name -> use_plan_status
EV3 = {"graph_hybrid_ev3": True, "graph_hybrid_ev3_noplan": False}

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
_DAY = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_MONTH = re.compile(r"^(\d{4})-(\d{2})$")
_YEAR = re.compile(r"^\d{4}$")


def turns_only(name: str):
    """One of graph_query's turn retrievers, unchanged. evaluate.graph_system falls through to here for every
    name it doesn't handle itself, so the ev2 systems are built here too (evaluate.py only lists their names)."""
    if name in EV2:
        return GoldDateEventSystem(use_plan_status=EV2[name])
    if name in EV3:
        return EventDateOnlySystem(use_plan_status=EV3[name])
    if name == "graph_hybrid_ev3_nd":     # ev3 without DATE lines on the turns
        return EventDateOnlyNoTurnDates(use_plan_status=True)
    if name == "graph_hybrid_ev3_ndr":    # ev3 without DATE lines on sessions fully covered by resolved events
        return EventDateOnlyResolvedTurnDates(use_plan_status=True)
    if name == "graph_hybrid_ev2_emb":
        from graph_query.embed_match import EmbGraphRetriever
        return GoldDateEventSystem(use_plan_status=True, graph=EmbGraphRetriever(use_plan_status=True))
    if name == "graph_hybrid_ev2_emb_noplan":   # ev2_emb with status and OutcomeOf hidden
        from graph_query.embed_match import EmbGraphRetriever
        return GoldDateEventSystem(use_plan_status=False, graph=EmbGraphRetriever(use_plan_status=False))
    if name == "graph_hybrid_ev2_emb_origlinks":   # ev2_emb with the original (unfiltered) links, for the ablation
        from graph_query.embed_match import EmbGraphRetriever
        graph = EmbGraphRetriever(use_plan_status=True)
        graph.links = "original"
        return GoldDateEventSystem(use_plan_status=True, graph=graph)
    if name == "graph_hybrid_ev3_nd_emb":   # ev3_nd with embedding match on events
        from graph_query.embed_match import EmbGraphRetriever
        return EventDateOnlyNoTurnDates(use_plan_status=True, graph=EmbGraphRetriever(use_plan_status=True))
    if name not in TURNS_ONLY:
        raise ValueError(f"unknown turns-only graph system {name!r}; expected one of {TURNS_ONLY}")
    return GRAPH_SYSTEMS[name]()


def _day(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def _single(value: str):
    """'2023-05-07' -> date, '2023-06' -> (2023, 6), '2023' -> 2023; None if it is none of these."""
    if m := _DAY.match(value):
        try:
            return date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            return None
    if (m := _MONTH.match(value)) and 1 <= int(m[2]) <= 12:
        return int(m[1]), int(m[2])
    if _YEAR.match(value):
        return int(value)
    return None


def _day_range(a: date, b: date) -> str:
    """'19-25 June 2023', '28 June-2 July 2023', '28 December 2022-3 January 2023' (a < b)."""
    if (a.year, a.month) == (b.year, b.month):
        return f"{a.day}-{b.day} {MONTHS[a.month - 1]} {a.year}"
    if a.year == b.year:
        return f"{a.day} {MONTHS[a.month - 1]}-{_day(b)}"
    return f"{_day(a)}-{_day(b)}"


def is_resolved_date(value) -> bool:
    """True for the resolved-date shapes gold_style_date rewrites (day, month, year, or a range of one of them)."""
    if not isinstance(value, str):
        return False
    parts = value.strip().split("/")
    return len(parts) in (1, 2) and all(_single(p) is not None for p in parts)


def gold_style_date(value, week_range: bool = False):
    """A resolved date (as in the events files) written the way LoCoMo gold answers write dates:
        '2023-05-07'             -> '7 May 2023'
        '2023-06-19/2023-06-25'  -> 'the week of 19 June 2023'     (7 days from a Monday)
        '2023-06-24/2023-06-25'  -> 'the weekend of 24 June 2023'  (Saturday + Sunday)
        '2023-06-16/2023-06-22'  -> '16-22 June 2023'              (any other day range; '28 June-2 July 2023',
                                                                   '28 December 2022-3 January 2023')
        '2023-06'                -> 'June 2023'
        '2023-06/2023-08'        -> 'June-August 2023'             ('December 2022-February 2023')
        '2022'                   -> '2022'
    week_range=True writes a Monday-Sunday week as 'the week of 19-25 June 2023' (used by the ev3 systems).
    Anything else (None, 'null', free text) is returned unchanged."""
    if not isinstance(value, str):
        return value
    v = value.strip()
    parts = v.split("/")
    if len(parts) == 1:
        x = _single(v)
        if isinstance(x, date):
            return _day(x)
        if isinstance(x, tuple):
            return f"{MONTHS[x[1] - 1]} {x[0]}"
        return v if x is not None else value
    if len(parts) != 2:
        return value
    a, b = _single(parts[0]), _single(parts[1])
    if isinstance(a, date) and isinstance(b, date) and a <= b:
        n = (b - a).days + 1
        if n == 7 and a.weekday() == 0:
            return f"the week of {_day_range(a, b)}" if week_range else f"the week of {_day(a)}"
        if n == 2 and a.weekday() == 5:
            return f"the weekend of {_day(a)}"
        return _day(a) if a == b else _day_range(a, b)
    if isinstance(a, tuple) and isinstance(b, tuple) and a <= b:
        if a == b:
            return f"{MONTHS[a[1] - 1]} {a[0]}"
        if a[0] == b[0]:
            return f"{MONTHS[a[1] - 1]}-{MONTHS[b[1] - 1]} {a[0]}"
        return f"{MONTHS[a[1] - 1]} {a[0]}-{MONTHS[b[1] - 1]} {b[0]}"
    if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool) and a <= b:
        return str(a) if a == b else f"{a}-{b}"
    return value


class EventSystem:
    """Callable like any retriever (graph evidence first, then TF-IDF), plus event_context for the prompt."""

    def _display(self, ev: dict) -> dict:
        """The event as it is written in the prompt (EventSystem: unchanged, ISO dates)."""
        return ev

    def _format(self, mem, ev: dict) -> str:
        """One event line ('- [id] name | ...') for an event already passed through _display."""
        return mem.format_context([ev])

    def __init__(self, use_plan_status: bool = True, flat=None, graph=None):
        """graph: a GraphRetriever (or subclass) to use instead of GraphRetriever(use_plan_status); its own
        use_plan_status must match."""
        self.graph = graph if graph is not None else GraphRetriever(use_plan_status=use_plan_status)
        if self.graph.use_plan_status != use_plan_status:
            raise ValueError("graph.use_plan_status must equal use_plan_status")
        self.use_plan_status = use_plan_status
        self._retrieve = hybrid(self.graph, flat if flat is not None else tfidf_retriever())

    def __call__(self, question: str, conversation_id: str, k: int) -> list[str]:
        return self._retrieve(question, conversation_id, k)

    def retrieved_events(self, question: str, conversation_id: str, k: int) -> list[tuple[dict, list[dict]]]:
        """[(event, outcomes)] for the events GraphRetriever(question, conversation_id, k) took evidence from."""
        mode = plan_question(question) if self.use_plan_status else None
        mem = self.graph.memory(conversation_id)
        ids, out = [], []
        for ev in self.graph.events(question, conversation_id):
            outcomes = []
            if ev["status"] == "planned":
                outcomes = mem.plan_outcomes(ev["event_id"])["outcomes"]  # [] with use_plan_status=False
            groups = [ev["evidence"]]
            if mode and ev["status"] == "planned":
                linked = [d for o in outcomes for d in o["evidence"]]
                groups = [linked, ev["evidence"]] if mode == "happen" else [ev["evidence"], linked]
            for d in (d for g in groups for d in g):
                if d not in ids:
                    ids.append(d)
            out.append((ev, outcomes))
            if len(ids) >= k:
                break
        return out

    def event_context(self, question: str, conversation_id: str, k: int) -> str:
        """Event lines for the prompt; '' when the graph found no events."""
        mem = self.graph.memory(conversation_id)
        lines, shown = [], set()
        for ev, outcomes in self.retrieved_events(question, conversation_id, k):
            if ev["event_id"] in shown:
                continue
            shown.add(ev["event_id"])
            ev = self._display({key: v for key, v in ev.items() if key != "score"})
            lines.append(self._format(mem, ev))
            for o in outcomes:  # shown under its plan, not again as its own line
                shown.add(o["event_id"])
                lines.append(f"  OutcomeOf [{ev['event_id']}]: " + self._format(mem, self._display(o))[2:])
        return EVENTS_HEADER + "\n" + "\n".join(lines) if lines else ""


class GoldDateEventSystem(EventSystem):
    """EventSystem whose event lines write date_resolved and session_date with gold_style_date.
    Retrieval, events, status and OutcomeOf are exactly EventSystem's."""

    def _display(self, ev: dict) -> dict:
        ev = dict(ev)
        for key in ("date_resolved", "session_date"):
            if ev.get(key):
                ev[key] = gold_style_date(ev[key])
        return ev


class EventDateOnlySystem(EventSystem):
    """ev3: gold-style event dates (weeks as 'the week of 19-25 June 2023'); the session date is dropped when the
    event has a resolved date, otherwise written as 'mentioned in the session of <date>'. Retrieval, events,
    status and OutcomeOf are exactly EventSystem's."""

    SESSION_LABEL = "mentioned in the session of "

    def _display(self, ev: dict) -> dict:
        ev = dict(ev)
        resolved = is_resolved_date(ev.get("date_resolved"))
        if ev.get("date_resolved"):
            ev["date_resolved"] = gold_style_date(ev["date_resolved"], week_range=True)
        ev["session_date"] = None if resolved else (gold_style_date(ev["session_date"]) or None)
        return ev

    def _format(self, mem, ev: dict) -> str:
        line = mem.format_context([ev])
        if ev.get("session_date"):
            line = line.replace(f"| said: {ev['session_date']}", f"| {self.SESSION_LABEL}{ev['session_date']}", 1)
        return line


class EventDateOnlyNoTurnDates(EventDateOnlySystem):
    """ev3_nd: ev3 with every DATE line left out of the turns block, so the only dates in the context are the
    event lines' (the turn headers otherwise show the session date first, and the model copies it)."""

    session_date_style = "none"


class EventDateOnlyResolvedTurnDates(EventDateOnlySystem):
    """ev3_ndr: ev3 with a session's DATE line left out only when every turn shown from that session is evidence
    of a shown event (or outcome) with a resolved date. Sessions with any other turn (e.g. TF-IDF fill-ins the
    graph did not date) keep their DATE line, so those turns still have a date."""

    def undated_sessions(self, question: str, conversation_id: str, k: int, ids: list[str]) -> set[int]:
        covered = set()
        for ev, outcomes in self.retrieved_events(question, conversation_id, k):
            for e in [ev, *outcomes]:
                if is_resolved_date(e.get("date_resolved")):
                    covered.update(e["evidence"])
        by_session: dict[int, list[str]] = {}
        for d in ids:
            if m := re.match(r"D(\d+):\d+$", d):
                by_session.setdefault(int(m[1]), []).append(d)
        return {s for s, turns in by_session.items() if all(d in covered for d in turns)}


def with_events(context: str, events: str) -> str:
    """Turns block, then the events block (unchanged turns block when there are no events)."""
    return context + "\n\n" + events if events else context
