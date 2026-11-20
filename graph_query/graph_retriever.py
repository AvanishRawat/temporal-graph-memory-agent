"""Graph retrievers for the evaluation harness: Layer 2 events -> LoCoMo dialogue IDs (no model calls, no Neo4j).

Same interface as flat_rag_baseline/evaluate.py:
    retrieve(question, conversation_id, k) -> ["D2:7", "D4:6", ...]  best first, deduplicated, at most k

How a question is answered
    1. Events: Layer2Memory.find_events(text=question), keeping only events whose name shares a word with the
       question (a match on the person alone is too weak: almost every conv-26 event involves Melanie or Caroline).
    2. Dates: if the question names a date, month or year ("in May 2023", "June 2023", "in June", "2022",
       "October 13, 2023"), events whose date_resolved overlaps it are ranked first. A month with no year gets the
       year(s) the conversation's sessions span.
    3. Plan status: for plan questions ("is X planning ...", "did X actually ...", "was X only planned",
       "what happened with X's plan"), each planned event among the hits is followed by the evidence of its
       OutcomeOf outcomes; for "did it happen" questions the outcomes come before the plan.
    4. The evidence turns of the events, in rank order.

Systems (see SYSTEMS)
    graph          graph evidence only (may return fewer than k)
    graph_hybrid   graph evidence first, then flat TF-IDF turns up to k
    graph_nodates  graph_hybrid with Layer2Memory(use_dates=False) and no date logic
    graph_noplan   graph_hybrid with Layer2Memory(use_plan_status=False) and no plan logic
    graph_hybrid_origlinks   graph_hybrid with the original (unfiltered) outcome links, for the link ablation
    graph_emb, graph_hybrid_emb   graph / graph_hybrid with embedding match on events (embed_match.py; needs
                   sentence-transformers, imported only when these systems are built)

    from graph_query.graph_retriever import GraphRetriever
    retrieve = GraphRetriever()
    retrieve("When is Melanie planning on going camping?", "conv-26", 10)
"""
from __future__ import annotations

import calendar
import re
import sys
from pathlib import Path
from typing import Callable, Optional

from .layer2_query import DATA_PATH, DEFAULT_LINKS, ROOT, Layer2Memory, events_path, tokens

FLAT_DIR = ROOT / "flat_rag_baseline"
TFIDF_STORE = FLAT_DIR / "results" / "flat_store_tfidf"
MAX_EVENTS = 50  # events pulled from find_events per query; evidence is cut to k afterwards

Retriever = Callable[[str, str, int], list[str]]

# ---- dates in the question ----

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}  # "jan" -> 1; full names use their first 3 letters
_MONTH = r"(January|February|March|April|May|June|July|August|September|October|November|December|" \
         r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?"
_YEAR = r"((?:19|20)\d{2})"
# Month names are matched case-sensitively so the verb "may" is never a month.
DATE_PATTERNS = [
    ("day", re.compile(rf"\b{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+{_YEAR}\b")),     # October 13, 2023
    ("day_rev", re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH},?\s+{_YEAR}\b")),  # 13 October 2023
    ("iso", re.compile(r"\b((?:19|20)\d{2})-(\d{2})(?:-(\d{2}))?\b")),                  # 2023-10-13 / 2023-10
    ("month_year", re.compile(rf"\b{_MONTH},?\s+(?:of\s+)?{_YEAR}\b")),                   # May 2023
    ("month", re.compile(rf"\b(?:in|during|of|early|mid|late|since|by|until)\s+{_MONTH}(?![\w-])(?!,?\s+\d)")),  # in June
    ("year", re.compile(rf"\b{_YEAR}\b")),                                                # 2022
]


def question_dates(question: str, years: list[int]) -> list[str]:
    """Date ranges named in a question as YYYY / YYYY-MM / YYYY-MM-DD strings, most specific first.
    years: the years the conversation spans, used for a month with no year."""
    found, used = [], []

    def free(m: re.Match) -> bool:
        return not any(m.start() < e and s < m.end() for s, e in used)

    for kind, pattern in DATE_PATTERNS:
        for m in pattern.finditer(question):
            if not free(m):
                continue
            g = m.groups()
            if kind == "day":
                found.append(f"{int(g[2]):04d}-{MONTHS[g[0].lower()[:3]]:02d}-{int(g[1]):02d}")
            elif kind == "day_rev":
                found.append(f"{int(g[2]):04d}-{MONTHS[g[1].lower()[:3]]:02d}-{int(g[0]):02d}")
            elif kind == "iso":
                found.append("-".join(x for x in g if x))
            elif kind == "month_year":
                found.append(f"{int(g[1]):04d}-{MONTHS[g[0].lower()[:3]]:02d}")
            elif kind == "month":
                month = MONTHS[g[0].lower()[:3]]
                found += [f"{y:04d}-{month:02d}" for y in years]
            else:
                found.append(g[0])
            used.append(m.span())
    return list(dict.fromkeys(found))


# ---- plan questions ----

# "did it happen" questions: outcomes first
HAPPEN_RE = re.compile(
    r"\b(?:actually|end(?:ed)? up|follow(?:ed)? through|only (?:a )?plan(?:ned)?|really happen|"
    r"what (?:ever )?happened (?:with|to) .*\bplans?|did .+ happen|did .+ (?:go|get) ahead)\b", re.I)
# other plan questions: plan first, then outcomes
PLAN_RE = re.compile(
    r"\b(?:plan|plans|planned|planning|going to|gonna|intend(?:s|ed)?|hop(?:es|ing) to|thinking (?:about|of)|"
    r"will|upcoming)\b", re.I)


# Wider plan questions: plain "Did/Has/Was X...?" and "As of ..., what stage ..." questions.
# Without these, plan_question() fired on only 10 of the 40 plan questions.
STAGE_RE = re.compile(r"\b(as of|what stage|how far|latest|next step|where was .+ with)\b|^(in|by) \w+ \d{4},", re.I)
DID_RE = re.compile(r"(^|,\s*)(did|has|have|was|were)\b", re.I)


def plan_question(question: str) -> Optional[str]:
    """'happen' (outcomes first), 'plan' (plan first), or None."""
    if HAPPEN_RE.search(question):
        return "happen"
    if PLAN_RE.search(question):
        return "plan"
    if STAGE_RE.search(question):
        return "plan"
    if DID_RE.search(question):
        return "happen"
    return None


# ---- retriever ----

class GraphRetriever:
    """retrieve(question, conversation_id, k) over Layer 2 events. One Layer2Memory per conversation (and flags)."""

    _cache: dict[tuple[str, bool, bool, str], Layer2Memory] = {}

    def __init__(self, use_dates: bool = True, use_plan_status: bool = True, links: str = DEFAULT_LINKS):
        self.use_dates = use_dates
        self.use_plan_status = use_plan_status
        self.links = links  # "cascade" (default) or "original" (ablation); see layer2_query.DEFAULT_LINKS

    def memory(self, conv_id: str) -> Layer2Memory:
        key = (conv_id, self.use_dates, self.use_plan_status, getattr(self, "links", DEFAULT_LINKS))
        if key not in self._cache:
            if not events_path(conv_id).exists():
                raise FileNotFoundError(
                    f"graph retriever: no Layer 2 events for {conv_id} (expected ingestion/out/"
                    f"{conv_id}_events_corrected.json or {conv_id}_events_resolved.json). "
                    f"Run the graph systems on conversations that have been extracted, e.g. --conversations conv-26.")
            self._cache[key] = Layer2Memory(conv_id, use_dates=self.use_dates, use_plan_status=self.use_plan_status,
                                            links=getattr(self, "links", DEFAULT_LINKS))
        return self._cache[key]

    def events(self, question: str, conv_id: str) -> list[dict]:
        """Matching events, best first: date-matching events (if the question names a date), then the rest."""
        mem = self.memory(conv_id)
        query = tokens(question)
        hits = []
        if self.use_dates:
            years = sorted({int(d[:4]) for d in mem._session_dates.values()})
            for when in question_dates(question, years):
                hits += mem.find_events(text=question, date_from=when, date_to=when, k=MAX_EVENTS)
        hits += mem.find_events(text=question, k=MAX_EVENTS)
        seen, out = set(), []
        for ev in hits:
            if ev["event_id"] not in seen and query & tokens(ev["name"]):
                seen.add(ev["event_id"])
                out.append(ev)
        return out

    def __call__(self, question: str, conversation_id: str, k: int) -> list[str]:
        mode = plan_question(question) if self.use_plan_status else None
        mem = self.memory(conversation_id)
        ids: list[str] = []
        for ev in self.events(question, conversation_id):
            groups = [ev["evidence"]]
            if mode and ev["status"] == "planned":
                outcomes = [d for o in mem.plan_outcomes(ev["event_id"])["outcomes"] for d in o["evidence"]]
                groups = [outcomes, ev["evidence"]] if mode == "happen" else [ev["evidence"], outcomes]
            for d in (d for g in groups for d in g):
                if d not in ids:
                    ids.append(d)
            if len(ids) >= k:
                break
        return ids[:k]


def hybrid(graph: Retriever, flat: Retriever) -> Retriever:
    """Graph evidence first, then flat results up to k, no duplicates."""

    def retrieve(question: str, conversation_id: str, k: int) -> list[str]:
        ids = graph(question, conversation_id, k)
        if len(ids) < k:
            # ask for k + len(ids) so k unique turns remain after dropping the ones the graph already gave
            for d in flat(question, conversation_id, k + len(ids)):
                if d not in ids:
                    ids.append(d)
                if len(ids) >= k:
                    break
        return ids[:k]

    return retrieve


def tfidf_retriever() -> Retriever:
    """Sebastian's flat TF-IDF store, loaded by absolute path (evaluate.py's own paths are relative to its folder)."""
    if not (TFIDF_STORE / "info.json").exists():
        raise FileNotFoundError(f"no TF-IDF store at {TFIDF_STORE}; build it with "
                                f"`python flat_store.py --embedder tfidf` from flat_rag_baseline/")
    if str(FLAT_DIR) not in sys.path:
        sys.path.insert(0, str(FLAT_DIR))
    from flat_store import FlatVectorStore

    store = FlatVectorStore.load(TFIDF_STORE)

    def retrieve(question: str, conversation_id: str, k: int) -> list[str]:
        return [h["dialogue_id"] for h in store.search(question, k=k, conversation_id=conversation_id)]

    return retrieve


def _emb_retriever():
    from .embed_match import EmbGraphRetriever  # lazy: embed_match imports this module and sentence-transformers

    return EmbGraphRetriever()


SYSTEMS: dict[str, Callable[[], Retriever]] = {
    "graph": lambda: GraphRetriever(),
    "graph_hybrid": lambda: hybrid(GraphRetriever(), tfidf_retriever()),
    "graph_nodates": lambda: hybrid(GraphRetriever(use_dates=False), tfidf_retriever()),
    "graph_noplan": lambda: hybrid(GraphRetriever(use_plan_status=False), tfidf_retriever()),
    "graph_hybrid_origlinks": lambda: hybrid(GraphRetriever(links="original"), tfidf_retriever()),
    "graph_emb": lambda: _emb_retriever(),
    "graph_hybrid_emb": lambda: hybrid(_emb_retriever(), tfidf_retriever()),
}

__all__ = ["GraphRetriever", "SYSTEMS", "hybrid", "plan_question", "question_dates", "tfidf_retriever", "DATA_PATH"]
