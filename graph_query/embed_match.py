"""Embedding match for the graph retriever: keyword score + semantic similarity of the question to each event.

GraphRetriever only keeps events whose name shares a stemmed word with the question, so "When did Caroline join a
mentorship program?" never reaches the event "mentoring transgender youth". EmbGraphRetriever ranks events by

    score = keyword_score + EMB_WEIGHT * cos(question, event)

where keyword_score is Layer2Memory.find_events' score (share of question words in the event name, people at half
weight) and the event text is its name plus the text of its first evidence turn ("mentoring LGBTQ youth. <turn>").
The question is embedded with the conversation's two speaker names removed ("When did Caroline join a mentorship
program?" -> "When did join a mentorship program?"): every event involves one of them, so the names only add noise.
An event is a candidate if its name shares a word with the question (as before) OR it is among the EMB_TOP_N events
most similar to the question (OR cos >= cutoff, if a cutoff is given; off by default).
Date logic is GraphRetriever's: events overlapping a date named in the question come first. Plan logic
(GraphRetriever.__call__) is unchanged.

With weight=0, top_n=0 and cutoff=None this is exactly GraphRetriever.events (tested), and no model is loaded.

Embeddings: all-MiniLM-L6-v2 via sentence-transformers, the setup of ingestion/embed_links.py
(SentenceTransformer("all-MiniLM-L6-v2"), cosine similarity). Event vectors are cached per conversation in
graph_query/cache/<conv>_events_<model>.npz and rebuilt when the event texts or the model change; question vectors
are kept in memory only.

Systems (graph_retriever.SYSTEMS)
    graph_emb          GraphRetriever with embedding match (graph evidence only)
    graph_hybrid_emb   graph_emb first, then flat TF-IDF turns up to k (as graph_hybrid)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Optional

import numpy as np

from .graph_retriever import MAX_EVENTS, GraphRetriever, question_dates
from .layer2_query import PEOPLE_WEIGHT, Layer2Memory, date_bounds, tokens

MODEL_NAME = "all-MiniLM-L6-v2"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
# Tuned on conv-26 only (2026-11-19 grid: weight 0/0.25/0.5/1/2 x cutoff 0.2-0.7 or top 1/2/3/5, event text name vs
# name+turn, speaker names kept vs removed). Name+turn, names removed, top 3 won clearly; weights 0.5-2 tied
# (non-adversarial hybrid hit@10 0.680-0.687), 1.0 is the middle of that plateau. Absolute cutoffs did worse: question/
# event cosines vary a lot between questions (best match 0.25 to 0.57 on the 11 known misses).
EMB_WEIGHT = 1.0
EMB_TOP_N = 3
EMB_CUTOFF = None


def strip_speakers(mem: Layer2Memory, question: str) -> str:
    """The question without the conversation's speaker names (and their 's)."""
    names = sorted({t["speaker"] for t in mem._turns.values()}, key=len, reverse=True)
    if not names:
        return question
    out = re.sub(r"(?<![A-Za-z])(?:" + "|".join(map(re.escape, names)) + r")(?:'s)?(?![A-Za-z])", "", question)
    return " ".join(out.split()) or question


def event_text(mem: Layer2Memory, ev: dict) -> str:
    """Event name plus the text of its first evidence turn (just the name if the turn is unknown)."""
    first = next((mem._turns[d]["text"] for d in ev["evidence"] if d in mem._turns), "")
    return f"{ev['name']}. {first}".strip() if first else ev["name"]


class Embedder:
    """all-MiniLM-L6-v2, loaded on first use; unit-length vectors so a dot product is the cosine."""

    _model = None

    def __init__(self, model_name: str = MODEL_NAME, cache_dir: Path = CACHE_DIR):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self._events: dict[str, tuple[list[str], np.ndarray]] = {}
        self._queries: dict[str, np.ndarray] = {}

    def model(self):
        """The SentenceTransformer for model_name, loaded once and shared across instances."""
        if Embedder._model is None or Embedder._model[0] != self.model_name:
            from sentence_transformers import SentenceTransformer
            Embedder._model = (self.model_name, SentenceTransformer(self.model_name))
        return Embedder._model[1]

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings (one row per text)."""
        return np.asarray(self.model().encode(texts, normalize_embeddings=True, show_progress_bar=False),
                          dtype=np.float32)

    def event_vectors(self, mem: Layer2Memory) -> tuple[list[str], np.ndarray]:
        """(event ids, vectors) for a conversation, from the disk cache when its texts and model still match."""
        if mem.conv_id in self._events:
            return self._events[mem.conv_id]
        ids = list(mem._events)
        texts = [event_text(mem, mem._events[i]) for i in ids]
        key = hashlib.sha256(json.dumps([self.model_name, ids, texts]).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{mem.conv_id}_events_{self.model_name}.npz"
        vecs = None
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if str(z["key"]) == key:
                    vecs = z["vectors"]
        if vecs is None:
            vecs = self.encode(texts) if texts else np.zeros((0, 384), dtype=np.float32)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(path, key=np.array(key), ids=np.array(ids), vectors=vecs)
        self._events[mem.conv_id] = (ids, vecs)
        return ids, vecs

    def similarities(self, mem: Layer2Memory, question: str) -> dict[str, float]:
        """{event_id: cosine(question, event text)}."""
        ids, vecs = self.event_vectors(mem)
        if question not in self._queries:
            self._queries[question] = self.encode([question])[0]
        return dict(zip(ids, (vecs @ self._queries[question]).tolist(), strict=False))


class EmbGraphRetriever(GraphRetriever):
    """GraphRetriever whose events() ranks by keyword score + weight * cosine (see module docstring)."""

    def __init__(self, use_dates: bool = True, use_plan_status: bool = True, *, weight: float = EMB_WEIGHT,
                 top_n: int = EMB_TOP_N, cutoff: Optional[float] = EMB_CUTOFF, embedder: Optional[Embedder] = None):
        super().__init__(use_dates=use_dates, use_plan_status=use_plan_status)
        self.weight = weight
        self.top_n = top_n
        self.cutoff = cutoff
        self.embedder = embedder or Embedder()

    def scored_events(self, question: str, conv_id: str) -> list[tuple[float, dict, bool]]:
        """[(score, raw event, eligible)], unsorted, for every event with a keyword score > 0 or eligible.
        Eligible = name shares a word with the question, or among the top_n by cosine, or cos >= cutoff. Events matched only on a person are kept
        (not eligible) because, as in Layer2Memory.find_events, they take part in the MAX_EVENTS cut."""
        mem = self.memory(conv_id)
        query = tokens(question)
        use_emb = self.weight != 0 or self.top_n > 0 or self.cutoff is not None
        sims = self.embedder.similarities(mem, strip_speakers(mem, question)) if use_emb else {}
        top = set(sorted(sims, key=lambda e: (-sims[e], self._rank_tiebreak(mem, e)))[:self.top_n])
        out = []
        for ev in mem._events.values():
            name = tokens(ev["name"])
            name_hits = len(query & name)
            people_hits = len(query & tokens(" ".join(ev["people"])) - name)
            kw = (name_hits + PEOPLE_WEIGHT * people_hits) / len(query) if query else 0.0
            cos = sims.get(ev["event_id"], 0.0)
            eligible = (bool(name_hits) or ev["event_id"] in top
                        or (self.cutoff is not None and cos >= self.cutoff))
            if kw > 0 or eligible:
                out.append((kw + self.weight * cos, ev, eligible))
        return out

    @staticmethod
    def _rank_tiebreak(mem: Layer2Memory, event_id: str) -> int:
        return mem._order[event_id]

    def events(self, question: str, conv_id: str) -> list[dict]:
        """Candidates best first: those overlapping a date named in the question, then all; MAX_EVENTS per group."""
        mem = self.memory(conv_id)
        scored = self.scored_events(question, conv_id)
        groups = []
        if self.use_dates:
            years = sorted({int(d[:4]) for d in mem._session_dates.values()})
            for when in question_dates(question, years):
                lo, hi = date_bounds(when, when)
                groups.append([h for h in scored
                               if (span := mem._span(h[1])) is not None and not (span[1] < lo or span[0] > hi)])
        groups.append(scored)
        seen, out = set(), []
        for group in groups:
            group = sorted(group, key=lambda h: (-h[0], mem._sort_key(h[1])))[:MAX_EVENTS]
            for s, ev, eligible in group:
                if eligible and ev["event_id"] not in seen:
                    seen.add(ev["event_id"])
                    out.append({**mem._view(ev), "score": round(s, 3)})
        return out
