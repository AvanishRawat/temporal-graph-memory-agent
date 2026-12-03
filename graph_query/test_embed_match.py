"""pytest graph_query/test_embed_match.py  (conv-26; no LLM, no Neo4j).
Tests marked needs_model load all-MiniLM-L6-v2 with sentence-transformers and are skipped if it can't be imported."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graph_query.embed_match import (EMB_TOP_N, EMB_WEIGHT, Embedder, EmbGraphRetriever, event_text,  # noqa: E402
                                     strip_speakers)
from graph_query.graph_retriever import SYSTEMS, GraphRetriever  # noqa: E402

needs_model = pytest.mark.skipif(importlib.util.find_spec("sentence_transformers") is None,
                                 reason="sentence-transformers not installed")
QA = {c["sample_id"]: c["qa"] for c in json.loads((ROOT / "flat_rag_baseline/data/locomo10.json").read_text("utf-8"))}
# The 11 conv-26 temporal questions graph-only retrieval missed at k=10 (Intermediate Report). Only 5 have an event
# citing the gold turn; the other 6 are extraction gaps no event match can fix.
MISSES = [1, 9, 10, 12, 36, 57, 58, 68, 72, 73, 80]
FIXABLE = [12, 36, 57, 68, 73]


class NoModel(Embedder):
    def similarities(self, mem, question):
        """Fail the test if embedding similarities are requested."""
        raise AssertionError("embedding used with weight=0, top_n=0, cutoff=None")


def test_without_embeddings_it_is_the_keyword_retriever():
    """weight=0, top_n=0, cutoff=None: same events (and evidence) as GraphRetriever on every conv-26 question."""
    g, e = GraphRetriever(), EmbGraphRetriever(weight=0, top_n=0, cutoff=None, embedder=NoModel())
    for q in QA["conv-26"]:
        assert e.events(q["question"], "conv-26") == g.events(q["question"], "conv-26")
        assert e(q["question"], "conv-26", 10) == g(q["question"], "conv-26", 10)


def test_strip_speakers():
    mem = GraphRetriever().memory("conv-26")
    assert strip_speakers(mem, "When did Caroline join a mentorship program?") == "When did join a mentorship program?"
    assert strip_speakers(mem, "When is Melanie's daughter's birthday?") == "When is daughter's birthday?"
    assert strip_speakers(mem, "Caroline") == "Caroline"  # nothing left -> unchanged


def test_event_text_is_name_plus_first_evidence_turn():
    mem = GraphRetriever().memory("conv-26")
    ev = mem._events["conv-26_s2_e2"]  # camping plan, D2:7
    assert event_text(mem, ev) == f"{ev['name']}. {mem._turns['D2:7']['text']}"
    assert event_text(mem, {**ev, "evidence": ["D999:1"]}) == ev["name"]


def test_defaults_are_the_tuned_values():
    assert (EMB_WEIGHT, EMB_TOP_N) == (1.0, 3)
    assert "graph_emb" in SYSTEMS and "graph_hybrid_emb" in SYSTEMS


@needs_model
def test_event_vectors_cached_on_disk(tmp_path):
    mem = GraphRetriever().memory("conv-26")
    ids, vecs = Embedder(cache_dir=tmp_path).event_vectors(mem)
    assert ids == list(mem._events) and vecs.shape == (len(ids), 384)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-4)
    assert (tmp_path / "conv-26_events_all-MiniLM-L6-v2.npz").exists()

    class FromCache(Embedder):
        def encode(self, texts):
            raise AssertionError("re-encoded instead of reading the cache")

    ids2, vecs2 = FromCache(cache_dir=tmp_path).event_vectors(mem)
    assert ids2 == ids and np.array_equal(vecs2, vecs)


@needs_model
def test_embedding_match_finds_the_fixable_misses():
    g, e = GraphRetriever(), EmbGraphRetriever()
    for i in FIXABLE:
        q = QA["conv-26"][i]
        assert not set(g(q["question"], "conv-26", 10)) & set(q["evidence"])
        assert set(e(q["question"], "conv-26", 10)) & set(q["evidence"]), q["question"]


@needs_model
def test_mentorship_reaches_mentoring_event():
    e = EmbGraphRetriever()
    names = [ev["name"] for ev in e.events("When did Caroline join a mentorship program?", "conv-26")]
    assert any("mentor" in n for n in names)


@needs_model
def test_ev2_emb_uses_emb_turns_and_ev2_dates():
    sys.path.insert(0, str(ROOT / "flat_rag_baseline"))
    from evaluate import SYSTEMS as ALL
    ev2e, hyb = ALL["graph_hybrid_ev2_emb"](), ALL["graph_hybrid_emb"]()
    q = QA["conv-26"][36]["question"]
    assert ev2e(q, "conv-26", 10) == hyb(q, "conv-26", 10)
    ctx = ev2e.event_context(q, "conv-26", 10)
    assert "mentoring" in ctx and "said: " in ctx
    assert "2023-" not in ctx  # ev2 dates, no ISO
