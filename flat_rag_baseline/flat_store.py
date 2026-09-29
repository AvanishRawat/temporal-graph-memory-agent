"""System 1 baseline: flat vector memory over LoCoMo dialogue turns.

"Flat" means every turn is one vector in a single list, searched by brute-force
cosine similarity. No graph, no temporal logic, no summarization - this is the
plain RAG memory the other systems are compared against.

Usage (e.g. from Khushi's agent):

    from flat_store import FlatVectorStore
    store = FlatVectorStore.load("results/flat_store_tfidf")
    hits = store.search("What did Caroline do at the support group?",
                        k=5, conversation_id="conv-26")
    for h in hits:
        print(h["dialogue_id"], h["speaker"], h["text"])
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


# ---------------------------------------------------------------- embedders
class TfidfEmbedder:
    """Sparse TF-IDF vectors. Runs offline, no API key needed."""

    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2),
            sublinear_tf=True, min_df=1,
        )

    def fit(self, texts):
        self.vec.fit(texts)
        return self

    def embed(self, texts):
        # sparse CSR, already L2-normalized by TfidfVectorizer (norm="l2")
        return self.vec.transform(texts).astype(np.float32)


class OpenAIEmbedder:
    """Dense embeddings via OpenAI. Reads OPENAI_API_KEY from the environment/.env."""

    name = "openai"

    def __init__(self, model="text-embedding-3-small", batch=256):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model
        self.batch = batch

    def fit(self, texts):
        return self

    def embed(self, texts):
        out = []
        for i in range(0, len(texts), self.batch):
            r = self.client.embeddings.create(model=self.model, input=texts[i:i + self.batch])
            out.extend(d.embedding for d in r.data)
        return _normalize(np.asarray(out, dtype=np.float32))


def _normalize(m):
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def make_embedder(kind="auto"):
    """'auto' uses OpenAI if a key is available, otherwise TF-IDF."""
    _load_dotenv()
    if kind == "openai" or (kind == "auto" and os.getenv("OPENAI_API_KEY")):
        return OpenAIEmbedder()
    return TfidfEmbedder()


def _load_dotenv():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


# ------------------------------------------------------------------- store
def turn_to_document(row) -> str:
    """What gets embedded for one turn: date + speaker + text (+ image caption)."""
    date = (row.get("session_timestamp") or "")[:10]
    doc = f"[{date}] {row['speaker']}: {row['text']}"
    cap = row.get("image_caption")
    if isinstance(cap, str) and cap:
        doc += f" [shared image: {cap}]"
    return doc


class FlatVectorStore:
    def __init__(self, embedder, meta: pd.DataFrame, vectors: np.ndarray):
        self.embedder = embedder
        self.meta = meta.reset_index(drop=True)
        self.vectors = vectors

    @classmethod
    def build(cls, turns: pd.DataFrame, embedder=None):
        embedder = embedder or make_embedder()
        docs = [turn_to_document(r) for r in turns.to_dict("records")]
        embedder.fit(docs)
        vectors = embedder.embed(docs)
        meta = turns.copy()
        meta["document"] = docs
        return cls(embedder, meta, vectors)

    def search(self, query: str, k: int = 5, conversation_id: str | None = None):
        """Top-k turns by cosine similarity. Filter to one conversation's memory
        with conversation_id (each LoCoMo conversation is a separate user)."""
        q = self.embedder.embed([query])
        idx = np.arange(len(self.meta))
        if conversation_id is not None:
            idx = idx[(self.meta["conversation_id"] == conversation_id).to_numpy()]
        scores = self.vectors[idx] @ q.T  # cosine, since all vectors are unit length
        scores = scores.toarray().ravel() if sparse.issparse(scores) else np.asarray(scores).ravel()
        order = np.argsort(-scores, kind="stable")[:k]
        top, top_scores = idx[order], scores[order]
        cols = ["conversation_id", "session", "session_timestamp", "dialogue_id", "speaker", "text"]
        return [
            {**{c: self.meta.at[i, c] for c in cols}, "score": float(s)}
            for i, s in zip(top, top_scores)
        ]

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if sparse.issparse(self.vectors):
            sparse.save_npz(path / "vectors.npz", self.vectors.tocsr())
        else:
            np.save(path / "vectors.npy", self.vectors)
        self.meta.to_parquet(path / "meta.parquet") if _has_parquet() else self.meta.to_pickle(path / "meta.pkl")
        if isinstance(self.embedder, TfidfEmbedder):
            # pickle only the sklearn vectorizer so loading works from any script
            with open(path / "tfidf_vectorizer.pkl", "wb") as f:
                pickle.dump(self.embedder.vec, f)
        (path / "info.json").write_text(json.dumps({"embedder": self.embedder.name, "n": len(self.meta)}))

    @classmethod
    def load(cls, path):
        path = Path(path)
        vectors = (sparse.load_npz(path / "vectors.npz") if (path / "vectors.npz").exists()
                   else np.load(path / "vectors.npy"))
        meta = pd.read_parquet(path / "meta.parquet") if (path / "meta.parquet").exists() else pd.read_pickle(path / "meta.pkl")
        info = json.loads((path / "info.json").read_text())
        if info["embedder"] == "tfidf":
            emb = TfidfEmbedder()
            with open(path / "tfidf_vectorizer.pkl", "rb") as f:
                emb.vec = pickle.load(f)
        else:
            _load_dotenv()
            emb = OpenAIEmbedder()
        return cls(emb, meta, vectors)


def _has_parquet():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build the flat vector store from the turn table.")
    ap.add_argument("--turns", default="data/locomo_turns_all.csv")
    ap.add_argument("--embedder", default="auto", choices=["auto", "tfidf", "openai"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    turns = pd.read_csv(a.turns)
    store = FlatVectorStore.build(turns, make_embedder(a.embedder))
    out = a.out or f"results/flat_store_{store.embedder.name}"
    store.save(out)
    print(f"built {len(turns)} turns with {store.embedder.name} -> {out}")
