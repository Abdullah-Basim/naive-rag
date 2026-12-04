"""Vector retrieval for Naive RAG: brute-force cosine similarity over the saved index."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend import embed

INDEX_PATH = Path(__file__).parent / "index.npz"


@dataclass
class Hit:
    text: str
    source: str
    score: float


def _load_index():
    if not INDEX_PATH.exists():
        raise SystemExit("No index found. Run `python ingest.py` first.")
    data = np.load(INDEX_PATH, allow_pickle=True)
    return data["chunks"], data["sources"], data["vectors"]


def retrieve(query: str, k: int = 3) -> list[Hit]:
    chunks, sources, vectors = _load_index()
    q = embed([query])[0]
    # Vectors are already L2-normalized, so the dot product is the cosine similarity.
    scores = vectors @ q
    top = np.argsort(-scores)[:k]
    return [Hit(text=str(chunks[i]), source=str(sources[i]), score=float(scores[i])) for i in top]


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or "What is phishing?"
    for hit in retrieve(query):
        print(f"[{hit.score:.3f}] {hit.source}: {hit.text[:100]}...")
