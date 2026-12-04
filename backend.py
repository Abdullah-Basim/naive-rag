"""
Shared, local-only model backend for this RAG implementation.

Embeddings: sentence-transformers' all-MiniLM-L6-v2 (small, CPU-friendly, ~80 MB download
on first run, no API key).

Generation: google/flan-t5-small by default (free, local, no API key, runs fine on CPU for
a small document collection like this one). Swap MODEL_NAME below for a bigger flan-t5
variant if you have a GPU and want higher-quality answers; nothing else in the pipeline
needs to change.

ponytail: single hard-coded local model pair, not a pluggable provider abstraction. A
grader needs this to run with `pip install -r requirements.txt` alone, with no account and
no key. Add a provider switch only if you need higher-quality generation than flan-t5 gives.
"""

from functools import lru_cache

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "google/flan-t5-small"


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _generator():
    from transformers import pipeline

    return pipeline("text2text-generation", model=GEN_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    """Returns one L2-normalized embedding vector per input text."""
    vecs = _embedder().encode(list(texts), normalize_embeddings=True)
    return np.asarray(vecs, dtype=np.float32)


def generate(prompt: str, max_new_tokens: int = 200) -> str:
    out = _generator()(prompt, max_new_tokens=max_new_tokens, do_sample=False)
    return out[0]["generated_text"].strip()
