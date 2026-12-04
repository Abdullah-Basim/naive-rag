"""
Minimal runnable self-check, not a full test suite. Proves the pipeline actually works
end to end: indexing, retrieval relevance, and generation.

    python ingest.py && python test_rag.py
"""

from retrieve import retrieve
from rag import answer


def test_retrieval_finds_the_right_document():
    hits = retrieve("What is phishing?", k=3)
    assert any(h.source == "phishing.txt" for h in hits), "expected phishing.txt in top results"


def test_retrieval_ranks_relevant_above_irrelevant():
    hits = retrieve("How does AES encryption work?", k=5)
    sources = [h.source for h in hits]
    assert sources[0] == "encryption.txt", f"expected encryption.txt first, got {sources}"


def test_generation_produces_a_grounded_answer():
    reply, sources = answer("What is ransomware?")
    assert reply, "generation returned an empty answer"
    assert "ransomware.txt" in sources


if __name__ == "__main__":
    test_retrieval_finds_the_right_document()
    print("ok: retrieval finds the right document")
    test_retrieval_ranks_relevant_above_irrelevant()
    print("ok: retrieval ranks the relevant document first")
    test_generation_produces_a_grounded_answer()
    print("ok: generation produces a grounded, sourced answer")
    print("\nAll checks passed.")
