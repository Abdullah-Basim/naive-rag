"""
Naive RAG: retrieve top-k chunks, stuff them into a prompt, generate one answer. No
relevance checking, no query rewriting, no iteration — this is the architecture every more
advanced RAG variant (including corrective-rag in the sibling repo) builds on top of.

    python rag.py "What is phishing?"
"""

import sys

from backend import generate
from retrieve import retrieve

PROMPT = """Answer the question using only the context below. If the context does not
contain the answer, say "I don't know based on the given context."

Context:
{context}

Question: {question}
Answer:"""


def answer(question: str, k: int = 3) -> tuple[str, list[str]]:
    hits = retrieve(question, k=k)
    context = "\n\n".join(h.text for h in hits)
    reply = generate(PROMPT.format(context=context, question=question))
    return reply, sorted({h.source for h in hits})


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is phishing?"
    reply, sources = answer(q)
    print(f"Q: {q}\nA: {reply}\nSources: {', '.join(sources)}")
