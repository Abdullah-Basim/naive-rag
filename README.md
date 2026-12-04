# Naive RAG — Cybersecurity Q&A

A from-scratch implementation of the baseline Retrieval-Augmented Generation architecture:
**retrieve the top-k most similar chunks, stuff them into a prompt, generate one answer.**
No relevance checking, no iteration, no query rewriting. This is the architecture that
[corrective-rag](../corrective-rag) (the second implementation submitted for this
assignment) extends with a self-correction loop.

## Approach

```
query --embed--> cosine search over pre-embedded chunks --top-k--> prompt --LLM--> answer
```

1. **Document collection.** 11 original short articles on core cybersecurity topics
   (phishing, malware, firewalls, encryption, zero-day vulnerabilities, MFA, VPNs, social
   engineering, ransomware, zero trust, incident response) in `docs/`.
2. **Processing / chunking** (`ingest.py`). Each document is split on paragraph breaks and
   packed into ~500-character chunks with 100 characters of overlap, so a fact near a chunk
   boundary still appears whole in at least one chunk.
3. **Indexing** (`ingest.py`). Every chunk is embedded with `all-MiniLM-L6-v2`
   (sentence-transformers) and saved to `index.npz` alongside its source text, so embedding
   only has to run once.
4. **Retrieval** (`retrieve.py`). The query is embedded with the same model; since every
   vector is L2-normalized, a plain dot product against the index gives cosine similarity.
   Brute-force `numpy` search is used deliberately — the corpus is ~40 chunks, nowhere near
   the scale where a vector database or approximate nearest-neighbour index would pay for
   its own complexity.
5. **Generation** (`rag.py`). The top-3 chunks are concatenated into a prompt that instructs
   the model to answer only from that context, and `google/flan-t5-small` generates the
   final answer. Both models are local and free — no API key, nothing to configure.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

First run downloads two small models (~400 MB total): `all-MiniLM-L6-v2` for embeddings and
`flan-t5-small` for generation. Both run on CPU; no GPU or API key is required.

## Dependencies

`numpy`, `sentence-transformers`, `transformers`, `torch` — pinned in `requirements.txt`.

## Execution

```sh
python ingest.py                          # build the index (run once, or after editing docs/)
python rag.py "What is phishing?"
python test_rag.py                        # self-check: retrieval + generation actually work
```

Example output:

```
$ python rag.py "What is phishing?"
Q: What is phishing?
A: a social engineering attack
Sources: phishing.txt, social_engineering.txt
```

(captured output from a real run; `flan-t5-small` is a small model and answers tersely —
swap `GEN_MODEL` in `backend.py` for a larger flan-t5 variant for more complete prose if you
have a GPU available)

## Known limitation (by design)

Naive RAG trusts whatever it retrieves. Ask it something the document collection does not
cover (`python rag.py "What is the capital of France?"`) and it will still retrieve the
*closest available* chunks and generate from them, with no check that they are actually
relevant. That failure mode, and how to fix it, is the entire point of the
[corrective-rag](../corrective-rag) implementation.
