"""
rerank.py - cross-encoder reranking over hybrid-retrieval candidates.

Why this exists: the retrievers in knowledge.py are BI-ENCODERS - they embed
the query and each chunk SEPARATELY, then compare. That's fast and great for a
first pass, but it never lets the query and the chunk "look at each other". A
CROSS-ENCODER reads (query, chunk) together in one forward pass and scores
their actual relevance - markedly better at "is THIS chunk really the answer
to THIS question", which is exactly the top-k precision that decides answer
quality.

The pattern: retrieve wide and cheap (hybrid, ~40 candidates), then rerank
narrow and expensive (cross-encoder -> best 6-8). Standard two-stage retrieval.

Design rule (same as the BM25 work): NEVER a hard dependency, NEVER a forced
API key. Three backends, chosen by what's configured:
  1. RERANK_BACKEND=cohere + COHERE_API_KEY  -> Cohere Rerank (one API call)
  2. RERANK_BACKEND=local (or a key-free default) -> a local cross-encoder
     (sentence-transformers CrossEncoder, e.g. BAAI/bge-reranker-base)
  3. nothing available / any failure -> identity (keep the fused order)
So reranking transparently upgrades results when configured and silently
no-ops when not - the tutor always gets an answer.
"""

from __future__ import annotations

import os

# module-level cache so a local model loads once per process, not per query
_LOCAL_MODEL = None
_LOCAL_TRIED = False
DEFAULT_LOCAL_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base")


def available() -> str | None:
    """Which backend WOULD be used, without doing the work. For diagnostics."""
    backend = os.environ.get("RERANK_BACKEND", "").lower()
    if backend == "cohere" and os.environ.get("COHERE_API_KEY"):
        return "cohere"
    if backend == "local":
        return "local"
    if backend in ("", "auto"):
        # auto: prefer cohere if a key is present, else try local, else none
        if os.environ.get("COHERE_API_KEY"):
            return "cohere"
        return "local"  # may still fall back to identity if not installed
    return None


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """
    Reorder `candidates` (each a chunk dict with a 'text' field) by
    cross-encoder relevance to `query`; return the best `top_k`. On any
    failure or when no backend is available, return the input order truncated
    to top_k (the RRF order is a perfectly good fallback).

    Adds 'rerank_score' to each returned chunk when a reranker actually ran,
    so callers/telemetry can see it took effect.
    """
    if not candidates:
        return []
    backend = available()
    try:
        if backend == "cohere":
            return _rerank_cohere(query, candidates, top_k)
        if backend == "local":
            return _rerank_local(query, candidates, top_k)
    except Exception:
        # a reranker failing must never break Q&A - fall through to identity
        pass
    return candidates[:top_k]


def _rerank_cohere(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    import cohere
    client = cohere.Client(os.environ["COHERE_API_KEY"])
    docs = [c["text"] for c in candidates]
    model = os.environ.get("COHERE_RERANK_MODEL", "rerank-english-v3.0")
    resp = client.rerank(model=model, query=query, documents=docs,
                         top_n=min(top_k, len(docs)))
    out = []
    for r in resp.results:
        c = dict(candidates[r.index])
        c["rerank_score"] = round(float(r.relevance_score), 5)
        out.append(c)
    return out


def _rerank_local(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    global _LOCAL_MODEL, _LOCAL_TRIED
    if _LOCAL_MODEL is None:
        if _LOCAL_TRIED:                 # already failed once - don't retry
            return candidates[:top_k]
        _LOCAL_TRIED = True
        from sentence_transformers import CrossEncoder  # optional dep
        _LOCAL_MODEL = CrossEncoder(DEFAULT_LOCAL_MODEL)

    pairs = [(query, c["text"]) for c in candidates]
    scores = _LOCAL_MODEL.predict(pairs)
    order = sorted(range(len(candidates)),
                   key=lambda i: float(scores[i]), reverse=True)
    out = []
    for i in order[:top_k]:
        c = dict(candidates[i])
        c["rerank_score"] = round(float(scores[i]), 5)
        out.append(c)
    return out
