"""
knowledge.py - the retrieval layer behind interactive Q&A.

Design decision worth remembering for interviews: we do NOT blindly split
code every N characters. Code has natural boundaries, so we chunk by SYMBOL:

  - one chunk per function / class (using the AST line ranges from analyze.py)
  - one chunk per doc section (split on markdown headings)
  - one chunk per commit (message + files touched + truncated diff)

Every chunk carries metadata (source type, file, lines, sha) so answers can
cite their evidence: [main.py:52-74] or [commit b1764f5].

Retrieval is HYBRID: two retrievers over the same chunks, fused with
Reciprocal Rank Fusion.
  - semantic: OpenAI embeddings in FAISS (inner product on normalized vectors
    = cosine). Finds concepts and paraphrases.
  - lexical: BM25 (rank_bm25, pure Python, no API key). Finds exact
    identifiers, error strings, and env var names that embeddings blur into
    mush - the classic failure of embedding-only code search.
A code-aware tokenizer splits camelCase/snake_case/dotted names into parts
AND keeps the originals, so `asimilarity_search` is findable however the query
phrases it. Either retriever can be absent and search still works (no key ->
lexical only; pre-hybrid index -> semantic only).
"""

from __future__ import annotations

import json
import os
import pickle
import re
from pathlib import Path

EMBED_MODEL = "text-embedding-3-small"
MAX_CHUNK_CHARS = 4000


# ---------------------------------------------------------------------------
# Chunk building (pure Python - runs without any API key)
# ---------------------------------------------------------------------------

def build_chunks(facts: dict, files: list, history: dict) -> list[dict]:
    chunks = []
    repo = facts.get("repo", "unknown")
    file_by_path = {f.path: f for f in files}

    # 1) Code, one chunk per symbol
    for mod in facts["modules"]:
        rf = file_by_path.get(mod["path"])
        if not rf:
            continue
        src_lines = rf.content.splitlines()
        symbols = mod["functions"] + mod["classes"]
        for sym in symbols:
            a, b = sym["lines"]
            body = "\n".join(src_lines[a - 1:b])[:MAX_CHUNK_CHARS]
            chunks.append({
                "type": "code",
                "ref": f"{mod['path']}:{a}-{b}",
                "title": f"{mod['path']} :: {sym['name']}",
                "text": body,
            })
        if not symbols:  # module with only top-level code
            chunks.append({"type": "code", "ref": mod["path"],
                           "title": mod["path"],
                           "text": rf.content[:MAX_CHUNK_CHARS]})

    # 2) Docs, split on headings
    for rf in files:
        if rf.kind != "doc":
            continue
        section, title = [], rf.path
        for line in rf.content.splitlines():
            if line.startswith("#") and section:
                chunks.append({"type": "doc", "ref": rf.path, "title": title,
                               "text": "\n".join(section)[:MAX_CHUNK_CHARS]})
                section, title = [line], f"{rf.path} :: {line.lstrip('# ')}"
            else:
                section.append(line)
        if section:
            chunks.append({"type": "doc", "ref": rf.path, "title": title,
                           "text": "\n".join(section)[:MAX_CHUNK_CHARS]})

    # 3) History, one chunk per commit
    for c in history.get("commits", []):
        text = (f"commit {c['short']} ({c['date']}) by {c['author']}\n"
                f"{c['subject']}\n{c['body']}\n"
                f"files: {', '.join(f['path'] for f in c['files'])}\n"
                + c.get("diff", "")[:2500])
        chunks.append({"type": "commit", "ref": f"commit {c['short']}",
                       "title": c["subject"], "text": text[:MAX_CHUNK_CHARS]})

    for c in chunks:
        c["repo"] = repo  # defense in depth against cross-repo answers
    return chunks


# ---------------------------------------------------------------------------
# Index build + hybrid search
#
# Two retrievers over the SAME chunks, fused with Reciprocal Rank Fusion:
#   - semantic (FAISS over OpenAI embeddings) - finds concepts, paraphrases
#   - lexical  (BM25, pure Python, no API key) - finds exact identifiers,
#     error strings, env var names that embeddings blur into mush
# Either half can be missing and search() still works:
#   no OPENAI_API_KEY -> lexical only;  old index w/o bm25 -> semantic only.
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _tokenize(text: str) -> list[str]:
    """
    Code-aware tokenizer for BM25. Splits identifiers into parts AND keeps the
    original, so `asimilarity_search` is findable whether the query says
    `asimilarity_search`, `asimilarity`, or `similarity search`. This split is
    the whole reason lexical retrieval catches rare literals that embeddings
    miss.
    """
    toks: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        low = raw.lower()
        toks.append(low)
        # snake_case -> parts
        parts = [p for p in raw.split("_") if p]
        for p in parts:
            pl = p.lower()
            if pl != low:
                toks.append(pl)
            # camelCase / PascalCase -> parts
            for sub in _CAMEL_RE.split(p):
                sl = sub.lower()
                if sl and sl != pl:
                    toks.append(sl)
    return toks


def _embed(texts: list[str]) -> "list[list[float]]":
    import os
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY not set - the Q&A index needs embeddings. "
            "Add your key to .env and reload the repo.")
    from openai import OpenAI
    client = OpenAI()
    out = []
    for i in range(0, len(texts), 100):  # API batch limit safety
        resp = client.embeddings.create(model=EMBED_MODEL,
                                        input=texts[i:i + 100])
        out += [d.embedding for d in resp.data]
    return out


def build_index(chunks: list[dict], out_dir: Path) -> None:
    """
    Build both indexes. The lexical (BM25) index is always built - it needs no
    API key. The semantic (FAISS) index is built only when embeddings are
    available; without a key we still get a working lexical-only search.
    """
    import os
    out_dir.mkdir(parents=True, exist_ok=True)

    # chunks -> SQLite store (lazy, indexed lookups instead of pickle-the-lot).
    # idx order here MUST match the order vectors are added to FAISS below.
    from .store import ChunkStore
    ChunkStore(out_dir).write_all(chunks)
    # BM25 searches title + text so a symbol's own name counts as a strong term
    tokenized = [_tokenize(f"{c.get('title', '')}\n{c['text']}")
                 for c in chunks]
    with open(out_dir / "bm25.pkl", "wb") as f:
        pickle.dump(tokenized, f)

    if not os.environ.get("OPENAI_API_KEY"):
        print(f"Indexed {len(chunks)} chunks (lexical/BM25 only - no API key) "
              f"-> {out_dir}/")
        return

    import faiss
    import numpy as np
    vecs = np.array(_embed([c["text"] for c in chunks]), dtype="float32")
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(out_dir / "code.faiss"))
    print(f"Indexed {len(chunks)} chunks (semantic + lexical) -> {out_dir}/")


def _semantic_ranked(query: str, out_dir: Path, depth: int) -> list[int]:
    """FAISS -> chunk indices, best first. [] if no index or no key."""
    import os
    if not (out_dir / "code.faiss").exists() or not os.environ.get("OPENAI_API_KEY"):
        return []
    import faiss
    import numpy as np
    index = faiss.read_index(str(out_dir / "code.faiss"))
    q = np.array(_embed([query]), dtype="float32")
    faiss.normalize_L2(q)
    _, ids = index.search(q, min(depth, index.ntotal))
    return [int(i) for i in ids[0] if i != -1]


def _lexical_ranked(query: str, out_dir: Path, depth: int) -> list[int]:
    """
    BM25 -> chunk indices, best first. Returns [] (a clean no-op) if the bm25
    index is missing (pre-hybrid index) OR the rank_bm25 package isn't
    installed. A missing OPTIONAL dependency must never break Q&A - semantic
    retrieval carries the query on its own, exactly like every other optional
    piece in this system.
    """
    bm = out_dir / "bm25.pkl"
    if not bm.exists():
        return []
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        return []  # lexical half unavailable -> semantic-only, no crash
    with open(bm, "rb") as f:
        tokenized = pickle.load(f)
    q_toks = _tokenize(query)
    if not q_toks:
        return []
    scores = BM25Okapi(tokenized).get_scores(q_toks)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    # keep only chunks that actually matched a query term (score > 0)
    return [i for i in ranked if scores[i] > 0][:depth]


def _rrf_fuse(rankings: list[list[int]], k_const: int = 60) -> list[tuple[int, float]]:
    """
    Reciprocal Rank Fusion: each list contributes 1/(k_const + rank) to every
    item it ranks. Rank-based, so the two retrievers' incomparable score scales
    (cosine vs BM25) never need normalizing - a robust, standard fusion.
    Returns (chunk_index, fused_score) pairs, best first.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k_const + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


def search(query: str, out_dir: Path, k: int = 6,
           candidate_depth: int = 40, rerank: bool = True) -> list[dict]:
    """
    Two-stage hybrid retrieval:
      1. RETRIEVE WIDE - semantic (FAISS) + lexical (BM25), fused with RRF into
         a deep candidate list (`candidate_depth`).
      2. RERANK NARROW - a cross-encoder reorders those candidates by true
         relevance to the query and we keep the top `k`. If no reranker backend
         is configured (or it fails), we simply keep the RRF top `k`.
    Return shape is unchanged (ref/type/title/text/repo + score), plus a
    `rerank_score` when a reranker actually ran, so callers stay the same.
    `rerank=False` forces the pure-RRF path (used by eval baselines).
    """
    from .store import ChunkStore
    store = ChunkStore(out_dir)

    sem = _semantic_ranked(query, out_dir, candidate_depth)
    lex = _lexical_ranked(query, out_dir, candidate_depth)
    fused = _rrf_fuse([sem, lex])

    if not fused:  # neither retriever produced anything usable
        fused = [(i, 0.0) for i in (sem or lex)]

    # fetch ONLY the retrieved chunks (a handful), never the whole repo -
    # this is the lazy lookup that makes large repos viable
    wanted = [i for i, _ in fused]
    got = store.by_indices(wanted)
    candidates = [{**got[i], "score": round(score, 5)}
                  for i, score in fused if i in got]

    if rerank and len(candidates) > k:
        from . import rerank as _rr
        return _rr.rerank(query, candidates, k)
    return candidates[:k]
