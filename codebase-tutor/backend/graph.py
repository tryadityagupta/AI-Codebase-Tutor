"""
graph.py - graph-aware retrieval expansion.

This is the payoff for building the AST facts engine. Naive code-RAG can't do
this because it never computed a call graph; you did (analyze.py), so retrieval
can reason about STRUCTURE, not just text similarity.

The idea: hybrid+rerank finds the chunks that best MATCH the question. But the
answer to "what breaks if I change X" isn't the chunk that mentions X - it's
X's CALLERS (the blast radius) and CALLEES (what it leans on). Those edges are
already in facts.json. After retrieval, we take the symbols among the hits and
pull in their graph neighbors as extra, clearly-labeled evidence.

Everything here is a pure lookup over data we already have - no embeddings, no
API key, no re-indexing.
"""

from __future__ import annotations

from collections import defaultdict


def build_symbol_graph(facts: dict) -> dict:
    """
    From facts, build:
      symbols: "path::name" -> {ref, path, name, lines, kind}
      callers: "path::name" -> [caller keys]   (who calls this)
      callees: "path::name" -> [callee keys]   (what this calls)
    A function's `calls` are bare names; we resolve each to a defining symbol,
    preferring a definition in the SAME file, then any file (conservative - we
    never invent an edge we can't resolve).
    """
    symbols: dict[str, dict] = {}
    # name -> list of keys defining it (for resolution)
    by_name: dict[str, list[str]] = defaultdict(list)
    # every callable: top-level functions AND class methods
    raw: list[tuple[str, dict]] = []

    for mod in facts["modules"]:
        path = mod["path"]
        for fn in mod.get("functions", []):
            raw.append((path, fn))
        for cls in mod.get("classes", []):
            for meth in cls.get("methods", []):
                raw.append((path, meth))

    for path, fn in raw:
        key = f"{path}::{fn['name']}"
        a, b = fn["lines"]
        symbols[key] = {"ref": f"{path}:{a}-{b}", "path": path,
                        "name": fn["name"], "lines": fn["lines"]}
        by_name[fn["name"]].append(key)

    def resolve(name: str, from_path: str) -> str | None:
        keys = by_name.get(name)
        if not keys:
            return None
        same = [k for k in keys if k.startswith(from_path + "::")]
        if same:
            return same[0]
        return keys[0] if len(keys) == 1 else None  # ambiguous -> skip

    callers: dict[str, list[str]] = defaultdict(list)
    callees: dict[str, list[str]] = defaultdict(list)
    for path, fn in raw:
        src = f"{path}::{fn['name']}"
        for called in fn.get("calls", []):
            dst = resolve(called, path)
            if dst and dst != src:
                callees[src].append(dst)
                callers[dst].append(src)

    # dedupe while preserving order
    def dedup(d): return {k: list(dict.fromkeys(v)) for k, v in d.items()}
    return {"symbols": symbols, "callers": dedup(callers),
            "callees": dedup(callees)}


def _ref_to_key(ref: str, graph: dict) -> str | None:
    """A retrieval hit's ref is 'path:a-b'. Find the symbol whose ref matches."""
    for key, sym in graph["symbols"].items():
        if sym["ref"] == ref:
            return key
    return None


def expand(hits: list[dict], graph: dict, chunk_by_ref: dict,
           max_expansions: int = 6, per_symbol: int = 3) -> list[dict]:
    """
    Given retrieval hits (each a chunk dict with a 'ref'), append graph
    neighbors (callers + callees) as extra evidence, bounded by budget.

    Each added chunk carries:
      - "via": human-readable reason, e.g. "caller of chat" / "calls chat"
      - "relation": "caller" | "callee"
      - "score": inherited but discounted, so neighbors rank BELOW direct hits
    Chunks already present in `hits` are never duplicated.
    """
    present = {h["ref"] for h in hits}
    added: list[dict] = []
    seen = set(present)

    for h in hits:
        if len(added) >= max_expansions:
            break
        key = _ref_to_key(h.get("ref", ""), graph)
        if not key:
            continue

        neighbors = ([(k, "caller") for k in graph["callers"].get(key, [])] +
                     [(k, "callee") for k in graph["callees"].get(key, [])])
        this_symbol = graph["symbols"][key]["name"]
        taken = 0
        for nkey, relation in neighbors:
            if taken >= per_symbol or len(added) >= max_expansions:
                break
            nsym = graph["symbols"].get(nkey)
            if not nsym:
                continue
            nref = nsym["ref"]
            if nref in seen:
                continue
            chunk = chunk_by_ref.get(nref)
            if not chunk:
                continue
            via = (f"calls {this_symbol}" if relation == "caller"
                   else f"called by {this_symbol}")
            # relationship phrased from the NEIGHBOR's perspective for the label
            label = (f"{nsym['name']} — {'caller of' if relation == 'caller' else 'called by'} "
                     f"{this_symbol}")
            added.append({**chunk,
                          "via": label,
                          "relation": relation,
                          "score": round(h.get("score", 0.0) * 0.5, 5)})
            seen.add(nref)
            taken += 1

    return hits + added
