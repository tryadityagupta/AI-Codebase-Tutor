"""
agent_tools.py - the tools the agentic loop can call.

Each tool is a thin, SAFE wrapper over capabilities we already built (hybrid
search, the call graph, git). They take simple JSON-able args and return short
strings the model reads back. Nothing here calls an LLM - these are the agent's
"hands", not its "brain".

Design rules:
  - every tool returns a STRING (what the model sees next turn)
  - every tool is read-only and bounded (truncate big outputs)
  - a tool that can't answer says so plainly instead of raising, so one bad
    call never kills the loop
"""

from __future__ import annotations

import json
import pickle
import subprocess
from pathlib import Path

_MAX_TOOL_CHARS = 6000


# ---------------------------------------------------------------------------
# loading session artifacts (facts, chunks, graph) - cached per run
# ---------------------------------------------------------------------------

class ToolContext:
    """Holds the per-question session state the tools operate over."""

    def __init__(self, out_dir: Path, repo_path: Path | None = None):
        self.out_dir = out_dir
        self.repo_path = repo_path  # local clone, for git tools; may be None
        self._facts = None
        self._chunks = None
        self._chunk_by_ref = None
        self._graph = None

    @property
    def facts(self):
        if self._facts is None:
            self._facts = json.loads(
                (self.out_dir / "facts.json").read_text(encoding="utf-8"))
        return self._facts

    @property
    def _store(self):
        from .store import ChunkStore
        if not hasattr(self, "_store_obj"):
            self._store_obj = ChunkStore(self.out_dir)
        return self._store_obj

    @property
    def chunks(self):
        if self._chunks is None:
            self._chunks = self._store.all_chunks()
            self._chunk_by_ref = {c["ref"]: c for c in self._chunks}
        return self._chunks

    @property
    def chunk_by_ref(self):
        if self._chunk_by_ref is None:
            _ = self.chunks
        return self._chunk_by_ref

    @property
    def graph(self):
        if self._graph is None:
            from . import graph as g
            self._graph = g.build_symbol_graph(self.facts)
        return self._graph


def _clip(s: str) -> str:
    return s if len(s) <= _MAX_TOOL_CHARS else s[:_MAX_TOOL_CHARS] + "\n…[truncated]"


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------

def tool_search(ctx: ToolContext, query: str, k: int = 6) -> str:
    """Hybrid+rerank+graph retrieval. Returns ranked snippets with refs."""
    from .knowledge import search
    hits = search(query, ctx.out_dir, k=k)
    if not hits:
        return "No results."
    out = []
    for h in hits:
        via = f" (via {h['via']})" if h.get("via") else ""
        out.append(f"[{h['ref']}] ({h['type']}){via}\n{h['text'][:900]}")
    return _clip("\n\n".join(out))


def tool_read_file(ctx: ToolContext, path: str) -> str:
    """Whole-file read - restores context a single symbol chunk loses."""
    rf = ctx.chunk_by_ref
    # find any chunk from this file to recover full content, else read disk
    for c in ctx.chunks:
        if c["ref"].split(":")[0] == path and c.get("type") == "code":
            # chunks are per-symbol; reassemble from repo clone if we have it
            break
    if ctx.repo_path and (ctx.repo_path / path).exists():
        try:
            return _clip((ctx.repo_path / path).read_text(
                encoding="utf-8", errors="replace"))
        except OSError:
            pass
    # fallback: concatenate this file's chunks
    parts = [c["text"] for c in ctx.chunks if c["ref"].split(":")[0] == path]
    if not parts:
        return f"No file '{path}' found in this repo."
    return _clip("\n".join(parts))


def tool_read_symbol(ctx: ToolContext, path: str, name: str) -> str:
    """One function/class by name, with its exact source."""
    key = f"{path}::{name}"
    sym = ctx.graph["symbols"].get(key)
    if not sym:
        # try any file defining that name
        matches = [k for k in ctx.graph["symbols"] if k.endswith(f"::{name}")]
        if not matches:
            return f"No symbol named '{name}' found."
        sym = ctx.graph["symbols"][matches[0]]
    chunk = ctx.chunk_by_ref.get(sym["ref"])
    body = chunk["text"] if chunk else "(source not in index)"
    return _clip(f"[{sym['ref']}] {sym['name']}\n{body}")


def tool_who_calls(ctx: ToolContext, name: str) -> str:
    """Callers of a symbol - the blast radius of changing it."""
    g = ctx.graph
    keys = [k for k in g["symbols"] if k.endswith(f"::{name}")]
    if not keys:
        return f"No symbol '{name}'."
    lines = []
    for key in keys:
        callers = g["callers"].get(key, [])
        if callers:
            lines.append(f"{key.split('::')[-1]} ({key.split('::')[0]}) is "
                         f"called by: " +
                         ", ".join(f"{c.split('::')[-1]} [{c.split('::')[0]}]"
                                   for c in callers))
        else:
            lines.append(f"{key.split('::')[-1]} has no callers in this repo "
                         f"(entry point, or called dynamically/externally).")
    return "\n".join(lines)


def tool_what_it_calls(ctx: ToolContext, name: str) -> str:
    """Callees of a symbol - what it depends on."""
    g = ctx.graph
    keys = [k for k in g["symbols"] if k.endswith(f"::{name}")]
    if not keys:
        return f"No symbol '{name}'."
    lines = []
    for key in keys:
        callees = g["callees"].get(key, [])
        if callees:
            lines.append(f"{key.split('::')[-1]} calls: " +
                         ", ".join(f"{c.split('::')[-1]} [{c.split('::')[0]}]"
                                   for c in callees))
        else:
            lines.append(f"{key.split('::')[-1]} calls no other repo-local "
                         f"functions.")
    return "\n".join(lines)


def _git(ctx: ToolContext, *args: str) -> str | None:
    if not ctx.repo_path:
        return None
    res = subprocess.run(["git", "-C", str(ctx.repo_path), *args],
                         capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    return res.stdout or ""


def tool_git_show(ctx: ToolContext, sha: str) -> str:
    """The diff + message for ONE specific commit (any commit, not just top-N)."""
    out = _git(ctx, "show", sha, "--patch", "--unified=1", "--no-color",
               "--stat")
    if out is None:
        return ("Git history isn't available in this session (repo was "
                "uploaded as a zip without .git, or clone is gone).")
    return _clip(out) if out.strip() else f"No commit '{sha}' found."


def tool_git_log(ctx: ToolContext, path: str = "", n: int = 15) -> str:
    """Recent commits, optionally for one file - reconstructs its evolution."""
    args = ["log", f"-{n}", "--oneline", "--no-color"]
    if path:
        args += ["--", path]
    out = _git(ctx, *args)
    if out is None:
        return "Git history isn't available in this session."
    return _clip(out) if out.strip() else f"No history for '{path}'."


# registry: name -> (callable, json-schema for the model)
def build_registry() -> dict:
    return {
        "search": {
            "fn": tool_search,
            "schema": {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Hybrid semantic+lexical search over the "
                    "repo's code, docs, and commits. Best first move for most "
                    "questions. Returns ranked snippets with citations.",
                    "parameters": {"type": "object", "properties": {
                        "query": {"type": "string"}}, "required": ["query"]},
                }}},
        "read_file": {
            "fn": tool_read_file,
            "schema": {"type": "function", "function": {
                "name": "read_file",
                "description": "Read a whole source file by path. Use when you "
                "need full context around a function (imports, module setup).",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"}}, "required": ["path"]}}}},
        "read_symbol": {
            "fn": tool_read_symbol,
            "schema": {"type": "function", "function": {
                "name": "read_symbol",
                "description": "Read one function or class by file path and "
                "name, with its exact source lines.",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"}, "name": {"type": "string"}},
                    "required": ["path", "name"]}}}},
        "who_calls": {
            "fn": tool_who_calls,
            "schema": {"type": "function", "function": {
                "name": "who_calls",
                "description": "List the callers of a function (its blast "
                "radius). Use for 'what breaks if I change X'.",
                "parameters": {"type": "object", "properties": {
                    "name": {"type": "string"}}, "required": ["name"]}}}},
        "what_it_calls": {
            "fn": tool_what_it_calls,
            "schema": {"type": "function", "function": {
                "name": "what_it_calls",
                "description": "List what a function calls (its dependencies).",
                "parameters": {"type": "object", "properties": {
                    "name": {"type": "string"}}, "required": ["name"]}}}},
        "git_show": {
            "fn": tool_git_show,
            "schema": {"type": "function", "function": {
                "name": "git_show",
                "description": "Show the diff and message for one commit SHA. "
                "Use to learn WHY a specific change was made.",
                "parameters": {"type": "object", "properties": {
                    "sha": {"type": "string"}}, "required": ["sha"]}}}},
        "git_log": {
            "fn": tool_git_log,
            "schema": {"type": "function", "function": {
                "name": "git_log",
                "description": "Recent commits, optionally for one file, to "
                "reconstruct how it evolved.",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"}}, "required": []}}}},
    }
