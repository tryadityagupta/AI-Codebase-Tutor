"""
tutor.py - the senior engineer persona. Every feature here is one carefully
prompted LLM call over the FACTS produced by analyze.py / ingest.py.

The single most important rule, repeated in every prompt: ground every claim
in evidence and cite it - [file.py:10-40] for code, [commit abc1234] for
history - and say "the history doesn't show why" instead of inventing reasons.
An onboarding tool that hallucinates architecture is worse than no tool.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_MODEL = os.environ.get("TUTOR_MODEL", "gpt-4o-mini")
# Long-document synthesis (walkthrough, evolution) benefits from a stronger
# model; Q&A over retrieved evidence usually doesn't. Override independently,
# e.g. TUTOR_MODEL_DOCS=gpt-5.4-mini
DOCS_MODEL = os.environ.get("TUTOR_MODEL_DOCS", DEFAULT_MODEL)

BASE_SYSTEM = """You are a senior engineer running an onboarding session for a \
new teammate. Explain in plain English, short sentences, no buzzwords. Use \
analogies where they genuinely help. You are given VERIFIED FACTS extracted \
from the repository (AST analysis, git history, real code). Rules:
1. Every claim must be supported by the facts given. Cite evidence inline: \
[path.py:12-40] for code, [commit abc1234] for history.
2. If the facts don't answer something, say so plainly. Never invent \
motivations, dates, or design intent.
3. Distinguish clearly between "the code shows X" (fact) and "this is likely \
because Y" (inference - label it as inference).
4. Write for a mid-level engineer seeing this repo for the first time."""


def _llm(user: str, system: str = BASE_SYSTEM, model: str = DEFAULT_MODEL) -> str:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY not set. The analyze/video-script steps run "
            "offline; walkthrough/history/ask need a key.")
    from openai import OpenAI
    resp = OpenAI().chat.completions.create(
        model=model, temperature=0.3,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content


def _facts_digest(facts: dict) -> str:
    """Compact, LLM-friendly view of the facts (keeps tokens under control)."""
    slim = {
        "repo": facts["repo"],
        "stats": facts["stats"],
        "entry_points": facts["entry_points"],
        "api_routes": facts["api_routes"],
        "external_dependencies": facts["external_dependencies"],
        "dependency_graph": facts["dependency_graph"],
        "modules": [{
            "path": m["path"],
            "docstring": (m.get("docstring") or "")[:500],
            "functions": [{"name": f["name"], "args": f["args"],
                           "lines": f["lines"],
                           "doc": (f.get("docstring") or "")[:200],
                           "calls": f["calls"][:12]}
                          for f in m["functions"]],
            "classes": [{"name": c["name"], "lines": c["lines"],
                         "doc": (c.get("docstring") or "")[:200],
                         "methods": [mm["name"] for mm in c["methods"]]}
                        for c in m["classes"]],
        } for m in facts["modules"]],
    }
    return json.dumps(slim, indent=1)


def _history_digest(history: dict, max_commits: int = 60) -> str:
    rows = []
    for c in history.get("commits", [])[:max_commits]:
        rows.append({
            "sha": c["short"], "date": c["date"][:10], "subject": c["subject"],
            "body": c["body"][:400],
            "files": [f"{f['path']} (+{f['added']}/-{f['deleted']})"
                      for f in c["files"][:15]],
            "diff_excerpt": c.get("diff", "")[:3000],
        })
    return json.dumps(rows, indent=1)


# ---------------------------------------------------------------------------
# Feature 1+2: architecture walkthrough & code understanding
# ---------------------------------------------------------------------------

def generate_walkthrough(facts: dict, history: dict) -> str:
    prompt = f"""Write ONBOARDING.md for this repository: a complete architecture
walkthrough a new engineer reads on day one. Structure:

1. What this system is (2-3 sentences, from README + code, not marketing)
2. Architecture at a glance - a Mermaid `graph LR` diagram built ONLY from the
   dependency_graph and entry_points facts below, then one paragraph per major
   module: its single responsibility and why it is separate
3. How data flows - trace one real request end to end (pick the most central
   API route), naming the actual functions in order with [file:lines] citations
4. The API surface - table of routes from the facts
5. External dependencies and what each is for
6. Where the critical business logic lives - the 3-5 functions a newcomer must
   read first, with [file:lines] citations and one line on why each matters
7. Common pitfalls - ONLY ones visible in code/comments (e.g. TODOs, hardcoded
   values, train/serve consistency notes). Cite them.

VERIFIED FACTS:
{_facts_digest(facts)}

README (may be incomplete - trust code over docs when they disagree):
{facts.get('readme') or '(no README)'}

RECENT HISTORY (for context only):
{_history_digest(history, 15)}"""
    return _llm(prompt, model=DOCS_MODEL)


def explain_file(facts: dict, files: list, path: str) -> str:
    rf = next((f for f in files if f.path == path), None)
    if rf is None:
        return f"No file named {path} in this repo."
    prompt = f"""Explain this file to a newcomer: overall job, then each
function/class in reading order (plain English, one short paragraph each,
cite [lines]). End with: how this file connects to the rest of the system,
using the dependency graph.

FILE {path}:
```
{rf.content[:12000]}
```
DEPENDENCY GRAPH: {json.dumps(facts['dependency_graph'])}"""
    return _llm(prompt)


def trace_execution(facts: dict, files: list, entry: str) -> str:
    code = {f.path: f.content[:8000] for f in files
            if f.language == "python"}
    prompt = f"""Trace execution starting at: {entry}.
Walk step by step from entry to final output: which function runs, what it
receives, what it returns, which function it calls next. Cite [file:lines]
at every hop. If a hop leaves the repo (network, DB, model inference), say so
explicitly. Finish with a compact call-chain summary line.

FACTS: {_facts_digest(facts)}

SOURCE FILES: {json.dumps(code)[:40000]}"""
    return _llm(prompt)


# ---------------------------------------------------------------------------
# Feature 3: historical context (git archaeology)
# ---------------------------------------------------------------------------

def generate_evolution(facts: dict, history: dict, github_meta: dict | None = None) -> str:
    meta = ""
    if github_meta and (github_meta["issues"] or github_meta["pulls"]):
        meta = f"\nISSUES/PRS:\n{json.dumps(github_meta, indent=1)[:8000]}"
    prompt = f"""Write EVOLUTION.md - the story of how this codebase became what
it is, reconstructed from real git history. For each meaningful era/commit:

- WHAT changed (from the diff and file stats - be concrete)
- WHY it changed (from commit messages, code comments in diffs, issue/PR text;
  if the evidence doesn't say why, write "history doesn't record why" and, if
  reasonable, add a clearly-labeled inference)
- The TRADE-OFF the change implies (e.g. accuracy vs cost, speed vs simplicity)
- Cite every claim: [commit abc1234], [file.py].

End with two short sections:
"Architecture then vs now" - how the module structure shifted over time.
"What this history teaches a newcomer" - 3 durable lessons from the evolution.

COMMITS (oldest first, with diff excerpts for the biggest ones):
{_history_digest(history)}
{meta}
CURRENT STRUCTURE (for the then-vs-now comparison):
{json.dumps([m['path'] for m in facts['modules']])}"""
    return _llm(prompt, model=DOCS_MODEL)


# ---------------------------------------------------------------------------
# System-story diagram: LLM supplies the SEMANTICS as strict JSON,
# diagrams.render_story() supplies the SYNTAX. The model never writes Mermaid.
# ---------------------------------------------------------------------------

def _key_sources(facts: dict, files: list, max_files: int = 6,
                 cap: int = 6000) -> str:
    """Full text of the most structurally important files - entry points
    first, then modules ranked by how connected they are."""
    degree: dict[str, int] = {}
    for e in facts["dependency_graph"]:
        degree[e["from"]] = degree.get(e["from"], 0) + 1
        degree[e["to"]] = degree.get(e["to"], 0) + 1
    entries = [ep["path"] for ep in facts["entry_points"]]
    ranked = sorted((m["path"] for m in facts["modules"]),
                    key=lambda p: (p not in entries, -degree.get(p, 0)))
    by_path = {f.path: f for f in files}
    parts = []
    for p in ranked[:max_files]:
        rf = by_path.get(p)
        if rf:
            parts.append(f"===== {p} =====\n{rf.content[:cap]}")
    return "\n\n".join(parts)


def generate_story_diagram(facts: dict, files: list) -> dict:
    """
    Returns a diagram spec:
      {"title": str,
       "lanes": [{"name": str,
                  "steps": [{"id","label","detail","kind","anchor"}]}],
       "edges": [{"from","to","label"}]}
    kinds: actor | process | store | external | model
    """
    prompt = f"""You are a senior AI/systems architect. Read this repository's
actual code and produce its END-TO-END SYSTEM STORY as a diagram spec: how
data enters, what happens to it step by step, where it is stored, which
external services or models are called, and what comes out. A newcomer should
understand the whole product from this one diagram.

Rules:
- Separate lanes for distinct phases, e.g. an offline/build-time pipeline
  (ingestion, chunking, embedding, indexing, training) vs the runtime
  request path. Only include lanes the code actually has.
- 6 to 14 steps total. Every step must correspond to something real in the
  code below; put the file (and function if clear) in "anchor".
- "label" <= 5 words (the story beat), "detail" <= 8 words (the concrete
  tech: library, model name, parameters like k=3 or 500/50).
- "kind": "actor" (human/client), "process" (code step), "store" (DB/index/
  files), "external" (third-party API), "model" (ML model or LLM call).
- ids: unique lowercase snake_case. Edges connect declared ids only;
  cross-lane edges are allowed and expected (e.g. index -> retrieval).
- Return ONLY the JSON object. No markdown, no commentary.

{{"title": str, "lanes": [{{"name": str, "steps": [{{"id": str, "label": str,
"detail": str, "kind": str, "anchor": str}}]}}], "edges": [{{"from": str,
"to": str, "label": str}}]}}

README (context):
{(facts.get('readme') or '(none)')[:3000]}

STRUCTURE:
{_structure_digest(facts)}

SOURCE FILES:
{_key_sources(facts, files)}"""
    raw = _llm(prompt, system="You are a precise systems architect. "
                              "Output strict JSON only.",
               model=DOCS_MODEL)
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    spec = json.loads(raw)
    steps = [st for lane in spec.get("lanes", [])
             for st in lane.get("steps", [])]
    if not (3 <= len(steps) <= 20) or not all(
            st.get("id") and st.get("label") for st in steps):
        raise ValueError("story spec failed validation")
    return spec

# ---------------------------------------------------------------------------
# Project-level understanding (the "whole product" view, not just files)
# ---------------------------------------------------------------------------


def _structure_digest(facts: dict) -> str:
    """One-screen orientation map, included with every answer so the tutor
    always sees the whole project, not just the retrieved chunks."""
    s = facts["stats"]
    rows = [f"{facts['repo']} — {s['code_files']} code files, "
            f"{s['total_lines']:,} lines; deps: "
            f"{', '.join(facts['external_dependencies'][:12]) or 'none'}"]
    for m in facts["modules"][:20]:
        fns = ", ".join(f["name"] for f in m["functions"][:8])
        rows.append(f"- {m['path']}: {fns or '(top-level script)'}")
    routes = "; ".join(f"{r['method']} {r['path']}"
                       for r in facts["api_routes"][:8])
    if routes:
        rows.append("API routes: " + routes)
    return "\n".join(rows)


def generate_project_brief(facts: dict, history: dict) -> str:
    """A ~200-word brief: what this project IS, its purpose, stack, flow,
    and the gaps a senior engineer would flag. Generated once per session,
    cached, and injected into every answer - this is what lets the tutor
    reason about the product, not just the files."""
    prompt = f"""Write a "project brief" (170-230 words, plain prose) for the
repository `{facts['repo']}`:
1. What it is and the problem it solves (its purpose/motive).
2. Tech stack and the key design choices actually visible in the code.
3. The main data/request flow, end to end, in two sentences - include
   offline/build-time phases (ingestion, indexing, training) if present.
4. Strengths, and the 2-3 gaps or improvement areas a senior engineer would
   flag first (be specific to THIS project, not generic).
Ground everything in the material below; do not invent features.

README:
{(facts.get('readme') or '(none)')[:4000]}

STRUCTURE:
{_structure_digest(facts)}

RECENT HISTORY (subjects only):
{json.dumps([c['subject'] for c in history.get('commits', [])[-15:]])}"""
    return _llm(prompt, system="You are a senior AI engineer writing crisp "
                               "internal project briefs. Prose only.")


def _expand_queries(question: str) -> list[str]:
    """
    Multi-query retrieval. A 5-part question embedded as ONE vector retrieves
    mush - no single chunk matches "chat() AND text splitters AND Cohere AND
    400MB AND torch". Split it into focused queries, search each, merge.
    Falls back to the raw question if the split isn't possible or needed.
    """
    if len(question) < 90 and question.count("?") <= 1:
        return [question]
    if not os.environ.get("OPENAI_API_KEY"):
        return [question]
    try:
        raw = _llm(
            "Rewrite the user's message into 2-4 short search queries, one "
            "per distinct sub-question, for retrieval over a codebase index "
            "(code, docs, commits). Return ONLY a JSON array of strings.\n\n"
            f"Message: {question}",
            system="You split questions into retrieval queries. Output JSON only.")
        raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        qs = [q.strip() for q in json.loads(raw)
              if isinstance(q, str) and q.strip()][:4]
        return qs or [question]
    except Exception:
        return [question]


def _gather(question: str, out_dir: Path, k: int = 6):
    """
    Multi-query retrieval -> (evidence text, deduped source list).
    After the best hits are chosen, expand along the AST call graph: pull in
    each hit-symbol's callers and callees as extra, clearly-labeled evidence,
    so "what breaks if I change X" sees X's blast radius, not just chunks that
    mention X. Graph expansion is pure lookup over facts we already have and
    degrades to a no-op if anything is missing.
    """
    from .knowledge import search
    hits, seen = [], set()
    for q in _expand_queries(question):
        for h in search(q, out_dir, k=k):
            if h["ref"] not in seen:
                seen.add(h["ref"])
                hits.append(h)
    hits = sorted(hits, key=lambda h: h["score"], reverse=True)[:10]

    # --- graph-aware expansion (uses facts.json + chunk store on disk) ---
    try:
        import json
        from . import graph as _g
        from .store import ChunkStore
        facts = json.loads(
            (out_dir / "facts.json").read_text(encoding="utf-8"))
        chunk_by_ref = {c["ref"]: c for c in ChunkStore(out_dir).all_chunks()}
        sym_graph = _g.build_symbol_graph(facts)
        hits = _g.expand(hits, sym_graph, chunk_by_ref)
    except Exception:
        pass  # any failure -> plain retrieval, no crash

    def _line(h):
        tag = f" ({h['via']})" if h.get("via") else ""
        return (f"[{h['ref']}] ({h['type']}){tag} {h['title']}\n"
                f"{h['text'][:1800]}")
    evidence = "\n\n".join(_line(h) for h in hits)

    sources, seen2 = [], set()
    for h in hits:
        if h["ref"] in seen2:
            continue
        seen2.add(h["ref"])
        src = {"ref": h["ref"], "type": h["type"],
               "repo": h.get("repo"), "score": round(h.get("score", 0.0), 3)}
        if h.get("via"):
            src["via"] = h["via"]          # surfaced on the UI chip
            src["relation"] = h.get("relation")
        sources.append(src)
    return evidence, sources


def _answer_prompt(question: str, repo: str | None,
                   history: list[dict] | None, brief: str | None,
                   structure: str | None, evidence: str) -> str:
    convo = "\n".join(
        f"{'Teammate' if m.get('role') == 'user' else 'You (earlier answer)'}: "
        f"{str(m.get('content', ''))[:500]}"
        for m in (history or [])[-6:])
    scope = f"`{repo}`" if repo else "this repository"
    return f"""You are a senior AI engineer and technical mentor who owns
{scope} and is walking a teammate through it. You know the product, not just
the files.

PROJECT BRIEF (what this system is - hold it in mind for every answer):
{brief or "(no brief available - reason from the structure and evidence)"}

REPO STRUCTURE (orientation map):
{structure or "(unavailable)"}

CONVERSATION SO FAR (only for resolving references like "these", "it",
"you said" - these are NOT questions to answer and NOT evidence):
{convo or "(start of conversation)"}

CURRENT MESSAGE - answer this, and ONLY this:
"{question}"

HOW TO ANSWER:
1. Repository facts (what THIS code/history does) come only from the
   EVIDENCE, cited [ref]. Never invent repo facts.
2. The documented behavior of libraries and APIs the code uses IS your
   expertise - use it. When the code calls a well-known API, state what that
   call actually does and pair it with the citation of where the repo uses
   it. Examples of expertise, not invention: an `a`-prefixed LangChain
   method is the async variant of the sync one; LangChain's FAISS wrapper
   defaults to L2 distance unless overridden. Treating standard library
   semantics as unknowable is a failure, not rigor.
3. General concepts ("what is X?") get a proper explanation prefixed
   "Background:", no citations on that part; connect it to this repo with a
   citation where the evidence allows.
4. Advisory questions ("can we add X?", "what would you improve?", "is this
   good practice?") demand your actual engineering opinion: concrete,
   opinionated recommendations naming specific techniques and libraries,
   exactly where in THIS repo each would land [cite the insertion point],
   and the trade-offs. Draw on best practice for this kind of system - for
   an LLM/RAG system that means retrieval quality (hybrid search, reranking),
   evaluation (golden Q&A sets, RAGAS), observability, cost/latency; for
   other systems, whatever fits. "The evidence doesn't specify" is never an
   acceptable reply to a request for advice or opinion.

Form: one focused answer for a single question - no numbered list unless the
CURRENT message itself contains multiple questions. Do not re-answer earlier
questions. If asked about a pipeline or architecture, tell it end to end -
offline/build-time phases AND the runtime path - and keep core stages
distinct from delivery details like streaming or caching. If the teammate
references an earlier claim, re-verify it against the EVIDENCE before
repeating it.

Some evidence items are tagged with a call-graph relationship, e.g.
"(foo — caller of bar)" means foo is a function that CALLS bar. Use these to
reason about structure: for "what breaks if I change X" or "what depends on
X", the callers ARE the blast radius - name them and cite them. Don't treat a
caller/callee chunk as the definition of X; it's the neighborhood around X.

EVIDENCE (from this repository):
{evidence}"""


def _llm_stream(user: str, system: str = BASE_SYSTEM,
                model: str = DEFAULT_MODEL):
    """Yields answer text deltas as the model generates them."""
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY not set. The analyze/video-script steps run "
            "offline; walkthrough/history/ask need a key.")
    from openai import OpenAI
    stream = OpenAI().chat.completions.create(
        model=model, temperature=0.3, stream=True,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def answer_question(question: str, out_dir: Path, k: int = 6,
                    repo: str | None = None,
                    history: list[dict] | None = None,
                    brief: str | None = None,
                    structure: str | None = None) -> dict:
    """Blocking variant (CLI and programmatic use)."""
    evidence, sources = _gather(question, out_dir, k)
    prompt = _answer_prompt(question, repo, history, brief, structure,
                            evidence)
    return {"answer": _llm(prompt), "sources": sources}


def stream_answer(question: str, out_dir: Path, k: int = 6,
                  repo: str | None = None,
                  history: list[dict] | None = None,
                  brief: str | None = None,
                  structure: str | None = None,
                  repo_path: "Path | None" = None,
                  use_agent: bool | None = None):
    """
    Streaming Q&A. Two modes:
      - AGENT (default when a key is present): a multi-step investigation loop
        that calls tools (search, read_file, who_calls, git_show, …), emitting
        "step" events as it works, then a cited answer.
      - ONE-SHOT (fallback): retrieve once, answer. Used when the agent is
        disabled (AGENT_MODE=off) or unavailable.
    Both yield the same downstream event types (sources/delta/done), so the API
    and UI are identical either way.
    """
    if use_agent is None:
        use_agent = os.environ.get("AGENT_MODE", "on").lower() not in (
            "off", "0", "false")

    if use_agent:
        try:
            from . import agent
            if agent.agent_available():
                yield from agent.stream_agent(
                    question, out_dir, repo=repo, history=history,
                    brief=brief, structure=structure, repo_path=repo_path)
                return
        except Exception:
            # any agent failure -> fall through to the reliable one-shot path
            pass

    # one-shot fallback
    evidence, sources = _gather(question, out_dir, k)
    yield {"type": "sources", "sources": sources}
    prompt = _answer_prompt(question, repo, history, brief, structure,
                            evidence)
    for delta in _llm_stream(prompt):
        yield {"type": "delta", "text": delta}
    yield {"type": "done"}
