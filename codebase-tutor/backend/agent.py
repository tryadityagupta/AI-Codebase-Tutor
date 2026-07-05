"""
agent.py - the agentic investigation loop.

Instead of retrieving once and answering (the _gather path), the agent is given
tools and runs a loop: plan -> call a tool -> observe -> decide -> repeat, then
synthesize a cited answer. This is the shape that lets it FOLLOW A THREAD -
search, find a symbol, check who calls it, read the commit that changed it -
which one-shot retrieval structurally can't do.

Streaming: it yields the SAME event types as stream_answer, plus "step" events
(what the agent is doing) so the UI feels alive. Falls back to one-shot answer
when tool-calling isn't available.

Guardrails (all deliberate):
  - MAX_STEPS hard cap: the loop always terminates.
  - thrash guard: identical (tool,args) calls are answered from cache, not
    re-run, so the model can't spin.
  - final synthesis is forced once the budget is hit, using everything
    gathered - the agent never ends without answering.
  - every tool result that carries a citation is collected as a "source" so
    the UI still shows evidence chips.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "6"))
AGENT_MODEL = os.environ.get("AGENT_MODEL", os.environ.get("TUTOR_MODEL",
                                                           "gpt-4o-mini"))

# refs look like "backend/main.py:10-40" or "commit abc1234"
_REF_RE = re.compile(
    r"\[([^\]]+\.[a-z]+:\d+-\d+|commit [0-9a-f]{7,}|[^\]]+\.[a-z]+)\]")


def agent_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def _system_prompt(repo: str | None, brief: str | None,
                   structure: str | None) -> str:
    scope = f"`{repo}`" if repo else "this repository"
    return f"""You are a senior engineer investigating {scope} to answer a
teammate's question. You have TOOLS to look things up. Work like a real
engineer: form a hypothesis, use a tool, read the result, decide the next
move. Don't guess when you can check.

PROJECT BRIEF:
{brief or "(none - build understanding via tools)"}

REPO STRUCTURE:
{structure or "(use tools to explore)"}

How to work:
- Start by searching for what's relevant. Then go deeper: read the actual
  file or symbol, check who_calls for blast-radius questions, use git_show on
  a specific commit to learn WHY something changed.
- Prefer 2-4 focused tool calls over one broad one. You have a limited budget,
  so make each call count; stop calling tools once you can answer well.
- When you have enough, STOP calling tools and write the final answer.

Final answer rules:
- Cite repository facts using the EXACT [ref] a tool returned for that fact -
  copy it verbatim, e.g. a code ref like [backend/api.py:120-145] or a commit
  like [commit abc1234]. Never write a generic placeholder like
  "[file.py:10-40]"; never invent or guess a ref. If you don't have a real ref
  for a claim, state the claim without a bracket rather than fabricating one.
- Library/API behavior the code uses is your expertise - state it and pair it
  with where the repo uses it.
- For "what breaks if I change X", the callers ARE the answer - name them.
- Answer only the question asked; be concrete."""


def stream_agent(question: str, out_dir: Path, repo: str | None = None,
                 history: list[dict] | None = None, brief: str | None = None,
                 structure: str | None = None, repo_path: Path | None = None):
    """
    Run the investigation loop, yielding events:
      {"type":"step","tool":..,"args":..,"summary":..}  each tool call
      {"type":"sources","sources":[...]}                refs gathered so far
      {"type":"delta","text":..}                        final answer tokens
      {"type":"done"}
    Raises only on missing key (caller wraps as an error event).
    """
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set - the agent needs a key.")

    from openai import OpenAI
    from . import agent_tools as at

    client = OpenAI()
    ctx = at.ToolContext(out_dir, repo_path)
    registry = at.build_registry()
    # git tools are useless without a clone; drop them so the model isn't tempted
    if repo_path is None:
        registry = {n: t for n, t in registry.items()
                    if n not in ("git_show", "git_log")}
    tools = [t["schema"] for t in registry.values()]

    messages = [{"role": "system",
                 "content": _system_prompt(repo, brief, structure)}]
    # prior turns for follow-up context (kept short)
    for m in (history or [])[-4:]:
        role = "user" if m.get("role") == "user" else "assistant"
        messages.append(
            {"role": role, "content": str(m.get("content", ""))[:600]})
    messages.append({"role": "user", "content": question})

    collected_refs: dict[str, dict] = {}
    call_cache: dict[str, str] = {}

    # The set of refs we can VERIFY. A ref becomes a citation chip only if it
    # is real - either it was returned by a tool (trusted: it came from actual
    # retrieval/graph/git), or it points at a file path that truly exists in
    # this repo. Model-invented placeholders like "file.py:10-40" match
    # neither and are dropped, protecting the citation-trust guarantee.
    try:
        from .store import ChunkStore
        _store = ChunkStore(out_dir)
        real_chunk_refs = _store.refs()
        real_files = _store.file_paths()
    except Exception:
        real_chunk_refs, real_files = set(), set()

    def _ref_is_real(ref: str) -> bool:
        if ref.startswith("commit"):
            return True  # commit SHAs are validated by git_show at call time
        if ref in real_chunk_refs:
            return True
        return ref.split(":")[0] in real_files  # real file, any line range

    def harvest_refs(text: str, trusted: bool = False):
        """
        trusted=True for text coming straight from a tool result (its refs are
        real by construction). trusted=False for the model's own prose - those
        refs must pass validation before becoming chips.
        """
        for m in _REF_RE.finditer(text):
            ref = m.group(1)
            if not trusted and not _ref_is_real(ref):
                continue  # drop hallucinated / placeholder citations
            collected_refs.setdefault(ref, {
                "ref": ref,
                "type": "commit" if ref.startswith("commit") else
                        ("doc" if ref.lower().endswith(".md") else "code"),
                "repo": repo})

    for step in range(MAX_STEPS):
        force_answer = step == MAX_STEPS - 1
        resp = client.chat.completions.create(
            model=AGENT_MODEL, temperature=0.2, messages=messages,
            tools=tools,
            tool_choice="none" if force_answer else "auto")
        msg = resp.choices[0].message

        if not msg.tool_calls:
            # model chose to answer - stream the final synthesis and finish
            break

        # record the assistant turn (with its tool calls) before answering them
        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name,
                                         "arguments": tc.function.arguments}}
                           for tc in msg.tool_calls]})

        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            key = f"{name}:{json.dumps(args, sort_keys=True)}"

            if key in call_cache:            # thrash guard
                result = call_cache[key]
                summary = f"(already looked that up)"
            else:
                tool = registry.get(name)
                if not tool:
                    result = f"Unknown tool '{name}'."
                else:
                    try:
                        result = tool["fn"](ctx, **args)
                    except Exception as e:
                        result = f"Tool error: {e}"
                call_cache[key] = result
                harvest_refs(result, trusted=True)  # tool output = real refs
                summary = _summarize_args(name, args)

            yield {"type": "step", "tool": name, "args": args,
                   "summary": summary}
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": result[:6000]})

    # emit gathered evidence before the answer (same UX as one-shot)
    yield {"type": "sources", "sources": list(collected_refs.values())}

    # final answer - stream it. If the loop already got a text answer above,
    # re-ask for a clean synthesis with tools off so we can stream tokens.
    stream = client.chat.completions.create(
        model=AGENT_MODEL, temperature=0.3, stream=True, messages=messages +
        [{"role": "user", "content":
          "Now write the final answer to my question, following the citation "
          "rules. Answer only what I asked."}])
    answer_acc = []
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            answer_acc.append(delta)
            yield {"type": "delta", "text": delta}

    # harvest any refs the model cited in prose (validated: hallucinated
    # placeholders like "file.py:10-40" are dropped, real refs kept)
    harvest_refs("".join(answer_acc))
    yield {"type": "sources", "sources": list(collected_refs.values()),
           "final": True}
    yield {"type": "done"}


def _summarize_args(name: str, args: dict) -> str:
    if name == "search":
        return f"searching: \"{args.get('query', '')[:50]}\""
    if name == "read_file":
        return f"reading {args.get('path', '')}"
    if name == "read_symbol":
        return f"reading {args.get('name', '')}() in {args.get('path', '')}"
    if name == "who_calls":
        return f"finding callers of {args.get('name', '')}()"
    if name == "what_it_calls":
        return f"checking what {args.get('name', '')}() calls"
    if name == "git_show":
        return f"examining commit {args.get('sha', '')[:10]}"
    if name == "git_log":
        return f"reading history of {args.get('path', '') or 'the repo'}"
    return f"{name}({args})"
