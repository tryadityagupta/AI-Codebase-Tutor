"""
diagrams.py - the diagram layer, hybrid by design:

  render_story()        - renders the SYSTEM STORY: tutor.generate_story_diagram
                          (an LLM reading the real source) supplies semantics as
                          strict JSON; this renderer supplies ALL the Mermaid
                          syntax. The model never writes Mermaid, so a syntax
                          error can't reach the screen, and every step is
                          anchored to a real file. Falls back to the module map
                          when there's no API key or the spec fails validation.
  architecture_mermaid  - MODULE MAP, fully deterministic: modules grouped into
                          Interface / Core / Support / Scripts by BFS depth from
                          entry points, real import edges between them.
  evolution_mermaid     - ERAS, deterministic: history bucketed into phases,
                          each showing headline change, commit count, net lines,
                          files born and removed.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date
from pathlib import Path

ACCENT = "#4da3ff"

# node shape per step kind (open, close) - mermaid syntax lives HERE, not in the LLM
_SHAPES = {
    "actor": ('(["', '"])'),      # stadium
    "process": ('["', '"]'),      # rectangle
    "store": ('[("', '")]'),      # cylinder
    "external": ('{{"', '"}}'),   # hexagon
    "model": ('[["', '"]]'),      # subroutine
}
_KIND_STYLE = {
    "store": "fill:#0f2430,stroke:#2aa198;",
    "external": "stroke:#d29922,stroke-dasharray:5 3;",
    "model": f"stroke:{ACCENT},stroke-width:2px;",
    "actor": "fill:#1c2129,stroke:#8b949e;",
}


def _safe(label: str, limit: int = 48) -> str:
    """Mermaid-safe label text. Never feed <br/> through this - sanitize the
    parts, then join with <br/>."""
    label = (label or "").replace('"', "'").replace("\n", " ")
    label = re.sub(r"[;{}<>`\[\]|]", "", label)
    return label[:limit].strip()


def _safe_id(raw: str, taken: set) -> str:
    sid = re.sub(r"[^a-z0-9_]", "_", str(raw).lower()) or "step"
    if sid[0].isdigit():
        sid = "s_" + sid
    base, n = sid, 2
    while sid in taken:
        sid, n = f"{base}_{n}", n + 1
    taken.add(sid)
    return sid


def render_story(spec: dict) -> str:
    """Diagram spec (see tutor.generate_story_diagram) -> Mermaid flowchart."""
    lines = ["flowchart LR"]
    taken: set = set()
    idmap: dict[str, str] = {}
    by_kind: dict[str, list] = defaultdict(list)

    for li, lane in enumerate(spec.get("lanes", [])):
        steps = lane.get("steps", [])
        if not steps:
            continue
        lines.append(f'    subgraph LANE{li}["{_safe(lane.get("name", ""), 42)}"]')
        lines.append("        direction LR")
        for st in steps:
            sid = _safe_id(st.get("id", ""), taken)
            idmap[str(st.get("id", ""))] = sid
            kind = st.get("kind", "process")
            open_, close = _SHAPES.get(kind, _SHAPES["process"])
            parts = [_safe(st.get("label", ""), 30)]
            if st.get("detail"):
                parts.append(_safe(st["detail"], 42))
            if st.get("anchor"):
                parts.append(_safe(st["anchor"], 34))
            lines.append("        " + sid + open_ + "<br/>".join(parts) + close)
            by_kind[kind].append(sid)
        lines.append("    end")

    if len(idmap) < 3:
        raise ValueError("story spec too small to render")

    for e in spec.get("edges", []):
        a, b = idmap.get(str(e.get("from"))), idmap.get(str(e.get("to")))
        if not a or not b or a == b:
            continue
        lab = _safe(e.get("label", ""), 20)
        arrow = f'-->|"{lab}"|' if lab else "-->"
        lines.append(f"    {a} {arrow} {b}")

    for kind, style in _KIND_STYLE.items():
        if by_kind.get(kind):
            lines.append(f"    classDef k_{kind} {style}")
            lines.append(f"    class {','.join(by_kind[kind])} k_{kind};")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Architecture - layered, grouped, styled
# ---------------------------------------------------------------------------

def architecture_mermaid(facts: dict) -> str:
    mods = [m["path"] for m in facts["modules"]]
    if not mods:
        return 'graph LR\n    n0["No Python modules found"]'

    edges = facts["dependency_graph"]
    out_adj: dict[str, set] = defaultdict(set)
    imported = set()
    for e in edges:
        out_adj[e["from"]].add(e["to"])
        imported.add(e["to"])

    types: dict[str, list] = defaultdict(list)
    for ep in facts["entry_points"]:
        types[ep["path"]].append(ep["type"])

    interface = [p for p in mods
                 if any(t in ("FastAPI app", "CLI") for t in types[p])]
    scripts = [p for p in mods if p not in interface
               and any(t.startswith("script") for t in types[p])
               and p not in imported]

    # BFS depth from every entry point, walking real import edges
    depth: dict[str, int] = {p: 0 for p in interface + scripts}
    frontier = list(depth)
    while frontier:
        nxt = []
        for p in frontier:
            for q in out_adj[p]:
                if q not in depth:
                    depth[q] = depth[p] + 1
                    nxt.append(q)
        frontier = nxt

    core = [p for p in mods if depth.get(p) == 1]
    support = [p for p in mods if depth.get(p, 0) >= 2]
    other = [p for p in mods
             if p not in interface + scripts + core + support]

    ids: dict[str, str] = {}
    def nid(p: str) -> str:
        if p not in ids:
            ids[p] = f"n{len(ids)}"
        return ids[p]

    def block(title: str, paths: list[str], sid: str) -> list[str]:
        if not paths:
            return []
        rows = [f'    subgraph {sid}["{title}"]', "        direction LR"]
        rows += [f'        {nid(p)}["{_safe(p)}"]' for p in sorted(paths)]
        rows.append("    end")
        return rows

    lines = ["graph TB"]
    fe = next((ep["path"] for ep in facts["entry_points"]
               if ep["type"] == "frontend page"), None)
    if fe:
        lines += ['    subgraph C["Client"]',
                  f'        fe["{_safe(fe)}"]', "    end"]
    lines += block("Interface layer — entry points", interface, "L0")
    lines += block("Core — what the interface directly uses", core, "L1")
    lines += block("Support — deeper internals", support, "L2")
    lines += block("Standalone scripts — run by hand", scripts, "SC")
    lines += block("Not wired in — unreferenced modules", other, "UN")

    # frontend -> API is the one structural inference, and it's labeled as such
    if fe and interface:
        lines.append(f'    fe -. "HTTP" .-> {nid(interface[0])}')
    for e in edges:
        lines.append(f"    {nid(e['from'])} --> {nid(e['to'])}")

    lines.append(f"    classDef entry stroke:{ACCENT},stroke-width:2px;")
    for p in interface:
        lines.append(f"    class {nid(p)} entry;")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. End-to-end flow - route -> handler -> real calls
# ---------------------------------------------------------------------------

def flow_mermaid(facts: dict) -> str:
    fn_home: dict[str, dict] = {}
    for m in facts["modules"]:
        for f in m["functions"]:
            fn_home.setdefault(f["name"], {"module": m["path"], "fn": f})

    handlers = []
    for r in facts["api_routes"]:
        mod = next((m for m in facts["modules"] if m["path"] == r["file"]), None)
        if not mod:
            continue
        fn = min((f for f in mod["functions"] if f["lines"][0] > r["line"]),
                 key=lambda f: f["lines"][0] - r["line"], default=None)
        if fn:
            handlers.append((r, mod["path"], fn))

    if not handlers:
        return 'graph TD\n    c(["No API routes detected in this repo"])'

    lines = ["graph TD", '    client(["Client / Browser"])']
    ids: dict[str, str] = {}
    decls: list[str] = []

    def nid(key: str, name: str, module: str) -> str:
        if key not in ids:
            ids[key] = f"f{len(ids)}"
            decls.append(f'    {ids[key]}["{_safe(name + "()")}'
                         f'<br/>{_safe(module)}"]')
        return ids[key]

    edges = []
    for r, mod_path, fn in handlers:
        h = nid(f"{mod_path}:{fn['name']}", fn["name"], mod_path)
        method, rpath = r["method"], _safe(r["path"], 24)
        edges.append(f'    client -->|"{method} {rpath}"| {h}')
        shown = 0
        for call in fn["calls"]:
            target = fn_home.get(call)
            if not target or target["fn"] is fn:
                continue
            t = nid(f"{target['module']}:{call}", call, target["module"])
            arrow = "-->" if target["module"] != mod_path else "-.->"
            edges.append(f"    {h} {arrow} {t}")
            shown += 1
            if shown >= 6:
                break
    lines.append("    %% solid = cross-module call, dashed = same-module helper")
    return "\n".join(lines + decls + edges)


# ---------------------------------------------------------------------------
# 3. Evolution - eras of structural change, not a commit-message dump
# ---------------------------------------------------------------------------

def _bucket_eras(commits: list[dict], max_eras: int = 6) -> list[list[dict]]:
    """Group commits into calendar-week buckets, then merge the smallest
    adjacent buckets until at most max_eras remain."""
    buckets: dict[tuple, list] = {}
    for c in commits:
        y, m, d = map(int, c["date"][:10].split("-"))
        buckets.setdefault(date(y, m, d).isocalendar()[:2], []).append(c)
    eras = [buckets[k] for k in sorted(buckets)]
    while len(eras) > max_eras:
        i = min(range(len(eras) - 1),
                key=lambda i: len(eras[i]) + len(eras[i + 1]))
        eras[i:i + 2] = [eras[i] + eras[i + 1]]
    return eras


def evolution_mermaid(history: dict) -> str | None:
    commits = history.get("commits", [])
    if not commits:
        return None

    lines = ["graph LR"]
    prev = None
    for i, era in enumerate(_bucket_eras(commits)):
        start, end = era[0]["date"][:10], era[-1]["date"][:10]
        span = start if start == end else f"{start} → {end}"
        headline = _safe(max(era, key=lambda c: c["churn"])["subject"], 46)
        net = sum(f["added"] - f["deleted"] for c in era for c_f in [c["files"]]
                  for f in c_f)
        born, gone = [], 0
        for c in era:
            for f in c["files"]:
                st = f.get("status", "M")
                if st == "A" and f["path"].split(".")[-1] in (
                        "py", "js", "ts", "tsx", "html"):
                    born.append(Path(f["path"]).name)
                elif st == "D":
                    gone += 1
        born = list(dict.fromkeys(born))[:3]

        rows = [span, headline, f"{len(era)} commits · {net:+,} lines"]
        if born:
            rows.append("new: " + _safe(", ".join(born), 44))
        if gone:
            rows.append(f"removed {gone} file" + ("s" if gone > 1 else ""))
        node = f"e{i}"
        lines.append(f'    {node}["{"<br/>".join(rows)}"]')
        if prev:
            lines.append(f"    {prev} --> {node}")
        prev = node
    lines.append(f"    style {prev} stroke:{ACCENT},stroke-width:2px;")
    return "\n".join(lines)
