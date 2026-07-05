"""
analyze.py - the facts engine.

Turns raw files into a structured, verifiable map of the codebase using
Python's `ast` module (no LLM, no guessing):

  - every module: docstring, imports, classes, functions (with line ranges)
  - a dependency graph: which internal module imports which
  - entry points: __main__ guards, FastAPI apps, CLI parsers
  - the API surface: every @app.get/post/... route
  - a call map: which functions each function calls (names, within the repo)

This is the anti-hallucination layer. Every explanation the tutor writes is
grounded in these facts, and every claim can cite a file + line range.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict

from .ingest import RepoFile

ROUTE_RE = re.compile(r"@(\w+)\.(get|post|put|delete|patch)\(\s*[\"']([^\"']+)[\"']")


def analyze_python(rf: RepoFile) -> dict:
    """One .py file -> {docstring, imports, classes, functions}."""
    info = {"path": rf.path, "docstring": None, "imports": [],
            "classes": [], "functions": []}
    try:
        tree = ast.parse(rf.content)
    except SyntaxError as e:
        info["error"] = f"syntax error: {e}"
        return info

    info["docstring"] = ast.get_docstring(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            info["imports"] += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            info["imports"].append(node.module)

    def fn_record(node) -> dict:
        calls = sorted({
            c.func.id if isinstance(c.func, ast.Name)
            else c.func.attr if isinstance(c.func, ast.Attribute) else ""
            for c in ast.walk(node) if isinstance(c, ast.Call)
        } - {""})
        return {
            "name": node.name,
            "args": [a.arg for a in node.args.args],
            "lines": [node.lineno, node.end_lineno],
            "docstring": ast.get_docstring(node),
            "calls": calls,
        }

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info["functions"].append(fn_record(node))
        elif isinstance(node, ast.ClassDef):
            info["classes"].append({
                "name": node.name,
                "lines": [node.lineno, node.end_lineno],
                "docstring": ast.get_docstring(node),
                "bases": [ast.unparse(b) for b in node.bases],
                "methods": [fn_record(m) for m in node.body
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))],
            })
    return info


def build_dependency_graph(py_infos: list[dict]) -> list[dict]:
    """Edges between the repo's OWN modules (external imports excluded)."""
    local = {info["path"].removesuffix(".py").replace("/", "."): info["path"]
             for info in py_infos}
    short = {name.split(".")[-1]: path for name, path in local.items()}
    edges = []
    for info in py_infos:
        for imp in info["imports"]:
            target = local.get(imp) or short.get(imp.split(".")[0])
            if target and target != info["path"]:
                edges.append({"from": info["path"], "to": target, "import": imp})
    return edges


def detect_entry_points(files: list[RepoFile], py_infos: list[dict]) -> list[dict]:
    entries = []
    for rf in files:
        if rf.kind != "code":
            continue
        c = rf.content
        if 'if __name__ == "__main__"' in c or "if __name__ == '__main__'" in c:
            entries.append({"path": rf.path, "type": "script (__main__)"})
        if re.search(r"\bFastAPI\s*\(", c):
            entries.append({"path": rf.path, "type": "FastAPI app"})
        if "ArgumentParser(" in c or "@click.command" in c:
            entries.append({"path": rf.path, "type": "CLI"})
        if rf.path.endswith("index.html"):
            entries.append({"path": rf.path, "type": "frontend page"})
    return entries


def find_api_routes(files: list[RepoFile]) -> list[dict]:
    routes = []
    for rf in files:
        if rf.language != "python":
            continue
        for line_no, line in enumerate(rf.content.splitlines(), 1):
            m = ROUTE_RE.search(line)
            if m:
                routes.append({"file": rf.path, "line": line_no,
                               "method": m.group(2).upper(), "path": m.group(3)})
    return routes


def external_dependencies(files: list[RepoFile], py_infos: list[dict]) -> list[str]:
    """Top-level third-party imports (stdlib and local modules filtered out)."""
    local = {i["path"].removesuffix(".py").split("/")[-1] for i in py_infos}
    import sys
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | {"os", "re", "json"}
    ext = set()
    for info in py_infos:
        for imp in info["imports"]:
            top = imp.split(".")[0]
            if top not in local and top not in stdlib:
                ext.add(top)
    return sorted(ext)


# ---------------------------------------------------------------------------
# Domain classification (drives the adaptive UI theme - deterministic,
# no API key needed, so the theme applies the instant a repo loads)
# ---------------------------------------------------------------------------

_DOMAIN_SIGNALS = {
    "ai_ml": {
        "deps": {"torch", "transformers", "tensorflow", "keras", "sklearn",
                 "xgboost", "datasets", "openai", "anthropic", "faiss",
                 "langchain", "langchain_core", "langchain_community",
                 "langchain_openai", "langchain_text_splitters",
                 "sentence_transformers", "llama_index"},
        "words": {"machine learning", "neural", "llm", "rag ", "embedding",
                  "fine-tun", "classifier", "inference", "prompt", "chatbot"},
    },
    "healthcare": {
        "deps": {"fhir"},
        "words": {"patient", "clinical", "medical", "healthcare", "hospital",
                  "diagnos", "pharma", "prescription"},
    },
    "finance": {
        "deps": {"yfinance", "ccxt", "quantlib"},
        "words": {"trading", "stock market", "banking", "ledger", "invoice",
                  "payment", "fintech", "portfolio management", "candlestick"},
    },
    "craft": {
        "deps": set(),
        "words": {"woodwork", "carpentry", "furniture", "timber", "joinery",
                  "workshop"},
    },
}


def classify_domain(ext_deps: list[str], readme: str | None,
                    file_paths: list[str]) -> str:
    """Best-effort project domain. Deps are strong signals (x2), README and
    file names weaker. Falls back to 'engineering' - the honest default for
    a code repo that isn't clearly anything else."""
    text = ((readme or "").lower() + " " + " ".join(file_paths).lower())
    deps = set(ext_deps)
    scores = {
        dom: 2 * len(sig["deps"] & deps)
        + sum(1 for w in sig["words"] if w in text)
        for dom, sig in _DOMAIN_SIGNALS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "engineering"


def build_facts(repo_name: str, files: list[RepoFile]) -> dict:
    """The master fact sheet - single JSON every downstream layer consumes."""
    py_infos = [analyze_python(f) for f in files if f.language == "python"]
    facts = {
        "repo": repo_name,
        "stats": {
            "files": len(files),
            "code_files": sum(1 for f in files if f.kind == "code"),
            "doc_files": sum(1 for f in files if f.kind == "doc"),
            "total_lines": sum(f.lines for f in files),
            "languages": sorted({f.language for f in files}),
        },
        "modules": py_infos,
        "dependency_graph": build_dependency_graph(py_infos),
        "entry_points": detect_entry_points(files, py_infos),
        "api_routes": find_api_routes(files),
        "external_dependencies": external_dependencies(files, py_infos),
        "readme": next((f.content[:6000] for f in files
                        if f.path.lower() == "readme.md"), None),
    }
    facts["domain"] = classify_domain(
        facts["external_dependencies"], facts["readme"],
        [f.path for f in files])
    return facts


def facts_summary(facts: dict) -> str:
    """One-screen human summary, used by the CLI after `analyze`."""
    s = facts["stats"]
    lines = [
        f"Repo: {facts['repo']}",
        f"Files: {s['files']} ({s['code_files']} code, {s['doc_files']} docs), "
        f"{s['total_lines']:,} lines",
        f"Languages: {', '.join(s['languages'])}",
        f"External deps: {', '.join(facts['external_dependencies']) or 'none'}",
        f"Entry points: " + (", ".join(f"{e['path']} [{e['type']}]"
                                       for e in facts["entry_points"]) or "none"),
        f"API routes: {len(facts['api_routes'])}",
        "Internal imports:",
    ]
    by_src = defaultdict(list)
    for e in facts["dependency_graph"]:
        by_src[e["from"]].append(e["to"])
    for src, targets in sorted(by_src.items()):
        lines.append(f"  {src} -> {', '.join(sorted(set(targets)))}")
    return "\n".join(lines)
