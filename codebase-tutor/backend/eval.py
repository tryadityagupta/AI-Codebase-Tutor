"""
eval.py - a RAGAS-style evaluation harness for the tutor.

Why this exists: hybrid retrieval, reranking, and graph expansion were each
shipped as "probably better" with no scoreboard. This turns that into numbers.

Two metric families:

  RETRIEVAL (deterministic, NO LLM, free) - given a golden set that says which
  file refs SHOULD be retrieved for each question:
    - hit_rate@k : fraction of questions where >=1 expected ref is in top-k
    - recall@k   : fraction of expected refs actually retrieved
    - mrr        : mean reciprocal rank of the first expected ref
  These measure the retriever directly and cost nothing to run.

  ANSWER (LLM-judged, needs OPENAI_API_KEY) - RAGAS's two core ideas:
    - faithfulness      : are the answer's claims supported by the evidence?
    - answer_relevance  : does the answer actually address the question?

The point isn't one score - it's COMPARISON. `--config` swaps retrieval
variants (semantic / +lexical / +rerank / +graph) so you can see which change
moved which metric. That's how you prove graph expansion earned its place.

Usage:
  python -m backend eval --out out/ --golden backend/eval_sets/portfolio_ai.json
  python -m backend eval --out out/ --golden ... --config semantic
  python -m backend eval --out out/ --golden ... --config full --answers
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# Retrieval variants: each is a knob-set passed to knowledge.search /
# the graph-expansion step, so we can isolate the effect of each upgrade.
CONFIGS = {
    "semantic": {"lexical": False, "rerank": False, "graph": False},
    "hybrid":   {"lexical": True,  "rerank": False, "graph": False},
    "rerank":   {"lexical": True,  "rerank": True,  "graph": False},
    "full":     {"lexical": True,  "rerank": True,  "graph": True},
}


def load_golden(path: Path) -> list[dict]:
    """
    Golden set schema (JSON list):
      {
        "question": str,
        "expected_refs": ["backend/main.py:101-141", "commit 3bc14b3", ...],
        "reference_answer": str        # optional, for answer metrics
      }
    expected_refs are matched by PREFIX so "backend/rag.py" matches any chunk
    whose ref starts with it (line ranges vary), and exact for commits.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("golden set must be a non-empty JSON list")
    for row in data:
        row.setdefault("expected_refs", [])
        row.setdefault("reference_answer", None)
    return data


def _ref_matches(expected: str, got: str) -> bool:
    """A retrieved ref satisfies an expected one if it starts with it (file
    refs, line ranges differ) or equals it (commits)."""
    if expected.startswith("commit"):
        return got == expected
    base = expected.split(":")[0]
    return got.split(":")[0] == base or got.startswith(expected)


# ---------------------------------------------------------------------------
# Retrieval-only path (deterministic, free) - reruns the real retrieval stack
# under a given config and scores the refs it returns.
# ---------------------------------------------------------------------------

def _retrieve_under_config(question: str, out_dir: Path, cfg: dict,
                           k: int = 8) -> list[str]:
    from . import knowledge as kn
    # temporarily force lexical on/off by honoring the config
    sem = kn._semantic_ranked(question, out_dir, 40)
    lex = kn._lexical_ranked(question, out_dir, 40) if cfg["lexical"] else []
    fused = kn._rrf_fuse([sem, lex]) or [(i, 0.0) for i in (sem or lex)]

    from .store import ChunkStore
    got = ChunkStore(out_dir).by_indices([i for i, _ in fused])
    candidates = [{**got[i], "score": round(s, 5)}
                  for i, s in fused if i in got]

    if cfg["rerank"] and len(candidates) > k:
        from . import rerank as rr
        candidates = rr.rerank(question, candidates, k)
    else:
        candidates = candidates[:k]

    if cfg["graph"]:
        try:
            from . import graph as g
            from .store import ChunkStore
            facts = json.loads(
                (out_dir / "facts.json").read_text(encoding="utf-8"))
            chunk_by_ref = {
                c["ref"]: c for c in ChunkStore(out_dir).all_chunks()}
            sg = g.build_symbol_graph(facts)
            candidates = g.expand(candidates, sg, chunk_by_ref)
        except Exception:
            pass
    return [c["ref"] for c in candidates]


def score_retrieval(golden: list[dict], out_dir: Path, cfg: dict,
                    k: int = 8) -> dict:
    hits, recalls, rrs = 0, [], []
    per_q = []
    for row in golden:
        got = _retrieve_under_config(row["question"], out_dir, cfg, k)
        exp = row["expected_refs"]
        if not exp:
            continue
        matched = [e for e in exp if any(_ref_matches(e, g) for g in got)]
        hit = len(matched) > 0
        hits += hit
        recalls.append(len(matched) / len(exp))
        # reciprocal rank of first expected ref
        rr = 0.0
        for rank, g in enumerate(got, 1):
            if any(_ref_matches(e, g) for e in exp):
                rr = 1.0 / rank
                break
        rrs.append(rr)
        per_q.append({"question": row["question"][:60],
                      "hit": hit, "recall": round(recalls[-1], 2),
                      "rr": round(rr, 2)})
    n = len(recalls) or 1
    return {
        "config": cfg, "k": k, "n": len(recalls),
        f"hit_rate@{k}": round(hits / n, 3),
        f"recall@{k}": round(sum(recalls) / n, 3),
        "mrr": round(sum(rrs) / n, 3),
        "per_question": per_q,
    }


# ---------------------------------------------------------------------------
# Answer metrics (LLM judge) - runs the real tutor answer, then scores it.
# ---------------------------------------------------------------------------

_JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "gpt-4o-mini")


def _judge(prompt: str) -> float:
    """Ask the judge for a single 0..1 score; parse robustly."""
    from openai import OpenAI
    resp = OpenAI().chat.completions.create(
        model=_JUDGE_MODEL, temperature=0,
        messages=[{"role": "system", "content":
                   "You are a strict evaluator. Reply with ONLY a number "
                   "between 0 and 1, no words."},
                  {"role": "user", "content": prompt}])
    txt = resp.choices[0].message.content.strip()
    import re
    m = re.search(r"[01](?:\.\d+)?", txt)
    return float(m.group()) if m else 0.0


def score_answers(golden: list[dict], out_dir: Path, cfg: dict,
                  repo: str | None) -> dict:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("answer metrics need OPENAI_API_KEY")
    from . import tutor

    faith, relev, rows = [], [], []
    brief = None
    bp = out_dir / "brief.md"
    if bp.exists():
        brief = bp.read_text(encoding="utf-8")
    facts = json.loads((out_dir / "facts.json").read_text(encoding="utf-8"))
    structure = tutor._structure_digest(facts)

    for row in golden:
        # use the real gather+answer path so we score the ACTUAL product
        evidence, _ = tutor._gather(row["question"], out_dir, k=8)
        prompt = tutor._answer_prompt(row["question"], repo, None, brief,
                                      structure, evidence)
        answer = tutor._llm(prompt)

        f = _judge(
            f"Question: {row['question']}\n\nEVIDENCE:\n{evidence[:6000]}\n\n"
            f"ANSWER:\n{answer}\n\nScore FAITHFULNESS: what fraction of the "
            f"answer's factual claims are directly supported by the EVIDENCE? "
            f"1.0 = every claim supported, 0.0 = none. Ignore general "
            f"background knowledge explicitly marked as such.")
        r = _judge(
            f"Question: {row['question']}\n\nANSWER:\n{answer}\n\nScore "
            f"ANSWER RELEVANCE: how well does the answer address the exact "
            f"question asked? 1.0 = fully on point, 0.0 = off topic.")
        faith.append(f)
        relev.append(r)
        rows.append({"question": row["question"][:60],
                     "faithfulness": f, "relevance": r})

    n = len(faith) or 1
    return {
        "config": cfg, "n": len(faith),
        "faithfulness": round(sum(faith) / n, 3),
        "answer_relevance": round(sum(relev) / n, 3),
        "per_question": rows,
    }


# ---------------------------------------------------------------------------
# Runner (called by cli.py)
# ---------------------------------------------------------------------------

def run(out_dir: Path, golden_path: Path, config: str = "full",
        k: int = 8, answers: bool = False, repo: str | None = None,
        compare: bool = False) -> dict:
    golden = load_golden(golden_path)
    result = {"golden": str(golden_path), "questions": len(golden)}

    configs = list(CONFIGS) if compare else [config]
    result["retrieval"] = {}
    for name in configs:
        result["retrieval"][name] = score_retrieval(golden, out_dir,
                                                    CONFIGS[name], k)
    if answers:
        result["answers"] = score_answers(golden, out_dir,
                                          CONFIGS[config], repo)
    return result


def format_report(result: dict) -> str:
    lines = [
        f"Eval on {result['golden']}  ({result['questions']} questions)\n"]
    lines.append("RETRIEVAL METRICS (deterministic)")
    # table across configs
    rk = result["retrieval"]
    metrics = [m for m in next(iter(rk.values()))
               if m.startswith(("hit", "recall", "mrr"))]
    header = f"  {'config':<10} " + " ".join(f"{m:>12}" for m in metrics)
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for name, r in rk.items():
        lines.append(f"  {name:<10} " +
                     " ".join(f"{r[m]:>12}" for m in metrics))
    if "answers" in result:
        a = result["answers"]
        lines.append("\nANSWER METRICS (LLM-judged)")
        lines.append(f"  faithfulness     {a['faithfulness']}")
        lines.append(f"  answer_relevance {a['answer_relevance']}")
    return "\n".join(lines)
