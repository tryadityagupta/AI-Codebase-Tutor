"""
cli.py - one command per capability.

  analyze       <repo-url-or-path>   offline: facts.json + history.json + summary
  walkthrough                        LLM: ONBOARDING.md (architecture + data flow)
  history                            LLM: EVOLUTION.md (git archaeology)
  explain       <file>               LLM: plain-English tour of one file
  trace         <entry>              LLM: execution path from an entry point
  index                              LLM: build FAISS index for Q&A
  ask           "<question>"         LLM: cited answer from code+docs+history
  video-script  [--offline]          scenes JSON + script.md + slide PNGs
  render-video                       narrated mp4 (TTS + ffmpeg)
  serve                              FastAPI server for all of the above

Typical flow:
  python -m backend analyze https://github.com/user/repo --out out/
  python -m backend walkthrough --out out/
  python -m backend index --out out/
  python -m backend ask "why did we replace the LLM classifier?" --out out/
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

try:  # pick up OPENAI_API_KEY (and GITHUB_TOKEN) from a local .env
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from . import analyze as an
from . import ingest, knowledge, session, tutor, video


def _load_state(out: Path):
    facts = json.loads((out / "facts.json").read_text(encoding="utf-8"))
    history = json.loads((out / "history.json").read_text(encoding="utf-8"))
    with open(out / "files.pkl", "rb") as f:
        files = pickle.load(f)
    return facts, history, files


def cmd_analyze(args):
    out = Path(args.out)
    session.reset_out(out)  # one repo per out/ dir - wipe the previous one
    repo = ingest.load_repo(args.source)
    files = ingest.collect_files(repo)
    facts = an.build_facts(repo.name, files)
    history = ingest.extract_git_history(repo)
    meta = (ingest.fetch_github_meta(args.source)
            if args.source.startswith("http") else {"issues": [], "pulls": []})

    (out / "facts.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    (out / "github_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    with open(out / "files.pkl", "wb") as f:
        pickle.dump(files, f)

    session.write_session(out, facts["repo"], args.source, facts, history)
    print(an.facts_summary(facts))
    print(f"\nHistory: {history['commit_count']} commits "
          f"({history['first_commit']} -> {history['last_commit']})")
    print(f"Wrote facts.json, history.json, github_meta.json -> {out}/")


def cmd_walkthrough(args):
    out = Path(args.out)
    facts, history, _ = _load_state(out)
    doc = tutor.generate_walkthrough(facts, history)
    (out / "ONBOARDING.md").write_text(doc, encoding="utf-8")
    print(f"Wrote {out}/ONBOARDING.md")


def cmd_history(args):
    out = Path(args.out)
    facts, history, _ = _load_state(out)
    meta = json.loads((out / "github_meta.json").read_text(encoding="utf-8"))
    doc = tutor.generate_evolution(facts, history, meta)
    (out / "EVOLUTION.md").write_text(doc, encoding="utf-8")
    print(f"Wrote {out}/EVOLUTION.md")


def cmd_explain(args):
    facts, _, files = _load_state(Path(args.out))
    print(tutor.explain_file(facts, files, args.file))


def cmd_trace(args):
    facts, _, files = _load_state(Path(args.out))
    print(tutor.trace_execution(facts, files, args.entry))


def cmd_index(args):
    out = Path(args.out)
    facts, history, files = _load_state(out)
    chunks = knowledge.build_chunks(facts, files, history)
    knowledge.build_index(chunks, out)


def cmd_ask(args):
    out = Path(args.out)
    brief = structure = repo = None
    if (out / "facts.json").exists():
        facts, history, _ = _load_state(out)
        repo = facts["repo"]
        structure = tutor._structure_digest(facts)
        bp = out / "brief.md"
        if bp.exists():
            brief = bp.read_text(encoding="utf-8")
        else:
            try:
                brief = tutor.generate_project_brief(facts, history)
                bp.write_text(brief, encoding="utf-8")
            except Exception:
                brief = None
    import sys
    srcs = []
    try:
        for ev in tutor.stream_answer(args.question, out, repo=repo,
                                      brief=brief, structure=structure):
            if ev["type"] == "delta":
                sys.stdout.write(ev["text"])
                sys.stdout.flush()
            elif ev["type"] == "sources":
                srcs = ev["sources"]
    except (RuntimeError, ImportError) as e:
        print(e)
        return
    print("\n\nSources:")
    for s in srcs:
        print(f"  [{s['ref']}] ({s['type']}, score {s['score']})")


def cmd_video_script(args):
    out = Path(args.out)
    facts, history, _ = _load_state(out)
    scenes = video.build_script(facts, history, use_llm=not args.offline)
    (out / "video_script.json").write_text(json.dumps(scenes, indent=1), encoding="utf-8")
    (out / "video_script.md").write_text(
        video.script_to_markdown(scenes, facts["repo"]), encoding="utf-8")
    slides = video.render_slides(scenes, out / "slides", facts["repo"])
    print(
        f"Wrote {len(scenes)} scenes -> video_script.md + {len(slides)} slides")


def cmd_render_video(args):
    out = Path(args.out)
    facts, _, _ = _load_state(out)
    scenes = json.loads(
        (out / "video_script.json").read_text(encoding="utf-8"))
    final = video.render_video(scenes, out / "video", facts["repo"])
    print(f"Wrote {final}")


def cmd_eval(args):
    from . import eval as ev
    out = Path(args.out)
    repo = None
    if (out / "facts.json").exists():
        repo = json.loads(
            (out / "facts.json").read_text(encoding="utf-8")).get("repo")
    result = ev.run(out, Path(args.golden), config=args.config, k=args.k,
                    answers=args.answers, repo=repo, compare=args.compare)
    print(ev.format_report(result))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2),
                                       encoding="utf-8")
        print(f"\nFull results -> {args.json_out}")


def cmd_serve(args):
    import uvicorn
    from .api import app
    app.state.out_dir = Path(args.out)
    uvicorn.run(app, host="0.0.0.0", port=args.port)


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default="out",
                        help="working/output directory")

    p = argparse.ArgumentParser(prog="backend",
                                description="AI codebase tutor for onboarding")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("analyze", parents=[common])
    s.add_argument("source")
    s.set_defaults(fn=cmd_analyze)
    sub.add_parser("walkthrough", parents=[
                   common]).set_defaults(fn=cmd_walkthrough)
    sub.add_parser("history", parents=[common]).set_defaults(fn=cmd_history)
    s = sub.add_parser("explain", parents=[common])
    s.add_argument("file")
    s.set_defaults(fn=cmd_explain)
    s = sub.add_parser("trace", parents=[common])
    s.add_argument("entry")
    s.set_defaults(fn=cmd_trace)
    sub.add_parser("index", parents=[common]).set_defaults(fn=cmd_index)
    s = sub.add_parser("ask", parents=[common])
    s.add_argument("question")
    s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("video-script", parents=[common])
    s.add_argument("--offline", action="store_true")
    s.set_defaults(fn=cmd_video_script)
    sub.add_parser(
        "render-video", parents=[common]).set_defaults(fn=cmd_render_video)
    e = sub.add_parser("eval", parents=[common])
    e.add_argument("--golden", required=True, help="path to golden set JSON")
    e.add_argument("--config", default="full", choices=["semantic", "hybrid",
                   "rerank", "full"], help="retrieval variant to score")
    e.add_argument("--compare", action="store_true",
                   help="score ALL configs side by side")
    e.add_argument("--answers", action="store_true",
                   help="also run LLM-judged faithfulness/relevance (needs key)")
    e.add_argument("--k", type=int, default=8)
    e.add_argument("--json-out", help="write full results JSON here")
    e.set_defaults(fn=cmd_eval)
    s = sub.add_parser("serve", parents=[common])
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
