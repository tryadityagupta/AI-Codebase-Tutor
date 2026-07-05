"""
api.py - the tutor as an HTTP service, built around ONE rule:

    The server holds exactly one repo at a time. Loading a new repo
    (by URL or zip) wipes every artifact of the previous one before
    a single byte of the new repo is ingested.

Endpoints:
    GET  /            the frontend (frontend/index.html)
    GET  /status      current session: which repo is loaded, its stats
    POST /load        {"source": "<github url or local path>"}
    POST /upload      multipart zip of a repo (works without .git too)
    POST /ask         {"question": "..."} -> cited answer + sources
    GET  /diagrams    deterministic mermaid: architecture, flow, evolution
    GET  /walkthrough ONBOARDING.md (LLM, cached until next load)
    GET  /evolution   EVOLUTION.md  (LLM, cached until next load)
    POST /speak       {"text": "..."} -> mp3 (OpenAI TTS; 503 if no key,
                      frontend falls back to the browser's own voice)
"""

from __future__ import annotations

import json
import pickle
import shutil
import tempfile
import zipfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from . import analyze as an
from . import diagrams, ingest, knowledge, session, tutor

app = FastAPI(title="Codebase Tutor")

app.add_middleware(  # fine for local dev; lock down in production
    CORSMiddleware, allow_origins=["*"],
    allow_methods=["*"], allow_headers=["*"],
)

MAX_ZIP_BYTES = 100 * 1024 * 1024
FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


class LoadIn(BaseModel):
    source: str


class AskIn(BaseModel):
    question: str
    history: list[dict] = []  # [{role: "user"|"assistant", content: str}]


class SpeakIn(BaseModel):
    text: str


def _out() -> Path:
    return getattr(app.state, "out_dir", Path("out"))


# ---------------------------------------------------------------------------
# Loading a repo (the only two places state is ever created)
# ---------------------------------------------------------------------------

def _ingest_repo(repo_path: Path, source: str,
                 repo_name: str | None = None) -> dict:
    """Wipe old state, ingest the new repo, write the session manifest."""
    out = _out()
    session.reset_out(out)  # <- the isolation guarantee

    files = ingest.collect_files(repo_path)
    if not files:
        raise HTTPException(
            400, "No readable source files found in that repo.")
    facts = an.build_facts(repo_name or repo_path.name, files)
    history = ingest.extract_git_history(repo_path)
    meta = (ingest.fetch_github_meta(source)
            if source.startswith("http") else {"issues": [], "pulls": []})

    (out / "facts.json").write_text(json.dumps(facts, indent=1),
                                    encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=1),
                                      encoding="utf-8")
    (out / "github_meta.json").write_text(json.dumps(meta, indent=1),
                                          encoding="utf-8")
    with open(out / "files.pkl", "wb") as f:
        pickle.dump(files, f)

    return session.write_session(out, facts["repo"], source, facts, history,
                                 repo_path=repo_path)


@app.post("/load")
def load_repo(body: LoadIn):
    try:
        repo_path = ingest.load_repo(body.source)
    except Exception as e:
        raise HTTPException(400, f"Could not load repo: {e}")
    return _ingest_repo(repo_path, body.source)


@app.post("/upload")
async def upload_repo(file: UploadFile):
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(400, "Upload a .zip of the repository.")
    data = await file.read()
    if len(data) > MAX_ZIP_BYTES:
        raise HTTPException(400, "Zip larger than 100 MB.")

    workdir = Path(tempfile.mkdtemp(prefix="tutor_zip_"))
    zpath = workdir / "repo.zip"
    zpath.write_bytes(data)
    try:
        with zipfile.ZipFile(zpath) as z:
            z.extractall(workdir / "x")
    except zipfile.BadZipFile:
        raise HTTPException(400, "That file is not a valid zip.")

    root = workdir / "x"
    tops = [p for p in root.iterdir() if p.name != "__MACOSX"]
    if len(tops) == 1 and tops[0].is_dir():  # zip of a single folder
        root = tops[0]
    nice = Path(file.filename).stem if root.name == "x" else root.name
    s = _ingest_repo(root, f"upload:{file.filename}", repo_name=nice)
    if s["commits"] == 0:
        s["note"] = ("No .git folder in the zip - Q&A and diagrams work, "
                     "but evolution/history features have nothing to read.")
    return s


# ---------------------------------------------------------------------------
# Session-guarded reads
# ---------------------------------------------------------------------------

def _require_session() -> dict:
    s = session.read_session(_out())
    if s is None:
        raise HTTPException(409, "No repo loaded. Load a repo first.")
    return s


def _state():
    out = _out()
    facts = json.loads((out / "facts.json").read_text(encoding="utf-8"))
    history = json.loads((out / "history.json").read_text(encoding="utf-8"))
    with open(out / "files.pkl", "rb") as f:
        files = pickle.load(f)
    return facts, history, files


@app.get("/status")
def status():
    s = session.read_session(_out())
    return s or {"repo": None}


def _project_brief(out: Path, facts: dict, history: dict) -> str | None:
    """Generate-once-per-session project brief; None when no key."""
    import os
    p = out / "brief.md"
    if p.exists():
        return p.read_text(encoding="utf-8")
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        brief = tutor.generate_project_brief(facts, history)
        p.write_text(brief, encoding="utf-8")
        return brief
    except Exception:
        return None


@app.get("/diagrams")
def get_diagrams():
    import os
    _require_session()
    out = _out()
    cache = out / "diagrams.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    facts, history, files = _state()
    payload = {
        "repo": facts["repo"],
        "modules": diagrams.architecture_mermaid(facts),
        "evolution": diagrams.evolution_mermaid(history),
        "mode": "fallback",
    }
    if os.environ.get("OPENAI_API_KEY"):
        try:
            spec = tutor.generate_story_diagram(facts, files)
            payload["architecture"] = diagrams.render_story(spec)
            payload["mode"] = "story"
        except Exception:
            pass
    if "architecture" not in payload:
        payload["architecture"] = payload["modules"]
        payload["hint"] = ("Showing the module map — the system-story "
                           "architecture needs OPENAI_API_KEY (or its "
                           "generation failed; try again).")
    if payload["mode"] == "story":  # only cache the expensive good result
        cache.write_text(json.dumps(payload), encoding="utf-8")
    return payload


@app.post("/ask")
def ask(body: AskIn):
    """
    Streams NDJSON events (application/x-ndjson), one JSON object per line:
      {"type":"status","message":...}   slow phases (indexing, brief)
      {"type":"sources","repo":...,"sources":[...]}   before any text
      {"type":"delta","text":...}       answer tokens as generated
      {"type":"done"} | {"type":"error","message":...}
    Errors mid-stream arrive as events so the client keeps partial output.
    """
    s = _require_session()
    out = _out()
    facts, history, files = _state()

    def gen():
        try:
            if not (out / "code.faiss").exists():
                yield json.dumps({"type": "status", "message":
                                  "Indexing repository (first question)…"}) + "\n"
                chunks = knowledge.build_chunks(facts, files, history)
                knowledge.build_index(chunks, out)
            if not (out / "brief.md").exists():
                yield json.dumps({"type": "status", "message":
                                  "Building project brief (first question)…"}) + "\n"
            brief = _project_brief(out, facts, history)
            rp = s.get("repo_path")
            from pathlib import Path as _P
            repo_path = _P(rp) if rp and _P(rp).exists() else None
            for ev in tutor.stream_answer(
                    body.question, out, repo=s["repo"], history=body.history,
                    brief=brief, structure=tutor._structure_digest(facts),
                    repo_path=repo_path):
                if ev.get("type") == "sources":
                    # belt and suspenders: sources must belong to this session
                    if any(src.get("repo") not in (None, s["repo"])
                           for src in ev["sources"]):
                        yield json.dumps({"type": "error", "message":
                                          "Index/session mismatch - reload "
                                          "the repo."}) + "\n"
                        return
                    ev["repo"] = s["repo"]
                yield json.dumps(ev) + "\n"
        except (RuntimeError, ImportError) as e:  # missing key / dependency
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error",
                              "message": f"Generation failed: {e}"}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/walkthrough")
def walkthrough():
    _require_session()
    facts, history, _ = _state()
    path = _out() / "ONBOARDING.md"
    try:
        if not path.exists():
            path.write_text(tutor.generate_walkthrough(facts, history),
                            encoding="utf-8")
    except (RuntimeError, ImportError) as e:
        raise HTTPException(503, str(e))
    return {"repo": facts["repo"], "markdown": path.read_text(encoding="utf-8")}


@app.get("/evolution")
def evolution():
    _require_session()
    facts, history, _ = _state()
    path = _out() / "EVOLUTION.md"
    try:
        if not path.exists():
            meta = json.loads((_out() / "github_meta.json")
                              .read_text(encoding="utf-8"))
            path.write_text(tutor.generate_evolution(facts, history, meta),
                            encoding="utf-8")
    except (RuntimeError, ImportError) as e:
        raise HTTPException(503, str(e))
    return {"repo": facts["repo"], "markdown": path.read_text(encoding="utf-8")}


@app.post("/speak")
def speak(body: SpeakIn):
    import os
    if not os.environ.get("OPENAI_API_KEY"):
        raise HTTPException(503, "No OPENAI_API_KEY - use browser voice.")
    from openai import OpenAI
    audio = OpenAI().audio.speech.create(
        model="gpt-4o-mini-tts", voice="onyx", input=body.text[:3000])
    return Response(content=audio.read(), media_type="audio/mpeg")


@app.get("/")
def root():
    if FRONTEND.exists():
        return FileResponse(FRONTEND)
    return {"status": "ok", "hint": "frontend/index.html not found"}
