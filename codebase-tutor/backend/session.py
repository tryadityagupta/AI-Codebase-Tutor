"""
session.py - single-repo isolation.

The rule: the out/ directory holds state for exactly ONE repo at a time.
Loading a new repo first destroys every artifact of the previous one -
facts, history, FAISS index, chunks, generated docs - then writes a
session.json manifest identifying what is currently loaded.

Why a hard wipe instead of namespacing: the failure mode we're preventing
is silent cross-repo contamination (repo B's question answered from repo A's
stale index). Deleting state makes that failure structurally impossible;
namespacing merely makes it unlikely. Answers can only come from the one
repo in the session - defense in depth adds a repo tag on every chunk and
the repo name in every prompt.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

# Every file/dir any command can produce. If a new artifact is added to the
# pipeline, add it here - the wipe list IS the isolation guarantee.
STATE_FILES = [
    "facts.json", "history.json", "github_meta.json", "files.pkl",
    "code.faiss", "chunks.db", "bm25.pkl", "session.json",
    "ONBOARDING.md", "EVOLUTION.md", "brief.md", "diagrams.json",
    "video_script.json", "video_script.md",
]
STATE_DIRS = ["slides", "video"]


def reset_out(out: Path) -> None:
    """Remove all previous-repo state. Called before every new load."""
    out.mkdir(parents=True, exist_ok=True)
    for name in STATE_FILES:
        (out / name).unlink(missing_ok=True)
    for name in STATE_DIRS:
        shutil.rmtree(out / name, ignore_errors=True)


def write_session(out: Path, repo: str, source: str, facts: dict,
                  history: dict, repo_path: "Path | None" = None) -> dict:
    session = {
        "repo": repo,
        "source": source,
        "domain": facts.get("domain", "engineering"),
        # where the working clone lives (for the agent's git tools); may be
        # gone on a later process, so readers must check it still exists
        "repo_path": str(repo_path) if repo_path else None,
        "loaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": facts["stats"]["files"],
        "lines": facts["stats"]["total_lines"],
        "commits": history.get("commit_count", 0),
        "head": (history["commits"][-1]["short"]
                 if history.get("commits") else None),
    }
    (out / "session.json").write_text(json.dumps(session, indent=1),
                                      encoding="utf-8")
    return session


def read_session(out: Path) -> dict | None:
    p = out / "session.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
