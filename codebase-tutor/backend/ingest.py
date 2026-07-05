"""
ingest.py - gets raw material into the system.

Three sources, three functions:
  1. load_repo()          - a GitHub URL or a local folder -> a working copy on disk
  2. collect_files()      - walk the repo, keep readable source/doc files, skip junk
  3. extract_git_history()- every commit: who, when, what changed, plus real diffs
                            for the most significant commits

Plus one optional extra:
  4. fetch_github_meta()  - issues + pull requests via the GitHub REST API
                            (works unauthenticated on public repos, token optional)

Everything here is deterministic - no LLM calls. This layer only gathers facts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path

# What counts as "code" vs "docs". Everything else is ignored.
CODE_EXTS = {
    ".py": "python", ".js": "javascript", ".ts": "typescript", ".jsx": "javascript",
    ".tsx": "typescript", ".html": "html", ".css": "css", ".sql": "sql",
    ".sh": "shell", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml",
    ".json": "json", ".java": "java", ".go": "go", ".rs": "rust",
}
DOC_EXTS = {".md": "markdown", ".rst": "rst", ".txt": "text"}

# Directories that are never worth reading.
SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", ".mypy_cache", ".pytest_cache", ".idea", ".vscode",
}
MAX_FILE_BYTES = 200_000  # anything bigger is probably data/binary, not source


@dataclass
class RepoFile:
    path: str        # relative path inside the repo
    language: str    # "python", "markdown", ...
    kind: str        # "code" or "doc"
    lines: int
    content: str


def _force_rmtree(path: Path) -> None:
    """shutil.rmtree chokes on git's read-only files inside .git on Windows;
    clear the read-only bit and retry instead of silently leaving it behind."""
    def onerror(func, p, exc_info):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(path, onerror=onerror)


def load_repo(source: str, workdir: str | None = None) -> Path:
    """
    Accepts a GitHub URL or a local path. Returns a Path to the repo on disk.
    URLs get cloned (full history - we need it for the archaeology layer).
    """
    if workdir is None:  # portable: /tmp doesn't exist on Windows
        import tempfile
        workdir = os.path.join(tempfile.gettempdir(), "codebase_tutor")
    if re.match(r"^https?://", source):
        os.makedirs(workdir, exist_ok=True)
        parts = source.rstrip("/").removesuffix(".git").split("/")
        # owner__repo, so two owners' repos with the same name never collide
        name = "__".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
        dest = Path(workdir) / name
        if dest.exists():  # always re-clone: fresh HEAD, no stale state
            _force_rmtree(dest)
        subprocess.run(
            ["git", "clone", source, str(dest)],
            check=True, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        return dest
    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"No repo at {path}")
    return path


def collect_files(repo: Path) -> list[RepoFile]:
    """Walk the repo and read every source/doc file we care about."""
    out: list[RepoFile] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for fname in sorted(files):
            ext = Path(fname).suffix.lower()
            kind = "code" if ext in CODE_EXTS else "doc" if ext in DOC_EXTS else None
            if kind is None:
                continue
            fpath = Path(root) / fname
            try:
                if fpath.stat().st_size > MAX_FILE_BYTES:
                    continue
                content = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            out.append(RepoFile(
                # forward slashes ALWAYS, even on Windows - every layer
                # downstream (dependency graph, diagrams, citation refs)
                # keys on this path, and "backend\\main.py" breaks them all
                path=str(fpath.relative_to(repo)).replace("\\", "/"),
                language=CODE_EXTS.get(ext) or DOC_EXTS.get(ext, "text"),
                kind=kind,
                lines=content.count("\n") + 1,
                content=content,
            ))
    return out


# ---------------------------------------------------------------------------
# Git history
# ---------------------------------------------------------------------------

_COMMIT_SEP = "===COMMIT==="


def extract_git_history(repo: Path, max_commits: int = 400,
                        diffs_for_top: int = 25,
                        max_diff_chars: int = 6000) -> dict:
    """
    Parse `git log` into structured commits, oldest first:
        {sha, short, author, date, subject, body, files: [{path, added, deleted}], pr}
    Then attach truncated real diffs to the most significant commits
    (ranked by lines touched) - those diffs are what lets an LLM explain
    WHY an implementation was replaced, not just that it was.
    """
    fmt = f"{_COMMIT_SEP}%n%H%n%h%n%an%n%ad%n%s%n%b"
    raw = _git(repo, "log", "--reverse", f"--max-count={max_commits}",
               "--date=iso-strict", f"--pretty=format:{fmt}", "--numstat")

    commits = []
    for block in raw.split(_COMMIT_SEP):
        block = block.strip("\n")
        if not block:
            continue
        lines = block.split("\n")
        sha, short, author, date, subject = lines[:5]
        body_lines, files = [], []
        for line in lines[5:]:
            m = re.match(r"^(\d+|-)\t(\d+|-)\t(.+)$", line)
            if m:
                files.append({
                    "path": m.group(3),
                    "added": 0 if m.group(1) == "-" else int(m.group(1)),
                    "deleted": 0 if m.group(2) == "-" else int(m.group(2)),
                })
            elif line.strip():
                body_lines.append(line)
        pr = re.search(r"#(\d+)", subject + " " + " ".join(body_lines))
        commits.append({
            "sha": sha, "short": short, "author": author, "date": date,
            "subject": subject, "body": "\n".join(body_lines).strip(),
            "files": files,
            "churn": sum(f["added"] + f["deleted"] for f in files),
            "pr": int(pr.group(1)) if pr else None,
        })

    # Second pass: A/M/D status per file per commit (--numstat doesn't say
    # whether a file was created, modified, or deleted - the evolution
    # diagram needs to know when files were BORN and REMOVED).
    raw_status = _git(repo, "log", "--reverse", f"--max-count={max_commits}",
                      "--name-status", "--pretty=format:==%h")
    status_by_sha: dict[str, dict[str, str]] = {}
    cur = None
    for line in raw_status.splitlines():
        if line.startswith("=="):
            cur = line[2:].strip()
            status_by_sha[cur] = {}
        elif line.strip() and cur and "\t" in line:
            parts = line.split("\t")
            status_by_sha[cur][parts[-1]] = parts[0][:1]  # A / M / D / R
    for c in commits:
        smap = status_by_sha.get(c["short"], {})
        for f in c["files"]:
            f["status"] = smap.get(f["path"], "M")

    # Attach real (truncated) diffs to the biggest commits.
    for c in sorted(commits, key=lambda c: c["churn"], reverse=True)[:diffs_for_top]:
        diff = _git(repo, "show", c["sha"], "--patch", "--unified=1",
                    "--pretty=format:", "--no-color")
        c["diff"] = diff[:max_diff_chars]

    return {
        "commit_count": len(commits),
        "first_commit": commits[0]["date"] if commits else None,
        "last_commit": commits[-1]["date"] if commits else None,
        "commits": commits,
    }


def _git(repo: Path, *args: str) -> str:
    # encoding="utf-8" matters: on Windows, text=True defaults to cp1252 and
    # crashes on binary-ish diff bytes (PDFs, images). Git speaks UTF-8.
    res = subprocess.run(["git", "-C", str(repo), *args],
                         capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    return res.stdout or ""


# ---------------------------------------------------------------------------
# GitHub issues + PRs (optional enrichment)
# ---------------------------------------------------------------------------

def fetch_github_meta(source_url: str, token: str | None = None,
                      limit: int = 50) -> dict:
    """
    Pull issues and PRs from the GitHub API for extra 'why' context.
    Unauthenticated works for public repos (rate-limited); pass a token
    via GITHUB_TOKEN for private repos or heavy use.
    """
    m = re.search(r"github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$", source_url)
    if not m:
        return {"issues": [], "pulls": []}
    owner, name = m.group(1), m.group(2)
    token = token or os.environ.get("GITHUB_TOKEN")

    def get(url):
        req = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github+json",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        })
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read().decode())
        except Exception:
            return []

    base = f"https://api.github.com/repos/{owner}/{name}"
    issues = get(f"{base}/issues?state=all&per_page={limit}")
    pulls = get(f"{base}/pulls?state=all&per_page={limit}")
    slim = lambda x: {"number": x.get("number"), "title": x.get("title"),
                      "state": x.get("state"), "body": (x.get("body") or "")[:1500],
                      "created": x.get("created_at")}
    return {
        "issues": [slim(i) for i in issues if isinstance(i, dict) and "pull_request" not in i],
        "pulls": [slim(p) for p in pulls if isinstance(p, dict)],
    }


def files_to_json(files: list[RepoFile]) -> list[dict]:
    return [asdict(f) for f in files]
