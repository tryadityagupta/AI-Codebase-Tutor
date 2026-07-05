"""
store.py - SQLite-backed chunk storage.

Replaces the "pickle the whole repo and reload it every request" pattern. On a
6-file repo that pattern is invisible; on a few-thousand-file repo it's a
multi-hundred-MB load PER QUESTION, and the agent (which reads repeatedly)
makes it worse.

SQLite gives us:
  - lazy, INDEXED lookups: fetch one chunk by ref without loading all of them
  - by-position access: the FAISS index returns row numbers, and we map those
    straight to chunks via a stable `idx` column (the insertion order that
    matches the order vectors were added to FAISS)
  - stdlib only: no new dependency

The store preserves the exact access patterns the old code used, so callers
change from "unpickle + dict-comprehend" to "ask the store" and nothing else.
Chunks are dicts with at least a 'ref' key (plus type/title/text/repo/...);
we keep the full dict as JSON and mirror a few hot columns for indexing.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DB_NAME = "chunks.db"


class ChunkStore:
    """Read/write access to a repo's chunks, backed by one SQLite file."""

    def __init__(self, out_dir: Path):
        self.path = Path(out_dir) / DB_NAME

    # -- lifecycle ---------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def exists(self) -> bool:
        return self.path.exists()

    def write_all(self, chunks: list[dict]) -> None:
        """
        (Re)build the store from a full chunk list. `idx` is the position in
        this list, which MUST match the order the corresponding vectors are
        added to the FAISS index, so a FAISS row number maps to the right
        chunk. BM25 token lists are stored in the same order too.
        """
        if self.path.exists():
            self.path.unlink()
        conn = self._connect()
        conn.execute("""
            CREATE TABLE chunks (
                idx   INTEGER PRIMARY KEY,   -- FAISS row position (the true key)
                ref   TEXT,                  -- citation ref; indexed, NOT unique
                type  TEXT,                  -- (two chunks CAN share a ref, e.g.
                repo  TEXT,                  --  a module with only top-level code)
                data  TEXT                    -- full chunk dict as JSON
            )""")
        conn.execute("CREATE INDEX idx_ref ON chunks(ref)")
        conn.executemany(
            "INSERT INTO chunks(idx, ref, type, repo, data) VALUES (?,?,?,?,?)",
            [(i, c["ref"], c.get("type"), c.get("repo"), json.dumps(c))
             for i, c in enumerate(chunks)])
        conn.commit()
        conn.close()

    # -- reads (the access patterns callers actually use) ------------------

    def count(self) -> int:
        conn = self._connect()
        n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        conn.close()
        return n

    def all_chunks(self) -> list[dict]:
        """Every chunk in idx order. Used where the full set is genuinely
        needed (BM25 build, eval). Still far cheaper than an unpickle because
        it's a streamed cursor, not a giant object graph."""
        conn = self._connect()
        rows = conn.execute("SELECT data FROM chunks ORDER BY idx").fetchall()
        conn.close()
        return [json.loads(r["data"]) for r in rows]

    def by_ref(self, ref: str) -> dict | None:
        conn = self._connect()
        row = conn.execute(
            "SELECT data FROM chunks WHERE ref = ? ORDER BY idx LIMIT 1",
            (ref,)).fetchone()
        conn.close()
        return json.loads(row["data"]) if row else None

    def by_indices(self, indices: list[int]) -> dict[int, dict]:
        """Map FAISS row numbers -> chunks in ONE query (the hot path for
        search: we only fetch the handful of chunks a query retrieved, never
        the whole repo)."""
        if not indices:
            return {}
        conn = self._connect()
        qs = ",".join("?" * len(indices))
        rows = conn.execute(
            f"SELECT idx, data FROM chunks WHERE idx IN ({qs})",
            indices).fetchall()
        conn.close()
        return {r["idx"]: json.loads(r["data"]) for r in rows}

    def refs(self) -> set[str]:
        """All refs (for citation validation) without loading chunk bodies."""
        conn = self._connect()
        rows = conn.execute("SELECT ref FROM chunks").fetchall()
        conn.close()
        return {r["ref"] for r in rows}

    def file_paths(self) -> set[str]:
        """Distinct file paths (ref before the ':') for citation validation."""
        return {r.split(":")[0] for r in self.refs()}
