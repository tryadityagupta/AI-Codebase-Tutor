# AI Codebase Tutor

**An AI onboarding tutor for unfamiliar codebases.** Point it at any GitHub
repo (URL or zip) and it gives you what a senior engineer would on your first
day: an architecture walkthrough, plain-English answers about the code, the
*history* of why the code became what it is, architect-style diagrams, and a
narrated tutorial video — with every repository claim cited to the exact file
lines or commit that prove it.

Built because new engineers spend weeks reverse-engineering repos that a good
mentor could explain in an afternoon — and that mentor's knowledge usually
lives only in their head.

## Project layout

```
AI-Codebase-Tutor/
└── codebase-tutor/
    ├── backend/          # the engine: ingestion, AST facts, RAG, tutor, diagrams, video
    ├── frontend/         # single-file web UI (chat · diagrams · docs · voice)
    ├── out/              # per-session state (wiped on every repo switch)
    ├── .env              # your OPENAI_API_KEY lives here (gitignored)
    └── requirements.txt
```

## Setup (once, from `codebase-tutor/`)

```bash
python -m venv venv
source venv/Scripts/activate      # Windows Git Bash / MINGW64
# venv\Scripts\activate           # Windows cmd / PowerShell
# source venv/bin/activate        # macOS / Linux

pip install -r requirements.txt
cp .env.example .env              # then paste your OpenAI key into .env
```

The CLI and server load `.env` automatically; `.env` is gitignored, so your
key never reaches the repo.

## Web UI

```bash
python -m backend serve --out out/ --port 8000
# open http://localhost:8000
```

Load any repo by GitHub URL or zip upload, then work in three tabs:

- **Chat** — ask anything, and the answer **streams in live** (token by
  token, like ChatGPT). By default the tutor runs as an **agent**: instead of
  retrieving once, it investigates in multiple hops — searching, reading a
  file or symbol, checking a function's callers, examining a specific commit —
  and shows each step live before answering, exactly like a senior engineer
  digging through an unfamiliar repo. Set `AGENT_MODE=off` for the simpler
  one-shot retrieve-then-answer path. Retrieval runs first, so the evidence chips appear
  *before* the text; the Ask button becomes **Stop** mid-answer (partial
  output is kept, never discarded), and interruptions or errors recover
  gracefully while preserving whatever already streamed. Markdown renders
  progressively as tokens arrive. Multi-part questions are split into focused
  retrieval queries under the hood; follow-ups work because the last few
  turns travel with each question. Repository claims carry `[file:lines]` /
  `[commit sha]` citations; general concepts ("what is a text splitter?",
  "could we use Cohere reranking?") get a proper explanation marked as
  background, tied back to the repo where the evidence allows. Every answer
  has a speak button (OpenAI TTS with a key, the browser's voice without).
- **Diagrams** — three architect-style views: a **layered/system-story
  architecture**, the **module map**, and an **evolution map**. See below.
- **Docs** — the generated `ONBOARDING.md` walkthrough and `EVOLUTION.md`
  git-archaeology story, cached until you load another repo.

### Adaptive theming

The UI re-skins itself to the loaded repo's domain, classified
deterministically from its dependencies, README, and file names — no API key
needed, so the theme applies the instant a repo loads. The default and
flagship look is **AI / ML**: a premium dark aesthetic with glassmorphism
panels, a cyan→indigo gradient identity, gentle motion, and an animated
neural-mesh backdrop (which honors `prefers-reduced-motion` and pauses when
the tab is hidden). Four more ship in the box — **engineering** (clean
terminal grid), **finance** (market green, dashboard feel), **healthcare**
(calm medical teal), and **craft** (warm workshop wood) — and a selector in
the header lets you pin any theme or leave it on `auto`. The classified
domain shows in the session card.

**One repo at a time, enforced.** Loading a new repo wipes every artifact of
the previous one — facts, history, FAISS index, cached docs, chat memory —
before a byte of the new repo is ingested. On top of the wipe: every chunk
is tagged with its repo, every prompt names the repo it's scoped to, and
`/ask` cross-checks retrieved sources against the session. Zips without a
`.git` folder still get full Q&A and architecture/flow diagrams; only the
history features go quiet, and the tutor says so instead of inventing one.

## CLI (same engine, no browser)

```bash
python -m backend analyze https://github.com/user/repo --out out/
python -m backend walkthrough --out out/     # ONBOARDING.md
python -m backend history --out out/         # EVOLUTION.md
python -m backend index --out out/           # build the Q&A index
python -m backend ask "why was X replaced?" --out out/
python -m backend video-script --out out/    # scenes + slides
python -m backend render-video --out out/    # narrated mp4
```

`analyze` and `video-script --offline` run with no API key at all.

## Evaluation (the scoreboard)

Every retrieval upgrade — hybrid, reranking, graph expansion — is measured, not
asserted. The harness runs a golden Q&A set and reports:

- **Retrieval metrics** (deterministic, no API key): `hit_rate@k`, `recall@k`,
  `mrr` — did the pipeline retrieve the chunks a human marked relevant?
- **Answer metrics** (LLM-judged, needs a key): `faithfulness` (are the
  answer's claims grounded in the retrieved evidence?) and `answer_relevance`.

The point is comparison — `--compare` scores every retrieval variant
side by side so you can see which upgrade moved which number:

```bash
# after `analyze` + `index` on a repo, from codebase-tutor/:
python -m backend eval --out out/ \
  --golden backend/eval_sets/portfolio_ai.json --compare

# add LLM-judged answer quality for one config:
python -m backend eval --out out/ \
  --golden backend/eval_sets/portfolio_ai.json --config full --answers \
  --json-out eval_results.json
```

Write your own golden set as a JSON list of
`{question, expected_refs, reference_answer}` — see
`backend/eval_sets/portfolio_ai.json` for the format.

## How it works

```
repo URL / zip / local path
        │
        ▼
┌─────────────────────┐     ┌──────────────────────────┐
│ ingest.py           │     │ analyze.py (facts engine)│
│ files · git log     │────▶│ AST module map · dep     │
│ diffs · A/M/D per   │     │ graph · entry points ·   │
│ file · issues/PRs   │     │ API routes · call map    │
└─────────────────────┘     └────────────┬─────────────┘
        │        facts.json + history.json
        │        (session.py wipes ALL of this on every repo switch)
        ▼                   ┌────────────┼──────────────┬─────────────┐
┌──────────────┐   ┌────────▼──────┐  ┌──▼──────────┐  ┌▼───────────┐
│ knowledge.py │   │ tutor.py      │  │ diagrams.py │  │ video.py   │
│ symbol-level │   │ walkthrough · │  │ layered arch│  │ script ·   │
│ chunks →     │   │ evolution ·   │  │ · flow ·    │  │ slides ·   │
│ FAISS index  │   │ Q&A w/ memory │  │ eras        │  │ TTS+ffmpeg │
└──────┬───────┘   └───────────────┘  └─────────────┘  └────────────┘
       ▼                    (api.py serves all of it + frontend/)
  ask() → streamed NDJSON: sources first, then answer tokens, with
          [backend/main.py:101-141] / [commit 3bc14b3] citations
```

**The design rule that matters:** the LLM never free-associates about the
repo. Deterministic layers extract *verified facts* first; every prompt
receives those facts and must cite them or say the evidence doesn't exist.
General engineering knowledge is welcome — but it's labeled as background,
never dressed up as a repository fact.

Other decisions, briefly:

- **Hybrid retrieval + reranking.** Two retrievers over the same chunks, fused
  with Reciprocal Rank Fusion: semantic (OpenAI embeddings + FAISS) for
  concepts, and lexical (BM25, no API key) for exact identifiers, error
  strings, and env var names that embeddings blur — with a code-aware
  tokenizer that splits `camelCase`/`snake_case` names so a rare symbol like
  `asimilarity_search` is findable however the question phrases it. The fused
  candidate list is then reranked by a cross-encoder (Cohere Rerank or a local
  bge-reranker) for top-k precision. Every stage degrades gracefully: either
  retriever can be absent, and reranking is optional — with no backend
  configured, the fused order is used as-is.
- **Multi-query retrieval.** A five-part question embedded as one vector
  retrieves mush. The tutor splits compound questions into focused queries,
  searches each, and merges the evidence.
- **Conversation memory, kept honest.** The last few turns travel with each
  question so follow-ups work — but prior answers are context, not evidence:
  the tutor re-verifies referenced claims against retrieval before repeating
  them.
- **Symbol-level chunking.** One chunk per function/class (AST line ranges),
  per doc section, per commit — so answers can cite complete, real units.
- **Deterministic diagrams.** An architecture diagram is exactly the artifact
  that must never be hallucinated, so all three are computed from the facts,
  not generated by the model.
- **Diffs for the biggest commits only** — churn-ranked, so the archaeology
  focuses on the changes that shaped the architecture.

## Limitations (honest ones)

- Deep AST analysis is Python-first; other languages get file-level treatment.
- The "why" reconstruction is only as good as commit messages, PRs, and code
  comments. Thin history → the tool says so instead of inventing reasons.
- "What breaks if I change X" reasons from imports and retrieved call sites —
  a guide for where to look, not a substitute for tests.

## Roadmap

- ~~Hybrid retrieval (BM25 + FAISS, RRF fusion)~~ ✓ done
- ~~Reranking (Cohere Rerank or local bge-reranker cross-encoder) over the
  fused candidate list~~ ✓ done
- ~~Graph-aware retrieval: expand hits along the AST call graph so "what breaks
  if I change X" pulls X's real callers~~ ✓ done
- ~~A RAGAS-style evaluation harness (retrieval metrics + LLM-judged
  faithfulness/relevance, with config toggles to compare retrieval variants)~~
  ✓ done
- ~~An agentic tool-loop (search / read_file / git_show / who_calls …) so the
  tutor investigates in multiple hops instead of retrieving once~~ ✓ done
- Tree-sitter parsers for JS/TS/Java/Go symbol-level analysis
- Scale infra (in progress): ~~SQLite-backed chunk storage (lazy indexed
  lookups instead of loading the whole repo per request)~~ ✓ done; next: HNSW
  index for sub-linear vector search, incremental re-embedding keyed on git
  blob hash