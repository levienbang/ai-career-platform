# AI Career Intelligence Platform

**Ask the job market a question, drop in your CV, get matched jobs and the skills you are missing.**

An LLM-powered job platform built on **1,081 real IT job postings** from Vietnam and Europe.
It extracts skills from raw job descriptions, searches jobs by meaning, answers analytics
questions in natural language with safe SQL, and scores a CV against every job.

[![CI](https://github.com/levienbang/ai-career-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/levienbang/ai-career-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Qdrant](https://img.shields.io/badge/Qdrant-vector_search-DC244C)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)

> Jobs arrive from a separate data-engineering pipeline:
> **[Job-Data-Engineering-Pipeline](https://github.com/levienbang/Job-Data-Engineering-Pipeline)**
> (VietJobs dataset + Arbeitnow API → Bronze/Silver/Gold → this platform).

## Introduction

A chatbot for IT jobs in Vietnam that answers **only from real data**. One tool-calling agent
(Qwen3 235B on AWS Bedrock, LangGraph) decides each turn whether to look data up, match jobs
to the user's saved CV, or update the user's profile. Lookups run through a DeepSeek workflow:
a router, **Text-to-SQL** checked by an AST validator and run by a read-only user (with a
self-repair loop when the SQL is rejected), and **hybrid search** (BM25 + vectors, RRF, LLM
reranking) that says "no matching job" below a relevance threshold. A CV uploaded once becomes
**long-term memory**; skills mentioned later in the chat are added by the agent. Every change
is measured: a 32-case tool-use eval, an LLM-as-judge faithfulness eval, and Langfuse traces
of cost and latency.

<img src="docs/images/architecture.png" width="100%" alt="Architecture: user and Chainlit chat, FastAPI routes in Docker Compose, ingestion, self-correction, RAG and user memory; the agent system (Qwen3 chat agent with five tools and the DeepSeek data workflow); model factory and LLM providers (Bedrock, DeepSeek, Gemini); PostgreSQL, Qdrant and SQLite storage; CI/CD, Langfuse observability and secrets">

<sub>Diagram source: [`docs/images/architecture.html`](docs/images/architecture.html) (HTML + inline SVG logos, rendered with headless Chrome).</sub>

![The chat answers an internship job count question with the SQL the LLM wrote and the result table](docs/images/chat-sql-chainlit.png)

*"Có bao nhiêu job thực tập?": the agent looks it up, shows the SQL the LLM wrote, and answers from the result row.*

---

## What you can do

| You do | The platform | Example |
|---|---|---|
| **Ask an analytics question** | Router picks SQL, LLM writes a query, a validator checks it, a read-only user runs it | *"Có bao nhiêu job thực tập?"* → `47` |
| **Search in plain words** | Keyword (BM25) + vector search, fused with RRF, optional LLM reranking | *"lập trình ứng dụng cho điện thoại chạy hệ điều hành của Google"* → Android jobs |
| **Drop a CV (PDF) once** | Extracts skills with evidence and saves them as your profile; later chats use it without a new upload | *"Hôm nay có job mới nào hợp em ở HCM?"* → jobs ranked by meaning **and** skill fit |
| **Check a skill gap** | Compares your saved profile with the jobs you name | *"Em còn thiếu skill gì cho job 12?"* → missing required / preferred skills |
| **Tell it about yourself** | The chat model decides to update your profile (skills, role, city, years) and says what changed | *"Em mới học Kubernetes, giờ muốn làm DevOps"* → profile updated, then matched |

All of it is available through a FastAPI backend (`/docs`) and a **ChatGPT-style chat (Chainlit)** with admin buttons for stats, skill review, indexing and imports.

![A paraphrased mobile development question returns Android jobs with rerank scores](docs/images/chat-search-chainlit.png)

*A question that describes Google’s phone operating system without naming it returns Android jobs, reranked by DeepSeek.*

![Jobs matched to a saved CV profile with fit scores, matched and missing skills](docs/images/cv-match-chainlit.png)

*After a fictional CV is uploaded once, the agent calls `match_my_cv`: jobs ranked by fit with matched and missing required skills.*

---

## How it works

### The big picture

See the [architecture diagram](#introduction) at the top.

### Importing a job: from raw text to clean, searchable data

```mermaid
flowchart TD
    A[Raw job record] --> B{Seen before?<br/>raw hash · source URL}
    B -- yes --> SKIP[Skip: no LLM call]
    B -- no --> C{Source already<br/>lists skills?}
    C -- yes --> FAST[Fast path: parse skills, no LLM]
    C -- no --> LLM[DeepSeek extracts skills + experience<br/>8 jobs per call · retry · split on failure]
    FAST --> G
    LLM --> G[Guard: title, company, location,<br/>description always kept from the source]
    G --> N[Skill normalization<br/>match key → alias table → new skill]
    N --> E{Skill mentioned<br/>in the job text?}
    E -- no --> DROP[Drop: no evidence]
    E -- yes --> DB[(Save job + skills)]
    DB --> IDX[Embed only new/changed jobs → Qdrant]
```

### Answering a question

```mermaid
flowchart LR
    Q[Question] --> R{LangGraph router}
    R -- "how many / which / top" --> SQL[LLM writes SQL]
    SQL --> V[Validator: 1 SELECT,<br/>table/column/function allowlist]
    V --> RO[(Read-only DB user<br/>row limit · timeout)]
    R -- "find jobs like…" --> H[BM25 + vector → RRF → rerank]
    R -- both --> SQL
    R -- both --> H
    RO --> ANS[Answer built from tool results,<br/>not free LLM text]
    H --> ANS
```

### Matching a CV (saved profile)

```mermaid
flowchart LR
    PDF[CV PDF in the chat] --> T[pdfium: text layer<br/>Gemini OCR if scanned]
    T --> X[DeepSeek: skills with a verbatim quote,<br/>years, desired roles, cities if stated]
    X --> SK[Map skills to the job taxonomy<br/>fewer than 3 → not saved]
    SK --> DB[(user_profiles)]
    Q["Chat: job nào hợp em ở HCM?"] --> M[match_my_cv tool]
    U["Chat: em mới học Kubernetes"] --> UP[update_profile tool<br/>LLM decides · source = chat]
    UP --> DB
    DB --> M
    M --> S["Score = 0.6 × meaning + 0.4 × skill fit<br/>filters: city, jobs added in N days"]
    S --> OUT[Ranked jobs · matched / missing skills]
```

---

## Results on real data

Measured on the real VietJobs IT corpus with rule-based labels frozen on the first 941 jobs
([`evaluation/real_cases.json`](evaluation/real_cases.json), script
[`evaluation/evaluate_real_data.py`](evaluation/evaluate_real_data.py)):

| Check | Result |
|---|---|
| Router picks the right tool (SQL / search / both) | **12 / 12** |
| Generated SQL returns the right number | **5 / 5** (all queries validated read-only) |
| Search, query names the skill — precision@5 | BM25 0.96 · vector 1.00 · hybrid 1.00 · + cross-encoder 0.96 |

Paraphrased queries (no skill names), 1081 jobs in the index, Apple M1:

| Method | precision@5 | MRR@10 | median latency |
|---|---|---|---|
| BM25, regex tokens | 0.30 | 0.44 | ~0.4 s |
| BM25 + pyvi compounds | 0.38 | 0.66 | ~0.2 s |
| Vector (Gemini embedding) | **0.88** | 1.00 | ~0.6 s |
| Hybrid RRF | 0.74 | 1.00 | ~0.4 s |
| Hybrid RRF, pyvi BM25 | 0.70 | 1.00 | ~0.4 s |
| Hybrid + `bge-reranker-v2-m3` (local) | 0.80 | 0.93 | ~4.8 s |
| Hybrid + reranker on 200-word chunks | 0.76 | 0.93 | ~7.9 s |

**What the numbers say:** keyword search collapses when users describe a job instead of naming
the skill ("phone OS made by Google" shares no words with "Android"); vector search keeps working.
Vietnamese word segmentation (pyvi) lifts BM25 but not the fused result. The local cross-encoder
recovers part of what equal-weight RRF loses, yet still trails pure vector search and costs ~4 s
on CPU/MPS. A manual 0/1/2 relevance pass over the pooled top-5 (one annotator) agrees: nDCG@5
dense 0.83 · cross-encoder 0.72 · hybrid 0.67. The reranker rarely surfaces unrelated jobs
(≥partial 0.92) but prefers adjacent roles, e.g. tabular Data Scientist jobs for a neural-network
query. `evaluation/evaluate_judge.py` repeats this with an LLM judge at scale.

---

## Engineering highlights

- **The LLM is never trusted blindly.** Extracted skills must appear in the job text; company,
  title and description always come from the source; CV skills need a verbatim quote.
- **Safe text-to-SQL.** One `SELECT` parsed with `sqlglot`, allowlisted tables/columns/functions,
  a read-only database user, row limit and statement timeout.
- **Skill normalization in three cost tiers:** a match key (`Scikit-learn` = `scikit learn`) →
  a curated alias file → LLM alias learning with confidence thresholds, a blocklist and human review.
- **Pay once.** Duplicates are dropped *before* the LLM, indexing only embeds new or changed jobs,
  and alias decisions are cached.
- **Fails loudly, recovers safely.** Bounded retries for transient errors only, batch splitting to
  isolate a bad record, resumable indexing, idempotent imports.
- **Ready for the public internet.** Admin key for writes, per-client and daily limits on routes
  that spend paid API calls, password login on the chat.
- **Evaluation beyond silver labels.** An LLM judge grades pooled (query, job) pairs 0/1/2 for
  judged precision/nDCG and Cohen's kappa against the rule-based labels, with a blind 30-pair human
  sheet.
- **Chat eval that found a real hallucination.** Short follow-ups ("thế còn Golang?") made the
  chat model invent counts in 3 of 16 cases; replaying earlier lookups as tool calls fixed it (16/16).
- **498 offline tests** in CI (fake LLM/embeddings, SQLite, in-memory Qdrant) — no keys, no cost.

---

## Quick start

```bash
cp .env.example .env            # add DEEPSEEK_API_KEY and EMBEDDING_API_KEY (Google)
docker compose up --build -d    # API + PostgreSQL + Qdrant
docker compose exec api python -m scripts.load_demo_jobs   # demo corpus (or import real jobs)
docker compose exec api python -m scripts.index_jobs

cd chat && cp .env.example .env && uv run chainlit run app.py --port 8502   # → http://localhost:8502, admin / admin
```

Optional local models (host machine, not the Docker image):

```bash
uv sync --extra rerank                            # torch + sentence-transformers
# bge-reranker-v2-m3 (~2.3 GB) downloads to the Hugging Face cache on first use
# .env: RERANKER_PROVIDER=cross_encoder  KEYWORD_TOKENIZER=pyvi  CV_OCR_ENABLED=true
uv run python -m evaluation.evaluate_real_data      # dry-run; --run compares all retrieval methods
uv run python -m evaluation.evaluate_judge          # dry-run; --run = 54 DeepSeek calls, then cached
```

PDF text comes from the PDF's own text layer (pypdfium2, no model). Scanned CVs: when it has
no text layer (under 50 characters), a Gemini vision model (`CV_OCR_MODEL`, same key as
the embeddings) transcribes the PDF, then extraction and the evidence check run as usual.

API docs: <http://localhost:8000/docs>. Real jobs come from the
[pipeline repo](https://github.com/levienbang/Job-Data-Engineering-Pipeline) via `POST /jobs/import`.

<img src="docs/images/api-docs-v2.png" width="700" alt="Swagger API documentation: jobs import, search index, agent chat, profile and admin endpoints">

## Tech stack

| Layer | Tools |
|---|---|
| API | FastAPI, Pydantic, SQLAlchemy, Alembic |
| Data | PostgreSQL 17, Qdrant |
| AI | DeepSeek (`deepseek-v4-flash`) via LangChain, Google `gemini-embedding-001`, LangGraph, pypdfium2, sqlglot; optional local `BAAI/bge-reranker-v2-m3` (sentence-transformers), pyvi, Gemini OCR for scanned CVs |
| UI | Chainlit (chat history in SQLite) |
| Ops | Docker Compose, uv, Ruff, Pytest, GitHub Actions |

## Project layout

```
app/
  api/         HTTP routes (thin)
  ingestion/   import pipeline: dedup → extraction → normalization → persist
  retrieval/   BM25, dense, RRF fusion, reranker, Qdrant indexing
  cv/          PDF → text → extraction → skill gap → job matching
  skills/      taxonomy, alias learning, human review
  graph/ tools/  LangGraph agent, SQL and search tools
scripts/       operations: sync skills, index, learn/review aliases
evaluation/    labelled cases and evaluation scripts
chat/          Chainlit chat UI with admin buttons
```

## Known limitations

- Import is synchronous; at high volume it should move to a queue with background workers.
- BM25 scores every job per query (tokens are cached per document); a full-text index would be needed at scale.
- Job descriptions lose line breaks at ingestion, so chunks follow sentences, not sections.
- The local cross-encoder is an optional extra (`uv sync --extra rerank`) that the Docker image
  does not ship. Scanned CVs are sent to Google for OCR (Gemini flash-lite, about 7 s with extraction).
- Job expiry is not modelled yet; closed postings stay searchable.
- Rate limits are in memory (one API process); behind the chat they act as one global limit.

---

**Deeper details** — settings, design decisions, milestone notes: [docs/REFERENCE.md](docs/REFERENCE.md) ·
deploy: [docs/DEPLOY.md](docs/DEPLOY.md) · scripts: [scripts/README.md](scripts/README.md) · chat: [chat/README.md](chat/README.md)
