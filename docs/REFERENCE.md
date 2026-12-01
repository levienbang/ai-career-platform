# Technical reference

> Detailed notes moved from the original README: settings, design decisions and
> per-milestone behaviour. Start with the [project README](../README.md).

Milestones 1–5 provide the FastAPI/PostgreSQL foundation, structured job ingestion,
BM25 and dense retrieval, Reciprocal Rank Fusion (RRF), bounded reranking, independent
SQL/search tools, and a LangGraph router. Milestone 6 adds a one-request CV PDF
skill-gap report. Frontend and application tracking remain out of scope.

## Run with Docker Compose

```bash
cp .env.example .env
docker compose up --build -d
docker compose exec api python -m scripts.load_demo_jobs
docker compose exec api python -m scripts.index_jobs
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

Swagger UI is available at <http://localhost:8000/docs>.

`/health` checks the API process. `/ready` checks PostgreSQL and Qdrant and returns
503 if either dependency is unavailable; Compose uses `/ready` for the API
healthcheck. Existing volumes are retained by normal `up --build` commands.

## Public deployment guards

All are off by default so local development is unchanged; set them before
exposing the API or demo on the Internet.

| Variable | Default | Effect |
|---|---|---|
| `ADMIN_API_KEY` | empty | When set, `POST /jobs/import` and `POST /search/index` require header `X-API-Key` (401 otherwise). Crawl sends it from `AI_PLATFORM_API_KEY`. |
| `PUBLIC_RATE_LIMIT_PER_MINUTE` | 0 | Per-client limit for routes that spend DeepSeek or embedding calls: `/agent/chat` and `/profile/cv` (429 + `Retry-After`). |
| `PUBLIC_DAILY_LIMIT` | 0 | Shared daily cap across all clients for the same routes. |
| `CHAT_PASSWORD` (chat) | `admin` | Login for the Chainlit chat (one account, also the admin). Refused in production. |

Limits are in memory for one API process. Behind a reverse proxy, run uvicorn
with `--proxy-headers` so the client address is the real visitor, not the proxy.

## Architecture

```mermaid
flowchart LR
  U[Swagger / FastAPI] --> I[Job ingestion]
  I --> P[(PostgreSQL: jobs and skill taxonomy)]
  P --> X[Explicit index operation]
  X --> Q[(Qdrant: job vectors)]
  U --> A[LangGraph router]
  A --> S[Validated SQL tool]
  S --> P
  A --> R[Keyword + dense + RRF + reranker]
  R --> P
  R --> Q
  U --> C[CV PDF loader → structured extractor → evidence and alias check → skill gap]
  C --> P
```

Routes and tools are kept separate so SQL safety, retrieval, and CV scoring can be
tested without a model call. The CV endpoint reads a PDF in memory and does not
persist its text or extracted profile. Indexing is explicit after import, so a
new PostgreSQL job is not searchable in Qdrant until indexed.

System prompts live in `app/prompts/`, one Markdown file each, loaded by
`load_prompt(name)`; code keeps only the short human-message templates that carry
variables. After editing a prompt, rerun the evaluation that covers it and restart the
API (prompts are read once per process):

| Prompt | Used by | Evaluation to rerun |
|---|---|---|
| `chat_system.md` | chat model (`app/graph/chatbot.py`) | `evaluation.evaluate_chat` |
| `router.md` | route SQL / search / both | `evaluation.evaluate_routing` |
| `sql_writer.md` | text-to-SQL | `evaluation.evaluate_real_data` |
| `rerank.md` | LLM reranker | `evaluation.evaluate_rerank_pools --run` |
| `job_extract.md` | job import | (imports; no frozen set) |
| `cv_extract.md` | CV upload | (no frozen set) |
| `skill_learning.md` | alias learning | (no frozen set) |

## Fast development with Docker

Build the development image once, then run Compose with source mounts and Uvicorn
reload:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build -d
```

After the first build, ordinary Python changes under `app/`, `scripts/`,
`evaluation/`, or `tests/` are visible inside the container immediately. Changes in
`app/` automatically restart Uvicorn; no image rebuild is needed:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
docker compose -f docker-compose.yml -f docker-compose.dev.yml logs -f api
docker compose -f docker-compose.yml -f docker-compose.dev.yml exec api pytest -q
```

Rebuild the dev image only after changing `pyproject.toml`, the Dockerfile, Python
version, or another system dependency. Use plain `docker compose up --build -d` when
you intentionally want to verify the production-style image without source mounts.

## Local development

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
alembic upgrade head
python -m scripts.load_demo_jobs
uvicorn app.main:app --reload
```

Run checks:

```bash
ruff check .
ruff format --check .
pytest                     # everything
pytest tests/unit          # pure functions, fakes only: no database, API or Qdrant (~4 s)
pytest tests/integration   # SQLite session, in-memory Qdrant, FastAPI TestClient, migrations
```

`tests/unit` and `tests/integration` share the fakes in `tests/conftest.py` and
`tests/factories.py`. A file with both kinds of test is split by name, for example
`tests/unit/test_keyword_tokenizer.py` and `tests/integration/test_keyword_tokenizer.py`.
Model quality (P@5, nDCG, routing accuracy) is measured separately by the scripts in
`evaluation/`, not by pytest.

The database URL defaults to local PostgreSQL and can be overridden with
`DATABASE_URL`.

## Real jobs from Crawl and CV matching

Apply the latest migration before importing. In the separate Crawl repository,
export and deliver VietJobs records with the `extended` payload profile and
JSON null for missing companies. On a fresh database, seed only the taxonomy so
the demo jobs do not affect real-data CV matches. Then index the imported jobs before
requesting CV matches:

```bash
# LLM repository, before delivery
uv run alembic upgrade head
uv run python -m scripts.sync_skills

# Crawl repository
DELIVERY_PAYLOAD_PROFILE=extended DELIVERY_MISSING_COMPANY=send_null \
  python -m job_pipeline export --source vietjobs
python -m job_pipeline deliver --source vietjobs --endpoint http://localhost:8000/jobs/import

# LLM repository
uv run python scripts/index_jobs.py
curl -F 'file=@cv.pdf' -F 'user_id=me' http://localhost:8000/profile/cv   # then ask the chat
```

`company` can be null. Skills with `origin=extracted` came from job text;
`skill_decisions` now records whether learning classified them as new or pending. Skills proposed by
the extractor without a matching mention in the source job are discarded.
CV matching combines dense semantic similarity with required and preferred
skill coverage; it does not compare years of experience or call the LLM
reranker. `CV_MATCH_CANDIDATES` controls the candidate pool (default 50), and
`CV_MATCH_SEMANTIC_WEIGHT` controls the semantic share of the final score
(default 0.6). Re-index all jobs after this milestone because the search
document no longer includes minimum experience.

## CV skill gap

Set `DEEPSEEK_API_KEY` in `.env` for CV structured extraction. Seed jobs and taxonomy
first. A CV is uploaded once as the user's saved profile (see "Saved profile (CV memory)");
the chat's `skill_gap_for` tool then compares it with the jobs the user names, and the
gap logic (`app/cv/gap.py`) is the same one the seed evaluation scores.

The PDF is limited by `MAX_CV_BYTES` and `MAX_CV_PAGES`. A skill counts only when
the extractor supplies a quote found in the PDF text and that quote names the
canonical skill or an existing alias. Unknown skills are reported separately.
Each job's score is `0.8 × required coverage + 0.2 × preferred coverage`;
weights are renormalized if one group has no requirements. A job with no skill
requirements scores zero. Market frequency is the share of selected jobs missing
that skill. The CV text is never stored; the saved profile keeps only the extracted facts.

A scanned PDF (no text layer) is transcribed by Gemini (`CV_OCR_MODEL`, 1 request) before
extraction. On a rendered Vietnamese CV both `gemini-3.5-flash` and the default
`gemini-3.5-flash-lite` read all 9 skills, the years, role and city; the whole upload took
33 s with flash and 6.5 s with flash-lite (OCR 636 input + 73 output tokens, $0.0004). Skills expressed without a configured alias can still be missed. Evidence checking blocks invented skills but cannot prove that a skill
was used proficiently.

## Job ingestion

Synchronize the reviewed skill taxonomy before importing real jobs:

```bash
docker compose exec api python -m scripts.sync_skills
```

This command creates or updates curated skills, merges extracted synonyms, and
adds aliases without creating companies or jobs. It is idempotent and works on
an existing database. `data/taxonomy/skill_aliases.json` is the single reviewed
source; `data/taxonomy/skill_alias_blocklist.json` keeps distinct concepts apart.
`SKILL_DATA_DIR` defaults to `data/taxonomy` relative to the working directory,
including when empty. Maintenance scripts locate these files relative to their
own location.

For demo/evaluation only, use `python -m scripts.load_demo_jobs` on an isolated
database. It synchronizes skills first and loads the 12 jobs from
`data/examples/demo_jobs.json` in one transaction. Do not mix them with real
Crawl data. `data/examples/sample_jobs.json` and `.csv` are import examples and
test fixtures, loaded through `/jobs/import` rather than the demo command.
See [scripts/README.md](../scripts/README.md) for every maintenance command.

Configure chat inference in `.env`:

```dotenv
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_STRUCTURED_OUTPUT_METHOD=function_calling
DEEPSEEK_THINKING=disabled
LLM_MAX_RETRIES=2
LLM_BATCH_SIZE=8
LLM_REQUESTS_PER_MINUTE=0
LLM_STRUCTURED_FAST_PATH=true
```

All chat and structured extraction calls (job extraction, CV extraction, agent
router, SQL generator, reranker) use the single `DEEPSEEK_MODEL`. Only embeddings
use Google. Timeouts and retries still apply per component.

### Chat (`POST /agent/chat`)

The chat UI calls `/agent/chat` with the message and the last turns as text
(`{"message": ..., "history": [{"role": "user"|"assistant", "content": ..., "lookups": [...]}]}`;
`lookups` lists the questions an assistant turn sent to the tool). A chat
model (`app/graph/chatbot.py`, a small LangGraph loop) either answers directly
(greetings, what the assistant can do) or calls one tool, `query_job_data`, which runs
the agent above (router → SQL / search) on a standalone question it
writes itself. It then replies from that result. The response carries `answer`,
`tool_runs` (each a full agent result, rendered as tables under the reply),
`warnings`, `llm_calls`, and the context meter: `context_tokens` (prompt tokens of the
last chat call, as the provider reported them), `context_limit`, `tokens_used` (all chat
tokens this turn) and `history_dropped`. The chat UI no longer prints it under every
reply: the chat model has a `context_usage` tool and calls it only when the user asks
("ngữ cảnh dùng bao nhiêu rồi?"). The tool reads the provider's prompt-token count of the
call that asked for it, the budget, earlier messages kept or dropped and tokens spent so
far, so the reply quotes measured numbers. Chat evaluation: 32 cases (one must call
`context_usage`, a follow-up after it must not), 32/32 with Qwen3 235B.

While the API works, the chat shows a Claude-style status line: a pulsing glyph, a new
word every 4 seconds from 205 shuffled ones, and a timer ("✻ Caramelizing… 4s"),
removed when the reply arrives.

`CHAT_PROVIDER` picks the chat model separately from the agent: `bedrock` uses Qwen
with DeepSeek as the backup, `deepseek` (default) the reverse when
`LLM_FALLBACK=bedrock`. The agent's router, SQL and reranker always follow
`LLM_PROVIDER` (DeepSeek), so the measured pipeline does not change.

Guards against made-up answers:

| Guard | How |
|---|---|
| Data only from this turn | Earlier turns keep their text, and their lookups are replayed as tool calls whose result reads "removed, call the tool again". Old data is never resent, and the model sees that earlier answers came from lookups, so a follow-up calls the tool again |
| Numbers need a lookup | A reply with digits before any tool ran this turn is sent back once with a reminder to call the tool; if it still answers without one, `warnings` says so |
| History by token budget | `CHAT_CONTEXT_TOKENS` (default 100000) per chat model call; 12K is kept free for the system prompt, tool results and the reply, and the oldest turns are dropped to fit (estimated at 3 characters per token). Each turn is capped at 8000 characters |
| Bounded loop | At most 3 tool calls per turn; then a model without tools must answer |
| Job IDs checked | A job ID in the reply that is not in this turn's results is listed in `warnings` |
| Data shown as is | The UI shows the SQL rows and job table from the tool result under the reply |
| Model failure | If the chat model fails after a lookup, the agent's template answer is returned; before any lookup, 503 |

One chat turn costs one paid-call slot in the limiter but can make several model calls:
two chat calls plus the agent's router and SQL/rerank calls for a data question.

**Chat evaluation** (`python -m evaluation.evaluate_chat`, 16 cases in
`evaluation/chat_cases.json`, results in `chat_results.json`) scores the chat model's own
two decisions without a judge: whether it calls the tool (no for greetings, thanks,
capability and off-topic messages; yes for data questions and short follow-ups), and
whether the standalone question keeps what the follow-up refers to (keyword groups,
matched without accents). Only the first model step runs, so a case costs one or two
Qwen calls and no agent calls. With Qwen3 235B:

| History sent to the model | Tool decision, first reply | After the numbers guard | Rewrites |
|---|---|---|---|
| Text only | 13/16 (invented "Có 2 job Golang ở Đà Nẵng", a total of "102 job AI", a city list) | 15/16 | 11/11 |
| Text with a `[looked up ...]` marker | 13/16 (copied the marker into the reply instead of calling the tool) | 16/16 (3 retries) | 11/12 |
| Lookups replayed as tool calls, results removed | **16/16** (two runs) | 16/16, no retries | 12/12 |

The model imitates the pattern in its context: earlier answers that look like plain text
teach it to answer follow-ups from memory, while real tool calls teach it to look up.
Median decision latency is 0.9 s, p95 2.1 s.

### Saved profile (CV memory)

Attaching a CV in the chat saves it as the signed-in user's profile (`POST /profile/cv`):
the CV is extracted, its skills are checked against the CV text and the job taxonomy, and
a CV under `CV_MATCH_MIN_SKILLS` taxonomy skills is not saved. Table `user_profiles` keeps
only the extracted facts: skills with their evidence, years of experience, desired roles
and cities (empty when the CV does not state them), a short summary. The PDF, the CV text,
names and contact details are not stored. Uploading again replaces the profile; typing
"hồ sơ" shows it and "xoá hồ sơ" deletes it (`GET` / `DELETE /profile/{user_id}`).

`/agent/chat` takes the chat's `user_id`. The system prompt then gets one line describing
the saved profile (or "no saved profile yet"), and the chat model has three more tools:

| Tool | What it does |
|---|---|
| `match_my_cv(location?, since_days?, limit?)` | jobs scored like CV match (semantic similarity and skill coverage); a city ("HCM", "Sài Gòn", "Hà Nội") or jobs added in the last N days (`ingested_at`) filters them |
| `skill_gap_for(job_ids)` | matched and missing skills of the profile for those jobs |
| `update_profile(add_skills?, remove_skills?, desired_roles?, locations?, years_experience?)` | saves what the user states about themselves ("em mới học Kubernetes", "em chuyển ra Hà Nội"); creates a profile when there is none |

The profile has two writers. A CV upload is written by code after the evidence check, always.
`update_profile` is the chat model's decision inside its tool loop: it runs on statements
about the user, not on questions ("job DevOps cần Kubernetes không?" goes to
`query_job_data`). Skills it adds must map to a taxonomy skill some job asks for (others
come back as `rejected_skills`) and are stored with `source: "chat"` and no quote; the
profile line marks them "(said in chat)", and they count like CV skills when scoring. A new
CV replaces the CV skills, roles, cities and years but keeps the skills added in chat. The
reply says what changed, and the chat shows it ("Đã cập nhật hồ sơ: …"), so the user sees
every write. A background writer after each session (a queue and a second model that
infers preferences) was left out: the profile drives scoring, so silent writes the user
never sees are a risk here.

Earlier profile tool calls are replayed in the history like lookups (`ChatTurn.calls`), and
job IDs from their results count as grounded. With `CHAT_SERVICE_KEY` set (and the same
value as `CAREER_SERVICE_KEY` in the chat app), the profile routes and a chat request that
names a user need the `X-Service-Key` header, so only the chat app can act for a user.
Chat evaluation: 30 cases, 14 of them on the profile (which tool, `since_days=1` for
"today", the city argument, `skill_gap_for` with the job ID, data questions still going to
`query_job_data`, no profile -> ask for a CV; `update_profile` for a new skill, a dropped
skill, a role and city, years, a statement plus a job question, and no profile yet; and two
questions that must not update). Qwen3 235B: tool choice 30/30 and 29/30 overall; the miss
was a rewrite of "fresher" as "người mới tốt nghiệp", correct but not in the case's word
list, which now accepts it. One earlier run sent "job DevOps có cần Kubernetes không?" to
no tool; the prompt now says such questions go to `query_job_data`, then 12/12 over three
runs of the four update/no-update cases.

### Faithfulness of chat answers (LLM-as-a-judge)

The chat eval stops at the first model step; nothing above graded the reply Qwen writes.
`python -m evaluation.evaluate_faithfulness` runs whole turns and checks each reply against
the evidence the chat model saw in that turn (the same JSON `evidence_json` /
`profile_evidence_json` build). A judge splits the reply into atomic claims and labels each
`supported` (with the evidence quoted), `contradicted` or `not_found`
(`evaluation/faithfulness_judge.md`). It checks the answer against the evidence only;
whether search found the right jobs is measured by the retrieval evaluations.

- Judge: DeepSeek with no Bedrock fallback, so Qwen never grades its own family.
- A supported claim's quote is checked against the evidence in code
  (`supported_without_quote`), to catch a lenient judge.
- `--collect` (real chat: Qwen, the agent, embeddings) and `--judge` (one DeepSeek call per
  answer) are separate paid steps saved to `faithfulness_runs.json` /
  `faithfulness_results.json`; `--report` and `--agreement` are free. Profile cases use a
  temporary user made with `update_profile` and deleted afterwards.

| Metric (20 cases: SQL, search, both, follow-ups, salary/benefit traps, off-domain, profile) | Value |
|---|---|
| Answers judged (one answered without a tool: the off-domain "đầu bếp" question) | 19 |
| Claims | 155 |
| Claim support rate | 98.7% (153 supported, 1 contradicted, 1 not found) |
| Faithful answers (every claim supported) | 89.5% (17/19) |
| Supported claims whose quote is not in the evidence | 1 (a claim that salary data is missing) |

The two flagged claims, checked by hand:
- `trap-salary`: "Có 5 công việc AI đang tuyển" counts the top search results as a total.
  Real, the known issue: the evidence key `jobs` reads like "all jobs".
- `search-android`: "Job 492 sử dụng Flutter, Firebase, RESTful API" was labelled
  contradicted, but the evidence lists Flutter, Firebase and API for job 492. A judge
  false positive.

So by hand 1 of 155 claims is unfaithful, and the judge over-flags about as often as it
finds. Two judge runs gave the same two flags. Before quoting the judge's rate as the
answer quality, label a sample yourself: set `human_label` on claims in
`faithfulness_results.json` and run `--agreement` (agreement and Cohen's kappa).

### "No matching job" gates

The platform lists IT jobs only, so without a gate a chef query or a nurse CV still gets
the nearest IT jobs. Two thresholds, calibrated with `python -m evaluation.evaluate_abstain`
(42 paid calls; synthetic CVs and out-of-domain queries in `abstain_cases.json`, results in
`abstain_results.json`, `--report` re-reads them for free):

| Gate | Setting | What it reads | Calibration |
|---|---|---|---|
| Search (agent and chat) | `SEARCH_MIN_RELEVANCE=0.3` | the LLM reranker's 0..1 relevance per job | on 87 graded pool jobs it drops 2/71 relevant and 9/16 irrelevant ones; chef, truck driver and nurse queries (top 0.12-0.20) return no job, accountant and English teacher still get adjacent jobs (0.55) |
| CV match | `CV_MATCH_MIN_SKILLS=3` | skills from the job taxonomy recognised in the CV | IT CVs had 7-12, borderline (embedded C, mechanical engineer learning Python) 5-8, non-IT 0-2; dense similarity cannot separate them (nurse 0.62, IT 0.75-0.78) |

Search keeps cross-encoder and hybrid results unchanged: only the LLM's relevance is on a
calibrated scale. The search tool reports `low_relevance_dropped`, and the chat model is
told to say "no matching job" when nothing is left. A gated CV match returns `jobs: []`
with a `notice`, before any embedding call. Ten synthetic CVs are a small sample: recheck
the threshold with real CVs.

### Tracing (Langfuse Cloud)

With `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` set, every chat turn and agent run is
traced: prompts, tool calls, model, tokens, latency and cost per step. The chat graph run is
named `chat_turn`; the agent graph it calls appears inside it. Only the graphs get the
callback: CV extraction and job import are never traced, so CV text is not sent. Traces are
batched in the background and flushed when the API stops. `LANGFUSE_HOST` defaults to the
EU region; a US project uses `https://us.cloud.langfuse.com`.

Gemini calls are traced too, through `traced_generation` (a Langfuse generation made by
hand, since LangChain callbacks do not see them): `cv_ocr` with token usage and cost, and
`embed_query` / `embed_documents` with call count and characters (LangChain returns no
embedding token counts). These record model, usage, latency and error type only, never the
input or output, so neither a CV nor a query is sent. `embed_query` nests in the chat turn.
A CV upload is one `profile_cv` trace with a timed span per step. Measured: a text CV takes
2.5-3.4 s (pypdfium2 text layer ~0 s, also on the first upload after the API starts; DeepSeek
extraction 2.4-3.0 s), a scanned CV 3.1 s (Gemini OCR 1.1 s, extraction 1.8 s). Extraction is
the slow step. Docling was dropped: it took ~2 s on the first upload and pulled in a layout
model, while extraction only needs the words, not the reading order.

Needs `langfuse>=5.2`: Langfuse Cloud removed its v3 APIs on 2026-11-16 and silently drops
spans from the 3.x SDK (the export still answers 200). Read data back with
`GET /api/public/v2/observations` (the old `/api/public/traces` answers 410). When the agent
runs as the chat's tool it uses the chat's callbacks only, so each model call is recorded
once. Costs show only after the models' prices are added in Langfuse (Settings, Models):
DeepSeek and Bedrock Qwen are not in its default price list. A measured chat turn with a
search: 4 model calls, Qwen 767 + 1289 input tokens, DeepSeek router 182, reranker 8107 (about
three quarters of the turn's tokens).

### Backup model (Qwen on Amazon Bedrock)

```dotenv
LLM_FALLBACK=bedrock              # default none
BEDROCK_MODEL=qwen.qwen3-235b-a22b-2507
BEDROCK_REGION=us-east-1
BEDROCK_STRUCTURED_OUTPUT_METHOD=function_calling   # or json_schema
AWS_BEARER_TOKEN_BEDROCK=         # a Bedrock API key
```

Every structured call above is built in `app/llm.py:build_structured_chat_model`,
which wraps the DeepSeek runnable with LangChain's `with_fallbacks`. The backup is
LangChain's `ChatOpenAI` pointed at Bedrock's OpenAI-compatible Mantle API
(`https://bedrock-mantle.<region>.api.aws/v1`, model list at `GET /v1/models`), with
`with_structured_output(<schema>)`, so it returns the same Pydantic object and callers
do not change. It runs when DeepSeek's API returns any error: connection error or timeout, 429,
5xx, but also 401/402/403 (a revoked key, no balance left, credit used up), and when
the output does not parse. The other provider can still answer in all of these cases.
Each failure is logged with its error type and counted in the admin stats, so a broken
key is still visible; a missing key fails when the model is built. With a backup, DeepSeek retries once
instead of `LLM_MAX_RETRIES` times, so a failing provider is left quickly. The backup
client is created when the model is built but makes no request until DeepSeek fails.

Fallback order per call:

| Call | Order |
|---|---|
| Router, SQL, job/CV extraction, skill learning | DeepSeek → Bedrock |
| LLM reranker | DeepSeek → Bedrock → local bge → hybrid order |

The admin stats (`GET /admin/stats`, chat **Thống kê**) count backup calls in
`llm_fallbacks`. The admin **LLM check** tests DeepSeek alone (`fallback=False`).
`LLM_PROVIDER=bedrock` makes Bedrock the primary model; it exists for benchmarks
(`evaluation/evaluate_rerank_pools.py`, `evaluate_real_data.py --results ...`), not
for serving. Set a billing alarm on the AWS account.

`deepseek-v4-flash` runs in thinking mode unless told otherwise, and thinking
mode rejects the forced tool call that `function_calling` sends (HTTP 400
"Thinking mode does not support this tool_choice"). `DEEPSEEK_THINKING=disabled`
(the default) turns it off for every chat call, which also avoids paying for
reasoning tokens. Structured extraction does not need it.

The default `function_calling` method uses tool calling. Switch to `json_mode`
if needed; every system prompt then includes the JSON object schema. Pydantic
validates the final output in both modes. Missing `DEEPSEEK_API_KEY` causes a
configuration error. The key must remain in the ignored `.env`.

Check connectivity with exactly one structured-output request (no retries):

```bash
uv run python scripts/check_deepseek.py
# Optional alternative, also one request:
uv run python scripts/check_deepseek.py --method json_mode
```

Job content and parsed CV text are sent to the DeepSeek API. Google receives
embedding inputs via the separate `EMBEDDING_API_KEY`. This provider change does
not change embedding dimensions and does not require re-indexing.

Import a small CSV or JSON file with:

```bash
curl -F "file=@data/examples/sample_jobs.json" http://localhost:8000/jobs/import
```

The response reports `processed`, `inserted`, `skipped_duplicates`, `failed`, and
record-level validation errors. A new skill with a matching mention in the job
is stored with `origin=extracted` for later review. Re-importing the
same source URL or normalized content does not create another job.

Import now runs in three stages within one request transaction:

1. Clean and validate each record, then deduplicate by source URL and raw hash
   against PostgreSQL and earlier records in the request. A valid lowercase
   SHA-256 `source_record_hash` is preserved; otherwise the cleaned, validated
   record is hashed as canonical JSON. Existing jobs retain null raw hashes.
2. Use a deterministic extraction when title, description and parseable source
   skills are present. Otherwise group records into sequential LLM batches.
3. Preserve content-hash business deduplication and skill evidence checks, then
   persist each record under a savepoint. Errors use the original 1-based record
   index and are sorted by that index.

VietJobs `technical_skills` do not distinguish required and preferred skills,
so they are stored as `required`. Explicit `required_skills` take priority;
`preferred_skills` remain preferred. Source skill strings support safe Python
list literals or comma, semicolon and newline delimiters. Skill evidence includes
the source title, description and original technical-skills field. Location,
employment type and experience are preserved or parsed from source fields.

The model never returns the description: it outputs title, skills, experience and
optional fields, and the import keeps the description (and title, company,
location, employment type, source URL) from the input record. This keeps answers
short, avoids truncated JSON on long postings, and guarantees the stored text is
the source text.

`LLM_BATCH_SIZE` defaults to 8 (1–25). `LLM_REQUESTS_PER_MINUTE` defaults to 0
(unlimited); a positive value up to 1000 spaces request starts by `60 / RPM`
seconds, including retries and split batches. The limiter is shared within an
API process; separate workers or deployments need their own quota allocation.
`LLM_STRUCTURED_FAST_PATH=false` forces validated, unique records through the LLM
for debugging or comparison. Batches send only title, company, location,
employment type, description, source URL and technical skills. Source company
always wins; other supplied title/location/employment type/source URL values
override model output.

With no split fallback, budget up to
`ceil(llm_records / LLM_BATCH_SIZE) × (1 + LLM_MAX_RETRIES)` requests. A whole
batch failure retries, then recursively splits the batch in half, so repeated
failures can exceed this estimate. Missing or ambiguous response indices fail
only the corresponding records. Re-delivery of already persisted raw records
makes zero LLM calls; legacy jobs with null raw hashes still use source-URL and
content-hash deduplication. One INFO line per successful import request reports
`processed`, `skipped_before_llm`, `deterministic`, `llm_records`, `llm_calls`
and `failed` without logging job text.

CV search queries combine extracted summary, recognized skill names, projects,
experience and education in that order, capped at 2,000 characters. Raw CV text
and skill-evidence strings are excluded. CV-match scoring weights remain unchanged.

The included fixture intentionally contains aliases, a duplicate source URL, and
one invalid record. Automated tests replace the LLM extractor with a deterministic
fake and never make a provider request.

## Retrieval baselines

Configure embeddings and Qdrant in `.env`:

```dotenv
EMBEDDING_PROVIDER=google
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_API_KEY=
EMBEDDING_DIMENSIONS=768
HYBRID_CANDIDATE_LIMIT=20
RRF_K=60
RERANKER_TIMEOUT_SECONDS=30
RERANKER_MAX_CANDIDATES=10
RERANKER_FALLBACK=cross_encoder
QDRANT_URL=http://qdrant:6333
QDRANT_COLLECTION=jobs
```

Dense and hybrid retrieval require `EMBEDDING_API_KEY`, independently of the chat
model. Missing this key is a configuration error; there is no keyword fallback.
Neither key belongs in source control. The reranker uses `DEEPSEEK_API_KEY` and
`DEEPSEEK_MODEL`. Google document and query
embeddings use the retrieval-specific task types and vectors are normalized before
Qdrant cosine search.

The search document contains title, location, employment type, minimum experience,
required/preferred canonical skills, and description. These fields express role,
constraints, seniority, and duties that a candidate normally searches for. Company
is retained as Qdrant metadata but excluded from the embedded text because employer
names can dominate similarity without describing role fit. This can underperform for
queries that explicitly search by company; metadata filtering can address that in a
later milestone.

Index all jobs and remove Qdrant points whose PostgreSQL jobs no longer exist:

```bash
docker compose exec api python -m scripts.index_jobs
```

The point ID is the PostgreSQL `job_id`, so indexing a new or updated job performs an
upsert instead of creating a duplicate. `POST /search/index` runs the same incremental sync (and removes stale points);
passing `{"job_id": 123}` indexes one job. After ingestion, run one of these index
operations. There is no background queue in Milestone 3, so PostgreSQL and Qdrant are
briefly out of sync until this explicit step runs.

Reindex once after upgrading from Milestone 3 because the Qdrant payload now includes
the complete search document needed by the reranker.

The API serves search only through the chat (`/agent/chat` -> `query_job_data`); the
retrieval services below are exercised directly by the evaluation scripts and tests.

Keyword search is an in-process BM25 baseline rebuilt from the current PostgreSQL
rows for each request. It is deterministic and needs no external model, but exact
token mismatch and Vietnamese word segmentation can reduce recall. Dense retrieval
handles paraphrases better, but quality depends on the embedding model and it cannot
see a PostgreSQL update until the Qdrant point is reindexed.

Hybrid search retrieves independently from BM25 and dense search, then applies RRF
with a stable rank-based tie-break. Raw BM25 and cosine scores are deliberately not
added because they have unrelated scales. A job returned by both sources receives
two reciprocal-rank contributions and is emitted only once by `job_id`.

Reranked search sends only the top hybrid candidate pool (10 by default) to the
configured reranker. The response must contain every candidate ID exactly once;
unknown, missing, or duplicate IDs are rejected. Reranking can improve top-result
ordering, but adds an LLM request and therefore substantially increases latency and
external API dependency.

When the reranker fails at request time (timeout, provider error, missing or
duplicate IDs), `RERANKER_FALLBACK` decides what happens:

| Value | Behaviour |
|---|---|
| `cross_encoder` (default) | Rerank with the local `RERANKER_MODEL`; if it is not installed or also fails, keep hybrid order |
| `hybrid` | Keep hybrid order |
| `none` | Return HTTP 503 (the old strict behaviour) |

The response never passes a fallback off as the configured reranker: the agent's
`search_result` carries `reranker` (`llm`, `cross_encoder` or `none` for
hybrid order) and `reranker_fallback`. The local model is loaded on the first fallback
(about 15 s on an M1), not at startup, because fallbacks are rare. Configuration errors
such as a missing `DEEPSEEK_API_KEY` still return 503 so a broken deployment is visible.

Run the labelled 12-query evaluation after seeding and indexing:

```bash
docker compose exec api python -m evaluation.evaluate_retrieval
```

The command compares keyword, dense, hybrid, and hybrid + reranking using Recall@5,
MRR@10, mean latency, and median latency, then writes
`evaluation/retrieval_results.json`. The same fixed labels from Milestone 3 are used.
Tests use deterministic fake embedding and reranking providers and never call a paid
API.

## SQL/Search tools and LangGraph agent

Configure the agent and a dedicated PostgreSQL read-only account:

```dotenv
AGENT_TIMEOUT_SECONDS=30
AGENT_MAX_RETRIES=1
AGENT_SEARCH_LIMIT=5
AGENT_TOOL_MAX_RETRIES=1
SQL_MAX_ROWS=100
SQL_MAX_REPAIRS=2
SQL_STATEMENT_TIMEOUT_MS=3000
POSTGRES_READONLY_USER=career_readonly
POSTGRES_READONLY_PASSWORD=choose-a-local-password
READONLY_DATABASE_URL=postgresql+psycopg://career_readonly:choose-a-local-password@postgres:5432/career
```

The router and SQL generator use `DEEPSEEK_API_KEY` and `DEEPSEEK_MODEL`. Never commit API keys or a real database password. On a fresh PostgreSQL volume, Compose creates the read-only
role automatically. With an existing volume, run the idempotent setup script once
after adding the two `POSTGRES_READONLY_*` values to `.env`:

```bash
docker compose up -d postgres
docker compose exec postgres /docker-entrypoint-initdb.d/10-readonly-role.sh
```

The SQL Tool treats generated SQL as untrusted. SQLGlot parses the PostgreSQL AST;
the validator accepts exactly one `SELECT` or `WITH ... SELECT`, rejects DML, DDL,
administrative nodes, unsafe functions, `SELECT *`, system tables, unknown columns,
locking queries, and multiple statements. It adds/caps `LIMIT`, while the executor
also uses a read-only transaction and a local statement timeout. These application
checks complement—not replace—the database role's SELECT-only grants.

**SQL repair loop.** When the validator or PostgreSQL rejects the generated query (unknown
column, `SELECT *`, type mismatch, timeout), the graph does not retry blindly: the `sql` node
loops back to itself and the writer sees its previous SQL and the error (first line, at most
300 characters), up to `SQL_MAX_REPAIRS` times (default 2, 0 turns it off). After that the
last error is reported. Outages (API or database down) still go through the plain retry
(`AGENT_TOOL_MAX_RETRIES`) and are never sent back as feedback. Each run reports
`sql_repairs`; the chat shows "sửa SQL N lần" on the lookup step. A repair only makes the
query valid, not right: asked for the average salary (there is no salary column), the
first query was rejected and the rewrite returned no rows, so the answer is "no data".

```
route ─┬─ sql ⟲ (rejected → feedback → rewrite, ≤ SQL_MAX_REPAIRS) ─→ answer
       └─ search ─(both)─→ sql …
```

The Search Tool is a thin wrapper over the existing hybrid plus reranking pipeline.
The graph routes each question to SQL, search, or both. Its final answer is rendered
only from structured tool output; a failed or empty tool produces an explicit
fallback instead of an inferred answer.

Ask through the chat (`POST /agent/chat`) to run the graph.

Run the fixed 12-question, pre-labelled agent evaluation with live PostgreSQL,
Qdrant, embedding, reranking, and agent provider configuration:

```bash
docker compose exec api python -m evaluation.evaluate_agent
```

It writes routing accuracy, required-tool success rate, mean/median/P95 latency, and
per-case failures to `evaluation/agent_results.json`. For `both` questions, search
runs first. The router marks whether SQL should cover the whole dataset or only the
returned job IDs. A statistic about "the jobs just found" therefore covers at most
the configured top search results, not the entire matching corpus. If a required
tool fails, the graph gives an explicit fallback.

To evaluate only routing without sending job candidate content to the reranker, run:

```bash
docker compose exec api python -m evaluation.evaluate_routing
```

This sends only the 12 labelled question strings to the configured agent model and
writes `evaluation/agent_routing_results.json`.

## Seed-corpus evaluation

`evaluation/retrieval_cases.json` and `evaluation/agent_cases.json` retain their
original 12 labels each. `evaluation/seed_cases.json` adds 5 SQL, 5 CV, and
5 error/unanswerable cases, for 39 cases total. Labels were assigned from
`data/examples/demo_jobs.json` before measuring results. SQL counts are scoped to its ten
`/eval/` jobs; CV fixtures contain synthetic skill text only.

Run the deterministic suite in a fresh, isolated database containing only the
12 jobs from `data/examples/demo_jobs.json`. The evaluator rejects extra jobs because they
change retrieval rankings and make the fixed labels incomparable:

```bash
docker compose exec api python -m evaluation.evaluate_seed_corpus
```

It writes `evaluation/seed_results.json` with Recall@5, MRR@10, P50/P95
retrieval latency, routing intent/tool-selection accuracy and task success, SQL
executable/exact-result/unsafe-query rejection rates, CV gap correctness, and
overall P50/P95 latency and error rate. It uses an in-memory Qdrant collection,
synthetic embeddings, a lexical reranker, a heuristic router, a fake SQL agent
tool, and the real PostgreSQL seed data. SQL evaluation executes validated fixed
queries against PostgreSQL in read-only transactions. These results test the
pipeline and fixtures; they do **not** measure live LLM quality, token usage, or
provider cost. `evaluation.evaluate_retrieval`, `evaluation.evaluate_agent`, and
`evaluation.evaluate_routing` are separate live-provider evaluations and require
configured keys. Never run them for a no-API-key evaluation.

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and optionally
`LANGSMITH_PROJECT` to send agent graph traces. Tracing is disabled by default;
missing key or client setup failure leaves the graph usable. Tests verify a local
callback receives a complete run. A remote LangSmith trace requires a valid key
and network access.


## Engineering decisions and failure analysis

| Decision | Reason | Failure case and limit |
|---|---|---|
| Explicit PostgreSQL → Qdrant indexing | Keeps ingestion simple and repeatable | Retrieval is stale before indexing; the operator must run `scripts.index_jobs` or `/search/index`. |
| Existing skill taxonomy and quote evidence | Prevents the CV extractor from inventing recognized skills | An unlisted alias or scanned PDF can be missed; add reviewed aliases and provide text PDFs. |
| AST-validated SQL plus read-only transaction and role | Model output is untrusted | An unavailable read-only role blocks production SQL; configure and verify its grants on existing volumes. |
| RRF followed by bounded reranking | Combines dissimilar ranking scales | A weak reranker can lower Recall@5; compare all four methods before choosing. |
| Optional LangSmith callback | Tracing should not stop user queries | No remote trace is produced without a valid key; local callback tests only prove integration. |

The deterministic evaluation can appear strong because its fake router and
embeddings are designed around a small fixed corpus. Run the live evaluation
scripts separately before claiming model quality. The 2–3 minute Swagger demo
script is in `docs/DEMO.md`.

## Portfolio release audit (29 September 2026)

On an isolated Compose project with a fresh PostgreSQL volume, the 39-case
deterministic evaluation indexed 12 seed jobs. It measured the following; all
retrieval embeddings, reranking, and routing in this table use fakes:

| Method | Recall@5 | MRR@10 | P95 latency |
|---|---:|---:|---:|
| Keyword | 1.000 | 0.917 | 3.80 ms |
| Dense | 0.958 | 0.833 | 0.66 ms |
| Hybrid | 1.000 | 0.958 | 4.28 ms |
| Reranked | 1.000 | 1.000 | 3.86 ms |

The fake router selected the expected route in 12/12 cases. Five fixed SQL
queries returned exact results against PostgreSQL through a dedicated read-only
role, and the five error cases passed. These timings exclude provider/network
latency. An import-to-answer integration test passed against PostgreSQL and
Qdrant, with fake extraction, routing, embedding, and reranking.

These are Milestone 7 numbers on the 12-job seed corpus with fake models. Live-model
results on the real crawled jobs (DeepSeek routing 12/12, exact SQL answers, retrieval
and reranker comparisons) are in `evaluation/real_results.json`, the README results
table and `docs/RERANKER_REPORT.md`. To see an agent run step by step, enable LangSmith
tracing (`LANGSMITH_TRACING=true`) or expand the steps shown in the chat UI.

## Skill maintenance (Milestone 12)

Skill resolution ignores spaces and `.`, `-`, `_`, `/`, while preserving `+` and
`#`. Synonyms come from the reviewed 55-group `data/taxonomy/skill_aliases.json`; source
and CV evidence still require literal wording with word boundaries. New extracted
skills are limited to five words and 50 characters. Parenthesized source lists
such as `Libraries (Scikit-learn, TensorFlow)` become individual skills.

On existing data, preview merges first, apply them, seed reviewed aliases, then
re-index before comparing CV results:

```bash
docker compose exec api python -m scripts.merge_skills
docker compose exec api python -m scripts.merge_skills --apply
docker compose exec api python -m scripts.sync_skills
docker compose exec api python -m scripts.index_jobs
```

The merge command defaults to dry-run; `--apply` commits all merges in one
transaction. It preserves aliases and job links, removes duplicate links, and
prefers required over preferred for the same skill/job. Seeding also merges
existing extracted synonyms into curated canonical skills. Re-indexing requires
the configured Google embedding key and makes the Qdrant skill names current.
Search endpoints using dense retrieval return 503 when their collection is
missing or empty. Extraction warnings include bounded, sanitized diagnostics and
terminal failure counts in `docker compose logs api`.

The Dockerfile installs dependencies before copying application code, so changing
`app/` reuses the dependency layer; the dev Compose override still uses `.[dev]`.


## Resumable indexing and skill learning (Milestone 13)

For a fresh database, use this order. Import requests can already learn aliases;
the explicit learning command also handles extracted skills from older imports.
Chat uses the configured DeepSeek model with `DEEPSEEK_THINKING=disabled`;
only Google handles embeddings. No embeddings are used for alias decisions.

```bash
docker compose up --build -d
docker compose exec api alembic upgrade head
docker compose exec api python scripts/sync_skills.py
# Import extended JSON/CSV through POST /jobs/import, then optionally process old skills:
docker compose exec api python scripts/learn_skill_aliases.py          # dry-run, saves decisions
docker compose exec api python scripts/learn_skill_aliases.py --apply --from skill_learning_proposals.json
docker compose exec api python scripts/merge_skills.py
docker compose exec api python scripts/merge_skills.py --apply
docker compose exec api python scripts/index_jobs.py --payload-only    # renamed skills, no embedding
docker compose exec api python scripts/index_jobs.py                   # embed new jobs only
```

`SKILL_DATA_DIR` defaults to `data/taxonomy` relative to the application's working directory
(`/app/data/taxonomy` in Docker); an empty value also means the default. Maintenance scripts
locate the repository's `data/taxonomy` directory relative to their own file, so they work
from another working directory and with a non-editable installed package.

Aliases record their provenance: `curated` for the seeded alias file, `merge` for
consolidation and deterministic canonical display corrections, and `llm` for
accepted model decisions. LLM aliases also retain confidence, reason and creation
time. `skill_decisions` caches every valid model decision by normalized match key:
`alias`, `new`, `pending`, or reviewer `rejected`. New/pending/rejected names are
not sent to the model again. Failed requests or invalid output create no decision,
so a future import retries learning while the current job remains importable.
Setting `SKILL_ALIAS_LEARNING=false` disables learning during import.

Learning first checks literal source evidence and the five-word/50-character limit.
It sends each unique unknown name with all curated skills plus ten string-nearest
candidates (`difflib`, without an extra dependency). Calls use the existing LLM RPM
throttle and batches of `SKILL_ALIAS_BATCH_SIZE` (default **40**, range 1–100).
`SKILL_ALIAS_AUTO_CONFIDENCE` defaults to **0.9** (range 0.5–1): an eligible
`same_as` creates an alias and uses the canonical skill; `new` creates an extracted
skill with the returned category once its confidence reaches
`SKILL_ALIAS_NEW_CONFIDENCE` (default **0.7**; keeping a name is lower risk than
merging). A `same_as` that points at the name's own skill counts as keeping it.
Low confidence or invalid candidate IDs become `pending`. Before applying, alias
decisions are grouped so opposite directions (`Excel` → `MS Excel` and back)
collapse to one canonical skill instead of merging into a removed one. `data/taxonomy/skill_alias_blocklist.json` blocks distinct concepts in both
directions for learning and merging, even if the alias file proposes a merge.
A model score is a confidence estimate, not a guarantee of correctness.

Both maintenance commands default to dry-run. A learning dry-run **calls DeepSeek**
but writes no database data; it prints each decision, proposed canonical, confidence
and reason, plus the number of LLM calls, and saves the decisions to
`skill_learning_proposals.json` (`--save PATH` to change). Apply that file with
`--apply --from FILE` so DeepSeek is not called twice; names decided in the meantime
are skipped. `--apply` commits in one
transaction, moves existing job links, preserves evidence for duplicate links and
prefers required over preferred links. Import logs report extraction `llm_calls`
and separate `alias_llm_calls`. Matching a known alias or cached decision needs no
additional learning call. Canonical display names come from `skill_aliases.json`
when that spelling does not collide with another skill's unique name.

Review decisions with these commands (quote skill names containing spaces):

```bash
docker compose exec api python scripts/review_skill_decisions.py list --decision pending
docker compose exec api python scripts/review_skill_decisions.py approve "Scikit learn lib" --as "Scikit-learn"
docker compose exec api python scripts/review_skill_decisions.py keep-new "Separate tool"
docker compose exec api python scripts/review_skill_decisions.py revert "Scikit learn lib"
docker compose exec api python scripts/index_jobs.py --payload-only
```

Approve/keep-new require a pending decision. Approve uses the same blocklist and
merge logic without calling the model. Revert accepts only `source=llm` aliases,
removes that alias, and separates an extracted skill only for links whose
`evidence_text` contains that spelling. It preserves canonical claims with separate
evidence and marks the decision `rejected` to stop new suggestions for that name.
This is evidence-based reversal: it cannot restore historical links/requirement
strength for evidence absent before a merge. Migration downgrade removes all
learning decisions and the alias provenance columns permanently.

Indexing embeds and immediately upserts each batch. Completed batches survive a
later provider failure. Each payload stores `document_hash`, the SHA-256 of the
search text; unchanged jobs are skipped on the next run, while changed canonical
skills cause only affected documents to be embedded again. Old points without a
hash are indexed once; deleted PostgreSQL jobs still have their points removed.
Progress prints `indexed X/Y` for changed jobs and final `indexed`, `skipped`,
`deleted` counts. Use `python scripts/index_jobs.py --full` to force re-embedding all
jobs, including after changing the embedding model without changing dimensions.
Dimension changes still require rebuilding the Qdrant collection.

`python scripts/index_jobs.py --payload-only` rewrites the stored payload (title,
location, skills, search text and `document_hash`) of already indexed jobs **without
embedding** and needs no Google key. Use it after changes that keep a job's meaning,
such as merged or renamed skills: results show the new names and the next
incremental run does not re-embed those jobs. Jobs not yet in Qdrant still need a
normal run.

| Environment variable | Default | Range / behavior |
|---|---:|---|
| `EMBEDDING_BATCH_SIZE` | 20 | 1–100 jobs per embed/upsert batch |
| `EMBEDDING_REQUESTS_PER_MINUTE` | 0 | 0–1000; zero disables spacing, otherwise wait between calls |
| `EMBEDDING_MAX_RETRIES` | 5 | 0–10 retries for 429/5xx only |
| `EMBEDDING_RETRY_BASE_SECONDS` | 20 | 1–300; exponential backoff capped at 120 seconds |

A numeric provider `retry-after` header overrides exponential backoff. Invalid keys
and other 4xx errors are not retried. When retries run out, the error states how
many jobs were saved; rerun the command to resume. For a restrictive Google quota,
start with batch size **10** and **1** request/minute and adjust to the actual token
and daily limits. RPM spacing does not guarantee staying within token/day quotas.
