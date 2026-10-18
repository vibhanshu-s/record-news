# Record

A multilingual browser extension and shared API for understanding news through
retrieved evidence. Review selected page text, find source reporting, read cited
excerpts, ask follow-up questions, and keep a private check history.

**Deployment target: Heroku + Postgres.** The current client is a Chromium
Manifest V3 extension. A hosted web interface uses the same API. Telegram and
WhatsApp are planned adapters, not included in this release.

## Features

- Manual selection/page capture and review before sending; no ambient scans.
- English, all 22 scheduled Indian languages, and Hinglish: core translations,
  Unicode retrieval, explicit language choice and right-to-left layout.
- Live discovery through Brave, SearXNG or keyless GDELT recent-news search.
  Candidate pages pass through SSRF-protected fetching with deadlines, redirect
  validation and body limits. Search snippets never become evidence.
- Curated evidence ingestion, persistent full-text retrieval, exact citations,
  quotation hashes and fetched-at timestamps.
- Extractive RAG by default. Optional hosted JSON-mode generation or local
  Ollama adds an attributed explanation labelled as AI interpretation.
  Invalid model output falls back to source excerpts.
- Personal access keys, owner-scoped history and conversations, deletion,
  retention, quotas, bounded jobs, reload/resume and JSON export.
- Postgres on Heroku and SQLite locally; release migrations and readiness checks.

## Start locally

Python 3.13 is the selected deployment version. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m services.manage migrate
.\.venv\Scripts\python.exe -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000
```

The example enables GDELT discovery without a key. It can rate-limit requests;
configure Brave for regular use, or set `RECORD_SEARCH_PROVIDER=none` for a
curated-corpus workflow. The checked page is a query, not corroborating evidence.

In Chrome open `chrome://extensions` (Edge: `edge://extensions`), enable Developer
mode, choose **Load unpacked**, and select `packages/extension`. Pin Record,
open a news article, capture or paste text, review it, and press check.
For the local web interface, set `RECORD_PUBLIC_URL=http://127.0.0.1:8000` in `.env`
and open [the local app](http://127.0.0.1:8000/app/popup.html).

Development permits unauthenticated access when no credential is supplied.
Set `RECORD_ADMIN_KEY` for administrative routes, then issue personal client keys
with `python -m services.manage create-key --label desktop`. Production requires
a strong administrator key and a Postgres `DATABASE_URL`.

## Deploy on Heroku

Follow [the complete Heroku guide](docs/05-heroku-deployment.md) for app/Postgres
creation, server credentials, Git deployment, readiness, personal keys, backups
and operating limits. `Procfile`, `.python-version`, `requirements.txt` and
`app.json` are at the repository root.

The supported topology is **one web dyno / one process** with a bounded executor.
A restart marks interrupted jobs failed for retry; completed history persists.
Move jobs to an external worker before horizontal scaling or enabling preboot.

## Sources and models

Index an authorized article:

```powershell
.\.venv\Scripts\python.exe scripts/index_evidence.py --url "https://publisher.example/article" --language en
```

Replace the illustrative URL with a real publisher URL. JSONL imports use
`--file corpus.jsonl` with `url`, `title`, `text` and `language` in each record.
Admins also have source-management API routes. Importing does not establish
source accuracy or independence. A user's submitted claim cannot add itself
to the global evidence corpus.

For hosted explanations set `RECORD_LLM_PROVIDER=compatible`,
`RECORD_LLM_BASE_URL`, `RECORD_LLM_MODEL` and `RECORD_LLM_API_KEY` on Heroku.
The JSON chat-completions protocol is supported, including Groq. Choose a model
available in your account. Without a model, cited extraction and follow-up
retrieval work. Local Ollama uses `OLLAMA_MODEL` and `OLLAMA_BASE_URL`; model
weights are not bundled or suitable for the lean Heroku build.

Interface coverage does not establish model accuracy in all languages. Shared
scripts make automatic detection ambiguous; selection overrides the script hint.
Core translations need native-speaker review; secondary setup and diagnostic
copy remains English. Quotes stay in their source language. Optional multilingual
embeddings can improve cross-language retrieval on a larger server; the standard
Heroku build uses indexed Postgres lexical retrieval.

Exact quotation checks establish what a source says, not that it is true.
Generated summaries have checked source references and numeric literals but no
independent semantic truth guarantee. The app labels that distinction.

## Shared API

Production routes require `Authorization: Bearer PERSONAL_KEY`. The extension,
web app and future messaging adapters use the same contracts.

| Endpoint | Purpose |
|---|---|
| `GET /healthz`, `GET /readyz` | Capabilities and database readiness |
| `GET /v1/languages` | Shared language catalog |
| `POST /v1/jobs`, `GET /v1/jobs/{id}` | Start and poll a check |
| `POST /v1/questions` | Start a cited follow-up job |
| `GET /v1/history` | Personal history |
| `GET /v1/analysis/{id}` | Saved result and citations |
| `GET /v1/analysis/{id}/messages` | Follow-up conversation |
| `GET /v1/evidence/{id}` | Evidence and derivation inspection |
| `DELETE /v1/analysis/{id}`, `DELETE /v1/history` | Delete a check or all history |
| `DELETE /v1/jobs/{id}` | Discard a pending result |
| `/v1/admin/sources`, `/v1/admin/keys` | Admin sources and personal-key management |

Synchronous `/v1/analyze` and `/v1/rag/answer` remain for integrations; use jobs
on Heroku to avoid long HTTP requests. OpenAPI is at `/docs`. Media remains
refused: no production media scanner, reverse-image backend or bot is configured.

## Verify and package

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
Set-Location packages/extension
npm ci
npm test
npm run test:postgres
npx playwright install chromium
npm run test:browser
Set-Location ../..
.\.venv\Scripts\python.exe scripts/build_extension.py
.\.venv\Scripts\python.exe scripts/package_release.py
```

The browser test normally loads the unpacked extension. If its Chromium cannot
launch locally, `RECORD_BROWSER_PREVIEW=1` tests the popup/API in installed Chrome;
this fallback does not verify installation or `activeTab` permissions. Postgres
tests use an isolated embedded database; CI also uses a Postgres service. Test
content never enters the working corpus. Screenshots go into `artifacts/`.

The source release ZIP includes deployment files, tests and a SHA-256 manifest;
the extension ZIP includes runtime assets only. Credentials, databases, weights
and dependencies are excluded. See [release validation](docs/06-release-validation.md)
for measured results and outstanding checks.

Historical research under `ml/` is retained. The scripted aggregation demo
illustrates dependence correction and abstention, not real-news accuracy.
