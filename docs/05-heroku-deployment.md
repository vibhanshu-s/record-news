# Deploy Record on Heroku

This guide targets one **Heroku web dyno plus Heroku Postgres**, with the browser
extension as the primary client and a web interface at `/app/popup.html`.
The repository includes a Procfile, a release migration, Python version selection,
dependency pins, an app manifest, tests, and extension packaging. Heroku resources
and external model/search usage are billed by their providers; this guide does
not create resources until you run the provisioning commands.

The lowest-cost configuration uses one Eco web dyno and Essential-0 Postgres
(listed at US$5/month each). Eco requires an account subscription and sleeps
after 30 minutes without traffic. Use Basic (listed at US$7/month) when you need
the web process to stay awake. Check current Heroku pricing before provisioning.

## 1. Create the app

Install the [Heroku CLI](https://devcenter.heroku.com/articles/heroku-cli), log in,
and choose a unique app name. The commands below use PowerShell:

```powershell
Set-Location D:\Fakenews
heroku login
$RecordApp = Read-Host "Choose your Heroku app name"
heroku create $RecordApp --stack heroku-24
heroku buildpacks:set heroku/python --app $RecordApp
heroku addons:create heroku-postgresql:essential-0 --app $RecordApp
```

You can choose another suitable database plan. Do not copy SQLite files into
Heroku: its filesystem is ephemeral. `DATABASE_URL` is supplied by the Postgres
add-on and used for evidence, keys, history, conversations, quotas and jobs.
Production startup refuses SQLite and short administrator keys. SSL is required
for the production database connection.

## 2. Set the server configuration

Generate an administrator credential locally and set it without pasting it into
source code. Keep the resulting credential in your password manager; never put
the administrator credential in a public extension package.

```powershell
$RecordAdmin = python -c "import secrets; print(secrets.token_urlsafe(48))"
heroku config:set RECORD_ENV=production "RECORD_ADMIN_KEY=$RecordAdmin" RECORD_SEARCH_PROVIDER=gdelt RECORD_LLM_PROVIDER=none WEB_CONCURRENCY=1 --app $RecordApp
heroku config:set RECORD_HISTORY_DAYS=7 RECORD_MAX_CONCURRENT_JOBS=2 RECORD_MAX_PENDING_JOBS=20 --app $RecordApp
```

GDELT provides keyless recent-news discovery. Coverage is limited to its news
corpus and it can rate-limit requests. **For regular live use, configure a search
provider with an account and appropriate capacity**, for example Brave:

```powershell
$RecordSearchKey = Read-Host "Your Brave Search API key"
heroku config:set RECORD_SEARCH_PROVIDER=brave "BRAVE_SEARCH_API_KEY=$RecordSearchKey" --app $RecordApp
```

Search finds candidate URLs. The server then downloads readable pages through
the guarded public-web fetcher. Snippets are not evidence. A rate limit, blocked
publisher, paywall, or timeout is reported as partial/unavailable retrieval,
never as evidence that the claim is false. The checked page is excluded as a
corroborating source. Switching off live search uses only the curated corpus.

## 3. Enable AI explanation when desired

Without a model, the application returns exact cited excerpts and supports
retrieval-based follow-ups. To add a short explanation in the reader's selected
language, configure a hosted chat-completions provider that supports JSON mode:

```powershell
$RecordModelURL = Read-Host "Provider base URL, ending in /v1 or its documented equivalent"
$RecordModelName = Read-Host "A JSON-mode model ID available in your provider account"
$RecordModelKey = Read-Host "Provider API key"
heroku config:set RECORD_LLM_PROVIDER=compatible "RECORD_LLM_BASE_URL=$RecordModelURL" "RECORD_LLM_MODEL=$RecordModelName" "RECORD_LLM_API_KEY=$RecordModelKey" --app $RecordApp
```

For example, Groq documents the base URL `https://api.groq.com/openai/v1` and JSON
object mode. Check its current model list and your account's access before
choosing a model. No hosted provider key is bundled or inferred from other work.
Provider credentials stay on the server. Your redacted question and retrieved
source text are sent to the model provider when synthesis is enabled.

The model returns source quotes and attributed summary sentences. Quotes must
match retrieved text exactly, citations must resolve, and new numeric literals
in summaries are refused. **A summary is labelled AI interpretation**, not an
independently verified truth verdict. Citation validation does not prove semantic
entailment. Invalid responses or provider outages fall back to source excerpts.
Quotations remain in the source language. Translation/model quality across all
24 language options requires native-language evaluation.

Do not run Ollama or download transformer weights on a small Heroku web dyno.
Local Ollama and the optional multilingual encoder remain local/large-server
options. The default Heroku build has neither Torch nor model weights.

## 4. Push the code

If this folder is not a Git repository yet:

```powershell
git init
git add .
git commit -m "Ship multilingual Record extension and Heroku API"
```

Then deploy the current commit:

```powershell
heroku git:remote --app $RecordApp
git push heroku HEAD:main
heroku ps:scale web=1 --app $RecordApp
heroku ps:type web=eco --app $RecordApp
heroku apps:info --app $RecordApp
```

Use the **actual Web URL** shown by Heroku (new apps can have generated URL
suffixes). Set that full HTTPS origin for the hosted web UI:

```powershell
$RecordURL = Read-Host "Paste the Web URL shown by Heroku, without a trailing slash"
heroku config:set "RECORD_PUBLIC_URL=$RecordURL" --app $RecordApp
Invoke-RestMethod "$RecordURL/healthz"
Invoke-RestMethod "$RecordURL/readyz"
```

The release command `python -m services.manage migrate` creates or upgrades both
database schemas before a release goes live. `/readyz` checks database access;
it does not claim that external search and model services are responding. The
health response states the configured capabilities.

## 5. Issue a personal client key and connect

```powershell
heroku run python -m services.manage create-key --label personal-extension --app $RecordApp
```

The command returns a key **once**. Copy it to the extension's **Your access key**
field. It is stored as a digest on the server. Use a different key for each user
or device whose history should remain separate.

In Chrome or Edge, load the unzipped `packages/extension` folder via **Load
unpacked** in the extensions page. Open Record's connection settings, enter the
Heroku HTTPS URL and personal key, press **Save**, and accept permission for that
specific backend host. The package's stable public key matches the API's default
allowed extension origin. A store-signed version with a different extension ID
needs its actual origin in `RECORD_ALLOWED_ORIGINS` and a rebuilt package.

The web UI is available at `$RecordURL/app/popup.html`. It uses the same API and
key; page capture is an extension feature, while pasting, history and follow-ups
work in the web UI. Web credentials are kept only in session storage for that
browser tab; the extension keeps its client credential in extension-local storage.
Provider API keys must never be entered as client keys.

## 6. Operation, deletion and backups

```powershell
heroku logs --tail --app $RecordApp
heroku run python -m services.manage list-keys --app $RecordApp
heroku run python -m services.manage prune --app $RecordApp
heroku pg:backups:capture --app $RecordApp
```

Use `revoke-key KEY_ID` to revoke a personal key. Users can delete an individual
check or all their history in the UI. History includes evidence excerpts,
conversation messages and job records; it expires after `RECORD_HISTORY_DAYS`.
Retention is enforced at startup and at most one minute after the next
authenticated request. For strict wall-clock expiry during idle periods,
schedule `python -m services.manage prune` with Heroku Scheduler. Database backups
have a separate Heroku retention policy; deleting live rows does not erase older
backups. Raw content is not included in request logs.
Short-lived request counters expire separately; deleting history does not reset
the current request quota.

Admins can manage curated sources via `/v1/admin/sources` and personal keys via
`/v1/admin/keys`, using the administrator credential. `scripts/index_evidence.py`
is also available in one-off dynos. Live retrieved sources are captured with
quotes, timestamps and hashes in the check result, not automatically promoted
into the global curated corpus.

## Capacity and job lifecycle

The extension submits `/v1/jobs` or `/v1/questions`, then polls `/v1/jobs/{id}`.
These HTTP requests are short and avoid holding a Heroku request open while
search and generation run. Closing/reopening the popup resumes the stored job ID.
Clearing a running check discards its job; a late result cannot recreate deleted
history. The UI can export a JSON report.

This release supports **one web dyno with one Uvicorn process**, with a bounded
in-process executor and durable Postgres job state. A dyno restart interrupts
active work; next startup marks unfinished jobs failed and the user can retry.
Completed checks remain. Do not scale horizontally or use preboot with this job
runner: startup recovery assumes one active instance. Upgrade to an external
worker/queue before that scale. Authentication uses administrator-issued client
keys, not public signup or password recovery.

Postgres full-text GIN retrieval is available up to 100,000 curated chunks under
the configured capacity guard. Optional dense retrieval is a separate, heavier
mode limited to 10,000 chunks. Neither limit is a throughput or accuracy promise.

## References

- [Heroku Python support and `.python-version`](https://devcenter.heroku.com/articles/python-support)
- [Heroku filesystem lifetime](https://help.heroku.com/K1PPS2WM/why-are-my-file-uploads-missing-deleted-from-the-application)
- [Postgres plans](https://devcenter.heroku.com/articles/heroku-postgres-plans)
- [Heroku HTTP routing](https://devcenter.heroku.com/articles/http-routing)
- [Brave API authentication](https://api-dashboard.search.brave.com/documentation/guides/authentication)
- [GDELT DOC API](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/)
- [Groq JSON mode](https://console.groq.com/docs/structured-outputs)
