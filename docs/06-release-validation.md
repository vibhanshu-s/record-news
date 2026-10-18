# Record 1.0 release validation

Date: 18 October 2026. Deployment target: Heroku, one web dyno, Postgres.

Implemented: HTTPS client configuration and per-host extension permission;
personal client keys and administrator key separation; persistent owner-scoped
history, conversations, quotas and deletion; bounded asynchronous checks and
questions; job recovery after restart; Postgres and SQLite schema setup; indexed
Unicode retrieval; live discovery adapters; guarded page fetching; grounded
source quotations; optional labelled synthesis; exports; Heroku build, release
and operational documentation; CI and source/extension release packaging.

## Verified locally

- **346 Python tests pass** in the complete local suite, including legacy aggregation, safety,
  temporal, stance and baseline tests and the new deployment contracts.
- A real isolated Postgres 18 instance passes migration, Unicode search,
  source replacement/deletion, restart persistence, key authentication and
  revocation, owner isolation, quotas, jobs, and authenticated API contracts.
  These are actual database tests, not SQLite-only emulation.
- Four JavaScript contract tests pass. Ruff passes. One installed dependency
  deprecation warning remains in FastAPI/Starlette's test client.
- JavaScript contract tests validate URL handling, source-link sanitization,
  extension permissions and stable extension/API origin identity.
- Browser popup/API preview tests pass English/Hindi retrieval, follow-ups,
  source hashes, private history reopening/deletion, Urdu RTL, empty evidence,
  reload behavior and absence of saved article text.
- A live guarded fetch of BBC News succeeded and extracted readable text.
- GDELT was reached but returned HTTP 429 during the live probe. The provider
  error path is handled explicitly; this is not a successful live-search result.
- Available local DeepSeek/Ollama models produced malformed or incomplete quote
  selections in smoke tests. The application correctly returned extractive
  fallback. No successful local LLM synthesis or hosted-provider result is claimed.
- Dependency wheel availability for the selected Python 3.13/Linux target is
  checked separately from running the application on the local Python 3.14 host.

## Pending external verification

The downloaded test Chromium could not launch on this Windows host. Installed
Chrome was used for popup preview testing. The provided real-MV3 sideload test
and actual `activeTab` capture still need execution on a working Chromium test
host or manual Chrome/Edge install. CI is configured to run that test; no remote
CI run is claimed.

No Heroku account, app or paid add-on has been provisioned by this task. The
Heroku CLI is not installed locally and no Heroku credentials were provided.
The release is prepared for deployment, not already hosted. Hosted generation
and Brave search need the user's own model/search credentials. Heroku billing
and database backup retention remain account settings.

The release supports client-key authentication rather than public account
signup. It runs one web dyno with a bounded executor; interrupted jobs fail for
retry. Horizontal scaling requires a separate durable worker. Media and future
Telegram/WhatsApp adapters remain outside this release, consistent with the
extension-first scope. Native-language review and real-news accuracy benchmarks
are still needed; automated correctness tests are not accuracy certification.
