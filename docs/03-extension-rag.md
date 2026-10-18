# Extension first, shared multilingual RAG backend

Historical v0.2 design. Current deployment and behavior are documented in `05-heroku-deployment.md` and the root README.

Decision: 18 October 2026. Supersedes the client and roadmap decisions in
`02-architecture-v2.md`. Earlier threat analyses remain historical context.

The first client is a Chromium Manifest V3 browser extension. Telegram and
WhatsApp are future adapters for forwarding news and asking about it. All clients
use the same retrieval, evidence policy, language catalog and answer API.
The old Telegram runtime is removed; no polling process or platform token is
required by the current application.

```mermaid
flowchart LR
    E[Browser extension] --> A[Shared API]
    T[Future Telegram adapter] -.-> A
    W[Future WhatsApp adapter] -.-> A
    A --> P[PII redaction and language choice]
    P --> R[Multilingual passage retrieval]
    D[Indexed source documents] --> R
    R --> G[Extractive answer or local quote selection]
    G --> C[Citation and exact quote validation]
    C --> O[Source excerpts and explicit limits]
    P --> V[Claim and verification pipeline]
    V --> O
```

## Boundaries

The extension reads a page after a user gesture and transmits reviewed text
only after check. It has `activeTab`, `scripting`, preference storage, and loopback
API hosts. It has no automatic content script, broad website permission, remote
code or article history. The page URL is metadata, never corroborating evidence.

The documented API command binds to loopback. Browser-site Origins are rejected
and extension Origins permitted. This local development boundary is not public
service authentication: another local process can call the API. A hosted or
shared deployment needs identity, quotas, retention, and shared persistence.

RAG searches sources populated by the indexing CLI. There is no live search
provider, automatic fact-check index, or licensed news feed. URL imports use
guarded egress. Native-script matching needs no downloads. An opt-in multilingual
encoder enables semantic cross-language search; no claim is made that every UI
language has good embeddings or a validated stance model.

Responses expose mode, language, citations, warnings, grounding status and
scope. Generation selects source text rather than asserting a new truth label.
Local model output is untrusted: only quote/source pairs matching retrieved text
survive. Failures fall back to extractive output visibly. Sources themselves
can be wrong or malicious. Translation and free-form summaries are outside this
version's grounding contract.

The English verifier remains behind dependency injection. Indexed RAG documents
have no attested source history; that lack is degradation and cannot license a
polar verdict. Non-English text is retained for context even if the English
claim gate selects nothing. One missing required component forces degraded
abstention. Search hits are deduplicated by URL before aggregation.

## Future adapters

1. Receive a message, link, or supported media after platform authentication,
   rate limiting, and consent handling.
2. Extract text; never bypass media scanning to reach OCR or ASR.
3. Call `/v1/analyze` with a language preference. Render source links, excerpts,
   verdict scope and degradation as returned.
4. Call `/v1/rag/answer` for follow-ups with explicit news context. The API is
   stateless for follow-up retrieval; adapters own conversation state and deletion.

No Telegram or WhatsApp integration is deployed or implemented in this version.
Media endpoints stay closed. Existing repository and snapshot modules need
integration before durable-history or retention promises can be made.

## Before release

Review core translations with native speakers; evaluate per-language retrieval
and stance on leakage-safe real-news data; user-test source scope; establish
source licensing/update policies; validate browser store packaging; and implement
production authentication, retention and abuse controls. Automated tests cover
software contracts and mechanics, not misinformation-detection accuracy.

References: [Chrome scripting](https://developer.chrome.com/docs/extensions/reference/api/scripting),
[extension network permissions](https://developer.chrome.com/docs/extensions/develop/concepts/network-requests),
[Playwright extension testing](https://playwright.dev/docs/chrome-extensions).
