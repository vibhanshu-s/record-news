# Repository analysis and implementation status

Historical v0.2 audit. See `06-release-validation.md` for the v1.0 implementation and current verification.

Audit and changes: 18 October 2026. This directory has no `.git` checkout, so no
commit history or branch-based diff was available. The initial source inventory
contained 56 Python files and about 18,100 Python lines, including tests.

## Project assessment

The strongest part of the project is its evidence policy: source dependence is
modeled separately from stance, missing components are represented explicitly,
and abstention has an explanation. The derivation graph and evidence-mass demo
are useful deterministic demonstrations. They do not establish effectiveness
on real misinformation, multilingual news, or adaptive attacks.

The original README overstated operational completeness. API and bot startup
constructed empty dependency sets, YAML loading was isolated from most consumers,
and cache, source profiles, snapshots, and SQLite repositories were standalone
components. Retrieval was a protocol with no real search backend. Some newer
modules were absent from the README. There was no browser client or measured
end-to-end real-news result.

The current delivery replaces the Telegram runtime with a Chromium extension,
adds a persistent evidence-retrieval path, and exposes stateless RAG follow-ups
through the same API intended for future messaging clients. UI and evidence
messages cover English, 22 scheduled Indian languages, and Hinglish, with
script hints and explicit overrides. This is input/UI coverage; native-speaker
review and per-language model evaluation remain outstanding.

## Corrections made during validation

- Missing retrieval now produces degraded abstention instead of a misleading
  claim that the public record is silent. One required failure is sufficient.
- Repeated retrieval hits are deduplicated before aggregation. Corpus documents
  without attested source history cannot gain a truth verdict from indexing.
- Unfamiliar scripts survive the English lexical claim gate as context candidates.
- The direct NLI scoring path now initializes its optional model; different
  calendar years no longer count as equal under a relative numeric tolerance.
- A precise publisher timestamp is retained over a date-only assertion on the
  same day. Invalid nonempty archive responses are not informative absence.
- A supposedly neutral synthetic baseline fixture leaked alternating labels
  through topic and numeric slots. Its labels are now independently shuffled
  while preserving enum types and the claim/evidence task.
- Lint issues were corrected without deleting meaningful Unicode handling.

## Validation evidence

Before changes: **312 passing / 7 failing Python tests**, plus 15 Ruff findings.
After changes: **334 passing Python tests**, 4 JavaScript contract checks, and
a passing browser-popup/API preview integration test. Ruff passes. One dependency
deprecation warning remains from the installed FastAPI/Starlette test client.

The preview test exercises real HTTP requests against an isolated source index,
English and Hindi evidence, follow-up retrieval, Urdu RTL rendering, no-evidence
behavior, and page reload without saved text. Browser screenshots are available
in `artifacts/`. The packaged ZIP contains only runtime extension assets.

The full MV3 sideload test is provided but was **not verified locally**: the
downloaded test Chromium failed to launch with `spawn UNKNOWN`. Preview validation
used the installed Chrome browser. It does not establish `activeTab` capture or
browser-store readiness. No live Ollama model or multilingual encoder was loaded
for this audit; model-selection grounding was tested with injected selectors.

## Remaining implementation priorities

1. Complete manual unpacked-extension capture testing in Chrome/Edge and review
   language copy with native speakers.
2. Establish a licensed, updated news/fact-check corpus or connect a real search
   provider. Current RAG searches indexed documents, not the live web.
3. Evaluate retrieval and calibrated abstention on leakage-safe real data;
   distinguish gold insufficient-evidence labels from system abstention. The
   baseline harness still excludes gold-NEI, so it is not full benchmark scoring.
4. Wire durable repositories, snapshots, configuration, identity and retention
   into one production runtime rather than treating component code as deployment.
5. Add Telegram and WhatsApp as thin adapters to this shared API after the
   extension behavior is validated. Media scanning remains a separate prerequisite.
