# Architecture v2 — Tipline-First

**Supersedes:** `00-technical-discovery.md` (v1), as amended by `01-evaluator-loop-v1.md`
**Decision date:** 2026-08-14
**Primary surface:** Telegram forward-to-check bot. Extension demoted to v2 and retained as the research vehicle.

---

## 1. Decision record

**ADR-001 — Primary surface is a tipline bot, not a browser extension.**

*Context.* v1 specified a Chrome MV3 extension. The evaluator panel established that Chrome for Android has no extensions, so the Hindi/Hinglish model investment reaches approximately none of its target audience; that a desktop verification extension is a category with a poor track record (Décodex ~27k installs, now delisted) against a strong tipline precedent (Meedan Check, 180k+ submissions across four languages with AFP/BOOM/Africa Check); and that roughly a third of the panel's 46 critical findings were extension-platform-specific.

*Decision.* Telegram bot as v1. WhatsApp Business API as the migration target contingent on demand evidence. Extension rebuilt in v2 on the same backend.

*Consequences.* Accepted below. The significant one is that **this is not "the same pipeline in a different envelope"** — the input distribution changes which half of the architecture carries the load (§3).

**ADR-002 — Telegram before WhatsApp.** Free Bot API, no per-conversation billing, no template approval, no Meta platform dependency. WhatsApp is where the users are but the wrong place to discover whether anyone wants this.

---

## 2. What the decision deletes and what it adds

### Deleted outright (with the v1 findings they resolve)

| Removed | Findings resolved |
|---|---|
| MV3 service worker, offscreen document, WASM/ONNX bundling, CSP work | C6 (SSE can't survive SW termination), ORT-in-MV3 loader problems, 235–561MB bundle |
| T0 in-browser inference tier | T0 <50ms off by 50–100×; white-box check-worthiness model shipped to the adversary; per-install threshold randomization |
| `activeTab` vs `<all_urls>`, `web_accessible_resources`, `externally_connectable` | Extension over-permission; detection-oracle fingerprinting; cross-extension messaging |
| Stored XSS into `chrome-extension://` origin | Rendering happens in Telegram's client, not our privileged origin |
| The 3 s p95 hard constraint | The T2a/T2b split, hedged-fanout urgency, deadline-truncation bias — all relaxed, not eliminated |
| Ambient/auto-scan mode | Implied truth effect from silence on unflagged content — **structurally impossible** when the user forwards each item explicitly |
| Anonymous session-token faucet | Telegram user ID is a real, persistent, rate-limitable key. §J-T7/T8 largely dissolve |

### Added, and non-negotiable

| Added | Why |
|---|---|
| **Ingest safety pipeline (CSAM/NCII)** | We now receive and store arbitrary user-submitted media. This is a legal obligation, not a feature. **M0, not M7.** See §7 |
| Content retention & deletion policy | We hold user content server-side; v1 held none |
| Conversational UX design | Progressive disclosure becomes a message sequence, not a panel |
| Server-side link fetching | The extension had the page; the bot has a URL and must fetch it |
| ASR path | Voice notes are a first-class input on messaging platforms |

---

## 3. The input taxonomy — the thing that actually changed

v1's pipeline assumed one input shape (a page with text, URL, date, and source). A tipline receives five, with wildly different verifiability. **This drives the whole architecture.**

| # | Input | Frequency (expected) | What we have | Dominant path | Ceiling |
|---|---|---|---|---|---|
| **I1** | Forwarded **image / screenshot** | ~45% | Pixels only. No URL, no date, EXIF stripped by platform | OCR → reverse image → **first-seen date** → fact-check hit | **High precision.** "This image is from March 2019" is establishable |
| **I2** | Forwarded **text** (no link) | ~25% | Bare claim, no provenance | Claim extraction → fact-check index → web evidence | The 63% ceiling applies in full |
| **I3** | **Link** | ~20% | URL → we fetch page, get date/source/context | v1's original pipeline, run server-side | 63% ceiling, but best evidence |
| **I4** | **Video** | ~7% | Keyframes + ASR | Keyframe reverse-image + transcript claims | Low precision, high cost |
| **I5** | **Voice note** | ~3% | Audio | ASR → I2 | As I2, plus ASR error |

**The strategic point.** I1 is the largest bucket *and* the highest-precision one, because its dominant question is **"when and where is this from?"** — a provenance question with a checkable answer — rather than **"is this true?"**, which is the question nobody can answer reliably. v1 buried reverse-image search in T3 at 5% of traffic, behind a push notification. That was backwards. **In a tipline it is the primary path.**

This is the single largest architectural consequence of the surface decision, and it is a genuine improvement: the product now leads with the part of the problem that is solvable.

---

## 4. Revised tier structure

The T0 client tier is gone. Latency budgets relax because messaging is asynchronous by nature — but *perceived* responsiveness still matters, so the SSE progressive-disclosure idea survives as a **message sequence**.

```
  Telegram forward
        │
        ▼
┌──────────────────────────────────────────────────┐
│ T-INGEST  (<200ms, blocking, before anything)    │
│  media hash → CSAM/NCII match → hard stop        │
│  PII detection + redaction                       │
│  rate limit by telegram_user_id                  │
│  content hash → cache probe                      │
└───────────────┬──────────────────────────────────┘
                │  ── ack within 2s ──▶ "Checking this…"
                ▼
┌──────────────────────────────────────────────────┐
│ T1  FAST  (<3s)  → first reply                   │
│  input router (I1–I5)                            │
│  OCR (images, pre-gate — not a T2 signal)        │
│  screenshot/UI-chrome detector                   │
│  pHash → known-image index                       │
│  fact-check index lookup (bidirectional          │
│    entailment gate, not bare k-NN)               │
│  claim extraction + check-worthiness             │
│  C2PA presence + trust-list check                │
└───────────────┬──────────────────────────────────┘
                │  Gate A (context) ALWAYS fires
                ▼
┌──────────────────────────────────────────────────┐
│ T2  EVIDENCE  (<15s)  → second reply             │
│  reverse image search        ◀── PRIMARY for I1  │
│  first-seen dating (Wayback/CC/CT/RDAP)          │
│  query generation (templated, no LLM)            │
│  retrieval → admissibility (causal, not          │
│    temporal) → rerank (ColBERT MaxSim)           │
│  derivation graph → evidence mass                │
│  stance / NLI                                    │
│  calibrated aggregation + conformal abstention   │
└───────────────┬──────────────────────────────────┘
                │  Gate B (verdict) — VoI-gated
                ▼
┌──────────────────────────────────────────────────┐
│ T3  DEEP  (<90s)  → third reply, or "no more"    │
│  VLM reasoning · video keyframes + ASR           │
│  deep archive · cross-modal consistency          │
│  explanation synthesis + faithfulness gate       │
└──────────────────────────────────────────────────┘
```

**Reply cadence** replaces SSE. Three messages maximum, each terminal and non-retracting — the panel's monotonicity rule ("only stream signals later stages cannot reverse") is easier to honour here than in a live-updating panel, because a sent message cannot be un-sent.

```
t≈1s    "Checking. This looks like a forwarded image."
t≈3s    "This image has been online since 12 March 2019.
         It's been fact-checked before — here's that check."
t≈12s   "6 sites carry this. All 6 trace to one Reuters wire
         from 2019. Nothing supports the 2026 framing."
```

If T2 or T3 adds nothing, we say so explicitly rather than going silent — the null state remains a designed output (§3.5 of the evaluator loop).

---

## 5. Revised cost and latency model

The panel demolished v1's numbers. The bot changes the inputs in **both** directions.

**Better:**
- **Cache hit rate is now plausible.** Viral forwards are extremely concentrated — the same image reaches thousands of users. This is the one place where the >60% assumption the panel destroyed for browsing becomes defensible, and it's exactly what tipline deployments report. Still instrumented from M1 with exact-hash / semantic / claim-level breakdown, and still modelled conservatively at 35% until measured.
- **No 3s constraint** removes the need for hedged fan-outs on every request and lets slow-but-valuable sources (archives, government, regional-language) actually return — which the panel showed was a systematic evidentiary bias under a hard deadline.
- **Rate limiting by real user ID** collapses the cost-amplification attack surface.

**Worse:**
- **No client-side prefilter.** Every forward costs server compute; v1 hoped to drop ~55% of pages for free. Offset by cache concentration.
- **Reverse image search is now on the primary path**, not 5% of traffic. This is the dominant new line item and needs a per-call price before M1.

**Revised targets** (derived, not asserted; each carries a line item in `configs/cost-model.yaml`):

| Path | p95 | Cost |
|---|---|---|
| Cache hit | < 1 s | ~$0 |
| T1 only (fact-check hit / no claim) | < 3 s | ~$0.001 |
| T1 + T2 | < 15 s | **$0.02–0.04** |
| + T3 | < 90 s | **$0.05–0.09** |

Blended target **$0.015–0.025** at a 35% hit rate. Brave remains a sampled audit tripwire (~2–10%), not a parallel index. Page fetch/parse is an explicit stage with its own row.

---

## 6. What survives unchanged from the evaluator loop

Every accepted revision in `01-evaluator-loop-v1.md` §3 and §5 carries over, except those deleted in §2 above. The load-bearing ones:

- **Admissibility is causal, not temporal** (`DERIVED_FROM_CLAIM`), with externally-attested dating. Strict pre-claim survives only as an AVerImaTeC benchmark flag.
- **`claim_date` from externally attested first-observation only** — never publisher-asserted.
- **Evidence independence re-scoped per §5.1** — prior art acknowledged (Dong et al. ACCUCOPY 2009; Pochampally et al. 2014); `n_eff` framed as a design effect; surviving novelty is derivation estimation over free text plus adaptive-adversary evaluation.
- **Prior-presence test and `COORDINATED_SOURCE_PATTERN`** as the strongest components.
- **Three falsification controls mandatory** — temperature-matched raw-count, shuffled-`n_eff`, naive-dedup.
- **`gold_NEI` and `system_abstain` separated**; conformal risk control replaces hand-tuned τ.
- **Citation Faithfulness Gate** (renamed), with pre-drop faithfulness, drop rate, and independent human audit reported separately.
- **Three-valued signal missingness**; degraded analyses are never cached.
- **Taxonomy extensions** — attributed claims, depiction claims, `CONTESTED_AMONG_EXPERTS`, split satire, split unverifiable, presupposition extraction, `UNVERIFIED_ATTRIBUTION`.
- **Compound fact-signature cache key**; semantic match reuses evidence sets only, never verdicts.
- **SSRF egress proxy** — now *more* important, since link-forwarding makes us a general-purpose fetcher by design.

**Interesting consequence for the research.** For I1 (image forwards), EIPA's evidence set is the reverse-image-search result set — the same image reposted across sites. That set has **explicit, observable derivation structure** (identical or near-identical media), which is a cleaner testbed for derivation estimation than free text, and closer to the shared-error signal that structured data fusion relies on. This may be the strongest version of the contribution.

---

## 7. Safety, legal, and retention — new and mandatory

This did not exist in v1 because the extension never held user content. It is **M0 scope**.

| # | Obligation | Implementation |
|---|---|---|
| **S1** | **CSAM detection at ingest** | Perceptual-hash matching before any storage or processing. Start with a free provider (e.g. Cloudflare's CSAM Scanning Tool) since direct NCMEC/PhotoDNA hash-list access is gated. Hard-stop the pipeline on match |
| **S2** | Reporting obligation | Documented path to the relevant authority per jurisdiction of operation. Legal review before launch — not an engineering decision |
| **S3** | NCII / adult content | Classifier at ingest; refuse rather than analyze |
| **S4** | Retention | Media deleted after analysis; only perceptual hash + extracted claim text retained. Default retention on raw media: hours, not days |
| **S5** | Deletion | `/forget` command purges a user's history; documented and honoured |
| **S6** | PII | Redaction moves to ingest (server-side, first stage). Aadhaar/PAN/phone/card patterns for the Indian market specifically |
| **S7** | Evidence snapshotting | Extracted evidence text + hash + fetch timestamp retained for any non-abstaining verdict about a named entity — the defamation mitigation (§J-T10) is unimplementable without it |
| **S8** | Abuse | Per-user rate limits; the Telegram user ID makes this tractable |

**S1–S3 are launch blockers.** A tipline without them is not shippable, and the cost is larger than the engineering saving from dropping the extension. That trade was made knowingly.

---

## 8. Evaluation changes

The research plan (`01-evaluator-loop-v1.md` §5) is largely surface-independent and carries over intact — the statistical protocol, the leakage fixes, the frozen retrieval snapshot, the GPE poisoning benchmark, the power-sized ≥2,000-claim live holdout.

**Bot-specific additions:**

- **Deployment-representative calibration set is now easier and more honest.** The panel's base-rate critique (§5.5) was that AVeriTeC is majority-`Refuted` while browsing is majority-no-claim. Tipline input is **neither** — forwarded content is pre-selected by users who found it suspicious, giving a third distribution. Calibration must be fit on *forwarded* content. This is a real sample we will have from week 1, which the extension would not have provided.
- **I1-path evaluation is separate and primary.** Metric: first-seen date accuracy against a labelled set, plus reverse-image recall. This path does not use the AVeriTeC label set at all and should not be scored with it.
- **The day-0 replay harness** (evaluator loop §3.14) matters more here — tiplines receive content while it is spreading, which is exactly the window retrospective benchmarks cannot measure.

---

## 9. Revised roadmap

| Milestone | Scope | Exit criteria |
|---|---|---|
| **M0** (3w) | Evaluation harness + **safety pipeline**. AVeriTeC/VERITE/HiFACTMix loaders, cluster-aware temporal splits, metric suite, B0–B4 incl. MUSE. CSAM/NCII ingest. 500-item true-claim probe corpus. Dual-annotation for Krippendorff's α | Baselines reproduce published ±3%. **S1–S3 operational.** Any Axis-1 category below α=0.6 merged or dropped |
| **M1** (3w) | Telegram bot skeleton + T-INGEST + T1. OCR, pHash index, fact-check lookup with entailment gate. Per-stage latency histograms, load harness | End-to-end on 50 real forwards. **Empirical n_eff distribution measured** — go/no-go for M3 |
| **M2** (3w) | T2: retrieval, causal admissibility, external dating, ColBERT rerank, stance, naive aggregation. Frozen retrieval snapshot | Beats B6 (naive RAG) on AVeriTeC temporal split |
| **M3** (8w — was 3) | Derivation graph + **gold-set annotation** (~200 sets × ~20 passages). Evidence-mass aggregation, conformal abstention, calibration on forwarded-content distribution. GPE poisoning suite. **All three falsification controls** | Edge-level P/R reported. H1/H2/H3 tested with pre-registered estimands. Institutional-asymmetry diagnostic <20% |
| **M4** (3w) | I1 path hardened: reverse image, first-seen, C2PA trust-list, cross-modal. AVerImaTeC submission | Beats MUSE on VERITE by ≥4pp, paired bootstrap |
| **M5** (2w) | Decomposition gating + oracle upper bound + ablations | Learned gating recovers ≥30% of oracle gap, else dropped |
| **M6** (3w) | Adversarial hardening, red team (external to EIPA implementers), failure ledger, retention/deletion | Primary acceptance criterion met — no waiver |
| **M7** | WhatsApp migration **contingent on demand evidence**; browser extension v2 | ≥3 invocations/weekly-active-user |
| **M8** | Research writeup, ablations, reproducibility package | — |

M3 grew from 3 to 8 weeks because `n_eff` has no ground truth and the gold set must be annotated before the contribution can be validated. That was the ML evaluator's call and it is correct.

---

## 10. Repository structure

```
misinfo-intel/
├── docs/                    00-, 01-, 02-, ADRs
├── services/
│   ├── bot/                 telegram adapter, conversation state, reply cadence
│   ├── api/                 FastAPI, schemas, auth, rate limit
│   ├── ingest/              ◀── SAFETY FIRST: csam, ncii, pii, hashing
│   └── pipeline/
│       ├── contracts/       tier-agnostic domain types (one check-worthiness impl)
│       ├── router/          I1–I5 input routing
│       ├── claims/          check-worthiness, presupposition, decomposition_gate
│       ├── media/           ocr, phash, dinov2, reverse_image, c2pa, screenshot_det
│       ├── retrieval/       query gen, hybrid search, rerank, admissibility
│       ├── independence/    derivation graph, evidence mass, prior-presence
│       ├── stance/          nli, stance, span extraction
│       ├── temporal/        external dating, archives, displacement
│       ├── source/          profiles (pure read-model), syndication graph
│       ├── aggregation/     bayesian, conformal, abstention
│       └── explanation/     synthesis + citation faithfulness gate
├── ml/
│   ├── datasets/  training/  evaluation/  baselines/  ablations/  adversarial/
│   └── annotation/          ◀── derivation gold set, probe corpora, IAA tooling
├── infra/  tests/  configs/  scripts/
└── packages/extension/      v2 — deferred, not deleted
```

**Stack:** FastAPI · PyTorch (train) / ONNX (serve) · Postgres + pgvector · Redis · object storage for evidence snapshots · Docker Compose → single node, with the T3 VLM pool on scale-to-zero serverless GPU. Lexical retrieval decision (ParadeDB `pg_search` vs dropping the M3-sparse commitment) recorded as an ADR before M2.

---

## 11. Open risks

1. **Telegram is not where the users are.** WhatsApp is. We are optimising for learning speed over reach and will discover demand on the wrong platform. Mitigation: the adapter boundary is thin by design; migration is an M7 line item, not a rewrite.
2. **Safety obligations may exceed a small team's capacity.** S1–S3 are non-negotiable and carry real legal exposure. If they cannot be resourced, the bot is not shippable and the extension becomes the fallback — which reverses ADR-001.
3. **I1 evidence sets may be too thin for EIPA.** Reverse-image results have clean derivation structure but may be too few per claim for independence estimation to matter. This is what M1's empirical `n_eff` measurement is for, and it is a genuine go/no-go.
4. **Forwarded content has no ground truth** and cannot be labelled without human fact-checkers. The live holdout requires annotation budget that is currently unfunded.
5. **The 63% ceiling still binds on I2 and I3.** The bot dodges it for image provenance, not for claim verification.
