# Evaluator Loop — Round 1

**Input:** `00-technical-discovery.md` v1
**Panel:** 7 commissioned, 7 returned (Software Architect, Security, Misinformation Researcher, Adversarial ML, Product, Performance, ML Research). The ML Research evaluator initially failed on a spend limit and was re-run separately; its findings are in §5.
**Yield:** 125 findings, 46 rated critical.

Structure follows §39 of the brief: CRITIQUE → CONFLICTING OPINIONS → ENGINEERING DECISION → ARCHITECTURE REVISION.

---

## 1. CRITIQUE — findings that survived arbitration

Ordered by severity. "Convergence" = number of evaluators who found it independently.

### 1.1 Self-contradictions in v1 (highest-value class — these are bugs, not debates)

| # | Contradiction | Convergence | Verdict |
|---|---|---|---|
| **C1** | §H.5 imports AVerImaTeC's "evidence must predate the claim" rule, but §B.2 names "the latency gap before a Community Note exists" as the product's opportunity. On day 0 of a hoax **all** counter-reporting postdates the claim and is therefore inadmissible — the only admissible evidence is the attacker's pre-seeded content. | 2 (misinfo, adversarial) | **Accept fully.** I imported a *benchmark* rule into a *product*. Fatal as written. |
| **C2** | §E argues dense embeddings blur "names, numbers, dates" — then §F keys the claim cache on dense semantic similarity. "1 in 10,000" and "1 in 1,000" have cosine ≈0.98 and opposite verdicts. | 3 (architect, security, adversarial) | **Accept fully.** Silent correctness failure, worst on the highest-stakes claims. |
| **C3** | §D.3's VoI gate ("don't spend on claims we'll abstain on") negates §A.1's reframe ("the primary product is evidence; the verdict is optional"). The claims we abstain on are exactly where context restoration has the most value. | 3 (architect, product, misinfo) | **Accept fully.** The gate as written guarantees the majority case returns an empty screen. |
| **C4** | §H.9 puts source reliability and n_eff in a posterior; §H.10 then hard-overrides with `n_eff < 2 → abstain`. | 4 (architect, misinfo, adversarial, performance) | **Accept fully.** See C7. |
| **C5** | §E forbids NLI as a verdict ("a feature, never the verdict") — then §H.12 makes an NLI entailment gate the final arbiter of what the user sees. | 1 (architect) | **Accept.** |
| **C6** | §G.2 says the MV3 service worker "cannot hold long tasks" — then §G.4 delivers a t≈30s SSE event to it. Chrome's 30s idle timer is **not** reset by network activity; a `fetch()` exceeding 30s kills the worker. T3 (10–60s) is dead on arrival. | 2 (architect, product) | **Accept fully.** |
| **C7** | EIPA collapses one wire story syndicated by 50 outlets to n_eff≈1 → abstain. A farm of 40 independently-generated pages scores n_eff≈40 → confident. **The novel contribution ranks fabrication above truth.** | 4 | **Accept — and it re-scopes the contribution.** See §3.1. |
| **C8** | §E is headed "Selected for CPU-servability" and then selects ~11.5B params of models; §L deploys via single-node Docker Compose with no GPU mentioned anywhere. | 2 (performance, architect) | **Accept.** |

### 1.2 Quantitative claims that are simply wrong

Every number below was independently re-derived by at least two evaluators. I am treating these as arithmetic, not opinion.

| v1 claim | Reality | Evidence |
|---|---|---|
| T2 p95 **< 3s** | **9.3–14s** | Stage decomposition, two independent budgets. LLM synthesis decode alone (~400 tok @ 60–80 tok/s) = 5–6.7s. Encoder work alone = ~3.5 GPU-s on an L40S at 40 TFLOPS effective — exceeding the whole SLO on an *idle* machine with zero network. |
| T0 **< 50ms** in-browser | **2.6–4.8s** (50–100× off) | Anchor: all-MiniLM-L6-v2 measures 8–12ms/inference under ORT-Web WASM+SIMD on an M2 Air. A 6-layer distilled XLM-R-base has 42.5M non-embedding params = **4.0× the FLOPs/token**. 40 sentences × 8–12ms × 4.0 = 1.28–1.92s on an M2; worse on mid-range Windows. Plus a **277MB** INT8 bundle, 192M params of which is the embedding table alone (250k vocab × 768). |
| Blended **$0.003**/analysis | **$0.012–0.05** (6–17× off) | A single Brave query ($0.005) exceeds the entire $0.004 T2 budget. 12 searches at Serper's own floor = $0.0036 = 90% of T2 budget. **Page fetching appears in no diagram, no latency table, and no cost table** — yet 15–25 pages must be fetched per analysis to extract dates and passages, and 20–35% of high-value sources (Reuters, WSJ, Cloudflare-fronted) will 403 a datacenter IP. GPU idle cost is a missing step function: at 1,500 analyses/day the GPU line alone is $0.013–0.025/analysis. |
| **>60%** cache hit | ~20% realistic | Directly anti-correlated with the product thesis: §B.2 targets brand-new content, which is a guaranteed cache miss. >60% requires Zipf α ≥ 1.0 over invocations; the realistic long-tail-web exponent (α≈0.8) gives top-1000 = 34%. |
| Traffic mix 55/15/25/5 | ~30/10/55/5 | The mix is measured on page population, but T2 is entered on **user invocation**, which selects for hard contested claims. |
| **ECE ≤ 0.05** gate | Below the estimator's bias floor | Naive binned ECE is biased; bias grows with bin count and shrinks only as √(1/n). At achievable sample sizes the gate is decidable by choosing the bin count. |
| **citation-faithfulness ≥ 0.98** | Unfalsifiable as specified | Measured *by* the Grounding Verifier, *on output from which the verifier already removed every failure it detected*. Reads ~1.00 by construction, including when the verifier is broken. |
| **FPR ≤ 0.02** on "true mainstream claims" | Measured on the easiest slice; corpus doesn't exist | Bounding 2% to ±1pp at 95% needs n≈753 human-adjudicated true claims **per slice**. No such corpus is named in §I.1 or budgeted in §K. |

### 1.3 Security findings absent from v1 entirely

- **SSRF has no row in §J at all.** The backend fetches, server-side: the user-submitted URL, DOM image URLs, every Serper/Brave result URL, archive URLs, and reverse-image results. All five are attacker-controlled — the third without the attacker ever touching the product (own a page that ranks and 302-redirects). With Redis colocated on a Compose bridge network, `http://redis:6379` via a redirect is a plausible chain. **Critical omission.**
- **Semantic cache poisoning** (security evaluator's kill shot). The cache is shared, anonymous-writable, embedding-keyed against **open-weights BGE-M3** (so the attacker holds the exact production encoder with white-box gradient access), and read at T0/T1 *before any safeguard runs*. Prior art: Zhong et al., *Poisoning Retrieval Corpora by Injecting Adversarial Passages* (EMNLP 2023); Song et al., *Adversarial Semantic Collisions* (EMNLP 2020). One request rewrites the verdict every other user sees.
- **Stored XSS into the extension origin.** Evidence snippets are attacker-controlled strings transiting the shared cache and rendered by React in `chrome-extension://<id>` — the origin holding the session token, `chrome.storage`, and every `chrome.*` API. Span highlighting is conventionally implemented with `dangerouslySetInnerHTML`. Poisoned once, delivered to every user checking that claim.
- **Claim date is attacker-written and fails open.** Every date source named in §H.5 (`article:published_time`, JSON-LD, `<time>`, URL slug, `Last-Modified`) is publisher-asserted. One meta tag set to 2016 makes all real reporting inadmissible → empty evidence set → `INSUFFICIENT_EVIDENCE`, which the UI renders as "not debunked."
- **License contamination.** AVeriTeC is CC-BY-NC-4.0. §E trains the *shipped, distributed* check-worthiness model on it. On the conservative reading this is a licence violation in a commercial product.
- **`web_accessible_resources` makes the extension a detection oracle**, letting misinformation sites cloak against exactly the users it protects. Not needed — `chrome.runtime.getURL()` from the offscreen document requires no WAR entry.
- **`externally_connectable` unset** means, per Chrome's documented default, **all other installed extensions can message the service worker**.
- **"mTLS-pinned" (§G.2) is not implementable** from MV3 — extension `fetch()` cannot present a client cert, and there is no cert-pinning API. Strike it; replace with Ed25519 response signing verified via WebCrypto against a bundled public key.

### 1.4 Adversarial findings that bypass the pipeline for ~zero cost

Ranked by (damage × ease). Each becomes a regression test.

1. **Post the claim as an image.** T0/T1 check-worthiness reads text; PaddleOCR lives in §H.8 inside T2; T2 is entered only if the text-driven VoI gate fires. A meme produces no Claim object → no escalation → OCR never runs. **Bypasses 100% of the pipeline at zero cost, in the native format of every platform in scope.** Pure stage-ordering bug.
2. **Manufacture independence, not volume.** Every EIPA edge is a *textual* signal (MinHash, quotation match, "according to X"). Generate 40 documents from different models/personas/genres, each citing a *different* fabricated primary, on unrelated free subdomains → zero detectable edges, n_eff≈40. Pairwise MinHash Jaccard between independently-generated documents on one topic is ~0.02. Cost: <$1 of tokens, $0 hosting, one weekend. Documented at industrial scale already — CopyCop/Storm-1516 (300+ inauthentic "local news" sites, content generated by self-hosted Llama so no shared n-grams, domains aged dormant), Pravda/Portal Kombat (~150–182 domains, ~3.6M articles in 2024, built specifically to be ingested by retrieval systems).
3. **Own the negation SERP.** §H.3 commits to deterministic query templates. For a *novel* fabricated claim there is by construction zero organic competition on "<claim> debunked" — 20–50 farm pages titled "Claim that X: debunked?" concluding TRUE occupy the entire SERP. The stage designed to defeat confirmation bias becomes the easiest to own, and its results carry *more* downstream weight because the system believes it sought disconfirmation. (PoisonedRAG needs ~5 passages for ~90% ASR against a corpus of millions; here there is no competing corpus.)
4. **Invisible-DOM verdict transfer.** Embed true, trivially-SUPPORTED text at `left:-9999px` beside the visible fabrication. The pipeline extracts it, verifies it correctly, and renders "SUPPORTED — 3 sources." Every stage behaves correctly; nothing downstream can defend it.
5. **Backdate one meta tag** (§1.3).
6. **Loaded questions and hearsay framing.** ClaimBuster's schema labels interrogatives NON-FACTUAL, and its prior is US presidential debate sentences 1960–2016. "Why is the ministry hiding that 3,000 children died in Bihar?" carries its entire payload in a presupposition. §D.3 *explicitly designs* the hearsay free pass by routing anecdote to `UNVERIFIABLE_IN_PRINCIPLE` as a cost optimization.
7. **C2PA staged capture / analog hole.** C2PA authenticates the sensor, not the world in front of it. Photograph a staged scene with a signing device, or photograph an AI image on a high-DPI monitor with a Pixel 10 — hardware-backed credential for synthetic content. Krawetz demonstrated with `c2patool` that a self-signed cert bearing Leica's corporate details produces a structurally valid manifest that nearly every validator accepted. **v1 specified no trust-list check.**
8. **Cache straddle** — publish a claim inside the semantic-dedup radius of a true SUPPORTED claim but with a negation/entity/year swap, and inherit its verdict at $0.

### 1.5 Epistemics — the strongest non-technical critique

- **Implied truth effect.** Pennycook, Bear, Collins & Rand (*Management Science* 2020, n=6,739): attaching warnings to a *subset* of false headlines **increased** perceived accuracy of the untagged false headlines. Their own remedy — tagging true content too — is defeated by construction by the VoI gate, which spends on easy-true claims and skips hard-false ones. v1's high-abstention design maximizes the effect and has no UI concept for the null state.
- **Errors will be correlated with institutional power.** Three components push the same direction: the source-reliability prior, n_eff (which collapses a true story carried by one outlet to n_eff=1 while a decentralised falsehood scores 40), and the pre-claim admissibility filter (emptiest exactly when a story is new and singly-sourced). Failures will not look random; they will look politically legible.
- **"Source reliability" is a free parameter in the posterior with no definition anywhere in v1** — no provenance, no locale scoping, no update cadence, no appeal path. It is the largest value judgement in the system and it is invisible in the architecture. NewsGuard covers ~35,000 sources across nine markets; India is not among them, and >65% of Indian digital news consumption is in regional languages.
- **The 63% ceiling measures agreement with fact-checkers, not accuracy.** AVeriTeC encodes one professional community's judgements as ground truth, including its claim-selection bias. v1 treats it as an epistemic bound on truth.
- **Taxonomy gaps with concrete counterexamples:** attributed claims ("X said Y" — accurate quotation of a falsehood resolves to SUPPORTED, the modal shape of political fact-checking); implied/presupposed claims; contested-among-experts (the 2023 Cochrane masks review vs public-health guidance — SUPPORTED, REFUTED, MIXED and INSUFFICIENT_EVIDENCE are all defensible and all political acts); synthetic image with a true caption (the image's implicit depiction claim is unrepresented).
- **No inter-annotator agreement requirement** on a label set whose middle categories are where human fact-checkers demonstrably disagree.

---

## 2. CONFLICTING OPINIONS

§39 asks for these explicitly. Four real disagreements:

### 2.1 Surface: extension vs. forward-to-check bot
**Product** says the extension cannot reach the user the ML stack is built for — Chrome for Android has no extensions, Indian misinformation consumption is overwhelmingly mobile and inside WhatsApp, so the Hinglish investment reaches ≈zero of its target exposure. Cites Meedan's Check tipline (180,000+ submissions across four languages with AFP/BOOM/Africa Check) versus Le Monde's Décodex (~27,000 Chrome users, extension now gone). Recommends demoting the extension to v2.
**Performance** says SSE progressive streaming is the single best decision in the document and is load-bearing for shippability.
**Security** assumes the extension throughout.

### 2.2 Is n_eff still a contribution if it isn't a gate?
**Architect and Performance** say delete the `n_eff < 2` rule. **Adversarial** says n_eff is invertible and "the EIPA ablation is the paper" — H1 will *pass* on the planned suite (which tests only syndication flooding, caught by MinHash at ~100% precision), the team will publish, and then meet an adversary who produces zero detectable edges.

### 2.3 Decomposition — does §C.4 apply to the verifier?
**Security** argues the Grounding Verifier *should* decompose, because "§C.4's argument does not apply here — the verifier's evidence is sub-claim-aligned by construction, which is exactly the +0.0625 F1 regime the alignment-bottleneck paper identifies."
**Adversarial** attacks claim-level verification directly: appositive and conjunction smuggling, where one well-covered true predicate carries an embedded unsupported one.

### 2.4 How much to cut from v1
**Product** wants synthetic-image detection *and* C2PA cut entirely, plus a fake-door demand test gating M0. **Adversarial** wants C2PA *strengthened* (trust-list checking, three-state validity).

---

## 3. ENGINEERING DECISIONS

Applying the §39 test — does it improve accuracy, robustness, latency, maintainability, or novelty, and does it add unjustified complexity?

### 3.1 ACCEPTED — EIPA is re-scoped, and the new version is stronger

The convergent attack (C7 + adversarial #2) is correct and I accept it in full. `n_eff` as a *count of derivation-collapsed clusters* is adversarially invertible and inverts in the true-positive direction, which is worse than useless.

**Revision.** Three changes convert it from a count into a quality-weighted independent-evidence *mass*:

1. **Prior-presence test.** Does this domain have indexed content about this entity/topic dated *before* the claim? Computed from our own index, not at query time. Domains with no pre-claim presence contribute a hard-capped fraction of a unit. This is what CopyCop-style dormant-domain aging is designed to defeat, and it is the one signal that survives it — aging a domain is cheap, but aging *topic-specific coverage* across every entity you might later target is not.
2. **Invert the unlocatable-primary logic.** N documents citing N *distinct* primaries, none of which resolve to a real artifact, is a farm signature, not independence. Add `CITES_UNLOCATABLE_PRIMARY` as a **negative** edge.
3. **Promote `COORDINATED_SOURCE_PATTERN` to a first-class output.** If all top-k results for a claim's entity set come from domains with no pre-claim presence, that is a **positive detection** — emit it and abstain loudly, rather than aggregating.

This is a better contribution than v1's. It is a *positive* detector of coordinated inauthentic evidence rather than a discount factor, it addresses a documented real-world adversary at industrial scale, and it degrades gracefully. **The hypotheses change accordingly** — H1 must now be tested against *manufactured-independence* attacks, not only syndication flooding, and the paired-attack suite must include the CopyCop pattern.

> **Superseded in part by §5.1.** The ML Research evaluator establishes that the *aggregation* half of this — dependence-corrected vote counting via estimated copying — is prior art (Dong et al. ACCUCOPY, PVLDB 2009; Pochampally et al., SIGMOD 2014), and that `n_eff` is the survey-statistics design effect. The surviving novelty is narrower: **derivation estimation over free text absent the shared-error signal that structured data fusion relies on**, a human-annotated derivation-graph gold set, and evaluation under an *adaptive* adversary (the truth-discovery literature assumed benign copying). The prior-presence test and `COORDINATED_SOURCE_PATTERN` remain the strongest parts and are what the adaptive-adversary claim rests on. Read §5.1 before §3.1 is treated as final.

**Rejected sub-point:** the `n_eff < 2` hard gate is deleted. n_eff enters only as a redundancy discount in the posterior; abstention is governed by the risk–coverage curve, which §H.10 already identified as the principled method.

### 3.2 ACCEPTED — admissibility becomes causal, not temporal

C1 is a genuine self-contradiction. The correct exclusion is **circularity, not recency**, and the machinery already exists: exclude evidence whose content *derives from the claim under analysis* (`DERIVED_FROM_CLAIM` — shares the claim's first-seen cluster, cites its URL, or is downstream in the derivation graph). Fact-checks *of this claim* route to the fact-check corpus as a distinct object type rather than into the general evidence pool.

Strict pre-claim filtering is retained **only** behind a config flag for the AVerImaTeC leaderboard submission and for the temporal-displacement path, where it is correct. This divergence is stated in the paper.

`claim_date` is redefined as a minimum over **externally attested** first-observation timestamps (Wayback first capture read from the final redirect and `X-Archive-Orig-Date`, CommonCrawl, our own first-seen index, RDAP registration, earliest Certificate Transparency entry). Self-asserted dates may only *lower* confidence, never establish precedence. `asserted_date < archive_first_seen − 30d` emits `BACKDATE_SUSPECTED`.

### 3.3 ACCEPTED — budgets rebuilt bottom-up; SLO split

- **T2a — evidence set + n_eff + stance + posterior. SLO: time-to-first-evidence-card p95 ≤ 1.5s.**
- **T2b — explanation synthesis + faithfulness gate. SLO: p95 ≤ 8s**, streamed as a separate SSE stage.
- Kill the LLM query-generation call — §H.3's three families are string templates over already-extracted entities and dates. Saves ~650ms p50 / ~1900ms p95 and ~$0.001 for approximately zero quality loss.
- **Rerank with BGE-M3's ColBERT MaxSim head**, already computed in the retrieval pass, instead of a separate 568M cross-encoder (~10,000× cheaper for the same job). Cross-encoder retained as a top-10 re-rank for high-VoI claims only. Added to §I.5 as a three-way ablation so the quality cost is measured, not assumed.
- Rerank on **snippets** (~120 tok) before fetching; fetch only the top-8 with an 800ms hard deadline. Cap BGE-M3 `max_length` at 512 explicitly (default is 8192).
- **Page fetch/parse becomes an explicit stage** with its own latency row, cost row, and failure-rate model.
- **Hedged requests** on both fan-outs — after p90 elapses, fire a duplicate and take the first response. This is the correct place to spend the Brave budget rather than duplicating every query.
- **Brave moves to sampled audit** (~2–10% of analyses) as a single-index-manipulation tripwire, preserving the §J-T3 security property at a fraction of the cost. If it cannot be funded even there, the "two independent indices" mitigation is *deleted* rather than carried unbudgeted.
- **Deployment split into three units:** always-hot GPU (BGE-M3 + distilled NLI student, ~2GB); scale-to-zero serverless GPU for the T3 VLM pool (with the 60–180s cold-start trap noted); CPU for everything else. §E's "CPU-servability" header is deleted as false.
- Revised targets: **$0.02–0.03/analysis** at low volume, T2a ≤1.5s, T2b ≤8s. These are now derived, not asserted.

### 3.4 ACCEPTED — T0 shrinks to a recall-oriented prefilter

Replace the distilled XLM-R with a **vocabulary-pruned student** (32k SentencePiece over EN+HI+Hinglish, 6 layers, H=384 → ~15M params, ~15MB INT8) or a char-n-gram lexical model. Tokenizer pruning alone takes the embedding table from 192M to 24.6M params.

Its job is **high-recall triage** (≥0.98 recall, is this page worth sending?), explicitly *not* a security decision — the model ships to the adversary and is white-box attackable. A **server-side second gate** of different architecture, never shipped, runs on everything forwarded *and* on a random sample of what the client suppressed. Client threshold randomized per install; **ε-greedy escalation at 1–3%** independent of VoI, which also generates the only labelled data we will ever have about the evasion frontier. T0 budget restated as **≤200ms p95, excluding model load**, with cold-start budgeted separately.

### 3.5 ACCEPTED — the null state becomes a first-class product surface

This resolves C3 and the implied-truth-effect finding together.

- **Gate A (context) always fires**, unconditionally: fact-check lookup, image pHash/first-seen, syndication clustering, publication-date extraction. All cacheable, sub-$0.001, sub-500ms.
- **Gate B (verdict) keeps the VoI test** and gates only the expensive stages.
- **Abstention means "no Axis-1 label," never "no output."** The abstain screen renders the context card: first-seen date, spread pattern, whether any named-byline outlet carried it, what similar claims resolved to, and the specific evidence gap.
- The VoI objective changes from `E[ΔH(verdict)]` to **expected utility change over the {report, abstain} action set** — entropy is the wrong quantity for a selective-prediction product, and the utility label ("what did T2 decide") is already logged.
- **No positive/green/checkmark state exists in the UI, SUPPORTED included.** Render the fact, not the verdict: "4 independent sources report this; earliest is Reuters, 12 March 2026."
- Three nulls are distinguished in copy: *nothing here is checkable* / *checkable, but the record is silent* / *we could not reach the evidence*. The user's next action differs in each.
- New blocking acceptance criteria: **substantive-answer rate ≥ 60% of invocations**; and in a 20-person study, **≥80% of users shown a null state correctly report that the content was not verified.**

### 3.6 ACCEPTED — taxonomy extensions

| Change | Driver |
|---|---|
| `AttributedClaim{speaker, utterance, attribution_verdict, content_verdict}` — both slots required before display | Accurate quotation of a falsehood resolved to SUPPORTED |
| Axis-2 `CONTESTED_AMONG_EXPERTS`, which **suppresses Axis 1 entirely** and outputs a structured disagreement | Cochrane masks case; all four Axis-1 labels are political acts there |
| Split `UNVERIFIABLE_IN_PRINCIPLE` → `UNFALSIFIABLE_BY_CONSTRUCTION` / `NOT_YET_RESOLVABLE` (with `resolvable_after`) | §D.3 made routing conspiracy claims to a cheap label a *cost optimization* |
| Explicit **depiction claim** ("this image is a photographic record of X") as its own Claim object with its own verdict | Synthetic image + true caption resolved to SUPPORTED |
| Split satire → `SATIRE_MARKED` / `SATIRE_ORIGIN_STRIPPED`; only the first softens the epistemic label; Axis-2 flags are **never cached and never inherited** | Cropped-masthead screenshots; and satire-flag laundering in both directions |
| **Presupposition extractor** between §H.1 and §H.2 for interrogatives and factive verbs | Loaded questions are the highest-frequency construction in real disinformation and ClaimBuster labels them NON-FACTUAL |
| Axis-2 `UNVERIFIED_ATTRIBUTION` whenever a claim is asserted inside a platform screenshot | Fabricated screenshots are the dominant carrier and had no verification path |
| **Krippendorff's α per category** on 300 dual-annotated items as an M0 exit criterion; any Axis-1 category below α=0.6 is merged or dropped before entering the posterior | No IAA requirement existed |

### 3.7 ACCEPTED — security baseline (all were absent or wrong)

SSRF row added at Critical (egress proxy in its own netns, default-deny, scheme allowlist, resolve-once-and-pin, re-validate every redirect hop). Cache key becomes a **compound fact signature** — normalized entity set, every numeral with units, polarity, temporal anchor — as a mandatory conjunct alongside cosine; semantic match may reuse only the **evidence set**, never the verdict, with stance re-run against the exact incoming claim (~$0.0002). `pipeline_version` in the cache key; TTL by claim volatility class; `INSUFFICIENT_EVIDENCE(reason=retrieval_unavailable)` is a distinct, **uncacheable** outcome, with a hard invariant that a retrieval failure can never produce a cached abstention. `dangerouslySetInnerHTML` banned by CI lint; full CSP written out; Trusted Types enabled. `web_accessible_resources` removed. `externally_connectable: {ids:[], matches:[]}` set. "mTLS-pinned" struck, replaced with Ed25519 response signing. Model weights pinned by commit SHA, mirrored, safetensors-only, `torch.load(weights_only=True)` enforced in CI. **Licence audit column added to §E and §I.1** — the shipped check-worthiness model trains on permissive and self-collected data only; AVeriTeC is evaluation-only under its NC terms. PII redaction moves **client-side** into the offscreen document. C2PA thumbnails and assertion bodies stripped client-side; only claim hash, cert chain, and assertion *labels* transmitted.

### 3.8 ACCEPTED — signal missingness

Every signal becomes three-valued at the interface: `{value, status ∈ present | absent_informative | absent_uninformative, reason_code}`. `absent_informative` (no C2PA) carries its documented asymmetric weight; `absent_uninformative` (timeout, OOM, load-shed) is **marginalized out** and increments a degradation counter. Above a degradation threshold, or on deadline-truncated retrieval: force `INSUFFICIENT_EVIDENCE(reason=degraded)` **and do not cache**. Without this, a crashed cross-modal check reads as affirmative evidence of consistency — and degradation correlates with load, which correlates with viral events, which is when verdicts matter most.

### 3.9 ACCEPTED — Grounding Verifier re-scoped and renamed

Renamed **Citation Faithfulness Gate**, and §J is amended to say explicitly that it provides **zero protection against evidence-level injection** (T2). v1 assigned T1 and T2 the same mitigation; that reasoning holds for T1 and fails completely for T2, because an injection inside a retrieved page *is* a real evidence object with a real ID — it cites cleanly, entails cleanly, passes the gate, and is rendered to the user with a citation as a trust signal. T2's real mitigation moves to source admissibility and independence.

Also: assertions split into **evidence-derived** (must entail from a cited object) and **system-derived** (must match a computed field — `n_eff`, `cluster_size`, `first_seen_date`); the second class is verified against the record, not by NLI. Without this the system structurally cannot state its own EIPA finding. Drop unit becomes a complete statement after discourse-role tagging — if the failing span is a negation, downtoner, or contrastive clause, escalate to whole-explanation replacement, because dropping "though none independently confirmed it" makes the output *more* wrong than silence. Metrics become three numbers: pre-drop faithfulness, drop rate, and post-drop faithfulness on an independent human-audited sample.

### 3.10 ACCEPTED — image-first path

Text extraction moves **pre-gate**: a cheap text-presence detector (DB/EAST-class, ~5–10ms CPU) at T0 on in-viewport images above a size threshold; any hit routes to a T1 OCR pass (PaddleOCR-lite INT8, capped at the 3 largest images) whose output is concatenated into the check-worthiness input, delivered as a second SSE frame so the T1 SLO isn't blown on image-heavy pages. Hard override: an image yielding ≥N OCR tokens with no corresponding text-side claim forces escalation. A **screenshot detector** (UI-chrome classifier — avatar circle, handle glyph, timestamp row) is added at T1.

Extraction is also gated on **rendered visibility** — non-degenerate `getBoundingClientRect()`, computed visibility/display/opacity, font-size ≥6px, contrast floor, `aria-hidden` subtrees dropped. Every Claim carries a DOM range and **the panel highlights the exact span in the page**; a `MutationObserver` invalidates on change. Product invariant: *if a user cannot see the text a badge refers to, the badge is a lie.*

### 3.11 ACCEPTED — retrieval integrity

Negation-seeking evidence may **never alone license REFUTED** — it requires corroboration from a neutral-query result, and its source must have prior standing. An **entity-anchored query family** is added that queries the entity's canonical sources (official site, Wikidata sitelinks, relevant regulator) rather than the claim's phrasing, so at least one retrieval path is not attacker-steerable. Total SERP capture by domains with no pre-claim presence becomes a positive detection (§3.1).

### 3.12 ACCEPTED with modification — decomposition (resolves conflict 2.3)

Security is right and it does **not** contradict §C.4. The alignment-bottleneck result concerns verification against *retrieved open-web evidence*, which is coarse and misaligned. The faithfulness gate operates against an evidence set that is **sub-claim-aligned by construction** — the +0.0625 F1 regime. So: **decompose inside the gate; keep the gating policy on the retrieval path.**

Adversarial's smuggling attack is also accepted, and it makes the gate two-input: `(predicted evidence granularity) AND (embedded-proposition detector)`. Any claim with more than one independently-checkable predicate, or a presupposition-bearing appositive/relative clause/factive complement, is **forced** to `hybrid`. The first input is an accuracy criterion; the second is a safety criterion. v1 had only the first.

### 3.13 REJECTED or MODIFIED

| Proposal | Decision | Reasoning |
|---|---|---|
| Cut **C2PA** from v1 (Product) | **Rejected** | The presence check is nearly free and Adversarial's finding argues the opposite — it needs *strengthening*, not removal. Adopted instead: mandatory trust-list membership check with three states (`valid_known_issuer` / `valid_unknown_issuer` / `invalid`), where `valid_unknown_issuer` carries **zero** positive weight, plus a type constraint barring provenance from contributing to the Axis-1 posterior about the *depicted* claim at all. |
| Cut **synthetic-image detection** from v1 (Product) | **Accepted** | Advisory-only, documented in-the-wild degradation, no decision value. It adds UI noise and liability for nothing. Deferred to a research track. |
| **Fake-door demand test gating M0** (Product) | **Modified** | Runs in parallel with M0, does not gate it. The brief asks for a defensible *research* system as well as a product; a failed demand test invalidates the product thesis, not the EIPA contribution. |
| **Privacy Pass / VOPRF token issuance** (Security) | **Deferred with a trigger** | Correct, premature at pre-launch volume. ADR records the trigger condition (anonymous analysis volume above a stated threshold). v1 uses IP rate-limiting plus install-time proof-of-work. |
| **Demote the extension, ship a WhatsApp/Telegram bot as v1** (Product) | **Escalated to the user — not mine to decide** | The reach argument is strong and evidence-backed. But the brief specifies a browser extension as the primary surface, and this is a product-strategy call with real cost implications (WhatsApp Business API pricing, template approval, a different abuse surface). See §5. |
| **AVeriTeC gate ≥0.40 instead of ≥0.55** (Performance) | **Provisional** | Directionally right — two large independent deltas (curated store → open web; standard → temporal split) were absorbed by a 0.08 concession. Final number deferred to the ML Research evaluator. |
| Neo4j | **Still rejected** — but for the right reason | Architect agrees the call is correct and notes I defended it against the wrong objection. The real hole is retrieval, not traversal: BGE-M3's learned-sparse output does not fit pgvector's `sparsevec` HNSW constraints, so the "hybrid dense+sparse" commitment in §E is undeliverable on the chosen stack. **Action:** either add a real lexical engine (ParadeDB `pg_search` keeps it in Postgres) or drop the M3-sparse commitment — recorded as an ADR either way. Also: recursive CTE over an attacker-influenceable source graph needs `UNION` (not `UNION ALL`), an explicit path array with cycle check, and a depth cap in the query. |

### 3.14 New evaluation requirements

- **Day-0 replay harness** (Adversarial). For each claim with a known first-assertion timestamp, restrict the retrievable corpus to what existed within ±24h of it, reconstructed from Wayback/CommonCrawl. Report AVeriTeC score, risk–coverage AUC, and abstention rate under that restriction as a **second headline number**. Without this, no planned evaluation can detect the breaking-news inversion, because AVeriTeC and AVerImaTeC are retrospective by construction.
- **Institutional-asymmetry diagnostic** (Misinformation researcher), as an M3 exit gate. Take ~200 well-established true claims that have organised denial communities (US politics, climate, vaccines, Indian communal rumour claims from Alt News/BOOM archives); compute n_eff on supporting and refuting evidence sets separately; report the fraction where `n_eff(refuting) > n_eff(supporting)`. **If that exceeds ~20%, H1 and H2 are falsified in the direction that matters** and the contribution must be restated.
- **Empirical n_eff distribution measured in M1**, before the M3 aggregator is designed, on ~500 real check-worthy claims from live social content at the actual affordable retrieval depth. This is a go/no-go, and it is publishable regardless of outcome.
- **500-item "true mainstream claims" probe corpus** as an M0 deliverable, stratified by domain and language, with per-item provenance — currently the FPR criterion has the least operational definition in the table and no corpus behind it.
- Statistical restatements: **Brier replaces ECE as the gate** (ECE only as a diagnostic with equal-mass bins and a bootstrap CI); the pollution criterion becomes the **relative** claim H1 actually makes — "n_eff-weighted degradation ≤ ⅓ of count-based degradation on paired claims, McNemar p<0.05" — with the absolute pp figure as a secondary number with a CI.
- **Evidence-completeness telemetry** on every analysis (`issued / returned / deadline_dropped / dropped_by_class`), because deadline-driven truncation drops the *slow* sources — archives, government, court, academic, regional-language — which is systematic evidentiary bias, not random loss, and it silently corrupts n_eff.
- **Per-stage latency histograms and a load-generation harness in M1**, not M6. Attribution must exist before the first SLO failure.

---

## 4. ARCHITECTURE REVISION — what changes in v2

1. Tier structure becomes **T0 / T1 / T2a / T2b / T3**, with SLOs per tier and page-fetch as an explicit stage.
2. **Gate A (context, unconditional) and Gate B (verdict, VoI-gated)** replace the single VoI gate.
3. **EIPA becomes prior-presence-weighted evidence mass + `COORDINATED_SOURCE_PATTERN` detection**; the `n_eff < 2` gate is deleted.
4. **Admissibility becomes causal (`DERIVED_FROM_CLAIM`)**, with externally-attested dating; strict pre-claim survives only as a benchmark flag.
5. **Image/OCR path moves pre-gate**; visibility-gated extraction; span highlighting as a product invariant.
6. Taxonomy gains attributed claims, depiction claims, `CONTESTED_AMONG_EXPERTS`, split satire, split unverifiable, presupposition extraction.
7. **Null state becomes a designed surface** with its own schema, metrics, and comprehension test.
8. **New §M: Source Reliability** — provenance per locale, cadence, appeal path, decomposed into four separately-reported fields, never a single scalar, versioned in `configs/` with an ADR per market.
9. **New §N: Failure & Degradation Semantics** — three-valued signals, degradation counters, uncacheable failure outcomes.
10. §J gains SSRF, cache integrity, XSS-into-extension-origin, date forgery, licence, and supply-chain rows.
11. §E gains licence and hardware columns; "CPU-servability" deleted; ColBERT reranking replaces the cross-encoder by default.
12. §I.7 thresholds rebuilt on power analysis; §K gains the day-0 replay harness, the probe corpora, and load testing in M1.

---

## 5. ML RESEARCH EVALUATOR — the novelty claim does not survive as written

This review is the most damaging of the seven and I accept nearly all of it.

### 5.1 The prior-art collision (critical)

§C.2 claimed "nobody in this literature treats evidence independence as a first-class estimated quantity feeding the verdict." **That sentence is false, and a reviewer from the data-integration community stops reading there.** The concept, the Bayesian formalisation, and the discount-the-vote-count-by-estimated-copying algorithm all exist:

- **Dong, Berti-Équille & Srivastava, *Integrating Conflicting Data: The Role of Source Dependence* (PVLDB 2009)** — Bayesian detection of copying between sources from shared values, then vote counting weighted by *independent* sources. Algorithm **ACCUCOPY**. This is `n_eff` for structured data, from 2009. Follow-up *Global Detection of Complex Copying Relationships Between Sources* (PVLDB 2010) handles transitive and co-copying — i.e. my `SHARES_UPSTREAM_SOURCE` edge.
- **Pochampally et al., *Fusing Data with Correlations* (SIGMOD 2014)** — estimates joint accuracy of correlated source sets directly.
- TruthFinder (KDD 2007) already contains a damping factor for inter-site influence; LTM (PVLDB 2012), CRH (SIGMOD 2014), Latent Credibility Analysis (WWW 2013); *A Survey on Truth Discovery* (SIGKDD Explorations 2016) has a source-dependence section.
- **IR:** Zhai, Cohen & Lafferty, *Beyond Independent Relevance* (SIGIR 2003) — the title is my §C.2 thesis. Clarke et al. α-nDCG (SIGIR 2008) discounts redundant nuggets. MMR (SIGIR 1998) ships as `max_marginal_relevance_search` in every RAG library today.
- **`n_eff` is verbatim the survey-statistics design effect**, n_eff = n / (1 + (m−1)ρ), Kish 1965. Meta-analysis has robust variance estimation for dependent effect sizes, and the Cochrane Handbook has a named error for exactly this failure mode ("unit-of-analysis error").
- My edge vocabulary is close to a renaming of W3C PROV-O (`wasDerivedFrom` / `wasQuotedFrom` / `hadPrimarySource`). `SYNDICATES` detection is a solved IR problem with existing benchmarks (Silcock et al., *Noise-Robust De-Duplication at Scale*, ICLR 2023).

**Decision: accept fully. The "nobody does this" framing is deleted.** The re-scoped contribution the evaluator identifies is narrower and genuinely defensible:

> Copy/derivation detection in data fusion depends on **shared errors over structured (entity, attribute, value) tuples** — a signal that does not exist for free-text passages. Transferring dependence-corrected aggregation to unstructured retrieved text, absent shared-error signal, is open.

Three claims, in this order of value:
1. A passage-level derivation-edge estimator.
2. **A human-annotated derivation-graph gold set** — the most citable artifact available here; Datasets & Benchmarks track.
3. Evaluation under an **adaptive** pollution adversary — which the truth-discovery literature never did, because it assumed *benign* copying. This is the sharpest genuine gap.

`n_eff` is formulated explicitly as a design effect, with Dong et al. and Pochampally et al. cited as method ancestors being extended.

### 5.2 Three controls that would falsify H2, and were missing (critical)

`−EIPA (n_eff → raw count)` **cannot isolate EIPA.** Any monotone down-weighting of evidence count reduces confidence, and any reduction in confidence improves ECE/Brier if the base system is overconfident — which §C.3 asserts it is. So H2 is confirmed by construction by a free temperature scalar, with no independence modelling anywhere. Added to §I.5:

1. **Temperature-matched raw-count baseline.** Raw count with a free temperature fit on the same calibration set. *If it matches `n_eff`, H2 is dead.*
2. **Shuffled-`n_eff` control.** Permute `n_eff` across claims preserving its marginal. *If shuffling helps as much, the effect is shrinkage, not independence.*
3. **Naive-dedup baseline.** MinHash near-duplicate removal, then plain count. Two-day build; what practitioners already do; every reviewer will demand it.

Also: report the **Murphy decomposition** (Brier = reliability − resolution + uncertainty), because shrinkage buys reliability by destroying resolution and a bare Brier hides it. H3's "top-3 feature" is not a hypothesis and is non-identifiable under correlated predictors — replaced with **ΔAURC, paired bootstrap, stratified by raw retrieved-document count**. If ΔAURC vanishes within raw-count strata, `n_eff` is a popularity proxy and we report that.

### 5.3 The attack suite is defender-authored and non-adaptive (critical)

`syndication flooding` (N copies of one upstream) tests MinHash, not EIPA. This is the most-rejected genre in adversarial ML — *Obfuscated Gradients* (ICML 2018) broke 7 of 9 ICLR defenses; Tramèr et al. (NeurIPS 2020) broke 13. Two changes:

- **Adopt an external benchmark instead of authoring our own: GPE** (arXiv 2607.20730, July 2026) — 638 claims, 11,313 evidence items, **controllable poisoning ratios 0/33/67/100%**, reporting accuracy collapse from 52.7% to 8.8% (−43.9pp) at full poisoning. This makes v1's single "≤3pp" number look naive.
- **Report degradation-vs-attack-budget as a curve**, and state the budget at which EIPA stops helping. "Our defense holds to 40% poisoning and breaks above it" is publishable; "≤3pp against our own attack" is not. Commission the independence-manufacturing attack from someone **not** implementing EIPA.

### 5.4 Statistical power — every claimed effect is under-powered by 2–3× (critical)

| Design | Minimum detectable effect |
|---|---|
| Paired, n=500, α=.05, power .80 | **4.9 pp** |
| Paired, n=1,000 | 3.4 pp |
| Paired, n=500, Bonferroni over 16 comparisons | **6.6 pp** |
| Unpaired, to detect 3pp | **4,317 per arm** |
| VERITE (n≈1,000) | 95% CI half-width ±3.1pp; the AITR gains of 3.3/7.5% cited in §B.3 sit *at or below* this noise floor |

8 ablations × 4 metrics × 6 splits ≈ **192 comparisons**; uncorrected α=.05 yields ~10 spurious significant results, and we would find them and believe them.

**H1's estimand is statistically catastrophic as written.** A *ratio* of two noisy degradations: with true values 9pp and 3pp and SE=2pp each, the delta-method 95% interval on the ratio 0.333 is **±0.46**. "Less than one-third" is unfalsifiable. **Replaced with a difference estimand**, pre-registered: `(degradation_count − degradation_neff) ≥ 5pp` at a fixed poisoning ratio.

Protocol adopted, pre-registered before M3: one primary estimand (AURC on `test-temporal`); H1/H2/H3 as a confirmatory family under Holm–Bonferroni at α=.0167 each; everything else explicitly exploratory under BH-FDR 0.10; paired bootstrap ≥10,000 resamples with CIs on every delta; ≥5 seeds; **MDE reported alongside every null result** so "no difference" is distinguishable from "no power."

**The single biggest missing number in the plan:** §I.1's self-collected live holdout has **no size target anywhere**. Set at **≥2,000 claims** with annotation budgeted — sized from the power calculation, not from what the public datasets happen to supply.

### 5.5 Base-rate mismatch invalidates calibration before it is measured (critical)

**Calibration is a property of a distribution, not of a model.** AVeriTeC is majority-`Refuted` by construction — journalists select claims they suspect are false. Deployment is a browser extension where ~55% of analyses find no claim at all. ECE measured on AVeriTeC says nothing about ECE in the browser, and a posterior fit on a ~65%-`Refuted` prior is **systematically biased toward REFUTED** — precisely the §J-T4 reputation-attack risk rated critical.

Adopted: a **deployment-representative calibration set** sampled the way the extension will encounter content; recalibration under explicit label shift (BBSE, Lipton et al. ICML 2018; or Saerens EM prior adjustment); ECE reported on *both* distributions with the prior stated. FPR moves onto a purpose-built true-claim set, sized: distinguishing 0.02 from 0.05 at 80% power needs **n ≥ 253**; observing 0 errors in 150 gives a 95% upper bound of exactly 0.02 (rule of three). Below ~250 curated true claims the criterion is unmeasurable.

### 5.6 Four leakage channels survive the v1 split design (major)

1. **Claim-cluster leakage.** §F.2 asserts as a *cost lever* that "the same claim recurs across pages." That is a leak — a date split does not separate semantic duplicates. Fix: cluster by embedding + entity overlap **before** splitting, split at cluster granularity, report cross-boundary duplicate rate.
2. **Fact-check retrieval leakage.** Open-web retrieval finds the PolitiFact/FullFact article and is handed the label. AVeriTeC filtered these from its knowledge store; live retrieval reintroduces them. Fix: run **two conditions** — *fact-check available* (the product number) and *fact-check suppressed* (the research number, headlined). v1 conflated them.
3. **Source-holdout is defeated by my own thesis** — syndicated wire copy appears on both held-out and in-train domains. Renamed to domain-holdout; a true content-holdout removing cross-boundary syndication clusters is added.
4. **Pretraining contamination with a moving boundary.** "Strictly post-cutoff" — post *whose* cutoff? The split's validity decays with every backbone upgrade. Fix: pin exact model versions with recorded cutoffs, report "days after backbone cutoff" as a covariate, and **repurpose B5 (LLM zero-shot, no retrieval) as the contamination probe** — a performance cliff at the cutoff boundary is the contamination signature. v1 had this baseline and did not use it for this.

Also adopted: a **frozen, versioned retrieval snapshot** (cache every SERP and fetched page, hash it, release it) for all headline and ablation numbers, with live-web performance reported separately as labelled drift. Without it no external party can reproduce any number, because Serper and Brave results move week to week by more than the claimed effect sizes.

### 5.7 §I.7 thresholds — rewritten

| v1 | Verdict | v2 |
|---|---|---|
| AVeriTeC ≥ 0.55 temporal "vs 0.63 published" | Not comparable in three ways: 0.63 was on the **frozen curated store**, official split, **Hungarian-METEOR ≥0.25** gate. The field has since moved to **Ev2R recall** with a ≤10B cap — so "0.63" doesn't even name a metric version | **≥0.45 on the official split with the official knowledge store** as the comparability anchor; open-web temporal reported descriptively with **no threshold in year one**. Realistic open-web range: **0.25–0.40** |
| ECE ≤ 0.05 | Below the estimator's noise floor: under *perfect* calibration, plug-in 10-bin ECE at n=500 is ≈**0.056** at p≈0.5. A perfectly calibrated system fails; a badly calibrated one passes by choosing bins | Debiased/scaling-binned estimator + bootstrap CI, noise floor stated next to it. Brier is the gate |
| FPR ≤ 0.02, evidence precision ≥ 0.80 | Both trivially gamed by abstaining more / surfacing less; neither defined at a fixed operating point | **FPR@fixed-coverage**, **evidence precision@k with recall** |
| citation-faithfulness ≥ 0.98 | Circular (already accepted §3.9) — and to place a 95% Wilson lower bound above 0.98 needs ≈**1,000** human-verified assertions; at n=300, 294/300 gives [0.957, 0.991] and cannot support the claim | Gate with model A, **measure by human audit**: either ≥0.95 at n=300, or budget the 1,000-item audit |
| degradation ≤ 3pp | The >9pp reference measures **multimodal OOC detectors**, not text claim-verification pipelines — different task, system class, and attack, with no budget | Degradation-vs-poisoning-ratio curve at {0, .25, .5, .75, 1.0} against the dedup baseline |

The criteria were also **jointly infeasible** with no primary named — FPR ≤0.02, error@50%-coverage ≤0.10, and AVeriTeC ≥0.55 trade off through a single τ. v2 names **one** operating point, **one** kill criterion, and a risk–coverage curve. And M6's "met or explicitly waived with rationale" meant none of them were gates; that escape hatch is removed for the primary criterion.

### 5.8 Abstention and gold-NEI are conflated (major)

`INSUFFICIENT_EVIDENCE` is simultaneously an Axis-1 epistemic class **and** the output of a system-side abstention rule. AVeriTeC scores "Not Enough Evidence" as a class — predicting it when gold is `Refuted` is an error; our abstention predicts it for engineering reasons. So "AVeriTeC ≥ 0.55" and "error@50% coverage ≤ 0.10" were computed under mutually incompatible conventions and v1 never said which applied where.

Split into `gold_NEI` (a class) and `system_abstain` (a coverage decision, orthogonal). Never reported as a single accuracy — always accuracy-on-covered **plus** coverage, as a pair. Hand-tuned τ is replaced with **conformal risk control** (Angelopoulos et al.), giving a distribution-free finite-sample bound on selective risk — the guarantee a product promising "error ≤ X" actually needs. Noted honestly: conformal validity assumes exchangeability, which the temporal split deliberately violates, so weighted/adaptive conformal (Tibshirani et al. 2019; Gibbs & Candès 2021) with the caveat stated.

### 5.9 The decomposition argument has a hole (major)

The evaluator agrees demoting decomposition is right and calls it the most intellectually honest move in v1 — but catches a real inconsistency: **the entire AVeriTeC leaderboard is question decomposition all the way down.** HerO/HerO 2 and TUDA_MAI decompose into QA pairs and win. I cite 0.63 in §A.1 and then argue in §C.4 that decomposition doesn't work in this regime.

Resolution, now stated explicitly: **question decomposition (retrieval-directed) and sub-claim decomposition (verification-directed) are different operations.** That distinction is exactly what the `hybrid` mode already encodes; v1 simply failed to say it, so it read as inconsistency.

Second gap: the gating policy has no labels — it will be trained by running both arms and labelling which won, i.e. oracle routing, and learned routers recover only a fraction of the oracle gap (FrugalGPT, RouteLLM). **Added: oracle gating as an upper bound in §I.5, with a pre-commitment — if learned gating recovers <30% of the oracle gap over the better of always/never-decompose, the contribution is dropped.** Also report the fraction of claims where gating chose differently from the default; a router firing on 4% of claims cannot move an aggregate metric above noise no matter how right it is.

### 5.10 Accepted, smaller

- **MUSE comparison is confounded.** Beating MUSE with better *retrieval* shows nothing about method. Run MUSE twice — with its published evidence and with ours. "Beats" = paired-bootstrap significant ≥4pp on VERITE (the MDE), under VERITE's own OOD-CV folds.
- **Report the official split too**, clearly labelled "for comparability only, not the headline." Refusing random splits was right, but it strands us with no external anchor — and §I.7 made exactly that error by comparing a self-built temporal number to the published 0.63. Costs one table row.
- **Human evaluation has no protocol** despite being called "the real product metric." AVeriTeC's own re-annotation of 100 claims gave Randolph κ=0.619 / Fleiss κ=0.503 — that is the agreement ceiling on this kind of judgment. Adopted: ≥3 annotators disjoint from the implementation team, published rubric, blinded, adjudication, Krippendorff's α; relevance and stance scored **separately**; sized (n=300 → ±0.045 on 0.80; distinguishing 0.80 from 0.75 needs n≈1,000).
- **AVeriTeC labels are fact-checker judgments** with an irreducible noise ceiling, collapsed from 50 organisations with different rating scales. Stratify and report per-organisation variance; if macro-F1 approaches the human ceiling on a slice, say so rather than celebrating.
- **§C.5 correction:** calibration is *not* "thinly reported" in this area — *AmbiFC* (TACL 2024) reports calibration for fact-checking under annotation ambiguity and is direct prior work. That contribution is demoted accordingly.
- **`n_eff` has no ground truth and M3 allocated 3 weeks** for the derivation graph, aggregator, calibration, abstention *and* the attack suite. Re-planned to ~8 weeks including annotation of a gold set (~200 evidence sets × ~20 passages, pairwise derivation labels), with **edge-level P/R per relation type** and a sensitivity curve showing at what edge precision `n_eff` becomes noise. `PARAPHRASES` via LLM is a research project on its own and comes off the critical path — v1 ships high-precision edges only (near-duplicate, explicit attribution), which is what Open Risk #1 already said.

---

## 6. OUTSTANDING

**User decision required — primary surface.** Extension (per the brief) vs. adding a forward-to-check bot. Evidence favours the bot for reach in the target language market; the brief specifies the extension. This changes the roadmap materially and is a product-strategy call, not an engineering one.
