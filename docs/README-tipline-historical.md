# misinfo-intel

Evidence-grounded misinformation verification. A forward-to-check tipline that
tells you **what the public record says, where it comes from, and how far back
it goes** — and says *I don't know* when it doesn't know.

## Why it is built this way

The best published result on real-world claim verification is an **AVeriTeC
score of 0.63** (correct verdict *and* adequate evidence), from a field
dominated by frontier-model systems. A product that renders verdicts is
confidently wrong on a large minority of exactly the cases users bring to it.

So the verdict is a derived, frequently-withheld output. The product is evidence
and context restoration, and the design target is **knowing when to shut up**.

Full reasoning: [`docs/00-technical-discovery.md`](docs/00-technical-discovery.md),
adversarial review in [`docs/01-evaluator-loop-v1.md`](docs/01-evaluator-loop-v1.md),
current design in [`docs/02-architecture-v2.md`](docs/02-architecture-v2.md).

## The core idea

Retrieval-based verifiers treat retrieved passages as independent evidence and
aggregate by counting. On the open web that is false — naturally (one wire
report republished fifty times) and adversarially (manufacturing corroboration
is cheap).

Run `python scripts/demo.py`. Three scenarios, each returning **six agreeing
sources**:

| Scenario | Raw | Design effect *(prior art)* | Corrected mass | Outcome |
|---|---|---|---|---|
| One wire story, 6 republications | 6 | 1.00 | 1.14 | abstain — "traces to 1 original source" |
| 6 fabricated sites, no shared text | 6 | **6.00** ← fooled | **1.05** | abstain — coordinated pattern detected |
| 6 genuinely separate accounts | 6 | 6.00 | 5.40 | supported |

A count-based aggregator cannot tell these apart. The classical design effect
(Kish 1965; ACCUCOPY, PVLDB 2009) separates the first but is fooled by the
second, because manufactured pages share no textual derivation signal. Prior
presence and unlocatable-primary weighting separate all three.

Prior art is acknowledged explicitly in
[`services/pipeline/independence/mass.py`](services/pipeline/independence/mass.py) —
dependence-corrected voting is not new. What is attempted here is derivation
estimation over *free text*, where the shared-error signal structured data
fusion relies on does not exist.

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate   # Windows
pip install -e ".[dev]"
pytest -q
python scripts/demo.py
```

Run the API:

```bash
uvicorn services.api.main:app --reload
```

Run the bot (needs `TELEGRAM_BOT_TOKEN`):

```bash
python -m services.bot.telegram
```

## What ships and what does not

**Working now, no external services required:** claim extraction with
presupposition lifting and attribution nesting, derivation-graph construction,
dependence-corrected aggregation, causal admissibility filtering, conformal
abstention, the citation-faithfulness gate, the full evaluation metric suite,
the HTTP API, and the Telegram text path.

**Deliberately not enabled:**

| Component | State | Why |
|---|---|---|
| **Media ingest** | **Refused** | No CSAM scanner is configured. `/v1/analyze/media` returns 503 and the bot declines images. This is a **launch blocker**, not a gap — see below |
| Web retrieval | Interface only | Needs a search API key; absent it the pipeline degrades explicitly rather than guessing |
| Stance / NLI | Interface only | Ships as `LexicalEntailment`; swap a model behind `EntailmentChecker` |
| OCR, reverse image | Interface only | Needed for the dominant input type; see roadmap M1/M4 |

Every missing backend records into `Analysis.degradation` and forces an explicit
`INSUFFICIENT_EVIDENCE(reason=degraded)` that is **never cached**. A crashed
component must not read as affirmative evidence.

## ⚠️ Before accepting user media

`services/ingest/safety.py` is an **integration point, not an implementation**.
Real detection requires an agreement with a provider holding the hash lists
(NCMEC/IWF, or a hosted service). Those lists are access-controlled and cannot
be shipped in a repository.

The gate **fails closed**: with no scanner configured, media is refused. Setting
`SafetyConfig.enforce=True` without a working scanner is the one change in this
codebase that creates legal exposure. It is deliberately explicit, separately
tested, and surfaced in `/healthz` as `safety_enforced`.

Do not accept user-submitted media until S1–S3 in
[`docs/02-architecture-v2.md`](docs/02-architecture-v2.md) §7 are satisfied and
reviewed by a lawyer.

## Layout

```
services/
  ingest/          safety gate, PII redaction — runs before anything else
  pipeline/
    contracts/     domain types; three-valued signals, two-axis taxonomy
    claims/        check-worthiness, presupposition, attribution
    independence/  derivation graph, evidence mass   ← the contribution
    retrieval/     admissibility (causal, not temporal)
    aggregation/   posterior, asymmetric floors, conformal abstention
    explanation/   citation faithfulness gate
    orchestrator   two-gate flow: context always, verdict when affordable
  api/             FastAPI
  bot/             Telegram adapter + user-facing rendering
ml/evaluation/     risk-coverage, debiased ECE, Murphy, paired bootstrap, MDE
```

## Design invariants (each has a test)

1. **Abstention never means silence.** Every path renders something explicit,
   and the three nulls — *nothing checkable*, *record silent*, *couldn't reach
   evidence* — are distinguishable. Flagging a subset while staying silent on
   the rest raises belief in the unflagged content.
2. **No positive badge.** There is no ✅ and no "VERIFIED". `SUPPORTED` renders
   as a fact about the record the reader can evaluate.
3. **Failures are not evidence.** Three-valued signals; degraded analyses
   abstain and are never cached.
4. **Dates come from observers, not publishers.** Self-asserted dates may lower
   confidence, never establish precedence.
5. **Admissibility is causal, not temporal.** A strict "evidence must predate
   the claim" rule empties the evidence set for any breaking story.
6. **Asymmetric floors.** `SUPPORTED` requires *more* evidence than `REFUTED` —
   a false endorsement of a fabrication is the more weaponisable error.
7. **The faithfulness gate certifies citation, not truth.** It gives zero
   protection against evidence-level injection, and says so.

## Status

Pre-M1. 110 tests passing. Not deployed. Not accepting media.
