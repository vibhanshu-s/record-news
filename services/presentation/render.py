"""User-facing rendering.

The null state is a designed screen here, not an absence. That is a direct
response to the implied truth effect: when a tool flags a subset of content and
stays silent on the rest, users read silence as endorsement, and the measured
effect is that warning *some* false headlines raises belief in the unwarned
ones. A system that abstains often -- as this one does by design -- maximises
that risk unless every outcome renders something explicit.

Rules enforced here:

*   **No positive state.** There is no green, no checkmark, no "verified".
    SUPPORTED renders as a *fact about the record* ("4 independent sources, the
    earliest from Reuters on 12 March") which the reader can evaluate, not as a
    badge that transfers authority to the whole post.
*   **Three distinct nulls.** "Nothing here is checkable", "checkable but the
    record is silent", and "we could not reach the evidence" call for different
    user actions and must never share a rendering.
*   **Scope is always stated.** A verdict covers one claim, not a post. The
    unchecked remainder is shown at the same weight as the finding.
"""

from __future__ import annotations

from services.pipeline.contracts.types import (
    AbstainReason,
    Analysis,
    EpistemicStatus,
    FrameFlag,
    Stance,
)
from services.pipeline.independence.mass import evidence_mass

_FRAME_NOTES: dict[FrameFlag, str] = {
    FrameFlag.SATIRE_MARKED: "This appears to come from a satire publication, and the satirical markers are still visible.",
    FrameFlag.SATIRE_ORIGIN_STRIPPED: "This traces to a satire publication, but nothing in the version you were sent says so — which is how satire gets mistaken for news.",
    FrameFlag.TEMPORALLY_DISPLACED: "This is older than it appears.",
    FrameFlag.OUT_OF_CONTEXT_MEDIA: "The image does not appear to come from the event described.",
    FrameFlag.UNVERIFIED_ATTRIBUTION: "This is a screenshot. We cannot confirm the post it shows was ever real.",
    FrameFlag.COORDINATED_SOURCE_PATTERN: "The sources carrying this all appeared recently and none covered this topic before. That pattern is consistent with coordinated seeding.",
    FrameFlag.BACKDATE_SUSPECTED: "At least one source claims a publication date earlier than any independent record of it.",
    FrameFlag.CONTESTED_AMONG_EXPERTS: "Qualified experts genuinely disagree about this. There is no settled answer to report.",
    FrameFlag.SYNTHETIC_MEDIA: "This image shows signs of being AI-generated. That is separate from whether the claim is true.",
}

_ABSTAIN_COPY: dict[AbstainReason, tuple[str, str]] = {
    AbstainReason.NO_ADMISSIBLE_EVIDENCE: (
        "Checkable, but the record is silent",
        "We found nothing that speaks to this either way. That is not evidence it is false — and not evidence it is true.",
    ),
    AbstainReason.LOW_EVIDENCE_MASS: (
        "Not enough independent evidence",
        "What we found traces back to too few original sources to support a conclusion.",
    ),
    AbstainReason.HIGH_ENTROPY: (
        "The evidence does not settle this",
        "We found material on both sides and cannot responsibly call it.",
    ),
    AbstainReason.COORDINATED_SOURCE_PATTERN: (
        "The evidence itself looks manufactured",
        "Sources agreeing here have no history on this topic. We will not treat that as corroboration.",
    ),
    AbstainReason.CONTESTED_AMONG_EXPERTS: (
        "Genuinely contested",
        "Qualified experts disagree. Presenting a verdict would misrepresent the state of knowledge.",
    ),
    AbstainReason.DEGRADED: (
        "We could not finish checking",
        "Part of our analysis failed. We would rather say so than guess.",
    ),
    AbstainReason.RETRIEVAL_UNAVAILABLE: (
        "We could not reach our sources",
        "This is a problem on our side, not a finding about the content.",
    ),
}


def render_first_reply(analysis: Analysis) -> str:
    """Fast acknowledgement: what we can say immediately."""
    lines: list[str] = []

    if analysis.first_seen.status.value == "present" and analysis.first_seen.value:
        lines.append(f"📅 This image has been online since {analysis.first_seen.value.date().isoformat()}.")

    verifiable = [c for c in analysis.claims if not c.is_depiction_claim]
    if verifiable:
        n = len(verifiable)
        lines.append(f"Found {n} checkable claim{'s' if n != 1 else ''}. Looking for evidence…")
    else:
        lines.append(
            "🔍 Nothing here is a checkable factual claim — it reads as opinion, "
            "prediction, or personal experience.\n"
            "That is *not* the same as it being true."
        )
    return "\n".join(lines)


def render_result(analysis: Analysis) -> str:
    """Terminal reply. Every path renders something explicit."""
    v = analysis.verdict
    mass = evidence_mass(analysis.admissible_evidence, analysis.edges)
    lines: list[str] = []

    if v is None or v.abstained:
        reason = v.abstain_reason if v else AbstainReason.NO_ADMISSIBLE_EVIDENCE
        title, body = _ABSTAIN_COPY.get(
            reason, ("Could not verify", "We were unable to reach a conclusion.")
        )
        lines.append(f"⚪ **{title}**")
        lines.append(body)
    else:
        lines.append(_render_status(analysis, mass))

    # Context is delivered regardless of whether a verdict was reached. This is
    # the whole point of the two-gate design.
    context = _render_context(analysis, mass)
    if context:
        lines.append("")
        lines.append(context)

    notes = [_FRAME_NOTES[f] for f in analysis.frame_flags if f in _FRAME_NOTES]
    if notes:
        lines.append("")
        lines.extend(f"⚠️ {n}" for n in notes)

    lines.append("")
    lines.append(_render_scope(analysis))
    return "\n".join(lines)


def _render_status(analysis: Analysis, mass) -> str:
    """Render the fact about the record, never a badge."""
    v = analysis.verdict
    assert v is not None
    supporting = [e for e in analysis.admissible_evidence if e.stance is Stance.SUPPORTS]
    refuting = [e for e in analysis.admissible_evidence if e.stance is Stance.REFUTES]

    if v.status is EpistemicStatus.SUPPORTED:
        earliest = _earliest(supporting)
        head = f"📗 **{mass.cluster_count} independent source(s) report this.**"
        return f"{head}\n{earliest}" if earliest else head

    if v.status is EpistemicStatus.REFUTED:
        earliest = _earliest(refuting)
        head = f"📕 **{mass.cluster_count} independent source(s) contradict this.**"
        return f"{head}\n{earliest}" if earliest else head

    if v.status is EpistemicStatus.MIXED:
        return (
            "📙 **Sources disagree, or this is true only in part.**\n"
            f"{len(supporting)} support it, {len(refuting)} contradict it."
        )

    if v.status is EpistemicStatus.NOT_YET_RESOLVABLE:
        return (
            "🕓 **This cannot be resolved yet.**\n"
            "It concerns something not yet settled or not yet observable."
        )

    return "⚪ **No conclusion.**"


def _earliest(items) -> str:
    dated = [e for e in items if e.effective_date]
    if not dated:
        return ""
    first = min(dated, key=lambda e: e.effective_date)
    return f"Earliest: {first.domain} on {first.effective_date.date().isoformat()}."


def _render_context(analysis: Analysis, mass) -> str:
    """The context card. Delivered on every path, including abstention."""
    lines: list[str] = []

    if mass.raw_count:
        if mass.cluster_count < mass.raw_count:
            lines.append(
                f"🔗 {mass.raw_count} pages carry this, but they trace back to "
                f"{mass.cluster_count} original source(s). Repetition is not confirmation."
            )
        else:
            lines.append(f"🔗 {mass.raw_count} source(s), no shared origin detected.")

    if analysis.first_seen.status.value == "present" and analysis.first_seen.value:
        lines.append(f"📅 First seen online: {analysis.first_seen.value.date().isoformat()}.")
    elif analysis.input_kind.value == "image":
        lines.append("📅 We could not establish when this image first appeared.")

    inadmissible = [e for e in analysis.evidence if not e.admissible]
    if inadmissible:
        lines.append(f"🚫 {len(inadmissible)} result(s) excluded as unreliable or circular.")

    return "\n".join(lines)


def _render_scope(analysis: Analysis) -> str:
    """State what was and was not checked. Never let a verdict imply clearance."""
    verifiable = [c for c in analysis.claims if not c.is_depiction_claim]
    checked = 1 if (analysis.verdict and not analysis.verdict.abstained) else 0
    total = max(len(verifiable), 1)
    note = f"_Checked {checked} of {total} claim(s). The rest were not assessed._"
    if analysis.degradation.count:
        note += f"\n_Some checks did not complete ({analysis.degradation.count})._"
    return note
