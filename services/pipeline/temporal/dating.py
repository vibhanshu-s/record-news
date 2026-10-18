"""Date extraction and attestation — whose clock is allowed to decide.

**The governing rule: dates come from observers, not publishers.** Every date a
page asserts about itself is attacker-controlled. Under a strict "evidence must
predate the claim" filter, one ``<meta property="article:published_time"
content="2016-…">`` on a hoax page makes every genuine counter-report look
*later* than the hoax, and the evidence set empties. That is the cheapest attack
on the whole system: one meta tag, no infrastructure, no coordination. Hence the
type-level split below — a self-asserted date can lower confidence and can be
displayed, but there is no code path by which it establishes precedence.

**Prior art, stated plainly.** Extracting a publication date from HTML is a
solved engineering problem: ``htmldate`` (Barbaresi, JOSS 2020) walks exactly
these surfaces — meta tags, JSON-LD, ``<time>``, URL slugs, visible text — with
a documented precedence order, and news crawlers have done it for a decade.
CarbonDate (SalahEldeen & Nelson, 2013) estimates a resource's creation date by
triangulating archives, shorteners and backlinks. Memento (RFC 7089) and the
Wayback CDX API are the standard interfaces to archival observation.

**What is different here is not the extraction, it is the epistemics.**
htmldate answers "what date does this page carry?" — that is the *publisher's*
answer, and under an adversary it is the wrong question. This module answers
"what is the earliest time a third party recorded seeing this?", keeps the
publisher's answer beside it as a *claim about itself*, and reports the
disagreement between the two as a forgery signal rather than resolving it into a
single scalar. Three consequences fall out:

*   ``Attestation`` partitions sources into OBSERVED / BOUNDED / SELF_ASSERTED.
    Only OBSERVED enters the minimum. BOUNDED (a domain's registry creation
    date) cannot establish precedence either, but it *can* refute an assertion:
    nothing on a domain registered in 2025 was published in 2016.
*   Internal inconsistency between two self-asserted surfaces (URL slug says
    2026, meta tag says 2016) is scored. It costs nothing, needs no network, and
    catches the single-field edit that is the actual attack.
*   Ambiguous dates are refused, never guessed. ``03/04/2019`` is either 3 April
    or March 4; picking a locale silently moves a date by up to eleven months,
    and this module exists precisely to not do that.

**Temporal displacement** (Axis-2 ``TEMPORALLY_DISPLACED``) is the largest
real-world out-of-context subclass fact-checkers report: authentic media, real
event, wrong year. It is scored here rather than in the media pipeline because
it is a comparison between three dates, only one of which is about pixels. The
decisive form is physical — *a photograph cannot depict an event that had not
yet happened* — so media-first-seen preceding the asserted event date is a
finding. Media merely being old is not: anniversaries, retrospectives and stock
photography are legitimate re-uses, and inferring deceptive intent from age
alone is the fastest way to flag a museum.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from html.parser import HTMLParser

from services.pipeline.contracts.types import EvidenceItem, FrameFlag, Signal, utcnow
from services.pipeline.retrieval.admissibility import BACKDATE_TOLERANCE

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Plausibility bounds. A date outside these is a parse artefact or a forgery;
# either way it must never become the minimum, because the minimum is what the
# admissibility gate compares against and a year-0001 timestamp would make every
# real page look backdated by two millennia.
# --------------------------------------------------------------------------

#: First page served over HTTP. Nothing on the web predates it.
EARLIEST_PLAUSIBLE = datetime(1991, 8, 6, tzinfo=UTC)
#: Clock skew plus timezone slack. Beyond this a "future" date is not a clock
#: problem, it is a fabrication or a mis-parse.
FUTURE_SKEW = timedelta(days=2)
#: Hostile input is unbounded; parsing is not. Truncation loses a tail meta tag
#: at worst, which is a cheaper failure than an unbounded parse.
MAX_HTML_CHARS = 2_000_000

# --------------------------------------------------------------------------
# Displacement tunables. Hypotheses to be fitted on the VERITE/out-of-context
# split, not constants.
# --------------------------------------------------------------------------

#: Below this, a gap is explained by extraction noise: event dates parsed at
#: month granularity land on the 1st, first-seen is an upper bound on capture,
#: and timezones move both.
DISPLACEMENT_TOLERANCE = timedelta(days=7)
#: Beyond this, no combination of extraction noise explains the gap.
DISPLACEMENT_SATURATION = timedelta(days=180)
DISPLACEMENT_FLAG_THRESHOLD = 0.6
#: Age alone is capped strictly below the flag threshold, so recirculation can
#: never raise TEMPORALLY_DISPLACED on its own. It is a prompt to look, not a
#: finding.
RECIRCULATION_CAP = 0.45


# --------------------------------------------------------------------------
# Provenance of a date
# --------------------------------------------------------------------------


class Attestation(str, Enum):
    """Who is speaking — which decides what a date is *allowed* to do.

    This is the load-bearing distinction of the module, and it is an enum rather
    than a boolean because ``BOUNDED`` is neither: a registry creation date is
    external and trustworthy, yet it is a statement about the domain, not an
    observation of the artefact. Folding it into OBSERVED would drag the minimum
    earlier than anyone actually saw the page and silently weaken backdate
    detection.
    """

    #: A third party recorded seeing this artefact. Establishes precedence.
    OBSERVED = "observed"
    #: A third party recorded that it could not have existed earlier. May refute
    #: an assertion; may never establish precedence.
    BOUNDED = "bounded"
    #: The page speaking about itself. Attacker-controlled.
    SELF_ASSERTED = "self_asserted"


class DateSource(str, Enum):
    ARCHIVE_CAPTURE = "archive_capture"
    CRAWL_FIRST_SEEN = "crawl_first_seen"
    CERTIFICATE_TRANSPARENCY = "certificate_transparency"
    REGISTRY_CREATION = "registry_creation"
    JSON_LD = "json_ld"
    META_TAG = "meta_tag"
    URL_SLUG = "url_slug"
    TIME_ELEMENT = "time_element"
    VISIBLE_TEXT = "visible_text"
    HTTP_HEADER = "http_header"


_ATTESTATION: dict[DateSource, Attestation] = {
    DateSource.ARCHIVE_CAPTURE: Attestation.OBSERVED,
    DateSource.CRAWL_FIRST_SEEN: Attestation.OBSERVED,
    DateSource.CERTIFICATE_TRANSPARENCY: Attestation.OBSERVED,
    DateSource.REGISTRY_CREATION: Attestation.BOUNDED,
    DateSource.JSON_LD: Attestation.SELF_ASSERTED,
    DateSource.META_TAG: Attestation.SELF_ASSERTED,
    DateSource.URL_SLUG: Attestation.SELF_ASSERTED,
    DateSource.TIME_ELEMENT: Attestation.SELF_ASSERTED,
    DateSource.VISIBLE_TEXT: Attestation.SELF_ASSERTED,
    DateSource.HTTP_HEADER: Attestation.SELF_ASSERTED,
}

#: Ordering *within* an attestation class only — it decides which date we
#: display and which we contrast, never which one wins precedence. The
#: self-asserted half is ordered by how well the surface tracks the publisher's
#: intended publication date: JSON-LD and meta tags are authored for machines;
#: a URL slug is coarse but expensive to change after the fact (inbound links
#: break); visible text often belongs to a comment or a quoted event rather than
#: the article; ``Last-Modified`` is usually a redeploy or a CDN touch and is a
#: poor proxy for authorship in the *non*-adversarial case, let alone the
#: adversarial one.
_RANK: dict[DateSource, int] = {
    DateSource.ARCHIVE_CAPTURE: 100,
    DateSource.CRAWL_FIRST_SEEN: 90,
    DateSource.CERTIFICATE_TRANSPARENCY: 80,
    DateSource.REGISTRY_CREATION: 70,
    DateSource.JSON_LD: 40,
    DateSource.META_TAG: 35,
    DateSource.URL_SLUG: 30,
    DateSource.TIME_ELEMENT: 25,
    DateSource.VISIBLE_TEXT: 15,
    DateSource.HTTP_HEADER: 10,
}


@dataclass(frozen=True, slots=True)
class DateCandidate:
    """One date, with the receipt for where it came from.

    ``raw`` is retained because a date that later turns out to be wrong is an
    incident to investigate, and "the archive said 2019" is not a reviewable
    statement without the string it was read from.
    """

    value: datetime
    source: DateSource
    raw: str = ""
    #: Parse confidence only — how sure we are the string means this instant.
    #: Deliberately *not* source trust: mixing the two would let a confidently
    #: parsed meta tag out-argue a coarsely parsed archive capture.
    confidence: float = 1.0

    @property
    def attestation(self) -> Attestation:
        return _ATTESTATION[self.source]

    @property
    def rank(self) -> int:
        return _RANK[self.source]

    @property
    def establishes_precedence(self) -> bool:
        """Only an observation may lower the resolved date. The whole point."""
        return self.attestation is Attestation.OBSERVED


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

_MONTHS: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

_NUMERIC_YMD = re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")
_TEXTUAL_DMY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})\b")
_TEXTUAL_MDY = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")
_AMBIGUOUS = re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b")
_SLUG = re.compile(r"/(\d{4})/(\d{1,2})(?:/(\d{1,2}))?(?:[/?#]|$)")

#: A date in body text is usually *about* something ("the 2019 election"), not a
#: publication timestamp. Requiring an explicit publication cue trades recall for
#: precision, which is the right trade: a spurious visible-text date can only
#: create a false backdate accusation, and a false forgery accusation silences
#: real evidence.
_BYLINE_CUE = re.compile(
    r"(?:published|posted|updated|last\s+modified|first\s+published|dated|"
    r"prakashit|प्रकाशित)"
    r"(?:\s+(?:on|at|by))?\s*[:\-]?\s*(.{0,48})",
    re.IGNORECASE,
)


def ensure_utc(value: datetime) -> datetime:
    """Naive datetimes are treated as UTC.

    Comparing a naive and an aware datetime raises, and a raise inside dating
    would propagate out of a stage whose contract is to degrade. Assuming UTC is
    wrong by at most a day, which the backdate tolerance absorbs; raising is
    wrong by an outage.
    """
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def is_plausible(value: datetime, *, now: datetime | None = None) -> bool:
    reference = now or utcnow()
    return EARLIEST_PLAUSIBLE <= value <= reference + FUTURE_SKEW


def _build(year: int, month: int, day: int) -> datetime | None:
    try:
        return datetime(year, month, day, tzinfo=UTC)
    except ValueError:  # 31 February and friends
        return None


def _month_number(name: str) -> int | None:
    return _MONTHS.get(name[:3].lower())


def _parse(raw: str) -> tuple[datetime, float] | None:
    """Return (instant, parse confidence), or None if the string is not a date.

    Confidence degrades with granularity, not with trust: a date with no
    time-of-day is only known to within a day, and a date with no timezone to
    within a further day. Both are absorbed by the backdate tolerance; recording
    them keeps that fact visible instead of implied.
    """
    text = raw.strip()
    if not text:
        return None

    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        pass
    else:
        aware = parsed.tzinfo is not None
        has_time = any(sep in text for sep in ("T", " ")) and ":" in text
        return ensure_utc(parsed), 1.0 if (aware and has_time) else 0.9

    m = _NUMERIC_YMD.search(text)
    if m:
        built = _build(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if built is not None:
            return built, 0.9

    for pattern, order in ((_TEXTUAL_DMY, "dmy"), (_TEXTUAL_MDY, "mdy")):
        for match in pattern.finditer(text):
            name = match.group(2) if order == "dmy" else match.group(1)
            number = match.group(1) if order == "dmy" else match.group(2)
            month = _month_number(name)
            if month is None:
                continue
            built = _build(int(match.group(3)), month, int(number))
            if built is not None:
                return built, 0.85

    # Purely numeric day/month order is locale-dependent and unrecoverable from
    # the string alone. Accept it only when one field is out of month range and
    # the reading is therefore forced; otherwise refuse. Guessing here moves a
    # date by up to eleven months, silently.
    m = _AMBIGUOUS.search(text)
    if m:
        a, b, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if a > 12 and b <= 12:
            built = _build(year, b, a)
        elif b > 12 and a <= 12:
            built = _build(year, a, b)
        else:
            built = None
        if built is not None:
            return built, 0.7

    return None


def parse_date(raw: str) -> datetime | None:
    """Tolerant date parse, UTC-normalised, ambiguity refused."""
    result = _parse(raw)
    return result[0] if result else None


def make_candidate(
    raw: str, source: DateSource, *, now: datetime | None = None
) -> DateCandidate | None:
    """Parse and admit a candidate, or drop it. Never raises."""
    result = _parse(raw)
    if result is None:
        return None
    value, confidence = result
    if not is_plausible(value, now=now):
        return None
    return DateCandidate(value=value, source=source, raw=raw.strip()[:120], confidence=confidence)


def observation(
    value: datetime, source: DateSource = DateSource.ARCHIVE_CAPTURE, *, raw: str = ""
) -> DateCandidate:
    """Wrap an already-parsed external observation (an oracle's Signal value)."""
    return DateCandidate(value=ensure_utc(value), source=source, raw=raw)


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

#: Publication-date surfaces seen in the wild. Modified/updated keys are
#: deliberately absent: they legitimately diverge from publication by years, so
#: they would poison the internal-consistency check while adding nothing to
#: precedence (a later date can never make evidence inadmissible).
_META_KEYS: frozenset[str] = frozenset(
    {
        "article:published_time",
        "og:published_time",
        "og:article:published_time",
        "datepublished",
        "date",
        "pubdate",
        "publish-date",
        "publication_date",
        "dc.date",
        "dc.date.issued",
        "dcterms.created",
        "dcterms.date",
        "citation_publication_date",
        "citation_date",
        "parsely-pub-date",
        "sailthru.date",
        "timestamp",
    }
)

_JSON_LD_KEYS: frozenset[str] = frozenset({"datepublished", "datecreated", "uploaddate"})
#: Nested @graph documents are normal; unbounded recursion on attacker-supplied
#: JSON is not.
_MAX_JSON_DEPTH = 8


class _Scraper(HTMLParser):
    """Stdlib-only surface collector.

    ``html.parser`` rather than a regex sweep or an added dependency: it is
    lenient by construction (no strict mode since 3.5), it keeps script and
    style content out of the visible-text stream — which matters, because a
    JSON-LD blob swept up as visible text yields a date with a wildly wrong
    provenance label — and it adds nothing to the install.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.metas: list[tuple[str, str]] = []
        self.times: list[str] = []
        self.json_ld: list[str] = []
        self.text: list[str] = []
        self._in_json_ld = False
        self._in_time = False
        self._suppressed = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta":
            key = (
                attributes.get("property")
                or attributes.get("name")
                or attributes.get("itemprop")
                or ""
            ).strip().lower()
            content = attributes.get("content", "").strip()
            if key and content:
                self.metas.append((key, content))
        elif tag == "time":
            self._in_time = True
            stamp = attributes.get("datetime", "").strip()
            if stamp:
                self.times.append(stamp)
        elif tag == "script":
            self._in_json_ld = "ld+json" in attributes.get("type", "").lower()
            self._suppressed += 1
        elif tag in {"style", "noscript", "template"}:
            self._suppressed += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_json_ld = False
            self._suppressed = max(0, self._suppressed - 1)
        elif tag in {"style", "noscript", "template"}:
            self._suppressed = max(0, self._suppressed - 1)
        elif tag == "time":
            self._in_time = False

    def handle_data(self, data: str) -> None:
        if self._in_json_ld:
            self.json_ld.append(data)
            return
        if self._suppressed:
            return
        stripped = data.strip()
        if not stripped:
            return
        if self._in_time:
            self.times.append(stripped)
        self.text.append(stripped)


def _walk_json(node: object, depth: int = 0) -> Iterable[str]:
    if depth > _MAX_JSON_DEPTH:
        return
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and key.lower() in _JSON_LD_KEYS and isinstance(value, str):
                yield value
            else:
                yield from _walk_json(value, depth + 1)
    elif isinstance(node, list):
        for element in node:
            yield from _walk_json(element, depth + 1)


def extract_date_candidates(
    document: str, *, url: str = "", now: datetime | None = None
) -> list[DateCandidate]:
    """Every date the artefact asserts about itself, with its surface labelled.

    Accepts HTML or plain text — a document with no tags simply yields the
    visible-text path, which is what a forwarded message body is.

    Note what this function does *not* return: an answer. It returns claims the
    publisher makes about itself, each tagged SELF_ASSERTED, for
    ``resolve_claim_date`` to weigh against external observation. Callers that
    want "the date of this page" and stop here have reintroduced the attack.
    """
    scraper = _Scraper()
    try:
        scraper.feed(document[:MAX_HTML_CHARS])
        scraper.close()
    except Exception as exc:  # malformed markup must degrade, not raise
        log.debug("html scrape aborted: %s", exc)

    candidates: list[DateCandidate] = []

    for key, content in scraper.metas:
        if key in _META_KEYS:
            found = make_candidate(content, DateSource.META_TAG, now=now)
            if found:
                candidates.append(found)

    for blob in scraper.json_ld:
        try:
            parsed = json.loads(blob)
        except (ValueError, RecursionError):
            continue
        for raw in _walk_json(parsed):
            found = make_candidate(raw, DateSource.JSON_LD, now=now)
            if found:
                candidates.append(found)

    for stamp in scraper.times:
        found = make_candidate(stamp, DateSource.TIME_ELEMENT, now=now)
        if found:
            candidates.append(found)

    slug = _SLUG.search(url)
    if slug:
        year, month, day = slug.group(1), slug.group(2), slug.group(3)
        built = _build(int(year), int(month), int(day or 1))
        if built is not None and is_plausible(built, now=now):
            candidates.append(
                DateCandidate(
                    value=built,
                    source=DateSource.URL_SLUG,
                    raw=slug.group(0),
                    # Month-granular slugs are pinned to the 1st: earlier than
                    # the truth, which biases towards *not* crying forgery.
                    confidence=0.9 if day else 0.6,
                )
            )

    body = " ".join(scraper.text)[:20_000]
    for match in _BYLINE_CUE.finditer(body):
        found = make_candidate(match.group(1), DateSource.VISIBLE_TEXT, now=now)
        if found:
            candidates.append(found)

    return _dedupe(candidates)


def _dedupe(candidates: Iterable[DateCandidate]) -> list[DateCandidate]:
    seen: dict[tuple[DateSource, datetime], DateCandidate] = {}
    for candidate in candidates:
        key = (candidate.source, candidate.value)
        current = seen.get(key)
        if current is None or candidate.confidence > current.confidence:
            seen[key] = candidate
    return sorted(seen.values(), key=lambda c: (-c.rank, c.value))


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DateResolution:
    """What we will defend, what the page claims, and how far apart they are.

    ``resolved`` and ``asserted`` are separate fields rather than a merged
    "best date" because merging them is the bug. Downstream code that wants a
    date it can act on reads ``resolved``; code that wants to *show* the user
    what the page says reads ``asserted``; nothing reads a blend of the two.
    """

    resolved: datetime | None = None
    source: DateSource | None = None
    asserted: datetime | None = None
    #: Earliest instant the artefact could possibly exist (e.g. domain
    #: registration). Refutes an assertion; never establishes precedence.
    floor: datetime | None = None
    backdated: bool = False
    backdate_margin: timedelta | None = None
    #: Two self-asserted surfaces disagree by more than the tolerance. Costs no
    #: network and catches the single-field edit, which is the actual attack.
    self_inconsistent: bool = False
    confidence: float = 0.0
    reason: str = "no_candidates"
    observations: tuple[DateCandidate, ...] = ()

    @property
    def attested(self) -> bool:
        return self.resolved is not None


def resolve_claim_date(
    candidates: Sequence[DateCandidate],
    *,
    tolerance: timedelta = BACKDATE_TOLERANCE,
) -> DateResolution:
    """Minimum over externally attested observations. Nothing else may lower it.

    Returning ``resolved=None`` when only self-asserted candidates exist is the
    entire contract. It is tempting to fall back to the meta tag "so we have
    something" — that fallback *is* the attack surface, and the caller's correct
    response to None is to treat the item as undated (see
    ``AdmissibilityConfig.require_attested_date``), not to substitute the
    publisher's word.

    ``tolerance`` is imported from the admissibility gate rather than redeclared:
    a second constant would mean the flag we raise and the exclusion we apply
    could disagree, and that divergence is invisible until it matters.
    """
    if not candidates:
        return DateResolution()

    observed = [c for c in candidates if c.attestation is Attestation.OBSERVED]
    bounded = [c for c in candidates if c.attestation is Attestation.BOUNDED]
    asserted_all = [c for c in candidates if c.attestation is Attestation.SELF_ASSERTED]

    earliest = min(observed, key=lambda c: c.value) if observed else None
    floor = max(bounded, key=lambda c: c.value).value if bounded else None
    # The *earliest* self-assertion is the one that matters: it is the one that
    # would push genuine reporting out of the evidence set.
    # A date-only <time> is less precise than a timestamp for the same day.
    # Retain the earliest day, then the best parsed surface within that day.
    asserted = min(asserted_all, key=lambda c: (c.value.date(), -c.confidence, -c.rank, c.value)).value if asserted_all else None

    inconsistent = False
    if len(asserted_all) > 1:
        span = max(c.value for c in asserted_all) - min(c.value for c in asserted_all)
        inconsistent = span > tolerance

    backdated = False
    margin: timedelta | None = None
    if asserted is not None:
        if earliest is not None and asserted < earliest.value - tolerance:
            backdated, margin = True, earliest.value - asserted
        elif floor is not None and asserted < floor - tolerance:
            # No capture needed: the artefact's host did not exist yet.
            backdated, margin = True, floor - asserted

    confidence = _resolution_confidence(
        observed=observed,
        earliest=earliest,
        asserted=asserted,
        tolerance=tolerance,
        backdated=backdated,
        inconsistent=inconsistent,
    )

    if earliest is None:
        reason = "self_asserted_only" if asserted_all else "no_attested_observation"
    else:
        reason = "attested_backdate_suspected" if backdated else "attested"

    return DateResolution(
        resolved=earliest.value if earliest else None,
        source=earliest.source if earliest else None,
        asserted=asserted,
        floor=floor,
        backdated=backdated,
        backdate_margin=margin,
        self_inconsistent=inconsistent,
        confidence=confidence,
        reason=reason,
        observations=tuple(sorted(observed, key=lambda c: c.value)),
    )


def _resolution_confidence(
    *,
    observed: list[DateCandidate],
    earliest: DateCandidate | None,
    asserted: datetime | None,
    tolerance: timedelta,
    backdated: bool,
    inconsistent: bool,
) -> float:
    """Every weight here is a hypothesis; the *shape* is the claim.

    Zero without an observation is not a tunable — an unattested date carries no
    confidence at all, however many meta tags agree with each other.
    """
    if earliest is None:
        return 0.0
    score = 0.6 * earliest.confidence
    if len({c.source for c in observed}) >= 2:
        # Two independent archives agreeing is worth more than one archive
        # twice, which is the same dependence correction the rest of the system
        # applies to evidence.
        score += 0.2
    if asserted is not None and abs(asserted - earliest.value) <= tolerance:
        score += 0.1  # the page corroborates the observers
    if backdated:
        score -= 0.25
    if inconsistent:
        score -= 0.15
    return round(max(0.0, min(1.0, score)), 4)


def apply_resolution(item: EvidenceItem, resolution: DateResolution) -> bool:
    """Write the defensible dates onto an evidence item; report backdating.

    Deliberately does *not* touch ``source_tier`` or ``admissible``. The
    admissibility gate already owns those transitions, and two owners for one
    field is how a demotion gets applied twice or not at all.
    """
    if resolution.resolved is not None:
        item.attested_first_seen = resolution.resolved
    if resolution.asserted is not None and item.asserted_date is None:
        item.asserted_date = resolution.asserted
    return resolution.backdated


# --------------------------------------------------------------------------
# Temporal displacement (Axis-2)
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TemporalContext:
    """The three clocks that have to be compared.

    ``event_date`` is what the presentation asserts *happened*, and it is the
    caller's job to fill it — including filling it with the claim date when the
    caption asserts a current event. This module will not infer contemporaneity
    from silence.
    """

    media_first_seen: Signal[datetime] = field(
        default_factory=lambda: Signal.unavailable("not_run")
    )
    event_date: datetime | None = None
    claim_date: datetime | None = None


@dataclass(frozen=True, slots=True)
class DisplacementReport:
    """No ``score`` shortcut property, on purpose.

    A ``score`` that reads 0.0 when the signal is unavailable is precisely the
    conflation ``SignalStatus`` exists to prevent: it turns "we could not date
    the image" into "the image is contemporaneous". Callers must inspect
    ``signal.status``.
    """

    signal: Signal[float] = field(default_factory=lambda: Signal.unavailable("not_run"))
    flag: FrameFlag | None = None
    gap: timedelta | None = None
    kind: str = "unknown"
    reason: str = "not_run"


def _ramp(gap: timedelta, tolerance: timedelta, saturation: timedelta) -> float:
    if gap <= tolerance:
        return 0.0
    span = (saturation - tolerance).total_seconds()
    if span <= 0:
        return 1.0
    return min(1.0, (gap - tolerance).total_seconds() / span)


def score_displacement(
    context: TemporalContext,
    *,
    tolerance: timedelta = DISPLACEMENT_TOLERANCE,
    saturation: timedelta = DISPLACEMENT_SATURATION,
    threshold: float = DISPLACEMENT_FLAG_THRESHOLD,
) -> DisplacementReport:
    """Score media/claim/event date separation; raise TEMPORALLY_DISPLACED or not.

    Two cases, deliberately asymmetric:

    *   **Media predates the asserted event.** A photograph cannot depict
        something that had not happened. Since attested first-seen is an *upper*
        bound on capture time, the inference only gets stronger. This flags.
    *   **Media merely predates the claim.** Old media reposted. Extremely
        common and usually innocent, so it is capped below the flag threshold
        and can never raise the flag alone.

    A media date that is missing or failed returns ``Signal.unavailable``, never
    a zero score. An undated image is not a contemporaneous image.
    """
    media = context.media_first_seen
    if media.degraded:
        return DisplacementReport(
            signal=Signal.unavailable(media.reason_code or "media_date_unavailable"),
            reason="media_date_unavailable",
        )
    if media.value is None:
        # Genuinely absent rather than failed — but still no measurement. The
        # honest output is "unknown", not "not displaced".
        return DisplacementReport(
            signal=Signal.unavailable("media_date_unattested"),
            reason="media_date_unattested",
        )

    first_seen = ensure_utc(media.value)

    if context.event_date is not None:
        gap = ensure_utc(context.event_date) - first_seen
        if gap > tolerance:
            score = _ramp(gap, tolerance, saturation)
            return DisplacementReport(
                signal=Signal.present(round(score, 4)),
                flag=FrameFlag.TEMPORALLY_DISPLACED if score >= threshold else None,
                gap=gap,
                kind="media_predates_event",
                reason="media_predates_asserted_event",
            )
        return DisplacementReport(
            signal=Signal.present(0.0),
            gap=gap,
            kind="consistent",
            reason="media_not_older_than_event",
        )

    if context.claim_date is not None:
        gap = ensure_utc(context.claim_date) - first_seen
        if gap > tolerance:
            score = min(RECIRCULATION_CAP, _ramp(gap, tolerance, saturation))
            return DisplacementReport(
                signal=Signal.present(round(score, 4)),
                gap=gap,
                kind="recirculated",
                reason="old_media_no_asserted_event_date",
            )
        return DisplacementReport(
            signal=Signal.present(0.0),
            gap=gap,
            kind="consistent",
            reason="media_contemporaneous_with_claim",
        )

    # Nothing asserts a time, so nothing is displaced. Genuinely absent and the
    # absence is informative, unlike the failure cases above.
    return DisplacementReport(
        signal=Signal.absent_informative("no_reference_date"),
        kind="no_reference",
        reason="no_event_or_claim_date",
    )
