"""Source profiles — the largest value judgement in the system, made inspectable.

Every retrieval-based verifier carries a "source reliability" term. Almost none
of them say what it *is*. In the posterior it appears as a free parameter with
no definition, no provenance, no scope of validity and no governance: a number
somebody typed. That number decides whose reporting counts, which makes it the
most consequential and least accountable object in the pipeline.

**Prior art, stated plainly.** Domain credibility scoring is a mature area with
a well-documented failure record. NewsGuard publishes nine weighted criteria and
a 0-100 score; the Global Disinformation Index rates "risk"; MBFC and Iffy.news
publish crowd- and editor-assigned labels; academic work (Lin et al. 2023 on
inter-rater agreement across six such lists) finds these lists disagree
substantially with each other, and the ACM FAccT literature on the same lists
finds their coverage is heavily Anglophone. The Journalism Trust Initiative
(RSF, CEN Workshop Agreement 17493) went the other way and published *indicators*
rather than a score, precisely because a scalar hides the disagreement.

**What this module does differently.** Three things, each traceable to a
specific way a scalar fails:

  * **No scalar in the API.** ``SourceProfile`` reports four separately-assessed
    dimensions — corrections record, ownership/state control, institutional
    interest in *this* claim, and local professional recognition. They are
    mapped to :class:`SourceTier` for the aggregator, which is deliberately
    coarse, and never collapsed into a number anywhere a human reads. A reader
    who disagrees with the tier can see which dimension produced it.
  * **Locale is part of the key, not metadata.** A rating asserted for the US
    news market is not evidence about a Bengali-language outlet in West Bengal,
    and silently applying it is how a credibility list becomes a mechanism for
    demoting the regional-language press. Entries declare the locales they are
    valid for; a lookup outside that scope returns UNKNOWN with the scope
    stated, never the out-of-scope rating.
  * **Interest is claim-relative.** A newspaper owned by the conglomerate named
    in the claim is not an independent observer of it, however good its
    corrections record. That fact cannot live in a static per-domain score,
    because it is a property of the (source, claim) pair.

**Keys are (registrable domain, path-prefix class).** A domain is not a
publisher. ``reddit.com/r/india``, ``medium.com/@someone`` and
``timesofindia.com/readersblog/`` carry the host's chrome and none of its
editorial process, and a UGC path inheriting its host's tier is the single
easiest way to launder an anonymous post into "established outlet". Non-editorial
surfaces therefore default to UNKNOWN and inherit nothing — not even downward.
Inheriting a low tier is the same category error in the other direction: a
credentialed expert posting on a low-trust host is not thereby low-trust.

**Governance is structural.** An entry without a named asserter, an assertion
date and a declared locale scope is rejected at load. Past its review date it
stops conferring credit. An unaccountable rating is not loaded at all, rather
than loaded and trusted.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from services.pipeline.contracts.types import EvidenceItem, SourceTier

#: Bump the major version for any change that alters what an existing field
#: *means*. The loader refuses unknown majors rather than guessing, because a
#: silently reinterpreted field flips ratings without anyone noticing.
SCHEMA_ID = "source-registry"
SCHEMA_VERSION = 1


# --------------------------------------------------------------------------
# Registrable domain
# --------------------------------------------------------------------------

#: Multi-label public suffixes. A naive "last two labels" rule reads
#: ``timesofindia.co.in`` as ``co.in`` and merges every Indian commercial site
#: into one profile — which then applies one outlet's rating to all of them.
#: This is a curated subset of the Mozilla PSL covering the markets we operate
#: in; the full list is a dependency we do not want on the import path, and an
#: unlisted suffix degrades to the conservative two-label answer rather than
#: failing.
_MULTI_LABEL_SUFFIXES: frozenset[str] = frozenset(
    {
        # India — the primary market, and the one a two-label rule breaks worst.
        "co.in", "net.in", "org.in", "gen.in", "firm.in", "ind.in", "gov.in",
        "nic.in", "ac.in", "edu.in", "res.in", "mil.in",
        # United Kingdom
        "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "net.uk", "ltd.uk",
        "plc.uk", "sch.uk", "nhs.uk", "police.uk",
        # South and Southeast Asia
        "com.pk", "gov.pk", "org.pk", "com.bd", "gov.bd", "com.np", "gov.np",
        "com.lk", "gov.lk", "com.sg", "gov.sg", "com.my", "gov.my",
        "com.ph", "gov.ph", "co.id", "or.id", "go.id", "ac.id",
        # Elsewhere, common enough to matter for wire copy
        "com.au", "net.au", "org.au", "gov.au", "edu.au", "co.nz", "govt.nz",
        "co.za", "gov.za", "co.ke", "com.ng", "com.eg", "com.sa", "com.tr",
        "com.br", "gov.br", "com.mx", "com.ar", "com.cn", "gov.cn", "co.jp",
        "or.jp", "ne.jp", "ac.jp", "go.jp", "co.kr", "or.kr", "go.kr",
        "com.hk", "gov.hk", "com.tw", "gov.tw", "com.ua", "com.ru",
    }
)

#: Private registries: hosts where each *subdomain* is a different publisher.
#: Treating ``blogspot.com`` as the registrable domain is the UGC-inheritance
#: bug moved up a level — one profile covering millions of unrelated authors.
_PRIVATE_REGISTRY_LABELS: frozenset[str] = frozenset(
    {
        "blogspot", "wordpress", "tumblr", "livejournal", "wixsite", "weebly",
        "squarespace", "github", "gitlab", "neocities", "substack", "ghost",
        "netlify", "vercel", "herokuapp", "pages", "webnode", "blogspot-com",
    }
)

_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


def _host_of(value: str) -> str:
    """Extract a bare hostname from a URL, a host:port, or a bare host."""
    from urllib.parse import urlsplit

    raw = value.strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw if "://" in raw else f"//{raw}")
        host = parts.hostname or ""
    except ValueError:
        return ""
    return host.lower().rstrip(".")


def _is_ip_literal(host: str) -> bool:
    return ":" in host or bool(_IPV4_RE.match(host))


def public_suffix_labels(host: str) -> int:
    """How many trailing labels form the public suffix."""
    labels = host.split(".")
    for n in (3, 2):
        if len(labels) > n and ".".join(labels[-n:]) in _MULTI_LABEL_SUFFIXES:
            return n
    return 1


def registrable_domain(value: str) -> str:
    """Registrable domain (eTLD+1) for a URL or host, with private registries split.

    Returns ``""`` for input we cannot parse. Callers treat that as UNKNOWN;
    it must never raise, because this sits on the path of every retrieved item
    and a malformed URL from a search backend is routine, not exceptional.
    """
    host = _host_of(value)
    if not host or _is_ip_literal(host):
        return host
    labels = host.split(".")
    k = public_suffix_labels(host)
    base = len(labels) - k - 1
    if base < 0:
        return host
    # ``author.github.io`` / ``someone.blogspot.co.in``: the label above the
    # public suffix is a hosting provider, so the publisher is one label deeper.
    if base > 0 and labels[base] in _PRIVATE_REGISTRY_LABELS:
        base -= 1
    return ".".join(labels[base:])


def is_shared_hosting(value: str) -> bool:
    """True when the publisher is a tenant of a platform rather than the host.

    Used to force a UGC path class even for a bare ``/`` path: on
    ``someone.wordpress.com`` there is no editorial surface to be at.
    """
    host = _host_of(value)
    if not host or _is_ip_literal(host):
        return False
    labels = host.split(".")
    k = public_suffix_labels(host)
    base = len(labels) - k - 1
    return base > 0 and labels[base] in _PRIVATE_REGISTRY_LABELS


# --------------------------------------------------------------------------
# Path-prefix class
# --------------------------------------------------------------------------


class PathClass(str, Enum):
    """Which editorial process, if any, produced content at this path.

    Coarse on purpose. The distinction that carries weight is EDITORIAL versus
    everything else; the finer labels exist so an explanation can say *why* a
    reputable domain contributed nothing.
    """

    EDITORIAL = "editorial"
    #: Author is a platform user, not the publisher: /user/, /r/, /@handle.
    USER_GENERATED = "user_generated"
    #: Reader comments and replies. UGC, but worth naming separately because
    #: retrieval snippets from comment sections read exactly like reporting.
    COMMENT = "comment"
    #: Advertorial, branded content, syndicated press releases. Carries the
    #: outlet's typography and none of its verification.
    SPONSORED = "sponsored"


_COMMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/(?:comment|comments|reply|replies|disqus)(?:/|$)"),
    re.compile(r"^#comment"),
)

_UGC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^/u(?:sers?)?/"),
    re.compile(r"^/r/"),
    re.compile(r"/@[^/]+"),
    re.compile(r"^/~[^/]+"),
    re.compile(r"^/wiki/user:"),
    re.compile(r"/(?:profile|profiles|member|members|people|community|communities)/"),
    re.compile(r"/(?:forum|forums|thread|threads|discussion|discussions|board|boards)/"),
    # Reader-blog surfaces on mainstream Indian outlets, which are the exact
    # case that motivated path-class keying.
    re.compile(r"/(?:readersblog|reader-blog|myblog|user-blog|blogs)/"),
)

_SPONSORED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/(?:sponsored|sponsor|partner|partnered|branded|brandpost|brand-post)/"),
    re.compile(r"/(?:advertorial|promoted|paid-content|paidpost)/"),
    re.compile(r"/(?:press-?release|pressreleases|prnewswire|businesswire|newsvoir)/"),
)


def classify_path(url: str) -> PathClass:
    """Classify the path-prefix of a URL. Never raises."""
    from urllib.parse import urlsplit

    if is_shared_hosting(url):
        return PathClass.USER_GENERATED
    try:
        parts = urlsplit(url if "://" in url else f"//{url}")
    except ValueError:
        return PathClass.EDITORIAL
    path = (parts.path or "/").lower()
    fragment = f"#{parts.fragment.lower()}" if parts.fragment else ""
    if any(p.search(path) for p in _COMMENT_PATTERNS) or any(
        p.search(fragment) for p in _COMMENT_PATTERNS
    ):
        return PathClass.COMMENT
    if any(p.search(path) for p in _UGC_PATTERNS):
        return PathClass.USER_GENERATED
    if any(p.search(path) for p in _SPONSORED_PATTERNS):
        return PathClass.SPONSORED
    return PathClass.EDITORIAL


# --------------------------------------------------------------------------
# The four dimensions
# --------------------------------------------------------------------------


class CorrectionsRecord(str, Enum):
    """Does the outlet publish and log its own errors?

    The one dimension with a behavioural, checkable definition, and the reason
    ``SourceTier.ESTABLISHED`` is documented as "named byline, corrections
    record" rather than "well known". NOT_ASSESSED is kept distinct from
    NONE_FOUND for the same reason ``SignalStatus`` splits its two absences: a
    dimension we never looked at must not read as a finding.
    """

    LOGGED_AND_PUBLIC = "logged_and_public"
    POLICY_ONLY = "policy_only"
    NONE_FOUND = "none_found"
    NOT_ASSESSED = "not_assessed"


class Ownership(str, Enum):
    """Who controls editorial output.

    STATE_CONTROLLED and PUBLICLY_FUNDED_INDEPENDENT are separated because
    collapsing them is the error that scores a publicly-funded broadcaster with
    statutory editorial independence identically to a ministry's own outlet.
    UNDISCLOSED is a finding, not a gap: an outlet whose ownership cannot be
    established has failed a check that most outlets pass trivially.
    """

    INDEPENDENT = "independent"
    PUBLICLY_FUNDED_INDEPENDENT = "publicly_funded_independent"
    STATE_CONTROLLED = "state_controlled"
    PARTY_OR_CANDIDATE = "party_or_candidate"
    UNDISCLOSED = "undisclosed"
    NOT_ASSESSED = "not_assessed"


class InstitutionalInterest(str, Enum):
    """The source's stake in *this* claim.

    Claim-relative, so it cannot be precomputed into a per-domain score — which
    is exactly why static credibility lists cannot express it. NAMED_PARTY is
    not a demerit: a company's own filing is the primary record of what the
    company said. It is a statement that the item is a self-report and must not
    be counted as independent corroboration of itself.
    """

    NONE_DETECTED = "none_detected"
    NAMED_PARTY = "named_party"
    AFFILIATED = "affiliated"
    NOT_ASSESSED = "not_assessed"


@dataclass(frozen=True, slots=True)
class Accreditation:
    """Local professional recognition, scoped and dated.

    IFCN and EFCSN signatory status is a real, revocable, externally verifiable
    fact with an expiry — unlike a reputation score. It is stored with the
    accrediting body's own locale so that recognition by a national press
    council is not read as a global credential.
    """

    body: str
    locale: str = "*"
    verified_on: date | None = None
    expires_on: date | None = None

    def active_on(self, when: date) -> bool:
        if self.verified_on is not None and when < self.verified_on:
            return False
        return self.expires_on is None or when <= self.expires_on


# --------------------------------------------------------------------------
# Locale scoping
# --------------------------------------------------------------------------

_LOCALE_COLON_RE = re.compile(r"^([A-Za-z]{2}|\*)(?::([A-Za-z]{2,3}))?$")
_LOCALE_BCP47_RE = re.compile(r"^([A-Za-z]{2,3})-([A-Za-z]{2})$")


@dataclass(frozen=True, slots=True)
class Locale:
    """Scope of validity for an assessment.

    Accepted spellings: ``IN``, ``IN:bn``, the BCP47 ``bn-IN``, and ``*`` for
    assessments that are genuinely global (IFCN signatory status is; "trustworthy
    outlet" never is).
    """

    region: str = "*"
    language: str | None = None

    @classmethod
    def parse(cls, value: str | Locale) -> Locale:
        if isinstance(value, Locale):
            return value
        raw = str(value).strip()
        if not raw:
            return cls("*", None)
        m = _LOCALE_BCP47_RE.match(raw)
        if m:
            return cls(m.group(2).upper(), m.group(1).lower())
        m = _LOCALE_COLON_RE.match(raw)
        if m:
            lang = m.group(2)
            return cls(m.group(1).upper(), lang.lower() if lang else None)
        raise ValueError(f"unparsable locale {value!r}")

    def covers(self, query: Locale) -> bool:
        """Does an assessment scoped to ``self`` apply to a lookup for ``query``?

        Asymmetric and deliberately strict in both directions. A ``*`` *query*
        does not match a region-scoped entry: "I did not say which market" is
        not a licence to use any market's rating. A language-scoped entry does
        not match a language-unspecified query for the same reason — an
        assessment valid for an outlet's Hindi desk says nothing about output we
        have not identified the language of.
        """
        if self.region != "*" and self.region != query.region:
            return False
        if self.language is None:
            return True
        return self.language == query.language

    def __str__(self) -> str:
        return self.region if self.language is None else f"{self.region}:{self.language}"


ANY_LOCALE = Locale("*", None)


# --------------------------------------------------------------------------
# Registry entries
# --------------------------------------------------------------------------


class SourceKind(str, Enum):
    OFFICIAL_RECORD = "official_record"  # court, gazette, registry, the entity itself
    NEWS_OUTLET = "news_outlet"
    FACT_CHECKER = "fact_checker"
    AGGREGATOR = "aggregator"
    PLATFORM = "platform"
    UNSPECIFIED = "unspecified"


@dataclass(frozen=True, slots=True)
class Provenance:
    """Who made this assessment, when, and when it expires.

    Required. The review found source reliability had "no provenance or
    governance anywhere"; making these fields mandatory at load is the fix that
    cannot be forgotten, because an entry without them does not load.
    """

    asserted_by: str
    asserted_on: date
    review_due: date | None = None
    evidence_url: str = ""

    def stale_on(self, when: date) -> bool:
        return self.review_due is not None and when > self.review_due


@dataclass(frozen=True, slots=True)
class RegistryEntry:
    domain: str
    path_class: PathClass = PathClass.EDITORIAL
    locales: tuple[Locale, ...] = ()
    kind: SourceKind = SourceKind.UNSPECIFIED
    corrections: CorrectionsRecord = CorrectionsRecord.NOT_ASSESSED
    ownership: Ownership = Ownership.NOT_ASSESSED
    accreditations: tuple[Accreditation, ...] = ()
    #: Owners, parent groups, funders, controlling party. Matched against claim
    #: entities to derive InstitutionalInterest.
    affiliations: frozenset[str] = frozenset()
    #: Names the outlet is known by, for detecting that it is itself the subject.
    self_names: frozenset[str] = frozenset()
    provenance: Provenance | None = None
    notes: str = ""

    def applies_to(self, locale: Locale) -> bool:
        return any(scope.covers(locale) for scope in self.locales)


# --------------------------------------------------------------------------
# Profile
# --------------------------------------------------------------------------

_WORD_RE = re.compile(r"\w+", re.UNICODE)
#: Below this, a normalised name is too short for containment matching to mean
#: anything — "ani" is a wire agency and also a substring of half the lexicon.
_MIN_MATCH_LEN = 4


def _norm_name(value: str) -> str:
    return " ".join(_WORD_RE.findall(value.lower()))


def _names_match(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) < _MIN_MATCH_LEN or len(b) < _MIN_MATCH_LEN:
        return False
    return f" {a} " in f" {b} " or f" {b} " in f" {a} "


@dataclass(frozen=True, slots=True)
class SourceProfile:
    """Four dimensions, reported separately, plus a coarse tier for aggregation.

    There is no ``score`` field and :meth:`to_public_dict` emits no number. That
    is the whole point: a caller that wants "how reliable is this, 0-1" must
    instead say which dimension it is acting on, and a reader who disagrees can
    see which one produced the tier.
    """

    domain: str
    path_class: PathClass
    locale: Locale
    as_of: date
    kind: SourceKind = SourceKind.UNSPECIFIED
    corrections: CorrectionsRecord = CorrectionsRecord.NOT_ASSESSED
    ownership: Ownership = Ownership.NOT_ASSESSED
    interest: InstitutionalInterest = InstitutionalInterest.NOT_ASSESSED
    accreditations: tuple[Accreditation, ...] = ()
    provenance: Provenance | None = None
    matched_entry: bool = False
    notes: tuple[str, ...] = ()

    # -- derived ----------------------------------------------------------

    def active_accreditations(self) -> tuple[Accreditation, ...]:
        return tuple(a for a in self.accreditations if a.active_on(self.as_of))

    def _assess(self) -> tuple[SourceTier, tuple[str, ...]]:
        """Map four dimensions onto the aggregator's four-valued tier.

        Ordered, and every branch names the failure it prevents. Tier bounds how
        much *independent mass* an item may contribute (see independence.mass);
        it never decides a verdict, which is why a coarse mapping is adequate and
        a fine-grained score would be false precision.
        """
        if not self.matched_entry:
            if self.path_class is not PathClass.EDITORIAL:
                # The default, and the one that matters: no entry was consulted
                # for the host, so there is nothing to inherit even by accident.
                return SourceTier.UNKNOWN, (
                    f"non_editorial_surface:{self.path_class.value}",
                    "ugc_does_not_inherit_host_tier",
                )
            return SourceTier.UNKNOWN, ("no_applicable_registry_entry",)

        stale = self.provenance is not None and self.provenance.stale_on(self.as_of)
        interested = self.interest in (
            InstitutionalInterest.NAMED_PARTY,
            InstitutionalInterest.AFFILIATED,
        )
        controlled = self.ownership in (Ownership.STATE_CONTROLLED, Ownership.PARTY_OR_CANDIDATE)

        # State or party control *plus* a stake in this claim. Not "state media
        # is false" — state media reporting a cricket score is fine. This is the
        # conjunction where the outlet is an instrument of a party to the claim.
        if controlled and interested:
            return SourceTier.LOW_TRUST, (
                f"{self.ownership.value}_with_interest_in_claim",
                "not_an_independent_observer",
            )

        # Undisclosed ownership and no corrections record together are the
        # content-farm shape. Either alone is common among legitimate small and
        # regional outlets, so neither alone is enough.
        if (
            self.ownership is Ownership.UNDISCLOSED
            and self.corrections is CorrectionsRecord.NONE_FOUND
        ):
            return SourceTier.LOW_TRUST, ("undisclosed_ownership_and_no_corrections_record",)

        why: list[str] = []
        if self.path_class is not PathClass.EDITORIAL:
            # Reached only when a registry entry names this surface directly — a
            # verified official handle, a moderated community. That is an
            # assertion with an asserter and a review date, not inheritance.
            why.append(f"directly_profiled_surface:{self.path_class.value}")
        if self.interest is InstitutionalInterest.NAMED_PARTY:
            tier = SourceTier.PRIMARY
            why.append("subject_of_claim_is_primary_record_not_corroboration")
        elif self.kind is SourceKind.OFFICIAL_RECORD:
            tier = SourceTier.PRIMARY
            why.append("official_record")
        elif self.interest is InstitutionalInterest.AFFILIATED:
            # The sharp one. A logged corrections record does not make an outlet
            # an independent observer of its own owner.
            tier = SourceTier.UNKNOWN
            why.append("owner_or_funder_named_in_claim")
        elif controlled:
            tier = SourceTier.UNKNOWN
            why.append(f"{self.ownership.value}_capped_pending_interest_check")
        elif self.active_accreditations():
            tier = SourceTier.ESTABLISHED
            why.append(
                "accredited:" + ",".join(a.body for a in self.active_accreditations())
            )
        elif self.corrections is CorrectionsRecord.LOGGED_AND_PUBLIC:
            tier = SourceTier.ESTABLISHED
            why.append("public_corrections_log")
        else:
            tier = SourceTier.UNKNOWN
            why.append(f"corrections:{self.corrections.value}")

        if self.interest is InstitutionalInterest.NOT_ASSESSED:
            why.append("institutional_interest_not_assessed")
        if self.ownership is Ownership.NOT_ASSESSED:
            why.append("ownership_not_assessed")

        # Governance: an assessment past its review date stops conferring
        # credit. It keeps its demerits — a stale bad rating is not evidence of
        # rehabilitation either, and laundering it upward is the worse error.
        if stale and tier in (SourceTier.PRIMARY, SourceTier.ESTABLISHED):
            why.append("assessment_past_review_due")
            tier = SourceTier.UNKNOWN

        return tier, tuple(why)

    @property
    def tier(self) -> SourceTier:
        """Coarse mapping for the aggregator. Bounds mass; never decides truth."""
        return self._assess()[0]

    @property
    def rationale(self) -> tuple[str, ...]:
        return self.notes + self._assess()[1]

    def to_public_dict(self) -> dict[str, Any]:
        """The API shape. Contains no number, by construction.

        Every value here is a string, a bool, a null, or a list of those. If a
        float ever appears in this dict, a reliability scalar has been
        reintroduced and the review finding has regressed.
        """
        return {
            "domain": self.domain,
            "path_class": self.path_class.value,
            "locale": str(self.locale),
            "as_of": self.as_of.isoformat(),
            "kind": self.kind.value,
            "corrections_record": self.corrections.value,
            "ownership": self.ownership.value,
            "institutional_interest_in_claim": self.interest.value,
            "professional_recognition": [
                {
                    "body": a.body,
                    "locale": a.locale,
                    "active": a.active_on(self.as_of),
                    "expires_on": a.expires_on.isoformat() if a.expires_on else None,
                }
                for a in self.accreditations
            ],
            "tier": self.tier.value,
            "rationale": list(self.rationale),
            "assessed_by": self.provenance.asserted_by if self.provenance else None,
            "assessed_on": self.provenance.asserted_on.isoformat() if self.provenance else None,
            "review_due": (
                self.provenance.review_due.isoformat()
                if self.provenance and self.provenance.review_due
                else None
            ),
            "evidence_url": self.provenance.evidence_url if self.provenance else None,
        }


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


def _as_date(value: Any, label: str) -> date:
    """Accept what YAML and JSON each hand us, and nothing else."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip())
    raise ValueError(f"{label}: expected a date, got {type(value).__name__}")


def _as_enum(cls: type[Enum], value: Any, label: str) -> Any:
    try:
        return cls(str(value).strip().lower())
    except ValueError as exc:
        allowed = ", ".join(m.value for m in cls)
        raise ValueError(f"{label}: {value!r} not one of [{allowed}]") from exc


def _as_name_set(value: Any) -> frozenset[str]:
    if not value:
        return frozenset()
    if isinstance(value, str):
        value = [value]
    return frozenset(_norm_name(str(v)) for v in value if str(v).strip())


@dataclass(slots=True)
class SourceRegistry:
    """Loaded profiles, keyed on (registrable domain, path class).

    Load failures are collected, not raised. A malformed registry must degrade
    the whole system to UNKNOWN — which costs evidence mass and pushes toward
    abstention — rather than take the service down or, worse, load half a file
    and apply whichever ratings happened to parse.
    """

    entries: dict[tuple[str, PathClass], list[RegistryEntry]] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    load_errors: tuple[str, ...] = ()
    source_path: str | None = None

    def add(self, entry: RegistryEntry) -> None:
        self.entries.setdefault((entry.domain, entry.path_class), []).append(entry)

    def __len__(self) -> int:
        return sum(len(v) for v in self.entries.values())

    def _candidates(self, domain: str, path_class: PathClass) -> list[RegistryEntry]:
        return self.entries.get((domain, path_class), [])

    def lookup(
        self,
        url: str,
        *,
        locale: Locale | str,
        claim_entities: Sequence[str] = (),
        as_of: date | None = None,
    ) -> SourceProfile:
        """Profile the source behind ``url``.

        ``locale`` is required, not defaulted. An unscoped lookup is precisely
        the bug this module exists to fix, and a default value would let every
        call site reintroduce it silently.

        ``claim_entities`` are the entities of the claim under analysis. Omitting
        them yields ``InstitutionalInterest.NOT_ASSESSED`` — reported as such,
        never as NONE_DETECTED, because "we did not check for a conflict of
        interest" and "there is none" are different statements.
        """
        try:
            loc = Locale.parse(locale)
        except ValueError:
            loc = ANY_LOCALE
        when = as_of or datetime.now(UTC).date()
        domain = registrable_domain(url)
        path_class = classify_path(url)

        base = SourceProfile(domain=domain, path_class=path_class, locale=loc, as_of=when)
        if not domain:
            return replace(base, notes=("unparsable_url",))

        # Non-editorial surfaces are answered without consulting the host entry
        # at all. Not a lookup whose result we discard — a lookup we do not
        # perform, so no later refactor can let the host's rating leak through.
        if path_class is not PathClass.EDITORIAL:
            notes = (f"path_class:{path_class.value}",)
            direct = self._pick(self._candidates(domain, path_class), loc)
            if direct is not None:
                # A registry may profile a specific surface directly: a verified
                # official handle, a moderated community, a named columnist.
                return _profile_from_entry(direct, base, claim_entities, notes)
            if self._candidates(domain, PathClass.EDITORIAL):
                notes += ("host_entry_exists_and_was_not_inherited",)
            return replace(base, notes=notes)

        candidates = self._candidates(domain, PathClass.EDITORIAL)
        if not candidates:
            return replace(base, notes=("no_registry_entry",))

        entry = self._pick(candidates, loc)
        if entry is None:
            # The load-bearing refusal: an out-of-scope rating exists and is not
            # used. Returning it would apply a US assessment to a Bengali outlet.
            scopes = sorted({str(s) for c in candidates for s in c.locales})
            return replace(
                base,
                notes=("entry_out_of_locale_scope", f"declared_scopes:{','.join(scopes)}"),
            )
        return _profile_from_entry(entry, base, claim_entities, ())

    @staticmethod
    def _pick(candidates: list[RegistryEntry], locale: Locale) -> RegistryEntry | None:
        """Most specific in-scope entry wins: language-scoped over region-scoped
        over global, so a dedicated assessment of an outlet's Bengali desk beats
        a generic national one."""
        applicable = [c for c in candidates if c.applies_to(locale)]
        if not applicable:
            return None

        def specificity(entry: RegistryEntry) -> int:
            best = 0
            for scope in entry.locales:
                if not scope.covers(locale):
                    continue
                best = max(best, (2 if scope.language else 0) + (1 if scope.region != "*" else 0))
            return best

        return max(applicable, key=specificity)

    def manifest(self) -> dict[str, Any]:
        """Publishable summary of what ratings this deployment is applying.

        Governance surface. A credibility registry that cannot be enumerated
        cannot be contested, and a registry that cannot be contested is the
        object the review objected to.
        """
        by_locale: dict[str, int] = {}
        for bucket in self.entries.values():
            for entry in bucket:
                for scope in entry.locales:
                    by_locale[str(scope)] = by_locale.get(str(scope), 0) + 1
        return {
            "schema": f"{SCHEMA_ID}/{self.schema_version}",
            "source_path": self.source_path,
            "entries": len(self),
            "domains": len({d for d, _ in self.entries}),
            "by_locale": dict(sorted(by_locale.items())),
            "load_errors": list(self.load_errors),
        }


def _fields(profile: SourceProfile) -> dict[str, Any]:
    return {
        "domain": profile.domain,
        "path_class": profile.path_class,
        "locale": profile.locale,
        "as_of": profile.as_of,
        "kind": profile.kind,
        "corrections": profile.corrections,
        "ownership": profile.ownership,
        "interest": profile.interest,
        "accreditations": profile.accreditations,
        "provenance": profile.provenance,
        "matched_entry": profile.matched_entry,
        "notes": profile.notes,
    }


def _institutional_interest(
    entry: RegistryEntry, claim_entities: Sequence[str]
) -> InstitutionalInterest:
    """Is this source a party to, or owned by a party to, the claim?

    Matching is on normalised names with a length floor rather than embeddings:
    a false positive here demotes real reporting, and a fuzzy matcher that
    occasionally decides an outlet is affiliated with whoever the claim mentions
    is a censorship primitive, not a robustness improvement.
    """
    if not claim_entities:
        return InstitutionalInterest.NOT_ASSESSED
    normalised = [_norm_name(e) for e in claim_entities if str(e).strip()]
    if not normalised:
        return InstitutionalInterest.NOT_ASSESSED

    own = set(entry.self_names)
    label = entry.domain.split(".")[0]
    if label:
        own.add(_norm_name(label))
    if any(_names_match(o, e) for o in own for e in normalised):
        return InstitutionalInterest.NAMED_PARTY
    if any(_names_match(a, e) for a in entry.affiliations for e in normalised):
        return InstitutionalInterest.AFFILIATED
    return InstitutionalInterest.NONE_DETECTED


def _profile_from_entry(
    entry: RegistryEntry,
    base: SourceProfile,
    claim_entities: Sequence[str],
    notes: tuple[str, ...],
) -> SourceProfile:
    return SourceProfile(
        domain=base.domain,
        path_class=base.path_class,
        locale=base.locale,
        as_of=base.as_of,
        kind=entry.kind,
        corrections=entry.corrections,
        ownership=entry.ownership,
        interest=_institutional_interest(entry, claim_entities),
        accreditations=entry.accreditations,
        provenance=entry.provenance,
        matched_entry=True,
        notes=notes,
    )


# --------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------


def _parse_schema(value: Any) -> int:
    text = str(value or "").strip()
    if "/" not in text:
        raise ValueError(f"schema must be '{SCHEMA_ID}/<major>', got {value!r}")
    name, _, major = text.partition("/")
    if name != SCHEMA_ID:
        raise ValueError(f"schema id {name!r} is not {SCHEMA_ID!r}")
    return int(major)


def _parse_entry(raw: Any, index: int) -> RegistryEntry:
    if not isinstance(raw, dict):
        raise ValueError(f"entry[{index}]: expected a mapping")
    label = f"entry[{index}]"
    domain_raw = str(raw.get("domain", "")).strip()
    domain = registrable_domain(domain_raw)
    if not domain:
        raise ValueError(f"{label}: missing or unparsable 'domain'")
    if domain != domain_raw.lower().rstrip("."):
        # Refuse rather than silently re-key: an entry written for
        # "news.example.co.in" that we store under "example.co.in" would apply
        # one desk's assessment to the whole publisher.
        raise ValueError(
            f"{label}: 'domain' must already be a registrable domain; "
            f"{domain_raw!r} normalises to {domain!r}"
        )

    locales_raw = raw.get("locales") or []
    if isinstance(locales_raw, str):
        locales_raw = [locales_raw]
    if not locales_raw:
        raise ValueError(f"{label}: 'locales' is required; an unscoped rating is not a rating")
    locales = tuple(Locale.parse(str(v)) for v in locales_raw)

    asserted_by = str(raw.get("asserted_by", "")).strip()
    if not asserted_by:
        raise ValueError(f"{label}: 'asserted_by' is required")
    if "asserted_on" not in raw:
        raise ValueError(f"{label}: 'asserted_on' is required")
    asserted_on = _as_date(raw["asserted_on"], f"{label}.asserted_on")
    review_due = (
        _as_date(raw["review_due"], f"{label}.review_due") if raw.get("review_due") else None
    )
    if review_due is not None and review_due < asserted_on:
        raise ValueError(f"{label}: 'review_due' precedes 'asserted_on'")

    accreditations: list[Accreditation] = []
    for j, acc in enumerate(raw.get("accreditations") or []):
        if not isinstance(acc, dict):
            raise ValueError(f"{label}.accreditations[{j}]: expected a mapping")
        body = str(acc.get("body", "")).strip().lower()
        if not body:
            raise ValueError(f"{label}.accreditations[{j}]: missing 'body'")
        Locale.parse(str(acc.get("locale", "*")))  # validate spelling
        accreditations.append(
            Accreditation(
                body=body,
                locale=str(acc.get("locale", "*")),
                verified_on=(
                    _as_date(acc["verified_on"], f"{label}.accreditations[{j}].verified_on")
                    if acc.get("verified_on")
                    else None
                ),
                expires_on=(
                    _as_date(acc["expires_on"], f"{label}.accreditations[{j}].expires_on")
                    if acc.get("expires_on")
                    else None
                ),
            )
        )

    return RegistryEntry(
        domain=domain,
        path_class=_as_enum(PathClass, raw.get("path_class", "editorial"), f"{label}.path_class"),
        locales=locales,
        kind=_as_enum(SourceKind, raw.get("kind", "unspecified"), f"{label}.kind"),
        corrections=_as_enum(
            CorrectionsRecord, raw.get("corrections", "not_assessed"), f"{label}.corrections"
        ),
        ownership=_as_enum(Ownership, raw.get("ownership", "not_assessed"), f"{label}.ownership"),
        accreditations=tuple(accreditations),
        affiliations=_as_name_set(raw.get("affiliations")),
        self_names=_as_name_set(raw.get("self_names")),
        provenance=Provenance(
            asserted_by=asserted_by,
            asserted_on=asserted_on,
            review_due=review_due,
            evidence_url=str(raw.get("evidence_url", "")).strip(),
        ),
        notes=str(raw.get("notes", "")).strip(),
    )


def parse_registry(document: Any, *, source_path: str | None = None) -> SourceRegistry:
    """Build a registry from an already-parsed mapping. Never raises.

    A rejected entry is dropped and reported. Dropping means UNKNOWN, which
    lowers mass and pushes toward abstention — the safe direction. Admitting a
    half-understood entry is the unsafe one.
    """
    if not isinstance(document, dict):
        return SourceRegistry(
            load_errors=("document root is not a mapping",), source_path=source_path
        )
    try:
        major = _parse_schema(document.get("schema"))
    except (ValueError, TypeError) as exc:
        return SourceRegistry(load_errors=(str(exc),), source_path=source_path)
    if major != SCHEMA_VERSION:
        return SourceRegistry(
            schema_version=major,
            load_errors=(
                f"schema major {major} != supported {SCHEMA_VERSION}; refusing to guess "
                "field meanings",
            ),
            source_path=source_path,
        )

    registry = SourceRegistry(schema_version=major, source_path=source_path)
    errors: list[str] = []
    raw_entries = document.get("entries") or []
    if not isinstance(raw_entries, list):
        return SourceRegistry(
            schema_version=major,
            load_errors=("'entries' is not a list",),
            source_path=source_path,
        )
    for i, raw in enumerate(raw_entries):
        try:
            registry.add(_parse_entry(raw, i))
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(str(exc))
    registry.load_errors = tuple(errors)
    return registry


def load_registry(path: str | Path) -> SourceRegistry:
    """Load a YAML or JSON registry from disk. Never raises, never touches the network.

    PyYAML is imported lazily so a deployment that ships only JSON registries
    does not carry the dependency, and so a broken PyYAML install degrades to
    "JSON only" instead of an import-time crash.
    """
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        return SourceRegistry(load_errors=(f"unreadable: {exc}",), source_path=str(target))

    document: Any = None
    if target.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml

            document = yaml.safe_load(text)
        except Exception as exc:
            return SourceRegistry(load_errors=(f"yaml parse failed: {exc}",), source_path=str(target))
    else:
        try:
            document = json.loads(text)
        except ValueError as exc:
            return SourceRegistry(load_errors=(f"json parse failed: {exc}",), source_path=str(target))
    return parse_registry(document, source_path=str(target))


# --------------------------------------------------------------------------
# Aggregator hand-off
# --------------------------------------------------------------------------

#: Higher is more credit. Used only to decide what a later stage may *not* undo.
_TIER_RANK: dict[SourceTier, int] = {
    SourceTier.LOW_TRUST: 0,
    SourceTier.UNKNOWN: 1,
    SourceTier.ESTABLISHED: 2,
    SourceTier.PRIMARY: 3,
}


def annotate(
    items: Iterable[EvidenceItem],
    registry: SourceRegistry,
    *,
    locale: Locale | str,
    claim_entities: Sequence[str] = (),
    as_of: date | None = None,
) -> dict[str, SourceProfile]:
    """Stamp ``source_tier`` onto evidence items and return the profiles behind it.

    ``LOW_TRUST`` is sticky. ``retrieval.admissibility`` sets it on a suspected
    backdate or a pollution hit, and those are findings about *this artefact*
    that a registry entry about the domain has no standing to overturn. Without
    this rule, profiling would launder a forged timestamp on a reputable domain
    back up to ESTABLISHED.

    The profiles are returned rather than attached because ``EvidenceItem`` has
    one tier field and four dimensions do not fit in it — the caller needs the
    full profile to explain the tier to a user.
    """
    out: dict[str, SourceProfile] = {}
    for item in items:
        profile = registry.lookup(
            item.url or item.domain,
            locale=locale,
            claim_entities=claim_entities,
            as_of=as_of,
        )
        out[item.id] = profile
        if _TIER_RANK[item.source_tier] == 0:
            continue
        item.source_tier = profile.tier
    return out
