"""Page fetch and content extraction.

The tipline receives a URL and nothing else; the extension used to receive an
already-rendered DOM. Everything the v1 pipeline got for free -- title, body
text, publication date, source -- now has to be recovered server-side from
hostile HTML, and this module is where that happens.

**Publisher dates are evidence about the publisher, not about time.** Every date
recoverable from a page -- ``article:published_time``, JSON-LD
``datePublished``, ``<time datetime=...>`` -- is written by whoever controls the
page. That is exactly the party a verification system must not trust, because a
single meta tag reading 2016 makes all genuine reporting look derivative and
empties the evidence set (`retrieval/admissibility.py`). So every date this
module produces is returned as a *candidate*, lands in
``EvidenceItem.asserted_date``, and never, under any code path, in
``attested_first_seen`` -- that slot belongs to independent observers (Wayback
first capture, CommonCrawl, Certificate Transparency, our own first-seen index)
and to nobody else. ``to_evidence`` enforces this structurally rather than by
convention.

**Extraction is readability-style, not a dependency.** The scoring below is the
classic arc90/readability heuristic -- text length plus comma count per block
container, discounted by link density, weighted by tag and by the
positive/negative class-name regexes -- reimplemented over ``html.parser``
because the alternatives (readability-lxml, trafilatura, bs4) each pull a C
extension or a large tree and the default path must run offline with no heavy
deps. The heuristic is genuinely worse than trafilatura on hard layouts; what it
buys is that a page that defeats it degrades to "short passage", never to an
import error at 3am.

**A fetch has a deadline and returns what it has.** Retrieval feeds T2, which is
budgeted at 15s for the whole stage including search, rerank and stance. A page
that stalls must yield a partial ``FetchedPage`` rather than consume the budget,
because a truncated passage still supports a stance decision while a blocked
worker produces nothing at all. ``fetch_many`` shares one budget across URLs for
the same reason: the alternative -- per-URL timeouts -- lets N slow hosts
multiply into N x timeout and systematically biases the evidence set toward fast
CDN-fronted sites, which is the deadline-truncation bias the evaluator panel
flagged.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from urllib.parse import urlsplit

from services.pipeline.contracts.types import EvidenceItem
from services.pipeline.retrieval.egress import EgressResult, GuardedEgress

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Extraction tunables
# --------------------------------------------------------------------------

#: Below this, a block is furniture (bylines, captions, "share this"), not prose.
MIN_PARAGRAPH_CHARS = 25
#: readability's constant: commas proxy for syntactic complexity, which
#: separates prose from navigation lists far better than raw length does.
COMMA_BONUS = 25
MAX_TEXT_CHARS = 20_000
DEFAULT_PASSAGE_CHARS = 1_200

#: Content dropped outright: no text, no dates, nothing.
_DROP_TAGS = frozenset(
    {"script", "style", "noscript", "template", "svg", "canvas", "iframe", "object", "select"}
)
#: Chrome. Excluded from body text but still scanned for <h1> and <time>, since
#: a headline inside <header> is the common case, not the exception.
_CHROME_TAGS = frozenset({"nav", "header", "footer", "aside", "form", "figcaption"})
_TEXT_BLOCKS = frozenset({"p", "h1", "h2", "h3", "h4", "pre", "blockquote", "dd"})
_CONTAINERS = frozenset(
    {"body", "article", "main", "section", "div", "td", "li", "blockquote"}
)

_TAG_WEIGHT: dict[str, float] = {
    "article": 1.6,
    "main": 1.4,
    "section": 1.1,
    "div": 1.0,
    "blockquote": 0.6,
    # <body> must lose to any real container: its paragraph set is a superset of
    # every descendant's, so an unweighted score would always pick the root.
    "body": 0.6,
    "td": 0.5,
    "li": 0.4,
}

_NEGATIVE_CLASS = re.compile(
    r"comment|disqus|sidebar|side-bar|footer|foot|nav|menu|share|social|promo|related|"
    r"recommend|advert|\bads?\b|banner|subscribe|newsletter|cookie|consent|popup|modal|"
    r"breadcrumb|widget|masthead|paywall|pagination|tag-list|meta",
    re.IGNORECASE,
)
_POSITIVE_CLASS = re.compile(
    r"article|articlebody|body|content|entry|main|page|post|story|text|blog|column",
    re.IGNORECASE,
)

# --------------------------------------------------------------------------
# Date parsing
# --------------------------------------------------------------------------

#: Priority is *provenance quality among self-assertions*, not correctness. A
#: machine-readable OpenGraph timestamp is at least deliberate; a bare <time>
#: element is frequently the "3 min read" widget. None of these are trusted --
#: the ordering only decides which untrusted value we surface first.
_META_DATE_KEYS: dict[str, float] = {
    "article:published_time": 0.9,
    "article:published": 0.9,
    "og:article:published_time": 0.9,
    "datepublished": 0.85,
    "citation_publication_date": 0.85,
    "dc.date.issued": 0.8,
    "dcterms.created": 0.8,
    "sailthru.date": 0.75,
    "parsely-pub-date": 0.75,
    "pubdate": 0.7,
    "publish-date": 0.7,
    "publication_date": 0.7,
    "dc.date": 0.65,
    "date": 0.6,
    "article:modified_time": 0.4,
    "og:updated_time": 0.35,
}

_JSONLD_DATE_KEYS = ("datePublished", "dateCreated", "uploadDate", "dateModified")

_ABSOLUTE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%d %B %Y",
    "%d %b %Y",
    "%Y%m%d",
)

_RELATIVE_RE = re.compile(
    r"\b(\d{1,3})\s+(second|minute|hour|day|week|month|year)s?\s+ago\b", re.IGNORECASE
)
_RELATIVE_UNITS: dict[str, float] = {
    "second": 1.0,
    "minute": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
    "week": 604800.0,
    "month": 2629800.0,
    "year": 31557600.0,
}


def parse_asserted_date(text: str, *, now: datetime | None = None) -> datetime | None:
    """Parse a publisher- or index-asserted date string. ``None`` on anything odd.

    Shared by the page parser and the SERP adapters so there is exactly one
    implementation of "what a self-asserted date looks like", matching the
    single-implementation rule the contracts module sets for check-worthiness.

    ``now`` is injected rather than read from the clock because SERP dates are
    relative ("3 days ago") and a test that cannot pin the reference point can
    only assert that parsing did not crash.

    Naive results are stamped UTC. Leaving them naive would raise on the first
    comparison against ``attested_first_seen`` inside admissibility -- a
    ``TypeError`` at aggregation time, which is exactly the shape of failure the
    three-valued signal design exists to prevent.
    """
    raw = text.strip()
    if not raw:
        return None

    reference = now or datetime.now(UTC)

    match = _RELATIVE_RE.search(raw)
    if match:
        seconds = int(match.group(1)) * _RELATIVE_UNITS[match.group(2).lower()]
        return reference - timedelta(seconds=seconds)

    iso = raw.replace("Z", "+00:00") if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError:
        parsed = None

    if parsed is None:
        cleaned = raw.split("T")[0].strip().rstrip(",")
        for fmt in _ABSOLUTE_FORMATS:
            try:
                parsed = datetime.strptime(cleaned, fmt)
                break
            except ValueError:
                continue

    if parsed is None:
        try:
            from email.utils import parsedate_to_datetime

            parsed = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    # A 1970 or 2200 date is a template default or a forgery, not a publication.
    if not 1990 <= parsed.year <= reference.year + 1:
        return None
    return parsed


@dataclass(frozen=True, slots=True)
class DateCandidate:
    """One self-asserted date, with where it came from.

    All of them are kept rather than collapsed to a single value: disagreement
    between JSON-LD and OpenGraph on the same page is itself a backdating
    signal, and that comparison is impossible once the parser has picked one.
    """

    value: datetime
    source: str
    confidence: float


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _Frame:
    tag: str
    weight: float
    boost: float
    para_idx: list[int] = field(default_factory=list)
    chars: int = 0
    link_chars: int = 0


class _Extractor(HTMLParser):
    """Single-pass readability-style extractor over ``html.parser``.

    No tree is built. Each open container keeps indices into one shared
    paragraph list, so assigning a paragraph to all its ancestors costs an int
    per level instead of a copy of the text -- which matters because the size cap
    admits 2MB of markup and a pathological page nests hundreds deep.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str = ""
        self.h1: str = ""
        self.dates: list[DateCandidate] = []
        self._paragraphs: list[str] = []
        root = _Frame("body", _TAG_WEIGHT["body"], 1.0)
        self._frames: list[_Frame] = [root]
        #: Frames are popped as their tags close, so scoring needs the record of
        #: every frame ever opened, not just the ones still on the stack.
        self._closed: list[_Frame] = [root]
        self._drop = 0
        self._chrome = 0
        self._anchor = 0
        self._buffer: list[str] = []
        self._in_block = False
        self._in_title = False
        self._title_buf: list[str] = []
        self._h1_buf: list[str] = []
        self._in_h1 = False
        self._ld_buf: list[str] | None = None

    # -- tag handling --------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}

        if tag == "script":
            # JSON-LD lives inside a tag we otherwise drop. html.parser puts
            # script bodies in CDATA mode, so entities arrive unmangled and the
            # payload is safe to hand to json.loads.
            if "ld+json" in a.get("type", "").lower():
                self._ld_buf = []
            else:
                self._drop += 1
            return
        if tag in _DROP_TAGS:
            self._drop += 1
            return
        if self._drop:
            return

        if tag == "meta":
            self._meta(a)
            return
        if tag == "time" and a.get("datetime"):
            conf = 0.55 if "pubdate" in a or a.get("itemprop") == "datePublished" else 0.35
            self._add_date(a["datetime"], "time", conf)
            return
        if a.get("itemprop") == "datePublished" and a.get("content"):
            self._add_date(a["content"], "itemprop:datePublished", 0.8)
            return

        if tag == "title":
            self._in_title = True
            return
        if tag == "h1" and not self.h1:
            self._in_h1 = True

        if tag in _CHROME_TAGS:
            self._chrome += 1
            return
        if tag == "a":
            self._anchor += 1
            return
        if tag in _CONTAINERS:
            marker = f"{a.get('class', '')} {a.get('id', '')} {a.get('role', '')}"
            boost = 1.0
            if _NEGATIVE_CLASS.search(marker):
                boost = 0.15
            elif _POSITIVE_CLASS.search(marker):
                boost = 1.25
            frame = _Frame(tag, _TAG_WEIGHT.get(tag, 1.0), boost)
            self._frames.append(frame)
            self._closed.append(frame)
            return
        if tag in _TEXT_BLOCKS:
            self._flush()
            self._in_block = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            if self._ld_buf is not None:
                self._json_ld("".join(self._ld_buf))
                self._ld_buf = None
            else:
                self._drop = max(0, self._drop - 1)
            return
        if tag in _DROP_TAGS:
            self._drop = max(0, self._drop - 1)
            return
        if self._drop:
            return

        if tag == "title":
            self._in_title = False
            self.title = self.title or _collapse("".join(self._title_buf))
            return
        if tag == "h1" and self._in_h1:
            self._in_h1 = False
            self.h1 = self.h1 or _collapse("".join(self._h1_buf))

        if tag in _CHROME_TAGS:
            self._chrome = max(0, self._chrome - 1)
            return
        if tag == "a":
            self._anchor = max(0, self._anchor - 1)
            return
        if tag in _TEXT_BLOCKS:
            self._flush()
            self._in_block = False
            return
        if tag in _CONTAINERS and len(self._frames) > 1:
            self._frames.pop()

    def handle_data(self, data: str) -> None:
        if self._ld_buf is not None:
            self._ld_buf.append(data)
            return
        if self._drop:
            return
        if self._in_title:
            self._title_buf.append(data)
            return
        if self._in_h1:
            self._h1_buf.append(data)
        if self._chrome:
            return

        stripped = data.strip()
        if not stripped:
            if self._in_block:
                self._buffer.append(" ")
            return

        n = len(stripped)
        for frame in self._frames:
            frame.chars += n
            if self._anchor:
                frame.link_chars += n
        if self._in_block:
            self._buffer.append(data)

    # -- metadata ------------------------------------------------------

    def _meta(self, a: dict[str, str]) -> None:
        key = (a.get("property") or a.get("name") or a.get("itemprop") or "").strip().lower()
        content = a.get("content", "").strip()
        if not content:
            return
        if key in ("og:title", "twitter:title") and not self.title:
            self.title = _collapse(content)
            return
        conf = _META_DATE_KEYS.get(key)
        if conf is not None:
            self._add_date(content, f"meta:{key}", conf)

    def _json_ld(self, payload: str) -> None:
        """JSON-LD is the highest-quality *self-assertion* available, and still
        self-assertion. Parsed defensively: schema.org graphs nest arbitrarily
        and a malformed one must cost nothing."""
        try:
            data = json.loads(payload)
        except (ValueError, TypeError):
            return
        stack: list[object] = [data]
        seen = 0
        while stack and seen < 200:
            node = stack.pop()
            seen += 1
            if isinstance(node, list):
                stack.extend(node)
            elif isinstance(node, dict):
                for key in _JSONLD_DATE_KEYS:
                    value = node.get(key)
                    if isinstance(value, str):
                        conf = 0.85 if key != "dateModified" else 0.4
                        self._add_date(value, f"jsonld:{key}", conf)
                stack.extend(node.values())

    def _add_date(self, raw: str, source: str, confidence: float) -> None:
        parsed = parse_asserted_date(raw)
        if parsed is not None:
            self.dates.append(DateCandidate(parsed, source, confidence))

    # -- assembly ------------------------------------------------------

    def _flush(self) -> None:
        text = _collapse("".join(self._buffer))
        self._buffer.clear()
        if len(text) < MIN_PARAGRAPH_CHARS:
            return
        index = len(self._paragraphs)
        self._paragraphs.append(text)
        for frame in self._frames:
            frame.para_idx.append(index)

    def best_text(self) -> str:
        """Score every container, take the winner, fall back to everything.

        The fallback matters more than the scoring: a page whose real content
        sits in unlabelled divs still yields all its paragraphs, which is a
        usable passage. Returning "" because no container scored well is the
        failure mode that silently empties the evidence set.
        """
        self._flush()
        best_score = 0.0
        best: _Frame | None = None
        for frame in self._closed:
            score = _score(frame, self._paragraphs)
            if score > best_score:
                best_score, best = score, frame

        idx = best.para_idx if best is not None else list(range(len(self._paragraphs)))
        if not idx:
            idx = list(range(len(self._paragraphs)))
        return "\n\n".join(self._paragraphs[i] for i in idx)[:MAX_TEXT_CHARS]


def _score(frame: _Frame, paragraphs: list[str]) -> float:
    if not frame.para_idx:
        return 0.0
    raw = sum(len(paragraphs[i]) + COMMA_BONUS * paragraphs[i].count(",") for i in frame.para_idx)
    density = min(frame.link_chars / frame.chars, 0.95) if frame.chars else 0.0
    return raw * (1.0 - density) * frame.weight * frame.boost


def _collapse(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------
# Public extraction API
# --------------------------------------------------------------------------


@dataclass(slots=True)
class ExtractedPage:
    title: str = ""
    text: str = ""
    date_candidates: tuple[DateCandidate, ...] = ()

    @property
    def asserted_date(self) -> datetime | None:
        """Best self-assertion, or ``None``. Never authoritative about time."""
        if not self.date_candidates:
            return None
        return max(self.date_candidates, key=lambda c: (c.confidence, -c.value.timestamp())).value

    @property
    def date_disagreement_days(self) -> float:
        """Spread across the page's own claims about itself.

        A page whose JSON-LD and OpenGraph timestamps are years apart is not
        merely sloppy; combined with an attested first-capture it is the input to
        the ``BACKDATE_SUSPECTED`` flag.
        """
        if len(self.date_candidates) < 2:
            return 0.0
        stamps = [c.value.timestamp() for c in self.date_candidates]
        return (max(stamps) - min(stamps)) / 86400.0


def extract(html: str) -> ExtractedPage:
    """Parse HTML into title, main text and date candidates. Never raises.

    Malformed markup is the norm, not the exception, and ``html.parser`` can
    raise on some inputs. Whatever was parsed before the failure is kept: half a
    page is evidence, an exception is not.
    """
    parser = _Extractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception as exc:
        log.debug("html parse aborted: %s", exc)

    try:
        text = parser.best_text()
    except Exception as exc:  # pragma: no cover - defensive
        log.debug("text assembly failed: %s", exc)
        text = ""

    candidates = tuple(sorted(parser.dates, key=lambda c: -c.confidence))
    return ExtractedPage(title=parser.title or parser.h1, text=text, date_candidates=candidates)


# --------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------

_HTML_TYPES = ("text/html", "application/xhtml", "text/plain", "application/xml", "text/xml")
_CHARSET_RE = re.compile(rb"""charset=["']?([A-Za-z0-9_\-]+)""", re.IGNORECASE)


@dataclass(slots=True)
class FetchConfig:
    #: Per-URL budget inside the shared one. Short by design: T2's whole budget
    #: is 15s and page fetch is one of five stages competing for it.
    deadline_seconds: float = 6.0
    passage_chars: int = DEFAULT_PASSAGE_CHARS


@dataclass(slots=True)
class FetchedPage:
    """Result of one guarded fetch. ``ok=False`` is a normal, expected outcome."""

    url: str
    ok: bool = False
    reason: str = ""
    status: int = 0
    final_url: str = ""
    title: str = ""
    text: str = ""
    date_candidates: tuple[DateCandidate, ...] = ()
    #: True when the body was cut by the size cap or the chain by the deadline.
    #: Partial content is still usable evidence; the flag exists so the caller
    #: can decline to treat an absent passage as an absent fact.
    partial: bool = False
    hops: tuple[str, ...] = ()
    elapsed: float = 0.0

    @property
    def domain(self) -> str:
        return _domain(self.final_url or self.url)

    @property
    def asserted_date(self) -> datetime | None:
        if not self.date_candidates:
            return None
        return max(self.date_candidates, key=lambda c: (c.confidence, -c.value.timestamp())).value

    def to_evidence(self, *, passage_chars: int = DEFAULT_PASSAGE_CHARS) -> EvidenceItem:
        """Build an ``EvidenceItem``.

        ``attested_first_seen`` is left ``None`` unconditionally. There is no
        parameter to override it and no branch that sets it: this method only
        ever sees publisher-controlled data, so any path from here to that field
        would be a path from an attacker's meta tag to the field the whole
        precedence argument rests on. Dating is the archive oracle's job.
        """
        return EvidenceItem(
            url=self.final_url or self.url,
            domain=self.domain,
            title=self.title,
            passage=self.text[:passage_chars],
            asserted_date=self.asserted_date,
            attested_first_seen=None,
        )


def _domain(url: str) -> str:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _decode(body: bytes, content_type: str) -> str:
    """Header charset, then a sniff of the first 2KB, then UTF-8 with replacement.

    ``errors="replace"`` rather than a chardet dependency: a handful of mojibake
    characters cost a little stance accuracy, whereas a ``UnicodeDecodeError``
    costs the entire evidence item.
    """
    encoding = ""
    match = _CHARSET_RE.search(content_type.encode("ascii", "ignore"))
    if match:
        encoding = match.group(1).decode("ascii", "ignore")
    if not encoding:
        sniff = _CHARSET_RE.search(body[:2048])
        if sniff:
            encoding = sniff.group(1).decode("ascii", "ignore")
    for candidate in (encoding, "utf-8"):
        if not candidate:
            continue
        try:
            return body.decode(candidate, errors="replace")
        except LookupError:
            continue
    return body.decode("utf-8", errors="replace")


@dataclass(slots=True)
class PageFetcher:
    """Fetch and parse pages. Every request goes through ``GuardedEgress``.

    The egress guard is a constructor field rather than a module-level default
    so a deployment cannot accidentally construct a fetcher that bypasses it --
    there is no unguarded code path in this module to reach.
    """

    egress: GuardedEgress = field(default_factory=GuardedEgress)
    config: FetchConfig = field(default_factory=FetchConfig)

    def fetch(self, url: str, *, deadline_seconds: float | None = None) -> FetchedPage:
        budget = deadline_seconds if deadline_seconds is not None else self.config.deadline_seconds
        if budget <= 0:
            return FetchedPage(url=url, reason="deadline_exceeded", partial=True)

        result = self.egress.fetch(url, deadline_seconds=budget)
        return self._parse(url, result)

    def fetch_many(
        self, urls: list[str], *, deadline_seconds: float | None = None
    ) -> list[FetchedPage]:
        """Sequential fetch under one shared budget.

        URLs not reached before the budget expires come back as explicit
        ``deadline_exceeded`` pages rather than being dropped. Silently
        returning a shorter list would let a slow host masquerade as a claim
        with less corroboration than it has -- the retrieval-outage-as-verdict
        failure the uncacheable-abstain rule exists to prevent.
        """
        total = deadline_seconds if deadline_seconds is not None else self.config.deadline_seconds
        deadline = time.monotonic() + total
        out: list[FetchedPage] = []
        for url in urls:
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                out.append(FetchedPage(url=url, reason="deadline_exceeded", partial=True))
                continue
            out.append(self.fetch(url, deadline_seconds=min(remaining, total)))
        return out

    def _parse(self, url: str, result: EgressResult) -> FetchedPage:
        if not result.ok:
            reason = result.reason.value if result.reason else "unknown"
            return FetchedPage(
                url=url,
                reason=reason,
                final_url=result.final_url,
                hops=result.hops,
                elapsed=result.elapsed,
                partial=reason == "deadline_exceeded",
            )

        if not 200 <= result.status < 300:
            return FetchedPage(
                url=url,
                reason=f"http_{result.status}",
                status=result.status,
                final_url=result.final_url,
                hops=result.hops,
                elapsed=result.elapsed,
            )

        content_type = result.header("content-type").lower()
        if content_type and not any(t in content_type for t in _HTML_TYPES):
            return FetchedPage(
                url=url,
                reason="unsupported_content_type",
                status=result.status,
                final_url=result.final_url,
                hops=result.hops,
                elapsed=result.elapsed,
            )

        page = extract(_decode(result.body, content_type))
        return FetchedPage(
            url=url,
            ok=True,
            status=result.status,
            final_url=result.final_url,
            title=page.title,
            text=page.text,
            date_candidates=page.date_candidates,
            partial=result.truncated,
            hops=result.hops,
            elapsed=result.elapsed,
        )
