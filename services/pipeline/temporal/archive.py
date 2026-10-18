"""Archive oracles — external attestation of when a URL was first observed.

These are the ``OBSERVED`` half of ``dating``: the only inputs permitted to
establish precedence, because they are the only ones the publisher does not
control. Wayback's CDX API is the reference implementation (Memento, RFC 7089,
is the standardised interface to the same idea; CommonCrawl's index and
Certificate Transparency logs are the other two practical observers, and both
fit the same ``FirstSeenOracle`` shape).

Three failure modes are designed against explicitly, each because it has bitten
real systems:

1.  **Reading the timestamp out of a URL you built yourself.** ``GET
    /web/2019/http://example.com/`` responds with *whatever capture is closest*,
    and a naive parser that regexes the timestamp back out of the request URL —
    or out of a response URL that was never redirected — reports 2019 with total
    confidence and no capture behind it. Every timestamp here comes from a
    response body, or from a redirect the *server* performed, and
    ``timestamp_from_redirect`` refuses any value that also appears in the URL
    we sent.

2.  **Confusing "closest snapshot" with "first capture".** The availability API
    answers the former, which is the wrong quantity: first-seen must be a
    minimum over observations. CDX with ascending order answers the latter, and
    the minimum is recomputed client-side rather than trusting the ordering.

3.  **A timeout reading as "no prior observation".** This is the load-bearing
    one. An unavailable oracle that returns "not archived" lets a lookup failure
    silently admit forged evidence, and under ``require_attested_date`` it does
    the mirror-image damage: it makes genuine evidence inadmissible. Every
    failure path returns ``Signal.unavailable``; only a successful query with an
    empty result set returns ``absent_informative`` — and even that is weak
    evidence, since most of the web is never archived at all.

``CompositeOracle`` inherits (3) transitively: if one oracle answers "no
capture" and another times out, the composite is *unavailable*, not "no
capture", because the silent one may have held the earliest observation.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import urlsplit

import httpx

from services.pipeline.contracts.types import Signal, SignalStatus
from services.pipeline.retrieval.admissibility import FirstSeenOracle
from services.pipeline.temporal.dating import ensure_utc, is_plausible

log = logging.getLogger(__name__)

CDX_ENDPOINT = "https://web.archive.org/cdx/search/cdx"
DEFAULT_TIMEOUT = 8.0
#: A handful of the earliest captures, not one: the first capture of a URL is
#: quite often an archived error page or a parked-domain placeholder, and taking
#: the literal first row would date the article to before it existed.
DEFAULT_ROW_LIMIT = 5
#: HTTP status prefixes whose capture is evidence the artefact existed. ``-``
#: marks a revisit record (byte-identical to an earlier capture) and counts.
_EXISTENCE_STATUSES = ("2", "3", "-")

_TIMESTAMP_WIDTHS = (4, 6, 8, 10, 12, 14)
_TIMESTAMP_PAD = "00000101000000"


def normalize_url(url: str) -> str:
    """Lookup-key normalisation, following Wayback's own SURT canonicalisation.

    Scheme, ``www.`` and a trailing slash are dropped because archives index
    across them — an http capture attests the https resource. The query string
    and path case are kept, because both routinely select a *different*
    resource, and merging two URLs would attribute one's archive history to the
    other. That is a fabricated attestation, which is worse than a miss.
    """
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if parts.port and parts.port not in (80, 443):
        host = f"{host}:{parts.port}"
    path = parts.path.rstrip("/") or "/"
    query = f"?{parts.query}" if parts.query else ""
    return f"{host}{path}{query}"


def parse_wayback_timestamp(raw: str, *, now: datetime | None = None) -> datetime | None:
    """``YYYYMMDDhhmmss`` (or a truncation of it) to an aware UTC datetime.

    Truncated forms are padded downwards, to the first instant they could
    denote. That biases the resulting observation *earlier*, which biases the
    backdate check towards silence — the safe direction, since a false forgery
    accusation demotes real reporting to LOW_TRUST.
    """
    digits = raw.strip()
    if not digits.isdigit() or len(digits) not in _TIMESTAMP_WIDTHS:
        return None
    padded = digits + _TIMESTAMP_PAD[len(digits) :]
    try:
        value = datetime.strptime(padded, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    except ValueError:
        return None
    if not is_plausible(value, now=now):
        return None
    return value


def timestamp_from_cdx(payload: object, *, now: datetime | None = None) -> datetime | None:
    """Earliest existence-implying capture in a CDX ``output=json`` payload.

    Column positions are resolved through the header row rather than hardcoded.
    The server honours ``fl`` field ordering, so an index constant silently
    starts reading ``original`` as a timestamp the day someone edits the query —
    a mis-parse that fails open (no date, evidence dropped) or closed (a garbage
    date accepted as attestation) depending on the URL, and neither is
    detectable from the outside.
    """
    if not isinstance(payload, list) or len(payload) < 2:
        return None
    header = payload[0]
    if not isinstance(header, list):
        return None
    columns = {str(name).strip().lower(): i for i, name in enumerate(header)}
    ts_col = columns.get("timestamp")
    if ts_col is None:
        return None
    status_col = columns.get("statuscode")

    found: list[datetime] = []
    for row in payload[1:]:
        if not isinstance(row, list) or len(row) <= ts_col:
            continue
        if status_col is not None and len(row) > status_col:
            status = str(row[status_col]).strip()
            if not status.startswith(_EXISTENCE_STATUSES):
                continue  # an archived 404 is not evidence the article existed
        parsed = parse_wayback_timestamp(str(row[ts_col]), now=now)
        if parsed is not None:
            found.append(parsed)
    return min(found) if found else None


def timestamp_from_redirect(
    response: httpx.Response, requested: str, *, now: datetime | None = None
) -> datetime | None:
    """Timestamp from a redirect the *server* performed. Never from our own URL.

    The guard is the point: if the digits also occur in the URL we sent, they
    are ours and prove nothing. ``/web/2019/http://x/`` echoed back unchanged is
    the canonical instance of this bug, and it reads as a confident 2019
    attestation for a page that may have been created yesterday.
    """
    location = response.headers.get("location") if response.is_redirect else None
    if location is None and response.history:
        location = str(response.url)
    if not location:
        return None

    marker = "/web/"
    index = location.find(marker)
    if index == -1:
        return None
    tail = location[index + len(marker) :]
    digits = ""
    for char in tail:
        if not char.isdigit():
            break
        digits += char
    if not digits or digits in requested:
        return None
    return parse_wayback_timestamp(digits, now=now)


@dataclass(slots=True)
class WaybackOracle:
    """``FirstSeenOracle`` over the Wayback CDX API.

    The client is injectable so tests — and the SSRF egress proxy this service
    is required to route through — can supply their own transport. Nothing here
    touches the network at import time.
    """

    client: httpx.Client | None = None
    endpoint: str = CDX_ENDPOINT
    timeout: float = DEFAULT_TIMEOUT
    limit: int = DEFAULT_ROW_LIMIT

    def _http(self) -> httpx.Client:
        if self.client is None:
            self.client = httpx.Client(timeout=self.timeout, follow_redirects=True)
        return self.client

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def first_seen(self, url: str) -> Signal[datetime]:
        """Earliest archival capture, or an explicit statement of why not.

        Never raises. Every exit that is not a parsed capture is either
        ``unavailable`` (we failed) or ``absent_informative`` (the archive
        answered, and it has nothing) — and the caller can tell which.
        """
        if not url.strip():
            return Signal.unavailable("empty_url")

        params = {
            "url": url,
            "output": "json",
            # Explicit projection keeps the payload small; the parser reads the
            # header row, so changing this list cannot silently shift columns.
            "fl": "timestamp,original,statuscode",
            "limit": str(self.limit),
        }
        try:
            response = self._http().get(self.endpoint, params=params, timeout=self.timeout)
        except httpx.TimeoutException:
            return Signal.unavailable("timeout")
        except httpx.HTTPError as exc:
            log.warning("wayback transport error for %s: %s", url, exc)
            return Signal.unavailable("transport_error")
        except Exception as exc:
            log.warning("wayback lookup failed for %s: %s", url, exc)
            return Signal.unavailable(type(exc).__name__)

        if response.status_code >= 400:
            return Signal.unavailable(f"http_{response.status_code}")

        try:
            payload = response.json()
        except ValueError:
            payload = None

        if payload is not None:
            captured = timestamp_from_cdx(payload)
            if captured is not None:
                return Signal.present(captured)
            if isinstance(payload, list):
                if len(payload) > 1:
                    return Signal.unavailable("no_valid_capture")
                # Well-formed response, no rows: the archive genuinely has no
                # capture. Weak information -- most of the web is unarchived --
                # but information, not a failure.
                return Signal.absent_informative("no_capture")
            return Signal.unavailable("unexpected_payload")

        redirected = timestamp_from_redirect(response, str(response.request.url))
        if redirected is not None:
            return Signal.present(redirected)
        return Signal.unavailable("unparseable_response")


@dataclass(slots=True)
class CompositeOracle:
    """Minimum over several observers, with failure propagated rather than hidden.

    The interesting case is partial success. Returning the minimum over the
    oracles that *did* answer yields an upper bound on the true first-seen — and
    an upper bound biases the backdate check towards firing, i.e. towards
    demoting genuine reporting to LOW_TRUST on the strength of an oracle that
    was merely slow. So a partial answer is returned PRESENT but carries a
    ``reason_code`` saying so, and ``strict`` promotes any degradation to a full
    ``unavailable`` for deployments that would rather lose coverage than risk a
    false forgery accusation.

    ``strict`` defaults to False because the opposite failure is worse in
    aggregate: one flaky oracle would otherwise strip attested dates from every
    item at once, and under ``require_attested_date`` that empties the evidence
    set -- the exact outcome this subsystem exists to prevent.
    """

    oracles: Sequence[FirstSeenOracle] = ()
    strict: bool = False

    def first_seen(self, url: str) -> Signal[datetime]:
        if not self.oracles:
            return Signal.unavailable("no_oracles_configured")

        observations: list[datetime] = []
        degraded = 0
        for oracle in self.oracles:
            try:
                signal = oracle.first_seen(url)
            except Exception as exc:
                # A raising oracle is a failed oracle, never a silent "no".
                log.warning("oracle %s raised: %s", type(oracle).__name__, exc)
                degraded += 1
                continue
            if signal.status is SignalStatus.PRESENT and signal.value is not None:
                observations.append(ensure_utc(signal.value))
            elif signal.degraded:
                degraded += 1

        if not observations:
            if degraded:
                return Signal.unavailable(f"unavailable_{degraded}_of_{len(self.oracles)}")
            return Signal.absent_informative("no_capture_in_any_oracle")

        if degraded and self.strict:
            return Signal.unavailable(f"strict_partial_{degraded}_of_{len(self.oracles)}")

        earliest = min(observations)
        if degraded:
            return Signal(
                SignalStatus.PRESENT, earliest, f"partial_{degraded}_of_{len(self.oracles)}"
            )
        return Signal.present(earliest)


@dataclass(slots=True)
class StaticOracle:
    """In-memory oracle: offline tests, fixtures, and the replay harness.

    ``unknown`` is injectable so a test can make a lookup *fail* rather than
    merely miss. Those two outcomes must produce different downstream behaviour,
    and a double that can only express one of them cannot test the difference.
    """

    dates: Mapping[str, datetime] = field(default_factory=dict)
    unknown: Signal[datetime] = field(
        default_factory=lambda: Signal.absent_informative("not_indexed")
    )

    def first_seen(self, url: str) -> Signal[datetime]:
        hit = self.dates.get(url)
        if hit is None:
            target = normalize_url(url)
            for key, value in self.dates.items():
                if normalize_url(key) == target:
                    hit = value
                    break
        if hit is None:
            return self.unknown
        return Signal.present(ensure_utc(hit))
