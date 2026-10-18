"""Guarded server-side egress (SSRF defence).

Moving from a browser extension to a tipline turned this backend into a
general-purpose fetcher *by design* (`docs/02-architecture-v2.md` §6). Four
sources of attacker-influenced URLs now reach the socket layer, and only the
first requires the attacker to touch the product at all:

  * the link a user forwards;
  * image and ``<link>`` URLs lifted out of a page we already fetched;
  * **every search-result URL** -- own a page that ranks for a topic and have it
    302 to wherever you like, and you aim our fetcher without ever opening the
    bot. This is the one that makes SSRF here a *routine* exposure rather than
    an interactive one;
  * archive/CDX URLs, which are themselves derived from the above.

The deployment target colocates Redis and Postgres with the API on a Compose
bridge network, so ``http://172.17.0.1:6379/`` is a live, unauthenticated target
from inside the container, and ``http://169.254.169.254/`` is the cloud
instance-metadata endpoint whose IMDSv1 flavour turned an SSRF into the 2019
Capital One breach. Neither is exotic; both are the first two things any scanner
tries.

**Why a policy object and not "validate the URL, then fetch it".** The boundary
is the socket, not the string. Between "this hostname resolved to a public
address" and "we connected" sits a second resolution that the validator never
observes -- DNS rebinding, a TOCTOU on the resolver, trivially armed with a
one-second TTL. Every design that hands a validated *URL string* to requests,
httpx or curl is defeated by it, because the library resolves again. So this
module resolves exactly once, rejects the request if *any* returned A/AAAA record
is non-public, then connects to the pinned literal and presents the original
hostname only for SNI, certificate validation and the ``Host`` header.

**Redirects are the same bug a second time.** Client libraries follow redirects
inside the transport, beneath any hook the caller can install, so a 302 to
``http://169.254.169.254/latest/meta-data/`` bypasses a front-door check
entirely. Redirect following is therefore implemented here, hop by hop, with a
full re-validation (scheme, port, denylist, resolution, pinning) at every hop.

**Nothing in this module raises for a network or policy failure.** A blocked or
broken fetch returns ``EgressResult(ok=False, ...)``. A guard that raises gets
wrapped in a bare ``except`` somewhere upstream and quietly becomes an allow.

Tunables, and what each one is defending against:

``allowed_schemes``
    Checked *before* resolution, so ``file://``, ``gopher://`` (CRLF smuggling
    into Redis) and ``dict://`` never reach the resolver at all.
``allowed_ports``
    A public IP is not a safe target if it fronts 6379 or 9200. Restricting to
    the web ports costs us the vanishingly rare ``:8080`` news site and removes
    a whole class of protocol-confusion target.
``max_redirects``
    Bounds redirect loops and, more importantly, bounds how many resolutions one
    inbound URL can force us to perform.
``max_bytes``
    Response cap. Combined with ``Accept-Encoding: identity`` it defeats both the
    endless-stream and the decompression-bomb shapes of memory exhaustion.
``deadline``
    One wall-clock budget for the whole redirect chain, not per hop, so N slow
    hops cannot multiply into N x timeout.
``denied_hosts`` / ``denied_host_suffixes`` / ``host_denied``
    Names that resolve to public addresses today but front internal services
    (split-horizon DNS, ``*.internal``, Kubernetes ``*.svc.cluster.local``). IP
    validation cannot see these; only a name policy can.

The address classifier is a pure function over a string so the block table can be
enumerated exhaustively in tests with no sockets and no DNS.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import ssl
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from http.client import HTTPConnection, HTTPSConnection
from typing import Protocol
from urllib.parse import urljoin, urlsplit

log = logging.getLogger(__name__)

#: 301/302/303 rewrite the method, 307/308 preserve it. We only ever GET or
#: HEAD, so the distinction does not matter here -- but every one of them is a
#: fresh, attacker-chosen URL and must be re-validated identically.
REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})

_DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}


class DenyReason(str, Enum):
    """Why a fetch was refused. Recorded, not raised.

    Kept fine-grained because these are the highest-signal security telemetry the
    service produces: a spike in ``LINK_LOCAL`` from search-result URLs is an
    active metadata-exfiltration attempt, and it is indistinguishable from a
    spike in ``DNS_FAILURE`` if both collapse to "fetch failed".
    """

    URL_MALFORMED = "url_malformed"
    SCHEME_NOT_ALLOWED = "scheme_not_allowed"
    PORT_NOT_ALLOWED = "port_not_allowed"
    NO_HOST = "no_host"
    HOST_DENYLISTED = "host_denylisted"
    DNS_FAILURE = "dns_failure"
    NO_ADDRESSES = "no_addresses"
    INVALID_ADDRESS = "invalid_address"
    UNSPECIFIED_ADDRESS = "unspecified_address"
    LOOPBACK = "loopback"
    PRIVATE_ADDRESS = "private_address"
    LINK_LOCAL = "link_local"
    UNIQUE_LOCAL = "unique_local"
    CARRIER_GRADE_NAT = "carrier_grade_nat"
    MULTICAST = "multicast"
    RESERVED = "reserved"
    TOO_MANY_REDIRECTS = "too_many_redirects"
    REDIRECT_WITHOUT_LOCATION = "redirect_without_location"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    TRANSPORT_ERROR = "transport_error"


# --------------------------------------------------------------------------
# Address classification -- pure, table-driven, exhaustively testable
# --------------------------------------------------------------------------

#: Ordered most-specific-first so the reported reason is the useful one:
#: 169.254.169.254 must read as LINK_LOCAL (metadata), not as a generic
#: RESERVED, or the telemetry above stops distinguishing attack from noise.
_V4_BLOCKS: tuple[tuple[ipaddress.IPv4Network, DenyReason], ...] = (
    (ipaddress.IPv4Network("0.0.0.0/8"), DenyReason.UNSPECIFIED_ADDRESS),
    (ipaddress.IPv4Network("127.0.0.0/8"), DenyReason.LOOPBACK),
    (ipaddress.IPv4Network("169.254.0.0/16"), DenyReason.LINK_LOCAL),
    (ipaddress.IPv4Network("10.0.0.0/8"), DenyReason.PRIVATE_ADDRESS),
    (ipaddress.IPv4Network("172.16.0.0/12"), DenyReason.PRIVATE_ADDRESS),
    (ipaddress.IPv4Network("192.168.0.0/16"), DenyReason.PRIVATE_ADDRESS),
    (ipaddress.IPv4Network("100.64.0.0/10"), DenyReason.CARRIER_GRADE_NAT),
    # 192.0.0.0/24 carries NAT64/DS-Lite well-known addresses; 198.18/15 is the
    # benchmarking range that some appliances answer on.
    (ipaddress.IPv4Network("192.0.0.0/24"), DenyReason.RESERVED),
    (ipaddress.IPv4Network("192.0.2.0/24"), DenyReason.RESERVED),
    (ipaddress.IPv4Network("198.18.0.0/15"), DenyReason.RESERVED),
    (ipaddress.IPv4Network("198.51.100.0/24"), DenyReason.RESERVED),
    (ipaddress.IPv4Network("203.0.113.0/24"), DenyReason.RESERVED),
    (ipaddress.IPv4Network("224.0.0.0/4"), DenyReason.MULTICAST),
    (ipaddress.IPv4Network("240.0.0.0/4"), DenyReason.RESERVED),
)

_V6_BLOCKS: tuple[tuple[ipaddress.IPv6Network, DenyReason], ...] = (
    (ipaddress.IPv6Network("::/128"), DenyReason.UNSPECIFIED_ADDRESS),
    (ipaddress.IPv6Network("::1/128"), DenyReason.LOOPBACK),
    (ipaddress.IPv6Network("fc00::/7"), DenyReason.UNIQUE_LOCAL),
    (ipaddress.IPv6Network("fe80::/10"), DenyReason.LINK_LOCAL),
    (ipaddress.IPv6Network("ff00::/8"), DenyReason.MULTICAST),
    (ipaddress.IPv6Network("100::/64"), DenyReason.RESERVED),
    (ipaddress.IPv6Network("2001:db8::/32"), DenyReason.RESERVED),
)

#: RFC 6052 NAT64. An address in this prefix is a v4 destination wearing a v6
#: costume; the low 32 bits are the real target and must be classified as v4.
_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")

_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def classify_address(address: str | _IPAddress) -> DenyReason | None:
    """Return why this address is off-limits, or ``None`` if it may be reached.

    Pure. No DNS, no sockets, no policy state -- the block table is the whole
    behaviour, which is what makes it worth enumerating in tests rather than
    trusting.

    The v6 handling is the part that is easy to get wrong and is the reason this
    is not a one-line ``ip.is_private`` call. ``::ffff:169.254.169.254``,
    ``2002:a9fe:a9fe::`` (6to4) and ``64:ff9b::a9fe:a9fe`` (NAT64) all route to
    the metadata service while being, syntactically, ordinary global v6
    addresses. Each embedded form is unwrapped and re-classified as v4.
    """
    if isinstance(address, str):
        try:
            ip: _IPAddress = ipaddress.ip_address(address.strip().strip("[]"))
        except ValueError:
            return DenyReason.INVALID_ADDRESS
    else:
        ip = address

    if isinstance(ip, ipaddress.IPv6Address):
        return _classify_v6(ip)
    return _classify_v4(ip)


def _classify_v4(ip: ipaddress.IPv4Address) -> DenyReason | None:
    for net, reason in _V4_BLOCKS:
        if ip in net:
            return reason
    # Backstop: the table above is explicit for auditability, but a range added
    # to the stdlib registry after this file was written should still be denied.
    if ip.is_private or ip.is_reserved or ip.is_multicast or ip.is_link_local:
        return DenyReason.RESERVED
    return None


def _classify_v6(ip: ipaddress.IPv6Address) -> DenyReason | None:
    for embedded in _embedded_v4(ip):
        reason = _classify_v4(embedded)
        if reason is not None:
            return reason

    for net, reason in _V6_BLOCKS:
        if ip in net:
            return reason
    if ip.is_private or ip.is_reserved or ip.is_multicast or ip.is_link_local:
        return DenyReason.RESERVED
    return None


def _embedded_v4(ip: ipaddress.IPv6Address) -> tuple[ipaddress.IPv4Address, ...]:
    """Every v4 destination reachable through this v6 address.

    Teredo yields two (server and client); both are real destinations and both
    are checked, because a Teredo address whose *server* half is 127.0.0.1 is
    not something we want to hand to the kernel either.
    """
    found: list[ipaddress.IPv4Address] = []
    if ip.ipv4_mapped is not None:
        found.append(ip.ipv4_mapped)
    if ip.sixtofour is not None:
        found.append(ip.sixtofour)
    if ip.teredo is not None:
        found.extend(ip.teredo)
    if ip in _NAT64:
        found.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return tuple(found)


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EgressPolicy:
    allowed_schemes: frozenset[str] = frozenset({"http", "https"})
    allowed_ports: frozenset[int] = frozenset({80, 443})
    max_redirects: int = 3
    max_bytes: int = 2_000_000
    #: Whole-chain budget. Per-hop timeouts multiply; this one does not.
    deadline_seconds: float = 8.0
    user_agent: str = "misinfo-intel-tipline/0.1 (+verification fetcher)"
    #: Split-horizon and container-DNS names. These resolve to public-looking
    #: addresses in some environments and to the service mesh in others, so the
    #: IP check alone cannot be relied on to catch them.
    denied_hosts: frozenset[str] = frozenset(
        {
            "localhost",
            "localhost.localdomain",
            "metadata",
            "metadata.google.internal",
            "instance-data",
            "redis",
            "postgres",
            "db",
            "api",
            "bot",
        }
    )
    denied_host_suffixes: tuple[str, ...] = (
        ".internal",
        ".local",
        ".localdomain",
        ".localhost",
        ".svc",
        ".cluster.local",
        ".onion",
    )
    #: Escape hatch for deployment-specific names (a private CDN origin, a
    #: staging host) without recompiling the frozen defaults.
    host_denied: Callable[[str], bool] | None = None

    def host_is_denied(self, host: str) -> bool:
        name = host.rstrip(".").lower()
        if name in self.denied_hosts:
            return True
        if any(name.endswith(sfx) for sfx in self.denied_host_suffixes):
            return True
        return bool(self.host_denied and self.host_denied(name))


# --------------------------------------------------------------------------
# Injectable resolution and transport
# --------------------------------------------------------------------------


class Resolver(Protocol):
    """Hostname -> addresses. Injectable so the guard is testable without DNS.

    Returning *all* records rather than one is deliberate: a name that answers
    with a public address and a private one is not half-safe, it is a rebinding
    attempt with the second half already staged.
    """

    def resolve(self, host: str, port: int) -> Sequence[str]: ...


class SystemResolver:
    def resolve(self, host: str, port: int) -> Sequence[str]:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        seen: list[str] = []
        for info in infos:
            # Scope ids ("fe80::1%eth0") are not addresses; strip before parsing.
            addr = str(info[4][0]).split("%", 1)[0]
            if addr not in seen:
                seen.append(addr)
        return seen


@dataclass(frozen=True, slots=True)
class PinnedRequest:
    """A request that has already passed policy. ``ip`` is authoritative.

    The transport must connect to ``ip`` and must not consult ``host`` for
    anything except SNI, certificate validation and the ``Host`` header. That
    split is the entire anti-rebinding property, so it lives in the type.
    """

    method: str
    scheme: str
    host: str
    port: int
    ip: str
    target: str
    headers: tuple[tuple[str, str], ...]
    timeout: float
    max_bytes: int


@dataclass(frozen=True, slots=True)
class RawResponse:
    status: int
    headers: tuple[tuple[str, str], ...]
    body: bytes
    truncated: bool

    def header(self, name: str) -> str:
        key = name.lower()
        for k, v in self.headers:
            if k.lower() == key:
                return v
        return ""


class Transport(Protocol):
    """One request, no redirect following, no re-resolution.

    Redirect following deliberately does *not* live here: every mainstream client
    follows redirects below the level any caller-supplied hook can inspect, which
    is precisely how front-door URL validation gets bypassed.
    """

    def send(self, request: PinnedRequest) -> RawResponse: ...


class _PinnedMixin:
    """Connect to the validated literal while keeping the real hostname.

    ``HTTPConnection.connect`` calls ``self._create_connection((self.host,
    self.port), ...)``. Overriding that -- rather than passing the IP as
    ``host`` -- keeps ``self.host`` set to the hostname, so ``http.client``
    still emits the correct ``Host`` header and ``HTTPSConnection`` still passes
    the hostname as ``server_hostname``, preserving certificate validation. The
    obvious alternative (connect to the IP, patch the Host header afterwards)
    silently disables hostname verification on TLS.
    """

    pinned_ip: str = ""
    port: int

    def _create_connection(
        self,
        address: tuple[str, int],
        timeout: float | None,
        source_address: tuple[str, int] | None,
    ) -> socket.socket:
        _host, port = address
        return socket.create_connection((self.pinned_ip, port), timeout, source_address)


class _PinnedHTTPConnection(_PinnedMixin, HTTPConnection):
    pass


class _PinnedHTTPSConnection(_PinnedMixin, HTTPSConnection):
    pass


@dataclass(slots=True)
class SocketTransport:
    """Default transport: ``http.client`` over a pinned socket.

    stdlib rather than httpx because the requirement is control over the
    address the socket connects to, and every high-level client abstracts
    exactly that away.
    """

    ssl_context: ssl.SSLContext | None = None

    def send(self, request: PinnedRequest) -> RawResponse:
        conn = self._connect(request)
        try:
            conn.request(request.method, request.target, headers=dict(request.headers))
            resp = conn.getresponse()
            # +1 byte so "exactly at the cap" is distinguishable from "cut off".
            body = resp.read(request.max_bytes + 1)
            truncated = len(body) > request.max_bytes
            return RawResponse(
                status=resp.status,
                headers=tuple(resp.getheaders()),
                body=body[: request.max_bytes],
                truncated=truncated,
            )
        finally:
            conn.close()

    def _connect(self, request: PinnedRequest) -> HTTPConnection:
        conn: HTTPConnection
        if request.scheme == "https":
            ctx = self.ssl_context or ssl.create_default_context()
            conn = _PinnedHTTPSConnection(
                request.host, port=request.port, timeout=request.timeout, context=ctx
            )
        else:
            conn = _PinnedHTTPConnection(
                request.host, port=request.port, timeout=request.timeout
            )
        conn.pinned_ip = request.ip  # type: ignore[attr-defined]
        return conn


# --------------------------------------------------------------------------
# Validation result
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Target:
    url: str
    scheme: str
    host: str
    port: int
    target: str
    #: The address we will connect to. Chosen once and never recomputed.
    ip: str
    addresses: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class UrlDecision:
    target: Target | None = None
    reason: DenyReason | None = None
    detail: str = ""

    @property
    def allowed(self) -> bool:
        return self.target is not None


@dataclass(frozen=True, slots=True)
class EgressResult:
    """Outcome of a guarded fetch. Never an exception, never a bare ``None``.

    ``hops`` is retained because a chain that ends at a public address after
    passing through three redirects is a different risk profile from a direct
    fetch, and the evidence-snapshot obligation (§7 S7) needs the chain, not the
    endpoint.
    """

    url: str
    ok: bool = False
    reason: DenyReason | None = None
    detail: str = ""
    status: int = 0
    final_url: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""
    truncated: bool = False
    hops: tuple[str, ...] = ()
    elapsed: float = 0.0

    def header(self, name: str) -> str:
        return self.headers.get(name.lower(), "")


# --------------------------------------------------------------------------
# The guard
# --------------------------------------------------------------------------


@dataclass(slots=True)
class GuardedEgress:
    """Policy object every outbound fetch in this service must pass through.

    Constructed once and shared. It holds no per-request state, so it is safe to
    reuse across threads as long as the injected transport is.
    """

    policy: EgressPolicy = field(default_factory=EgressPolicy)
    resolver: Resolver = field(default_factory=SystemResolver)
    transport: Transport = field(default_factory=SocketTransport)

    # ---- validation ------------------------------------------------------

    def validate(self, url: str) -> UrlDecision:
        """Scheme -> port -> name policy -> single resolution -> every record.

        The order is load-bearing. Scheme is checked before anything else so a
        ``file://`` or ``gopher://`` URL never reaches the resolver, where it
        would at best waste a lookup and at worst leak the target of an internal
        probe to a DNS log the attacker controls.
        """
        try:
            parts = urlsplit(url)
        except ValueError as exc:
            return UrlDecision(reason=DenyReason.URL_MALFORMED, detail=str(exc))

        scheme = parts.scheme.lower()
        if scheme not in self.policy.allowed_schemes:
            return UrlDecision(reason=DenyReason.SCHEME_NOT_ALLOWED, detail=scheme or "<none>")

        try:
            explicit_port = parts.port
            host = parts.hostname
        except ValueError as exc:
            return UrlDecision(reason=DenyReason.URL_MALFORMED, detail=str(exc))

        if not host:
            return UrlDecision(reason=DenyReason.NO_HOST, detail=url)
        host = host.rstrip(".").lower()

        port = explicit_port if explicit_port is not None else _DEFAULT_PORTS[scheme]
        if port not in self.policy.allowed_ports:
            return UrlDecision(reason=DenyReason.PORT_NOT_ALLOWED, detail=str(port))

        if self.policy.host_is_denied(host):
            return UrlDecision(reason=DenyReason.HOST_DENYLISTED, detail=host)

        addresses = self._addresses(host, port)
        if isinstance(addresses, DenyReason):
            return UrlDecision(reason=addresses, detail=host)
        if not addresses:
            return UrlDecision(reason=DenyReason.NO_ADDRESSES, detail=host)

        for addr in addresses:
            reason = classify_address(addr)
            if reason is not None:
                # Deny on *any* bad record, not just the one we would have used.
                # A mixed answer is a staged rebind, not a partially safe host.
                return UrlDecision(reason=reason, detail=f"{host} -> {addr}")

        target = parts.path or "/"
        if parts.query:
            target = f"{target}?{parts.query}"

        return UrlDecision(
            target=Target(
                url=url,
                scheme=scheme,
                host=host,
                port=port,
                target=target,
                ip=addresses[0],
                addresses=tuple(addresses),
            )
        )

    def _addresses(self, host: str, port: int) -> list[str] | DenyReason:
        """Literal hosts skip DNS entirely; there is nothing to rebind."""
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            return [host]

        try:
            return list(self.resolver.resolve(host, port))
        except Exception as exc:
            log.debug("resolution failed for %s: %s", host, exc)
            return DenyReason.DNS_FAILURE

    # ---- fetch -----------------------------------------------------------

    def fetch(
        self,
        url: str,
        *,
        method: str = "GET",
        extra_headers: Mapping[str, str] | None = None,
        deadline_seconds: float | None = None,
    ) -> EgressResult:
        """Fetch ``url``, re-validating at every redirect hop. Never raises."""
        started = time.monotonic()
        budget = deadline_seconds if deadline_seconds is not None else self.policy.deadline_seconds
        deadline = started + budget
        hops: list[str] = []
        current = url

        for _ in range(self.policy.max_redirects + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._fail(url, DenyReason.DEADLINE_EXCEEDED, current, hops, started)

            decision = self.validate(current)
            if decision.target is None:
                assert decision.reason is not None
                return self._fail(
                    url, decision.reason, current, hops, started, detail=decision.detail
                )

            hops.append(current)
            request = self._build(decision.target, method, extra_headers, remaining)
            try:
                raw = self.transport.send(request)
            except TimeoutError as exc:
                return self._fail(
                    url, DenyReason.DEADLINE_EXCEEDED, current, hops, started, detail=str(exc)
                )
            except Exception as exc:
                # Connection refused, TLS failure, malformed response. A broken
                # fetch is a non-result; it is never allowed to look like one.
                log.debug("transport error for %s: %s", current, exc)
                return self._fail(
                    url,
                    DenyReason.TRANSPORT_ERROR,
                    current,
                    hops,
                    started,
                    detail=f"{type(exc).__name__}: {exc}",
                )

            if raw.status in REDIRECT_STATUSES:
                location = raw.header("location")
                if not location:
                    return self._fail(
                        url, DenyReason.REDIRECT_WITHOUT_LOCATION, current, hops, started
                    )
                # Relative Locations are common and legal; resolve against the
                # hop we are actually on, then re-validate from scratch.
                current = urljoin(current, location)
                continue

            return EgressResult(
                url=url,
                ok=True,
                status=raw.status,
                final_url=current,
                headers={k.lower(): v for k, v in raw.headers},
                body=raw.body,
                truncated=raw.truncated,
                hops=tuple(hops),
                elapsed=time.monotonic() - started,
            )

        return self._fail(url, DenyReason.TOO_MANY_REDIRECTS, current, hops, started)

    def _build(
        self,
        target: Target,
        method: str,
        extra_headers: Mapping[str, str] | None,
        remaining: float,
    ) -> PinnedRequest:
        headers: dict[str, str] = {
            "User-Agent": self.policy.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.8,*/*;q=0.5",
            # No gzip: a 10KB body that inflates to 10GB costs the attacker
            # nothing and the size cap cannot see it until after decompression.
            "Accept-Encoding": "identity",
            "Connection": "close",
        }
        if extra_headers:
            headers.update(extra_headers)
        return PinnedRequest(
            method=method,
            scheme=target.scheme,
            host=target.host,
            port=target.port,
            ip=target.ip,
            target=target.target,
            headers=tuple(headers.items()),
            timeout=max(0.05, remaining),
            max_bytes=self.policy.max_bytes,
        )

    @staticmethod
    def _fail(
        url: str,
        reason: DenyReason,
        current: str,
        hops: list[str],
        started: float,
        *,
        detail: str = "",
    ) -> EgressResult:
        return EgressResult(
            url=url,
            ok=False,
            reason=reason,
            detail=detail,
            final_url=current,
            hops=tuple(hops),
            elapsed=time.monotonic() - started,
        )
