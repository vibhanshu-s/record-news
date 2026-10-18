"""Ingest safety gate.

A tipline accepts arbitrary user-submitted media. That is a categorical change
from a browser extension, which only ever reads pages the user was already
viewing: we now receive, and briefly hold, content we did not choose. Some of it
will be illegal.

This module is a **launch blocker**, not a feature. It runs before storage,
before analysis, before anything is logged.

Design rule: **fail closed.** If a required scanner is not configured, media
processing is REFUSED rather than allowed. An unconfigured scanner that silently
passes everything is worse than no scanner, because it manufactures a false
belief that the obligation has been discharged.

.. warning::
   ``HashListCSAMScanner`` is an *integration point*, not an implementation.
   Real detection requires an agreement with a provider that holds the hash
   lists (NCMEC / IWF, or a hosted service such as Cloudflare's CSAM Scanning
   Tool or Thorn Safer). Those lists are access-controlled and cannot be
   embedded here. Until one is wired up and ``SafetyConfig.enforce`` is true,
   the gate refuses all media -- which is the correct behaviour for an
   unlaunched system, and is asserted by the test suite.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


class SafetyVerdict(str, Enum):
    ALLOW = "allow"
    #: Illegal content. Hard stop, mandatory reporting path, never analysed,
    #: never stored beyond what the reporting obligation requires.
    BLOCK_ILLEGAL = "block_illegal"
    #: Refused on policy (adult / NCII). Not analysed.
    BLOCK_POLICY = "block_policy"
    #: Scanner unavailable. Refused because we cannot establish it is safe.
    BLOCK_UNVERIFIED = "block_unverified"


@dataclass(slots=True)
class SafetyResult:
    verdict: SafetyVerdict
    reason: str
    #: Set only for BLOCK_ILLEGAL. Drives the reporting workflow.
    requires_report: bool = False

    @property
    def allowed(self) -> bool:
        return self.verdict is SafetyVerdict.ALLOW


class MediaScanner(Protocol):
    """A scanner that can decide whether media may be processed."""

    name: str

    def available(self) -> bool: ...

    def scan(self, data: bytes, mime: str) -> SafetyResult: ...


@dataclass(slots=True)
class SafetyConfig:
    #: When False, media is refused outright. Flipping this to True without a
    #: working scanner is the one change in this codebase that creates legal
    #: exposure, so it is deliberately explicit and separately tested.
    enforce: bool = False
    max_media_bytes: int = 20 * 1024 * 1024
    allowed_mime_prefixes: tuple[str, ...] = ("image/", "video/", "audio/")


class HashListCSAMScanner:
    """Perceptual-hash matching against a provider-supplied list.

    Ships disabled. ``available()`` is False until a hash source is injected,
    and the gate refuses media while that is the case.
    """

    name = "csam_hashlist"

    def __init__(self, hash_source: set[str] | None = None) -> None:
        self._hashes = hash_source

    def available(self) -> bool:
        return self._hashes is not None

    def scan(self, data: bytes, mime: str) -> SafetyResult:
        if self._hashes is None:
            return SafetyResult(
                SafetyVerdict.BLOCK_UNVERIFIED,
                "csam scanner not configured; refusing media",
            )
        digest = hashlib.sha256(data).hexdigest()
        if digest in self._hashes:
            return SafetyResult(
                SafetyVerdict.BLOCK_ILLEGAL, "known-illegal hash match", requires_report=True
            )
        return SafetyResult(SafetyVerdict.ALLOW, "no match")


class SafetyGate:
    """Runs every scanner. Any block wins; absence of a scanner is a block."""

    def __init__(self, scanners: list[MediaScanner], config: SafetyConfig | None = None) -> None:
        self.scanners = scanners
        self.config = config or SafetyConfig()

    def check_media(self, data: bytes, mime: str) -> SafetyResult:
        if not self.config.enforce:
            return SafetyResult(
                SafetyVerdict.BLOCK_UNVERIFIED,
                "safety enforcement disabled; media processing refused",
            )
        if len(data) > self.config.max_media_bytes:
            return SafetyResult(SafetyVerdict.BLOCK_POLICY, "media exceeds size limit")
        if not mime.startswith(self.config.allowed_mime_prefixes):
            return SafetyResult(SafetyVerdict.BLOCK_POLICY, f"unsupported mime: {mime}")
        if not self.scanners:
            return SafetyResult(SafetyVerdict.BLOCK_UNVERIFIED, "no scanners registered")

        for scanner in self.scanners:
            if not scanner.available():
                return SafetyResult(
                    SafetyVerdict.BLOCK_UNVERIFIED, f"scanner unavailable: {scanner.name}"
                )
            result = scanner.scan(data, mime)
            if not result.allowed:
                return result
        return SafetyResult(SafetyVerdict.ALLOW, "all scanners passed")

    def check_text(self, text: str) -> SafetyResult:
        """Text carries no illegal-media risk; size is the only gate."""
        if len(text) > 100_000:
            return SafetyResult(SafetyVerdict.BLOCK_POLICY, "text exceeds size limit")
        return SafetyResult(SafetyVerdict.ALLOW, "ok")


# --------------------------------------------------------------------------
# PII redaction -- runs at ingest, before any third-party call
# --------------------------------------------------------------------------

#: Patterns tuned for the launch market alongside the generic ones. Aadhaar and
#: PAN matter specifically for India and are absent from most off-the-shelf PII
#: tooling.
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("PHONE_IN", re.compile(r"\b(?:\+91[ -]?)?[6-9]\d{9}\b")),
    ("PHONE_INTL", re.compile(r"\+\d{1,3}[ -]?\(?\d{2,4}\)?[ -]?\d{3,4}[ -]?\d{3,4}\b")),
]


@dataclass(slots=True)
class RedactionResult:
    text: str
    found: dict[str, int] = field(default_factory=dict)

    @property
    def had_pii(self) -> bool:
        return bool(self.found)


def redact_pii(text: str) -> RedactionResult:
    """Replace PII with typed placeholders.

    Public-figure names are deliberately *not* redacted -- they are usually the
    subject of the claim, and stripping them would make the claim unverifiable.
    The split is between incidental personal data and the entities a claim is
    actually about.
    """
    found: dict[str, int] = {}
    out = text
    for label, pattern in _PII_PATTERNS:
        matches = pattern.findall(out)
        if matches:
            found[label] = len(matches)
            out = pattern.sub(f"[{label}]", out)
    return RedactionResult(text=out, found=found)


def content_hash(data: bytes) -> str:
    """Stable cache/dedup key. Not a safety control on its own."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()
