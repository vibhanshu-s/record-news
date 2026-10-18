"""Ingest safety.

The fail-closed tests are the most important in the suite. A scanner that
silently passes everything is worse than no scanner, because it manufactures a
false belief that a legal obligation has been discharged.
"""

from __future__ import annotations

import pytest

from services.ingest.safety import (
    HashListCSAMScanner,
    SafetyConfig,
    SafetyGate,
    SafetyVerdict,
    content_hash,
    redact_pii,
)


class TestFailClosed:
    def test_media_refused_when_enforcement_disabled(self):
        gate = SafetyGate(scanners=[HashListCSAMScanner(set())])
        result = gate.check_media(b"\xff\xd8\xff", "image/jpeg")
        assert result.verdict is SafetyVerdict.BLOCK_UNVERIFIED
        assert not result.allowed

    def test_media_refused_when_no_scanners_registered(self):
        gate = SafetyGate(scanners=[], config=SafetyConfig(enforce=True))
        assert gate.check_media(b"data", "image/jpeg").verdict is SafetyVerdict.BLOCK_UNVERIFIED

    def test_media_refused_when_scanner_unconfigured(self):
        # hash_source=None means "no list injected" -> unavailable -> refuse.
        gate = SafetyGate(scanners=[HashListCSAMScanner(None)], config=SafetyConfig(enforce=True))
        result = gate.check_media(b"data", "image/jpeg")
        assert result.verdict is SafetyVerdict.BLOCK_UNVERIFIED
        assert "unavailable" in result.reason

    def test_allows_only_when_fully_configured(self):
        gate = SafetyGate(scanners=[HashListCSAMScanner(set())], config=SafetyConfig(enforce=True))
        assert gate.check_media(b"clean", "image/jpeg").allowed

    def test_known_hash_blocks_and_flags_for_report(self):
        import hashlib

        payload = b"known-bad"
        digest = hashlib.sha256(payload).hexdigest()
        gate = SafetyGate(
            scanners=[HashListCSAMScanner({digest})], config=SafetyConfig(enforce=True)
        )
        result = gate.check_media(payload, "image/jpeg")
        assert result.verdict is SafetyVerdict.BLOCK_ILLEGAL
        assert result.requires_report is True


class TestPolicyGates:
    def test_oversize_media_refused(self):
        gate = SafetyGate(
            scanners=[HashListCSAMScanner(set())],
            config=SafetyConfig(enforce=True, max_media_bytes=10),
        )
        assert gate.check_media(b"x" * 11, "image/jpeg").verdict is SafetyVerdict.BLOCK_POLICY

    def test_unsupported_mime_refused(self):
        gate = SafetyGate(
            scanners=[HashListCSAMScanner(set())], config=SafetyConfig(enforce=True)
        )
        assert (
            gate.check_media(b"MZ", "application/x-msdownload").verdict is SafetyVerdict.BLOCK_POLICY
        )

    def test_text_allowed_and_bounded(self):
        gate = SafetyGate(scanners=[])
        assert gate.check_text("a normal claim").allowed
        assert not gate.check_text("x" * 100_001).allowed


class TestPIIRedaction:
    @pytest.mark.parametrize(
        ("text", "label"),
        [
            ("mail me at ravi.kumar@example.com now", "EMAIL"),
            ("my aadhaar is 1234 5678 9012 ok", "AADHAAR"),
            ("pan ABCDE1234F here", "PAN"),
            ("call me on 9876543210 today", "PHONE_IN"),
        ],
    )
    def test_detects_and_replaces(self, text, label):
        result = redact_pii(text)
        assert label in result.found
        assert f"[{label}]" in result.text
        assert result.had_pii

    def test_leaves_claims_intact(self):
        text = "The health ministry said 3,000 people were affected in Bihar last year."
        result = redact_pii(text)
        assert result.text == text
        assert not result.had_pii

    def test_public_figures_are_not_redacted(self):
        """Redacting claim subjects would make the claim unverifiable."""
        text = "Narendra Modi announced the policy on Tuesday."
        assert redact_pii(text).text == text


class TestHashing:
    def test_stable_and_distinct(self):
        assert content_hash(b"abc") == content_hash(b"abc")
        assert content_hash(b"abc") != content_hash(b"abd")
