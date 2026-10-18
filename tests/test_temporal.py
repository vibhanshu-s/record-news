"""Tests for temporal attestation.

The governing invariant, stated once: **a page's claim about its own date may
never establish precedence.** Most of what follows is that sentence expressed as
executable assertions from a different angle each time -- because the failure it
guards against (one meta tag set to 2016 empties the evidence set) is silent,
cheap, and indistinguishable from a normal result unless something checks.

The second invariant: **a failed lookup is not an observation of absence.** A
timeout that reads as "never archived" admits forged evidence; the same timeout
under ``require_attested_date`` excludes genuine evidence. Both directions are
tested.

Everything here runs offline. Network access is exercised through injected
``httpx.MockTransport`` clients only.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from services.pipeline.contracts.types import (
    Claim,
    EvidenceItem,
    FrameFlag,
    InadmissibleReason,
    Signal,
    SignalStatus,
    SourceTier,
)
from services.pipeline.retrieval.admissibility import (
    AdmissibilityConfig,
    FirstSeenOracle,
    assess,
)
from services.pipeline.temporal.archive import (
    CDX_ENDPOINT,
    CompositeOracle,
    StaticOracle,
    WaybackOracle,
    normalize_url,
    parse_wayback_timestamp,
    timestamp_from_cdx,
    timestamp_from_redirect,
)
from services.pipeline.temporal.dating import (
    Attestation,
    DateCandidate,
    DateSource,
    DisplacementReport,
    TemporalContext,
    apply_resolution,
    extract_date_candidates,
    make_candidate,
    observation,
    parse_date,
    resolve_claim_date,
    score_displacement,
)

NOW = datetime(2026, 8, 14, tzinfo=UTC)
OLD = datetime(2016, 1, 4, tzinfo=UTC)


def _at(year: int, month: int = 1, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _cdx(*rows: tuple[str, str], fields: tuple[str, ...] = ("timestamp", "original", "statuscode")):
    """CDX ``output=json``: a header row followed by value rows."""
    header = list(fields)
    body = [[ts, "http://example.com/story", status] for ts, status in rows]
    return [header, *body]


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


class TestParsing:
    def test_iso_with_zone(self):
        assert parse_date("2019-03-12T10:00:00Z") == datetime(2019, 3, 12, 10, tzinfo=UTC)

    def test_naive_iso_is_treated_as_utc(self):
        parsed = parse_date("2019-03-12T10:00:00")
        assert parsed is not None and parsed.tzinfo is not None

    def test_offset_is_normalised_not_discarded(self):
        assert parse_date("2016-01-04T09:00:00+05:30") == datetime(2016, 1, 4, 3, 30, tzinfo=UTC)

    def test_day_month_year_text(self):
        assert parse_date("4 January 2016") == OLD

    def test_month_day_year_text(self):
        assert parse_date("January 4, 2016") == OLD

    def test_ordinal_suffix(self):
        assert parse_date("4th January 2016") == OLD

    def test_date_embedded_in_a_sentence(self):
        assert parse_date("Published on 12 March 2019 by the desk") == _at(2019, 3, 12)

    def test_ambiguous_numeric_date_is_refused(self):
        """03/04/2019 is either 3 April or March 4. Guessing moves it 11 months."""
        assert parse_date("03/04/2019") is None

    def test_unambiguous_numeric_date_is_accepted(self):
        assert parse_date("25/03/2019") == _at(2019, 3, 25)
        assert parse_date("03/25/2019") == _at(2019, 3, 25)

    def test_impossible_calendar_date_is_refused(self):
        assert parse_date("31 February 2019") is None

    def test_bare_year_is_not_a_date(self):
        assert parse_date("2019") is None

    def test_garbage_returns_none_rather_than_raising(self):
        for junk in ("", "   ", "not a date", "9999999999999999999999"):
            assert parse_date(junk) is None

    def test_pre_web_dates_are_rejected_as_candidates(self):
        assert make_candidate("1970-01-01", DateSource.META_TAG) is None

    def test_far_future_dates_are_rejected_as_candidates(self):
        assert make_candidate("2099-01-01", DateSource.META_TAG, now=NOW) is None

    def test_granularity_lowers_parse_confidence(self):
        precise = make_candidate("2019-03-12T10:00:00Z", DateSource.META_TAG)
        coarse = make_candidate("2019-03-12", DateSource.META_TAG)
        assert precise is not None and coarse is not None
        assert precise.confidence > coarse.confidence


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

PAGE = """
<html><head>
<meta property="article:published_time" content="2016-01-04T09:00:00Z">
<meta name="article:modified_time" content="2024-05-05T09:00:00Z">
<script type="application/ld+json">
{"@graph": [{"@type": "NewsArticle", "datePublished": "2016-01-04T09:00:00Z"}]}
</script>
</head><body>
<time datetime="2016-01-04">4 January 2016</time>
<p>Published on 4 January 2016 by the newsroom.</p>
<p>The 2019 general election was a landmark event.</p>
</body></html>
"""


class TestExtraction:
    def test_every_surface_is_found(self):
        found = {c.source for c in extract_date_candidates(PAGE, url="https://x.test/a/b")}
        assert {
            DateSource.META_TAG,
            DateSource.JSON_LD,
            DateSource.TIME_ELEMENT,
            DateSource.VISIBLE_TEXT,
        } <= found

    def test_url_slug_is_its_own_surface(self):
        found = extract_date_candidates("", url="https://x.test/2019/03/12/headline")
        assert [c.source for c in found] == [DateSource.URL_SLUG]
        assert found[0].value == _at(2019, 3, 12)

    def test_month_granular_slug_is_pinned_to_the_first(self):
        found = extract_date_candidates("", url="https://x.test/2019/03/headline")
        assert found[0].value == _at(2019, 3, 1)
        assert found[0].confidence < 0.9

    def test_modified_time_is_not_a_publication_date(self):
        """It legitimately diverges by years and would poison consistency checks."""
        values = {c.value for c in extract_date_candidates(PAGE)}
        assert datetime(2024, 5, 5, 9, tzinfo=UTC) not in values

    def test_body_dates_without_a_publication_cue_are_ignored(self):
        found = extract_date_candidates("<p>The 4 January 2016 summit was cancelled.</p>")
        assert found == []

    def test_plain_text_is_accepted_as_well_as_html(self):
        found = extract_date_candidates("Forwarded message. Published: 4 January 2016.")
        assert [c.source for c in found] == [DateSource.VISIBLE_TEXT]

    def test_json_ld_is_not_also_read_as_visible_text(self):
        found = extract_date_candidates(PAGE)
        assert not any(
            c.source is DateSource.VISIBLE_TEXT and c.value.hour == 9 for c in found
        )

    def test_malformed_markup_degrades_instead_of_raising(self):
        broken = '<html><meta property="article:published_time" content="2016-01-04"><p>x'
        assert any(c.source is DateSource.META_TAG for c in extract_date_candidates(broken))

    def test_empty_document_is_safe(self):
        assert extract_date_candidates("") == []

    def test_candidates_are_ordered_by_authority(self):
        found = extract_date_candidates(PAGE, url="https://x.test/2019/03/12/a")
        ranks = [c.rank for c in found]
        assert ranks == sorted(ranks, reverse=True)


# --------------------------------------------------------------------------
# Authoritativeness
# --------------------------------------------------------------------------


class TestAuthoritativeness:
    def test_no_self_asserted_surface_may_establish_precedence(self):
        for source in DateSource:
            candidate = DateCandidate(value=OLD, source=source)
            if candidate.attestation is Attestation.SELF_ASSERTED:
                assert not candidate.establishes_precedence

    def test_every_observed_source_outranks_every_self_asserted_one(self):
        observed = [DateCandidate(OLD, s) for s in DateSource if _is(s, Attestation.OBSERVED)]
        asserted = [DateCandidate(OLD, s) for s in DateSource if _is(s, Attestation.SELF_ASSERTED)]
        assert observed and asserted
        assert min(c.rank for c in observed) > max(c.rank for c in asserted)

    def test_registry_creation_is_bounded_not_observed(self):
        """A domain's birthday says the page cannot be older, not that it existed."""
        candidate = DateCandidate(OLD, DateSource.REGISTRY_CREATION)
        assert candidate.attestation is Attestation.BOUNDED
        assert not candidate.establishes_precedence


def _is(source: DateSource, attestation: Attestation) -> bool:
    return DateCandidate(OLD, source).attestation is attestation


# --------------------------------------------------------------------------
# Resolution -- the core contract
# --------------------------------------------------------------------------


class TestResolveClaimDate:
    def test_self_asserted_only_resolves_to_nothing(self):
        """The whole attack in one assertion: a meta tag is not a date."""
        resolution = resolve_claim_date(extract_date_candidates(PAGE))
        assert resolution.resolved is None
        assert resolution.attested is False
        assert resolution.asserted == datetime(2016, 1, 4, 9, tzinfo=UTC)
        assert resolution.reason == "self_asserted_only"

    def test_minimum_is_taken_over_observations(self):
        candidates = [
            observation(_at(2019, 5, 1), DateSource.ARCHIVE_CAPTURE),
            observation(_at(2019, 3, 12), DateSource.CRAWL_FIRST_SEEN),
            observation(_at(2020, 1, 1), DateSource.CERTIFICATE_TRANSPARENCY),
        ]
        resolution = resolve_claim_date(candidates)
        assert resolution.resolved == _at(2019, 3, 12)
        assert resolution.source is DateSource.CRAWL_FIRST_SEEN

    def test_an_earlier_self_assertion_cannot_lower_the_resolved_date(self):
        candidates = [
            observation(_at(2026, 7, 1)),
            DateCandidate(OLD, DateSource.META_TAG),
            DateCandidate(OLD, DateSource.JSON_LD),
            DateCandidate(OLD, DateSource.URL_SLUG),
        ]
        assert resolve_claim_date(candidates).resolved == _at(2026, 7, 1)

    def test_a_bounded_date_cannot_lower_the_resolved_date_either(self):
        candidates = [
            observation(_at(2026, 7, 1)),
            DateCandidate(_at(2025, 1, 1), DateSource.REGISTRY_CREATION),
        ]
        resolution = resolve_claim_date(candidates)
        assert resolution.resolved == _at(2026, 7, 1)
        assert resolution.floor == _at(2025, 1, 1)

    def test_backdating_is_detected(self):
        candidates = [observation(_at(2026, 7, 1)), DateCandidate(OLD, DateSource.META_TAG)]
        resolution = resolve_claim_date(candidates)
        assert resolution.backdated is True
        assert resolution.backdate_margin is not None
        assert resolution.backdate_margin > timedelta(days=3000)
        assert resolution.reason == "attested_backdate_suspected"

    def test_publication_lag_within_tolerance_is_not_backdating(self):
        """Archives crawl late. A three-day gap is normal, not a forgery."""
        candidates = [
            observation(_at(2026, 7, 4)),
            DateCandidate(_at(2026, 7, 1), DateSource.META_TAG),
        ]
        assert resolve_claim_date(candidates).backdated is False

    def test_a_bound_can_refute_an_assertion_with_no_capture_at_all(self):
        candidates = [
            DateCandidate(OLD, DateSource.META_TAG),
            DateCandidate(_at(2025, 6, 1), DateSource.REGISTRY_CREATION),
        ]
        resolution = resolve_claim_date(candidates)
        assert resolution.resolved is None
        assert resolution.backdated is True

    def test_disagreeing_self_asserted_surfaces_are_flagged(self):
        candidates = [
            DateCandidate(OLD, DateSource.META_TAG),
            DateCandidate(_at(2026, 7, 12), DateSource.URL_SLUG),
        ]
        assert resolve_claim_date(candidates).self_inconsistent is True

    def test_agreeing_self_asserted_surfaces_are_not_flagged(self):
        candidates = [
            DateCandidate(OLD, DateSource.META_TAG),
            DateCandidate(OLD, DateSource.JSON_LD),
        ]
        assert resolve_claim_date(candidates).self_inconsistent is False

    def test_confidence_is_zero_without_an_observation(self):
        candidates = [DateCandidate(OLD, s) for s in (DateSource.META_TAG, DateSource.JSON_LD)]
        assert resolve_claim_date(candidates).confidence == 0.0

    def test_two_independent_observers_beat_one(self):
        one = resolve_claim_date([observation(_at(2019, 3, 12))])
        two = resolve_claim_date(
            [
                observation(_at(2019, 3, 12), DateSource.ARCHIVE_CAPTURE),
                observation(_at(2019, 3, 14), DateSource.CRAWL_FIRST_SEEN),
            ]
        )
        assert two.confidence > one.confidence

    def test_backdating_lowers_confidence(self):
        clean = resolve_claim_date(
            [observation(_at(2026, 7, 4)), DateCandidate(_at(2026, 7, 1), DateSource.META_TAG)]
        )
        forged = resolve_claim_date(
            [observation(_at(2026, 7, 4)), DateCandidate(OLD, DateSource.META_TAG)]
        )
        assert forged.confidence < clean.confidence

    def test_empty_input_is_safe(self):
        resolution = resolve_claim_date([])
        assert resolution.resolved is None
        assert resolution.confidence == 0.0
        assert resolution.backdated is False

    def test_end_to_end_on_a_backdated_page(self):
        """The realistic shape: a real page, a forged meta tag, one archive hit."""
        candidates = [*extract_date_candidates(PAGE), observation(_at(2026, 7, 14))]
        resolution = resolve_claim_date(candidates)
        assert resolution.resolved == _at(2026, 7, 14)
        assert resolution.backdated is True


class TestApplyResolution:
    def test_attested_date_is_written_through(self):
        item = EvidenceItem(url="https://x.test/a")
        resolution = resolve_claim_date([observation(_at(2019, 3, 12))])
        assert apply_resolution(item, resolution) is False
        assert item.attested_first_seen == _at(2019, 3, 12)

    def test_an_unattested_resolution_invents_no_date(self):
        item = EvidenceItem(url="https://x.test/a")
        apply_resolution(item, resolve_claim_date(extract_date_candidates(PAGE)))
        assert item.attested_first_seen is None
        assert item.asserted_date == datetime(2016, 1, 4, 9, tzinfo=UTC)

    def test_tier_demotion_is_left_to_the_admissibility_gate(self):
        """One owner per field, or a demotion lands twice or not at all."""
        item = EvidenceItem(url="https://x.test/a", source_tier=SourceTier.ESTABLISHED)
        resolution = resolve_claim_date(
            [observation(_at(2026, 7, 4)), DateCandidate(OLD, DateSource.META_TAG)]
        )
        assert apply_resolution(item, resolution) is True
        assert item.source_tier is SourceTier.ESTABLISHED


# --------------------------------------------------------------------------
# Temporal displacement
# --------------------------------------------------------------------------


class TestDisplacement:
    def test_a_failed_media_lookup_never_scores_zero(self):
        """The invariant: 'we could not date it' is not 'it is contemporaneous'."""
        report = score_displacement(
            TemporalContext(
                media_first_seen=Signal.unavailable("timeout"), event_date=_at(2026, 7, 1)
            )
        )
        assert report.signal.degraded is True
        assert report.signal.is_usable is False
        assert report.flag is None

    def test_an_unattested_media_date_is_also_unknown(self):
        report = score_displacement(
            TemporalContext(
                media_first_seen=Signal.absent_informative("no_capture"),
                event_date=_at(2026, 7, 1),
            )
        )
        assert report.signal.degraded is True

    def test_media_predating_the_event_by_years_is_flagged(self):
        report = score_displacement(
            TemporalContext(
                media_first_seen=Signal.present(_at(2019, 3, 12)),
                event_date=_at(2026, 7, 1),
                claim_date=NOW,
            )
        )
        assert report.flag is FrameFlag.TEMPORALLY_DISPLACED
        assert report.signal.value == 1.0
        assert report.kind == "media_predates_event"

    def test_media_surfacing_after_the_event_is_normal(self):
        report = score_displacement(
            TemporalContext(
                media_first_seen=Signal.present(_at(2026, 7, 10)),
                event_date=_at(2026, 7, 1),
            )
        )
        assert report.signal.value == 0.0
        assert report.flag is None
        assert report.kind == "consistent"

    def test_a_few_days_of_slack_does_not_flag(self):
        report = score_displacement(
            TemporalContext(
                media_first_seen=Signal.present(_at(2026, 6, 28)),
                event_date=_at(2026, 7, 1),
            )
        )
        assert report.signal.value == 0.0

    def test_score_is_monotone_in_the_gap(self):
        scores = []
        for days in (30, 90, 150, 400):
            report = score_displacement(
                TemporalContext(
                    media_first_seen=Signal.present(NOW - timedelta(days=days)),
                    event_date=NOW,
                )
            )
            assert report.signal.value is not None
            scores.append(report.signal.value)
        assert scores == sorted(scores)
        assert scores[-1] == 1.0

    def test_old_media_alone_can_never_raise_the_flag(self):
        """Anniversaries and retrospectives are legitimate re-use of old media."""
        report = score_displacement(
            TemporalContext(
                media_first_seen=Signal.present(_at(2005, 1, 1)),
                claim_date=NOW,
            )
        )
        assert report.kind == "recirculated"
        assert report.flag is None
        assert report.signal.value is not None and report.signal.value < 0.5

    def test_no_reference_date_is_informative_absence_not_failure(self):
        report = score_displacement(
            TemporalContext(media_first_seen=Signal.present(_at(2019, 3, 12)))
        )
        assert report.signal.status is SignalStatus.ABSENT_INFORMATIVE
        assert report.signal.is_usable is True
        assert report.flag is None

    def test_report_exposes_no_score_shortcut(self):
        """A score that reads 0.0 when unavailable is the conflation to avoid."""
        assert not hasattr(DisplacementReport(), "score")

    def test_naive_datetimes_do_not_explode(self):
        report = score_displacement(
            TemporalContext(
                media_first_seen=Signal.present(datetime(2019, 3, 12)),
                event_date=datetime(2026, 7, 1),
            )
        )
        assert report.flag is FrameFlag.TEMPORALLY_DISPLACED


# --------------------------------------------------------------------------
# Wayback CDX parsing
# --------------------------------------------------------------------------


class TestWaybackParsing:
    def test_full_timestamp(self):
        assert parse_wayback_timestamp("20190312101010") == datetime(
            2019, 3, 12, 10, 10, 10, tzinfo=UTC
        )

    def test_truncated_timestamp_pads_downwards(self):
        assert parse_wayback_timestamp("2019") == _at(2019)
        assert parse_wayback_timestamp("201903") == _at(2019, 3)

    def test_nonsense_timestamps_are_refused(self):
        for junk in ("", "abc", "20191", "99999999999999", "00010101000000"):
            assert parse_wayback_timestamp(junk) is None

    def test_columns_are_resolved_through_the_header_row(self):
        """Hardcoding index 0 breaks silently the day the fl= projection changes."""
        reordered = _cdx(
            ("20190312101010", "200"), fields=("original", "statuscode", "timestamp")
        )
        # The helper builds rows as (timestamp, original, statuscode); rebuild to
        # match the declared field order so the header is the only thing to go on.
        reordered[1] = ["http://example.com/story", "200", "20190312101010"]
        assert timestamp_from_cdx(reordered) == datetime(2019, 3, 12, 10, 10, 10, tzinfo=UTC)

    def test_earliest_row_wins_regardless_of_response_order(self):
        payload = _cdx(("20200101000000", "200"), ("20180101000000", "200"))
        assert timestamp_from_cdx(payload) == _at(2018)

    def test_archived_error_pages_are_not_evidence_of_existence(self):
        payload = _cdx(("20150101000000", "404"), ("20190312000000", "200"))
        assert timestamp_from_cdx(payload) == _at(2019, 3, 12)

    def test_revisit_records_count(self):
        payload = _cdx(("20180101000000", "-"))
        assert timestamp_from_cdx(payload) == _at(2018)

    def test_header_only_payload_has_no_capture(self):
        assert timestamp_from_cdx(_cdx()) is None

    def test_unexpected_payload_shapes_are_refused(self):
        for payload in (None, {}, [], ["nope"], [["original"], ["http://x/"]]):
            assert timestamp_from_cdx(payload) is None


class TestRedirectTimestamp:
    def test_a_timestamp_we_supplied_is_never_read_back(self):
        """The bug class: /web/2019/<url> answers with the *closest* capture."""
        url = "https://web.archive.org/web/2019/http://example.com/"
        response = httpx.Response(200, request=httpx.Request("GET", url))
        assert timestamp_from_redirect(response, url) is None

    def test_a_server_performed_redirect_is_trusted(self):
        requested = "https://web.archive.org/web/2019/http://example.com/"
        response = httpx.Response(
            302,
            headers={"location": "https://web.archive.org/web/20190312101010/http://example.com/"},
            request=httpx.Request("GET", requested),
        )
        assert timestamp_from_redirect(response, requested) == datetime(
            2019, 3, 12, 10, 10, 10, tzinfo=UTC
        )

    def test_an_echoed_redirect_is_refused(self):
        requested = "https://web.archive.org/web/20190312101010/http://example.com/"
        response = httpx.Response(
            302, headers={"location": requested}, request=httpx.Request("GET", requested)
        )
        assert timestamp_from_redirect(response, requested) is None


# --------------------------------------------------------------------------
# WaybackOracle
# --------------------------------------------------------------------------


class TestWaybackOracle:
    def test_first_capture_is_returned(self):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path.endswith("/cdx")
            return httpx.Response(200, json=_cdx(("20190312101010", "200")))

        signal = WaybackOracle(client=_client(handler), endpoint=CDX_ENDPOINT).first_seen(
            "http://example.com/story"
        )
        assert signal.status is SignalStatus.PRESENT
        assert signal.value == datetime(2019, 3, 12, 10, 10, 10, tzinfo=UTC)

    def test_timeout_is_unavailable_never_absence(self):
        """A timeout reading as 'never archived' silently admits forged evidence."""

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectTimeout("too slow")

        signal = WaybackOracle(client=_client(handler)).first_seen("http://example.com/story")
        assert signal.status is SignalStatus.ABSENT_UNINFORMATIVE
        assert signal.reason_code == "timeout"

    def test_transport_error_is_unavailable(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        assert WaybackOracle(client=_client(handler)).first_seen("http://x/").degraded

    def test_server_error_is_unavailable(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="down")

        signal = WaybackOracle(client=_client(handler)).first_seen("http://x/")
        assert signal.degraded
        assert signal.reason_code == "http_503"

    def test_empty_result_set_is_informative_absence(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=[])

        signal = WaybackOracle(client=_client(handler)).first_seen("http://x/")
        assert signal.status is SignalStatus.ABSENT_INFORMATIVE
        assert signal.is_usable is True

    def test_unparseable_body_is_unavailable(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>rate limited</html>")

        assert WaybackOracle(client=_client(handler)).first_seen("http://x/").degraded

    def test_unexpected_json_shape_is_unavailable(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"error": "nope"})

        signal = WaybackOracle(client=_client(handler)).first_seen("http://x/")
        assert signal.reason_code == "unexpected_payload"

    def test_an_unexpected_exception_still_degrades(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise RuntimeError("boom")

        signal = WaybackOracle(client=_client(handler)).first_seen("http://x/")
        assert signal.degraded
        assert signal.reason_code == "RuntimeError"

    def test_implausible_capture_dates_are_dropped(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_cdx(("19700101000000", "200")))

        assert not WaybackOracle(client=_client(handler)).first_seen("http://x/").is_usable

    def test_empty_url_is_unavailable(self):
        assert WaybackOracle().first_seen("   ").reason_code == "empty_url"

    def test_a_server_redirect_body_still_yields_a_date(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                302,
                headers={"location": "https://web.archive.org/web/20190312101010/http://x/"},
                text="redirecting",
            )

        signal = WaybackOracle(client=_client(handler)).first_seen("http://x/")
        assert signal.value == datetime(2019, 3, 12, 10, 10, 10, tzinfo=UTC)

    def test_it_satisfies_the_oracle_protocol(self):
        oracle: FirstSeenOracle = WaybackOracle()
        assert callable(oracle.first_seen)


# --------------------------------------------------------------------------
# Composite and static oracles
# --------------------------------------------------------------------------


def _static(value: datetime | None = None, *, unknown: Signal[datetime] | None = None):
    dates = {"http://example.com/story": value} if value else {}
    return StaticOracle(
        dates=dates, unknown=unknown or Signal.absent_informative("not_indexed")
    )


class TestCompositeOracle:
    URL = "http://example.com/story"

    def test_minimum_across_oracles(self):
        composite = CompositeOracle(oracles=[_static(_at(2020)), _static(_at(2018))])
        assert composite.first_seen(self.URL).value == _at(2018)

    def test_a_single_failure_does_not_erase_a_real_observation(self):
        composite = CompositeOracle(
            oracles=[_static(_at(2018)), _static(unknown=Signal.unavailable("timeout"))]
        )
        signal = composite.first_seen(self.URL)
        assert signal.status is SignalStatus.PRESENT
        assert signal.value == _at(2018)
        assert signal.reason_code == "partial_1_of_2"

    def test_absence_plus_a_timeout_is_not_absence(self):
        """The silent oracle may have held the earliest observation."""
        composite = CompositeOracle(
            oracles=[_static(), _static(unknown=Signal.unavailable("timeout"))]
        )
        assert composite.first_seen(self.URL).status is SignalStatus.ABSENT_UNINFORMATIVE

    def test_unanimous_absence_stays_informative(self):
        composite = CompositeOracle(oracles=[_static(), _static()])
        signal = composite.first_seen(self.URL)
        assert signal.status is SignalStatus.ABSENT_INFORMATIVE
        assert signal.reason_code == "no_capture_in_any_oracle"

    def test_strict_mode_refuses_a_partial_answer(self):
        composite = CompositeOracle(
            oracles=[_static(_at(2018)), _static(unknown=Signal.unavailable("timeout"))],
            strict=True,
        )
        assert composite.first_seen(self.URL).degraded

    def test_a_raising_oracle_counts_as_degraded_not_as_silence(self):
        class Exploding:
            def first_seen(self, url: str) -> Signal[datetime]:
                raise RuntimeError("boom")

        composite = CompositeOracle(oracles=[_static(), Exploding()])
        assert composite.first_seen(self.URL).status is SignalStatus.ABSENT_UNINFORMATIVE

    def test_no_oracles_is_a_failure_not_an_answer(self):
        assert CompositeOracle().first_seen(self.URL).reason_code == "no_oracles_configured"


class TestStaticOracle:
    def test_exact_hit(self):
        oracle = StaticOracle(dates={"http://a.test/p": _at(2020)})
        assert oracle.first_seen("http://a.test/p").value == _at(2020)

    def test_lookup_survives_scheme_and_www_differences(self):
        oracle = StaticOracle(dates={"https://www.a.test/p/": _at(2020)})
        assert oracle.first_seen("http://a.test/p").value == _at(2020)

    def test_query_strings_are_not_merged_away(self):
        oracle = StaticOracle(dates={"https://a.test/p?id=1": _at(2020)})
        assert oracle.first_seen("https://a.test/p?id=2").is_usable
        assert oracle.first_seen("https://a.test/p?id=2").value is None

    def test_miss_returns_the_injected_outcome(self):
        assert _static(unknown=Signal.unavailable("timeout")).first_seen("http://q/").degraded
        assert _static().first_seen("http://q/").status is SignalStatus.ABSENT_INFORMATIVE

    def test_naive_dates_are_normalised(self):
        oracle = StaticOracle(dates={"http://a.test/p": datetime(2020, 1, 1)})
        value = oracle.first_seen("http://a.test/p").value
        assert value is not None and value.tzinfo is not None


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("https://www.a.test/p/", "http://a.test/p"),
        ("https://A.test/p", "https://a.test/p"),
        ("https://a.test", "https://a.test/"),
    ],
)
def test_url_normalisation_equivalences(left: str, right: str):
    assert normalize_url(left) == normalize_url(right)


# --------------------------------------------------------------------------
# Integration with the admissibility gate
# --------------------------------------------------------------------------

LONG_PASSAGE = (
    "Officials at the district administration published a detailed statement covering the "
    "revised procedure, the affected wards, and the timetable for the transition, with "
    "annexes listing the offices responsible for each stage of the rollout and the contact "
    "points for queries about implementation across the region."
)


def _item(**kwargs) -> EvidenceItem:
    defaults = {
        "url": "http://example.com/story",
        "domain": "example.com",
        "title": "Statement on the revised procedure",
        "passage": LONG_PASSAGE,
    }
    return EvidenceItem(**{**defaults, **kwargs})


class TestAdmissibilityIntegration:
    """These oracles are consumed by code this module does not own."""

    claim = Claim(text="The district cancelled every polling station in the northern belt.")

    def test_an_oracle_populates_the_attested_date(self):
        item = _item()
        oracle = StaticOracle(dates={"http://example.com/story": _at(2026, 7, 14)})
        assess([item], self.claim, oracle=oracle)
        assert item.attested_first_seen == _at(2026, 7, 14)

    def test_backdating_reaches_the_gate(self):
        item = _item(asserted_date=OLD)
        oracle = StaticOracle(dates={"http://example.com/story": _at(2026, 7, 14)})
        _, _, backdated = assess([item], self.claim, oracle=oracle)
        assert backdated is True
        assert item.source_tier is SourceTier.LOW_TRUST

    def test_a_timeout_leaves_the_item_undated_rather_than_dated(self):
        item = _item(asserted_date=OLD)
        oracle = StaticOracle(unknown=Signal.unavailable("timeout"))
        _, _, backdated = assess([item], self.claim, oracle=oracle)
        assert item.attested_first_seen is None
        assert backdated is False

    def test_under_require_attested_date_a_timeout_excludes_rather_than_admits(self):
        item = _item(asserted_date=OLD)
        oracle = StaticOracle(unknown=Signal.unavailable("timeout"))
        assess(
            [item],
            self.claim,
            oracle=oracle,
            config=AdmissibilityConfig(require_attested_date=True),
        )
        assert item.admissible is False
        assert item.inadmissible_reason is InadmissibleReason.NO_ATTESTED_DATE

    def test_composite_of_wayback_and_static_flows_through(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_cdx(("20260701000000", "200")))

        composite = CompositeOracle(
            oracles=[
                WaybackOracle(client=_client(handler)),
                StaticOracle(dates={"http://example.com/story": _at(2026, 7, 14)}),
            ]
        )
        item = _item()
        assess([item], self.claim, oracle=composite)
        assert item.attested_first_seen == _at(2026, 7)
