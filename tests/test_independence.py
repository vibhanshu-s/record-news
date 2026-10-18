"""Tests for dependence-corrected aggregation.

These encode the central claim of the project. If `test_manufactured_*` fails,
the contribution is falsified in the direction that matters and the design must
change, not the test.
"""

from __future__ import annotations

from services.pipeline.contracts.types import Stance
from services.pipeline.independence.mass import (
    build_derivation_graph,
    cluster_items,
    design_effect_neff,
    evidence_mass,
    extract_upstream_attribution,
    jaccard,
    longest_common_token_run,
    shingles,
    stance_mass,
)


class TestPrimitives:
    def test_jaccard_identical(self):
        a = shingles("the quick brown fox jumps over the lazy dog today")
        assert jaccard(a, a) == 1.0

    def test_jaccard_disjoint(self):
        a = shingles("completely unrelated sentence about maritime navigation charts")
        b = shingles("entirely different topic concerning agricultural subsidy reform")
        assert jaccard(a, b) < 0.1

    def test_shingles_short_text_does_not_crash(self):
        assert shingles("hi") != set()
        assert shingles("") == set()

    def test_common_run_detects_quotation(self):
        a = "The minister told parliament that the bridge would open in March next year."
        b = "Reporting elsewhere: the minister told parliament that the bridge would open in March next year, though critics disagree."
        assert longest_common_token_run(a, b) >= 12

    def test_common_run_ignores_paraphrase(self):
        a = "The minister told parliament the bridge opens in March."
        b = "A government official indicated the crossing becomes operational in spring."
        assert longest_common_token_run(a, b) < 12

    def test_upstream_attribution_extraction(self):
        found = extract_upstream_attribution("The figure was confirmed, according to Reuters.")
        assert "reuters" in found


class TestSyndicationCollapse:
    def test_syndicated_wire_collapses_to_one_cluster(self, syndicated):
        edges = build_derivation_graph(syndicated)
        clusters = cluster_items(syndicated, edges)
        assert len(clusters) == 1, "six republications of one wire story are one observation"

    def test_mass_stays_near_one_despite_six_pages(self, syndicated):
        report = evidence_mass(syndicated, build_derivation_graph(syndicated))
        assert report.raw_count == 6
        assert report.cluster_count == 1
        # Sublinear redundancy credit, not six units.
        assert 0.9 <= report.mass <= 1.5

    def test_design_effect_matches_cluster_count(self, syndicated):
        clusters = cluster_items(syndicated, build_derivation_graph(syndicated))
        # The classical prior-art baseline reduces to counting clusters.
        assert design_effect_neff(clusters) == 1.0

    def test_collapse_ratio_reports_the_useful_number(self, syndicated):
        report = evidence_mass(syndicated, build_derivation_graph(syndicated))
        assert report.collapse_ratio < 0.2


class TestManufacturedIndependence:
    """The attack the classical formulation cannot see."""

    def test_no_derivation_edges_are_detectable(self, manufactured):
        edges = build_derivation_graph(manufactured)
        assert edges == [], "independently generated text shares no textual derivation signal"

    def test_naive_clustering_is_fooled(self, manufactured):
        clusters = cluster_items(manufactured, build_derivation_graph(manufactured))
        assert len(clusters) == 6
        # This is the number the prior-art baseline would use, and it is wrong.
        assert design_effect_neff(clusters) == 6.0

    def test_corrected_mass_is_not_fooled(self, manufactured):
        report = evidence_mass(manufactured, build_derivation_graph(manufactured))
        assert report.cluster_count == 6
        # Quality weighting must keep this far below the raw cluster count.
        assert report.mass < 2.0, f"manufactured independence scored {report.mass}"

    def test_coordination_is_positively_detected(self, manufactured):
        report = evidence_mass(manufactured, build_derivation_graph(manufactured))
        assert report.coordinated is True
        assert report.no_prior_presence_fraction == 1.0

    def test_fabrication_does_not_outscore_truth(self, syndicated, manufactured):
        """The inversion that would falsify the whole contribution."""
        true_mass = evidence_mass(syndicated, build_derivation_graph(syndicated)).mass
        fake_mass = evidence_mass(manufactured, build_derivation_graph(manufactured)).mass
        assert fake_mass <= true_mass * 1.5, (
            f"manufactured evidence ({fake_mass}) must not dominate genuine "
            f"syndicated reporting ({true_mass})"
        )


class TestQualityWeighting:
    def test_prior_presence_is_load_bearing(self):
        from tests.conftest import make_evidence

        with_history = [
            make_evidence(domain=f"a{i}.com", passage=f"Distinct report number {i} about the matter at hand with unique wording throughout.", prior_presence=True)
            for i in range(4)
        ]
        without = [
            make_evidence(domain=f"b{i}.com", passage=f"Distinct report number {i} about the matter at hand with unique wording throughout.", prior_presence=False)
            for i in range(4)
        ]
        m1 = evidence_mass(with_history, build_derivation_graph(with_history)).mass
        m2 = evidence_mass(without, build_derivation_graph(without)).mass
        assert m1 > m2 * 2

    def test_unlocatable_primary_reduces_mass(self):
        from tests.conftest import make_evidence

        base = [make_evidence(domain=f"c{i}.com", passage=f"Unique passage {i} with entirely separate phrasing and no overlap.") for i in range(3)]
        penalised = [
            make_evidence(domain=f"d{i}.com", passage=f"Unique passage {i} with entirely separate phrasing and no overlap.", unlocatable_primary=True)
            for i in range(3)
        ]
        assert evidence_mass(base, []).mass > evidence_mass(penalised, []).mass

    def test_inadmissible_items_contribute_nothing(self, syndicated):
        for item in syndicated:
            item.admissible = False
        assert evidence_mass(syndicated, []).mass == 0.0


class TestStanceMass:
    def test_mass_is_computed_per_side(self, syndicated):
        for item in syndicated[:3]:
            item.stance = Stance.REFUTES
        report = stance_mass(syndicated, build_derivation_graph(syndicated))
        assert report[Stance.SUPPORTS.value].raw_count == 3
        assert report[Stance.REFUTES.value].raw_count == 3

    def test_empty_input_is_safe(self):
        assert evidence_mass([], []).mass == 0.0
        assert build_derivation_graph([]) == []
