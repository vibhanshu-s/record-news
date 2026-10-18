"""Configuration loading and the safety default."""

from __future__ import annotations

from pathlib import Path

import pytest

from services import config


@pytest.fixture(autouse=True)
def _reset():
    config.reset()
    yield
    config.reset()


class TestLoading:
    def test_default_config_exists_and_parses(self):
        settings = config.load()
        assert settings.path is not None
        assert settings.get("pipeline.version")

    def test_missing_file_degrades_to_empty_not_crash(self, tmp_path: Path):
        settings = config.load(tmp_path / "absent.yaml")
        assert settings.raw == {}
        # Consumers fall back to their own conservative defaults.
        assert settings.get("aggregation.target_risk", 0.10) == 0.10

    def test_dotted_lookup(self):
        settings = config.load()
        assert isinstance(settings.get("independence.redundancy_alpha"), float)
        assert settings.get("nope.nothing.here", "fallback") == "fallback"

    def test_section_returns_dict_for_missing(self):
        assert config.load().section("does_not_exist") == {}


class TestPipelineVersion:
    def test_is_stable_across_loads(self):
        assert config.load().pipeline_version == config.load().pipeline_version

    def test_changes_when_a_threshold_changes(self, tmp_path: Path):
        """A threshold change must invalidate cached verdicts computed under it."""
        base = tmp_path / "a.yaml"
        base.write_text("aggregation:\n  min_mass_for_refuted: 1.6\n", encoding="utf-8")
        changed = tmp_path / "b.yaml"
        changed.write_text("aggregation:\n  min_mass_for_refuted: 2.4\n", encoding="utf-8")

        assert config.load(base).pipeline_version != config.load(changed).pipeline_version

    def test_ignores_cosmetic_sections(self, tmp_path: Path):
        """Only verdict-affecting config participates in the version hash."""
        a = tmp_path / "a.yaml"
        a.write_text("aggregation:\n  target_risk: 0.1\nbot:\n  poll_timeout: 30\n", encoding="utf-8")
        b = tmp_path / "b.yaml"
        b.write_text("aggregation:\n  target_risk: 0.1\nbot:\n  poll_timeout: 60\n", encoding="utf-8")

        assert config.load(a).pipeline_version == config.load(b).pipeline_version


class TestSafetyDefault:
    def test_defaults_to_refusing_media(self):
        assert config.load().safety_enforced is False

    def test_env_var_overrides_file(self, tmp_path: Path, monkeypatch):
        cfg = tmp_path / "c.yaml"
        cfg.write_text("safety:\n  enforce: true\n", encoding="utf-8")
        monkeypatch.setenv("SAFETY_ENFORCE", "false")
        assert config.load(cfg).safety_enforced is False

    def test_env_var_can_enable(self, monkeypatch):
        monkeypatch.setenv("SAFETY_ENFORCE", "1")
        assert config.load().safety_enforced is True

    def test_shipped_config_does_not_enable_media_ingest(self):
        """Regression guard on the one change that creates legal exposure."""
        assert config.load().get("safety.enforce") is False
