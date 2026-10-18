"""Configuration loading.

Configuration is separated from code so thresholds can be refitted without a
deploy, and so the values a given result was produced under are recoverable.
Every threshold in ``configs/default.yaml`` is a hypothesis to be fitted on
held-out data, not a constant.

``pipeline_version`` is a hash over the model registry *and* the thresholds, and
it is part of every cache key. Without it, changing a threshold silently
invalidates nothing and stale verdicts computed under different rules are served
as current.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


@dataclass(slots=True)
class Settings:
    raw: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    def section(self, name: str) -> dict[str, Any]:
        value = self.raw.get(name, {})
        return value if isinstance(value, dict) else {}

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def pipeline_version(self) -> str:
        """Hash of everything that can change a verdict.

        Part of the cache key. A threshold change must invalidate cached results
        computed under the old value -- otherwise the cache serves conclusions
        the current system would not reach.
        """
        material = json.dumps(
            {
                "version": self.get("pipeline.version", "0"),
                "independence": self.section("independence"),
                "aggregation": self.section("aggregation"),
                "admissibility": self.section("admissibility"),
                "explanation": self.section("explanation"),
            },
            sort_keys=True,
        )
        return hashlib.blake2b(material.encode("utf-8"), digest_size=8).hexdigest()

    @property
    def safety_enforced(self) -> bool:
        """Media ingest gate.

        Env var wins so a deployment cannot accidentally inherit an enabling
        value from a checked-in file. Defaults to False: refusing media is the
        correct behaviour for a system with no CSAM scanner configured.
        """
        env = os.environ.get("SAFETY_ENFORCE")
        if env is not None:
            return env.strip().lower() in {"1", "true", "yes", "on"}
        return bool(self.get("safety.enforce", False))


def load(path: str | Path | None = None) -> Settings:
    """Load settings. A missing file yields empty settings, not a crash.

    Every consumer already has a hardcoded conservative default, so an absent
    config degrades to "abstain more" rather than to an unstartable service.
    """
    target = Path(path) if path else DEFAULT_CONFIG
    if not target.exists():
        return Settings(raw={}, path=None)
    with target.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    return Settings(raw=loaded if isinstance(loaded, dict) else {}, path=target)


_SETTINGS: Settings | None = None


def settings() -> Settings:
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = load()
    return _SETTINGS


def reset() -> None:
    """Test hook."""
    global _SETTINGS
    _SETTINGS = None
