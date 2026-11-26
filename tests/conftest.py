"""Shared pytest fixtures for Phase 1+ tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from drone_security.ingestion.telemetry_processor import TelemetryProcessor


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return repository root path."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def property_zones_path(project_root: Path) -> Path:
    """Return path to the default property_zones.yaml configuration."""
    return project_root / "configs" / "property_zones.yaml"


@pytest.fixture
def telemetry_processor(property_zones_path: Path) -> TelemetryProcessor:
    """Provide a TelemetryProcessor loaded with the default multi-property zones."""
    return TelemetryProcessor.from_yaml(property_zones_path)
