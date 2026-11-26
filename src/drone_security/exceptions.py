"""Domain-specific exception hierarchy for the Drone Security Analyst system."""

from __future__ import annotations

from typing import Any


class DroneSecurityError(Exception):
    """Base exception carrying a structured error code and diagnostic context."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "DRONE_SECURITY_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "details": self.details,
        }


class ConfigurationError(DroneSecurityError):
    """Raised when environment, model, or YAML configuration is invalid or missing."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="CONFIGURATION_ERROR", details=details)


class TelemetryValidationError(DroneSecurityError):
    """Raised when incoming drone telemetry fails schema or physical invariant checks."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="TELEMETRY_VALIDATION_ERROR", details=details)


class ZoneMappingError(DroneSecurityError):
    """Raised when property-zone resolution fails or references an unknown property."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="ZONE_MAPPING_ERROR", details=details)


class SimulationScenarioError(DroneSecurityError):
    """Raised when a deterministic simulation scenario cannot be built or resolved."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="SIMULATION_SCENARIO_ERROR", details=details)


class VideoIngestionError(DroneSecurityError):
    """Raised when video decoding, sampling, or frame extraction fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="VIDEO_INGESTION_ERROR", details=details)


class SynchronizationError(DroneSecurityError):
    """Raised when frames and drone telemetry cannot be aligned within tolerance."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="SYNCHRONIZATION_ERROR", details=details)


class VisionProviderError(DroneSecurityError):
    """Base error for vision analysis providers (reserved for Phase 3+)."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="VISION_PROVIDER_ERROR", details=details)


class StorageError(DroneSecurityError):
    """Base error for persistence and indexing operations (reserved for Phase 5+)."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, error_code="STORAGE_ERROR", details=details)
