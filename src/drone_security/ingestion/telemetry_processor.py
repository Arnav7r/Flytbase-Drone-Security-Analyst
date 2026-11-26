"""Telemetry validation, physical invariant verification, and property-zone mapping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from drone_security.exceptions import (
    ConfigurationError,
    TelemetryValidationError,
    ZoneMappingError,
)
from drone_security.logging_utils import get_logger
from drone_security.schemas.telemetry import (
    DroneTelemetry,
    PropertyDefinition,
)

logger = get_logger(__name__)


class TelemetryProcessor:
    """Validates incoming multi-drone telemetry and resolves monitored property zones."""

    def __init__(
        self,
        properties: dict[str, PropertyDefinition],
        *,
        allow_unknown_property: bool = False,
    ) -> None:
        self._properties = properties
        self._allow_unknown_property = allow_unknown_property

    @classmethod
    def from_yaml(
        cls,
        config_path: Path | str,
        *,
        allow_unknown_property: bool = False,
    ) -> TelemetryProcessor:
        """Load property and zone definitions from a YAML configuration file."""
        path = Path(config_path)
        if not path.exists():
            raise ConfigurationError(
                f"Property zones config file not found: {path}",
                details={"config_path": str(path)},
            )
        try:
            raw_data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            raw_properties = raw_data.get("properties", [])
            if not isinstance(raw_properties, list) or not raw_properties:
                raise ConfigurationError(
                    "Property zones config must define a non-empty 'properties' list.",
                    details={"config_path": str(path)},
                )
            properties: dict[str, PropertyDefinition] = {}
            for item in raw_properties:
                prop = PropertyDefinition.model_validate(item)
                if prop.property_id in properties:
                    raise ConfigurationError(
                        f"Duplicate property_id '{prop.property_id}' in '{path}'.",
                        details={"property_id": prop.property_id, "config_path": str(path)},
                    )
                properties[prop.property_id] = prop
            return cls(properties, allow_unknown_property=allow_unknown_property)
        except ConfigurationError:
            raise
        except (yaml.YAMLError, ValidationError, TypeError) as exc:
            raise ConfigurationError(
                f"Failed to parse property zones config '{path}': {exc}",
                details={"config_path": str(path)},
            ) from exc

    @property
    def properties(self) -> dict[str, PropertyDefinition]:
        """Return loaded property definitions keyed by property_id."""
        return dict(self._properties)

    def get_property(self, property_id: str) -> PropertyDefinition:
        """Retrieve a property definition or raise ZoneMappingError."""
        prop = self._properties.get(property_id)
        if prop is None:
            raise ZoneMappingError(
                f"Unknown property_id '{property_id}'.",
                details={
                    "property_id": property_id,
                    "known_properties": sorted(self._properties.keys()),
                },
            )
        return prop

    def resolve_zone(self, telemetry: DroneTelemetry) -> tuple[str, bool]:
        """Map telemetry local coordinates and timestamp to (camera_zone, in_restricted_zone)."""
        prop = self._properties.get(telemetry.property_id)
        if prop is None:
            if self._allow_unknown_property:
                return telemetry.camera_zone or "UNMAPPED_PROPERTY", False
            raise ZoneMappingError(
                f"Cannot map zone for unknown property_id '{telemetry.property_id}'.",
                details={"property_id": telemetry.property_id, "drone_id": telemetry.drone_id},
            )

        for zone in prop.zones:
            if zone.bounds.contains(telemetry.location_local):
                return zone.zone_id, zone.is_restricted_at(telemetry.timestamp)

        return "PERIMETER_GENERAL", False

    def validate_and_enrich(
        self, raw_telemetry: DroneTelemetry | dict[str, Any]
    ) -> DroneTelemetry:
        """Validate raw telemetry and populate resolved camera_zone and restriction flags."""
        try:
            telemetry = (
                raw_telemetry
                if isinstance(raw_telemetry, DroneTelemetry)
                else DroneTelemetry.model_validate(raw_telemetry)
            )
        except ValidationError as exc:
            raise TelemetryValidationError(
                f"Telemetry validation failed: {exc}",
                details={"errors": exc.errors()},
            ) from exc

        camera_zone, in_restricted = self.resolve_zone(telemetry)
        enriched = telemetry.model_copy(
            update={
                "camera_zone": camera_zone,
                "in_restricted_zone": in_restricted,
            }
        )

        logger.debug(
            "Processed telemetry sample",
            extra={
                "property_id": enriched.property_id,
                "drone_id": enriched.drone_id,
                "session_id": enriched.session_id,
                "camera_zone": enriched.camera_zone,
                "in_restricted_zone": enriched.in_restricted_zone,
                "drone_state": enriched.drone_state.value,
            },
        )
        return enriched

    def process_batch(
        self, records: list[DroneTelemetry | dict[str, Any]]
    ) -> list[DroneTelemetry]:
        """Validate and zone-map a sequence of telemetry samples."""
        return [self.validate_and_enrich(record) for record in records]
