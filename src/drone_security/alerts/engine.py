"""Deterministic evidence-based security alert rules engine."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from drone_security.alerts.rules_loader import RulesLoader
from drone_security.logging_utils import get_logger
from drone_security.schemas.alerts import AlertEventType, AlertRule, SecurityAlert
from drone_security.schemas.telemetry import DockStatus, DroneState, LocalPoint
from drone_security.schemas.tracking import ContextualizedFrame, ReIDStatus, TrackedObject
from drone_security.schemas.vision import CertaintyStatus

logger = get_logger(__name__)


def _rule_active_at(rule: AlertRule, timestamp: datetime) -> bool:
    if not rule.enabled:
        return False
    if rule.active_hours is None:
        return True
    start_hr, end_hr = rule.active_hours
    hour = timestamp.astimezone(UTC).hour
    if start_hr <= end_hr:
        return start_hr <= hour <= end_hr
    return hour >= start_hr or hour <= end_hr


class AlertEngine:
    """Evaluates YAML security rules deterministically and enforces evidence frame linkage."""

    def __init__(self, rules: list[AlertRule]) -> None:
        self._rules = list(rules)
        self._alert_seq = 0
        self._last_fired: dict[tuple[str, str, str, str], datetime] = {}
        self._entity_track_history: dict[tuple[str, str], set[str]] = defaultdict(set)

    @classmethod
    def from_yaml(cls, config_path: Path | str) -> AlertEngine:
        return cls(RulesLoader.from_yaml(config_path))

    @property
    def rules(self) -> list[AlertRule]:
        return list(self._rules)

    def _next_alert_id(self, session_id: str) -> str:
        self._alert_seq += 1
        return f"ALT-{session_id}-{self._alert_seq:04d}"

    def _in_cooldown(
        self,
        rule: AlertRule,
        property_id: str,
        subject_key: str,
        timestamp: datetime,
    ) -> bool:
        key = (rule.rule_id, property_id, subject_key, rule.event_type.value)
        prev_ts = self._last_fired.get(key)
        if prev_ts is None:
            return False
        return (timestamp - prev_ts).total_seconds() < rule.cooldown_sec

    def _mark_fired(
        self,
        rule: AlertRule,
        property_id: str,
        subject_key: str,
        timestamp: datetime,
    ) -> None:
        key = (rule.rule_id, property_id, subject_key, rule.event_type.value)
        self._last_fired[key] = timestamp

    def _matches_zone_and_category(
        self,
        rule: AlertRule,
        zone: str,
        obj: TrackedObject,
    ) -> bool:
        if rule.zones and zone not in rule.zones:
            return False
        if rule.categories and obj.category not in rule.categories:
            return False
        return not (rule.require_confirmed_certainty and obj.certainty_status != CertaintyStatus.CONFIRMED)

    def evaluate(self, ctx_frame: ContextualizedFrame) -> list[SecurityAlert]:
        """Evaluate all enabled rules for a ContextualizedFrame and return evidence-backed alerts."""
        alerts: list[SecurityAlert] = []
        telem = ctx_frame.telemetry
        zone = ctx_frame.camera_zone or (telem.camera_zone if telem and telem.camera_zone else "UNKNOWN_ZONE")
        loc_local = telem.location_local if telem else LocalPoint(x_m=0.0, y_m=0.0)
        loc_geo = telem.location_geo if telem else None
        in_restricted = telem.in_restricted_zone if telem else False

        # Record distinct tracklets observed per (property_id, entity_id)
        for obj in ctx_frame.tracked_objects:
            self._entity_track_history[(ctx_frame.property_id, obj.entity_id)].add(obj.track_id)

        for rule in self._rules:
            if not _rule_active_at(rule, ctx_frame.timestamp):
                continue

            if rule.event_type == AlertEventType.TELEMETRY_ANOMALY:
                if telem is None:
                    continue
                low_bat = (
                    rule.min_battery_pct is not None
                    and telem.battery_pct < rule.min_battery_pct
                    and telem.dock_status == DockStatus.UNDOCKED
                )
                faulted = telem.drone_state == DroneState.OFFLINE_FAULT
                if (low_bat or faulted) and not self._in_cooldown(
                    rule, ctx_frame.property_id, ctx_frame.drone_id, ctx_frame.timestamp
                ):
                    reason = (
                        f"battery {telem.battery_pct:.1f}% < {rule.min_battery_pct:.1f}%"
                        if low_bat
                        else f"drone_state={telem.drone_state.value}"
                    )
                    alerts.append(
                        SecurityAlert(
                            alert_id=self._next_alert_id(ctx_frame.session_id),
                            event_type=rule.event_type,
                            severity=rule.severity,
                            timestamp=ctx_frame.timestamp,
                            property_id=ctx_frame.property_id,
                            drone_id=ctx_frame.drone_id,
                            session_id=ctx_frame.session_id,
                            location_zone=zone,
                            location_local=loc_local,
                            location_geo=loc_geo,
                            confidence=1.0,
                            certainty_status=CertaintyStatus.CONFIRMED,
                            supporting_frame_ids=[ctx_frame.frame_id],
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            summary=f"Drone {ctx_frame.drone_id} telemetry anomaly in {zone}: {reason}.",
                        )
                    )
                    self._mark_fired(rule, ctx_frame.property_id, ctx_frame.drone_id, ctx_frame.timestamp)
                continue

            for obj in ctx_frame.tracked_objects:
                evidence_frames = list(dict.fromkeys([*obj.supporting_frame_ids, ctx_frame.frame_id]))
                subject_key = f"{obj.entity_id}"

                if rule.event_type == AlertEventType.ZONE_INTRUSION:
                    if not self._matches_zone_and_category(rule, zone, obj):
                        continue
                    zone_restricted_now = in_restricted or (rule.active_hours is not None)
                    if not zone_restricted_now:
                        continue
                    if self._in_cooldown(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp):
                        continue
                    alerts.append(
                        SecurityAlert(
                            alert_id=self._next_alert_id(ctx_frame.session_id),
                            event_type=rule.event_type,
                            severity=rule.severity,
                            timestamp=ctx_frame.timestamp,
                            property_id=ctx_frame.property_id,
                            drone_id=ctx_frame.drone_id,
                            session_id=ctx_frame.session_id,
                            location_zone=zone,
                            location_local=loc_local,
                            location_geo=loc_geo,
                            confidence=obj.confidence,
                            certainty_status=obj.certainty_status,
                            supporting_frame_ids=evidence_frames,
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            summary=(
                                f"Confirmed {obj.sub_label} ({obj.entity_id}) detected inside "
                                f"restricted zone {zone}."
                            ),
                            entity_id=obj.entity_id,
                            track_id=obj.track_id,
                        )
                    )
                    self._mark_fired(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp)

                elif rule.event_type == AlertEventType.LOITERING:
                    if not self._matches_zone_and_category(rule, zone, obj):
                        continue
                    if rule.require_restricted_zone and not in_restricted:
                        continue
                    threshold_sec = rule.min_dwell_sec if rule.min_dwell_sec is not None else 8.0
                    if obj.dwell_sec < threshold_sec:
                        continue
                    if self._in_cooldown(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp):
                        continue
                    alerts.append(
                        SecurityAlert(
                            alert_id=self._next_alert_id(ctx_frame.session_id),
                            event_type=rule.event_type,
                            severity=rule.severity,
                            timestamp=ctx_frame.timestamp,
                            property_id=ctx_frame.property_id,
                            drone_id=ctx_frame.drone_id,
                            session_id=ctx_frame.session_id,
                            location_zone=zone,
                            location_local=loc_local,
                            location_geo=loc_geo,
                            confidence=obj.confidence,
                            certainty_status=obj.certainty_status,
                            supporting_frame_ids=evidence_frames,
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            summary=(
                                f"Confirmed {obj.sub_label} ({obj.entity_id}) loitering in {zone} "
                                f"for {obj.dwell_sec:.1f}s ({obj.dwell_frames} frames)."
                            ),
                            entity_id=obj.entity_id,
                            track_id=obj.track_id,
                        )
                    )
                    self._mark_fired(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp)

                elif rule.event_type == AlertEventType.RECURRING_VISITOR:
                    if not self._matches_zone_and_category(rule, zone, obj):
                        continue
                    min_rec = rule.min_recurrences if rule.min_recurrences is not None else 2
                    distinct_tracks = self._entity_track_history[(ctx_frame.property_id, obj.entity_id)]
                    if len(distinct_tracks) < min_rec or obj.reid_status == ReIDStatus.UNCONFIRMED_NEW:
                        continue
                    if self._in_cooldown(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp):
                        continue
                    alerts.append(
                        SecurityAlert(
                            alert_id=self._next_alert_id(ctx_frame.session_id),
                            event_type=rule.event_type,
                            severity=rule.severity,
                            timestamp=ctx_frame.timestamp,
                            property_id=ctx_frame.property_id,
                            drone_id=ctx_frame.drone_id,
                            session_id=ctx_frame.session_id,
                            location_zone=zone,
                            location_local=loc_local,
                            location_geo=loc_geo,
                            confidence=obj.reid_confidence,
                            certainty_status=obj.certainty_status,
                            supporting_frame_ids=evidence_frames,
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            summary=(
                                f"Recurring {obj.dominant_color or ''} {obj.sub_label} ({obj.entity_id}) "
                                f"re-identified ({obj.reid_status.value}, {len(distinct_tracks)} tracklets) in {zone}."
                            ).replace("  ", " "),
                            entity_id=obj.entity_id,
                            track_id=obj.track_id,
                        )
                    )
                    self._mark_fired(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp)

                elif rule.event_type == AlertEventType.UNATTENDED_OBJECT:
                    if not self._matches_zone_and_category(rule, zone, obj):
                        continue
                    min_dwell = rule.min_dwell_sec if rule.min_dwell_sec is not None else 6.0
                    if obj.dwell_sec < min_dwell:
                        continue
                    if self._in_cooldown(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp):
                        continue
                    alerts.append(
                        SecurityAlert(
                            alert_id=self._next_alert_id(ctx_frame.session_id),
                            event_type=rule.event_type,
                            severity=rule.severity,
                            timestamp=ctx_frame.timestamp,
                            property_id=ctx_frame.property_id,
                            drone_id=ctx_frame.drone_id,
                            session_id=ctx_frame.session_id,
                            location_zone=zone,
                            location_local=loc_local,
                            location_geo=loc_geo,
                            confidence=obj.confidence,
                            certainty_status=obj.certainty_status,
                            supporting_frame_ids=evidence_frames,
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            summary=(
                                f"Unattended {obj.sub_label} ({obj.entity_id}) stationary in {zone} "
                                f"for {obj.dwell_sec:.1f}s."
                            ),
                            entity_id=obj.entity_id,
                            track_id=obj.track_id,
                        )
                    )
                    self._mark_fired(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp)

                elif rule.event_type == AlertEventType.UNCERTAIN_ANOMALY:
                    if obj.certainty_status != CertaintyStatus.UNCERTAIN:
                        continue
                    if rule.zones and zone not in rule.zones:
                        continue
                    if rule.categories and obj.category not in rule.categories:
                        continue
                    if self._in_cooldown(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp):
                        continue
                    alerts.append(
                        SecurityAlert(
                            alert_id=self._next_alert_id(ctx_frame.session_id),
                            event_type=rule.event_type,
                            severity=rule.severity,
                            timestamp=ctx_frame.timestamp,
                            property_id=ctx_frame.property_id,
                            drone_id=ctx_frame.drone_id,
                            session_id=ctx_frame.session_id,
                            location_zone=zone,
                            location_local=loc_local,
                            location_geo=loc_geo,
                            confidence=obj.confidence,
                            certainty_status=CertaintyStatus.UNCERTAIN,
                            supporting_frame_ids=evidence_frames,
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            summary=(
                                f"Uncertain visual sighting ({obj.sub_label}, {obj.entity_id}) in {zone} "
                                "flagged for operator review."
                            ),
                            entity_id=obj.entity_id,
                            track_id=obj.track_id,
                        )
                    )
                    self._mark_fired(rule, ctx_frame.property_id, subject_key, ctx_frame.timestamp)

        if alerts:
            logger.info(
                "Generated security alerts",
                extra={
                    "property_id": ctx_frame.property_id,
                    "drone_id": ctx_frame.drone_id,
                    "frame_id": ctx_frame.frame_id,
                    "alert_count": len(alerts),
                    "event_types": [a.event_type.value for a in alerts],
                },
            )
        return alerts
