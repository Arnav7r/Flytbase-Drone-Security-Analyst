"""Typed SQLite + FTS5 repository for multi-drone indexing and historical retrieval."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

from drone_security.exceptions import StorageError
from drone_security.schemas.alerts import SecurityAlert
from drone_security.schemas.tracking import ContextualizedFrame, EntityProfile
from drone_security.storage.database import SQLiteDatabase


def _iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    normalized = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return normalized.isoformat()


def _sanitize_fts_query(raw_query: str) -> str:
    """Build a safe FTS5 query string while preserving valid uppercase boolean operators."""
    tokens = [tok.strip() for tok in raw_query.strip().split() if tok.strip()]
    if not tokens:
        return ""
    operators = {"AND", "OR", "NOT"}
    cleaned: list[str] = []
    for idx, tok in enumerate(tokens):
        if tok in operators:
            # Keep boolean operators only in valid binary position between two operands
            has_prev = bool(cleaned) and cleaned[-1] not in operators
            has_next = idx + 1 < len(tokens) and tokens[idx + 1] not in operators
            if has_prev and has_next:
                cleaned.append(tok)
            continue
        safe_tok = tok.replace('"', "").replace("'", "")
        if safe_tok:
            cleaned.append(f'"{safe_tok}"')
    return " ".join(cleaned)


class SecurityRepository:
    """Provides transactional persistence, batched writes, FTS5 search, and historical queries."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db
        self._conn = db.connection

    def upsert_session(
        self,
        *,
        session_id: str,
        property_id: str,
        drone_ids: list[str],
        scenario_id: str | None,
        provider_name: str,
        model_name: str,
        started_at: datetime,
        ended_at: datetime | None = None,
    ) -> None:
        try:
            self._conn.execute(
                """
                INSERT INTO sessions (
                    session_id, property_id, drone_ids_json, scenario_id,
                    provider_name, model_name, started_at, ended_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    drone_ids_json = excluded.drone_ids_json,
                    ended_at = COALESCE(excluded.ended_at, sessions.ended_at)
                """,
                (
                    session_id,
                    property_id,
                    json.dumps(sorted(set(drone_ids))),
                    scenario_id,
                    provider_name,
                    model_name,
                    _iso_utc(started_at),
                    _iso_utc(ended_at),
                ),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to upsert session '{session_id}': {exc}") from exc

    def _insert_bundle_no_commit(
        self,
        ctx_frame: ContextualizedFrame,
        alerts: list[SecurityAlert],
    ) -> None:
        telem = ctx_frame.telemetry
        fa = ctx_frame.frame_analysis
        zone = ctx_frame.camera_zone or (telem.camera_zone if telem and telem.camera_zone else "UNKNOWN")
        fq = fa.frame_quality

        self._conn.execute(
            """
            INSERT OR REPLACE INTO frames (
                frame_id, session_id, property_id, drone_id, frame_index, timestamp,
                elapsed_sec, camera_zone, in_restricted_zone, drone_state, dock_status,
                battery_pct, altitude_m, lat, lon, x_m, y_m,
                blur_laplacian_var, brightness_mean, is_blurry, is_low_light,
                image_path, scene_summary, sliding_window_summary,
                provider_name, model_name, telemetry_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ctx_frame.frame_id,
                ctx_frame.session_id,
                ctx_frame.property_id,
                ctx_frame.drone_id,
                ctx_frame.frame_index,
                _iso_utc(ctx_frame.timestamp),
                telem.elapsed_sec if telem else float(ctx_frame.frame_index),
                zone,
                int(telem.in_restricted_zone) if telem else 0,
                telem.drone_state.value if telem else None,
                telem.dock_status.value if telem else None,
                telem.battery_pct if telem else None,
                telem.altitude_m if telem else None,
                telem.location_geo.lat if telem else None,
                telem.location_geo.lon if telem else None,
                telem.location_local.x_m if telem else None,
                telem.location_local.y_m if telem else None,
                fq.blur_laplacian_var if fq else None,
                fq.brightness_mean if fq else None,
                int(fq.is_blurry) if fq else 0,
                int(fq.is_low_light) if fq else 0,
                None,
                fa.scene_summary,
                ctx_frame.sliding_window_summary,
                fa.provider_name,
                fa.model_name,
                telem.model_dump_json() if telem else None,
            ),
        )

        # Upsert entities referenced in this frame
        for entity in ctx_frame.active_entities:
            self._conn.execute(
                """
                INSERT INTO entities (
                    entity_id, property_id, category, descriptive_label, dominant_color,
                    appearance_descriptors_json, first_seen_ts, last_seen_ts,
                    seen_by_drones_json, sighting_count, last_camera_zone,
                    last_x_m, last_y_m, identity_confidence, reid_status,
                    supporting_frame_ids_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    dominant_color = COALESCE(excluded.dominant_color, entities.dominant_color),
                    appearance_descriptors_json = excluded.appearance_descriptors_json,
                    last_seen_ts = excluded.last_seen_ts,
                    seen_by_drones_json = excluded.seen_by_drones_json,
                    sighting_count = excluded.sighting_count,
                    last_camera_zone = excluded.last_camera_zone,
                    last_x_m = excluded.last_x_m,
                    last_y_m = excluded.last_y_m,
                    identity_confidence = excluded.identity_confidence,
                    reid_status = excluded.reid_status,
                    supporting_frame_ids_json = excluded.supporting_frame_ids_json
                """,
                (
                    entity.entity_id,
                    entity.property_id,
                    entity.category.value,
                    entity.descriptive_label,
                    entity.dominant_color,
                    json.dumps(entity.appearance_descriptors),
                    _iso_utc(entity.first_seen_ts),
                    _iso_utc(entity.last_seen_ts),
                    json.dumps(entity.seen_by_drones),
                    entity.sighting_count,
                    entity.last_camera_zone,
                    entity.last_location_local.x_m if entity.last_location_local else None,
                    entity.last_location_local.y_m if entity.last_location_local else None,
                    entity.identity_confidence,
                    entity.reid_status.value,
                    json.dumps(entity.supporting_frame_ids),
                ),
            )

        det_text_parts: list[str] = []
        raw_dets = fa.detections
        for idx, tracked in enumerate(ctx_frame.tracked_objects):
            raw_det = raw_dets[idx] if idx < len(raw_dets) else None
            activity = raw_det.activity if raw_det else "observed"
            uncertainty_reason = raw_det.uncertainty_reason if raw_det else None
            det_id = f"{ctx_frame.frame_id}-D{idx:03d}"

            self._conn.execute(
                """
                INSERT OR REPLACE INTO detections (
                    detection_id, frame_id, session_id, property_id, drone_id,
                    timestamp, track_id, entity_id, category, sub_label,
                    dominant_color, appearance_descriptors_json, activity, bbox_json,
                    confidence, certainty_status, uncertainty_reason,
                    reid_status, reid_confidence, track_state,
                    dwell_frames, dwell_sec, supporting_frame_ids_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    det_id,
                    ctx_frame.frame_id,
                    ctx_frame.session_id,
                    ctx_frame.property_id,
                    ctx_frame.drone_id,
                    _iso_utc(ctx_frame.timestamp),
                    tracked.track_id,
                    tracked.entity_id,
                    tracked.category.value,
                    tracked.sub_label,
                    tracked.dominant_color,
                    json.dumps(tracked.appearance_descriptors),
                    activity,
                    tracked.bbox.model_dump_json(),
                    tracked.confidence,
                    tracked.certainty_status.value,
                    uncertainty_reason,
                    tracked.reid_status.value,
                    tracked.reid_confidence,
                    tracked.track_state.value,
                    tracked.dwell_frames,
                    tracked.dwell_sec,
                    json.dumps(tracked.supporting_frame_ids),
                ),
            )
            det_text_parts.append(
                " ".join(
                    filter(
                        None,
                        [
                            tracked.category.value,
                            tracked.sub_label,
                            tracked.dominant_color,
                            " ".join(tracked.appearance_descriptors),
                            activity,
                            tracked.certainty_status.value,
                            tracked.track_id,
                            tracked.entity_id,
                            tracked.reid_status.value,
                        ],
                    )
                )
            )

        alert_text_parts: list[str] = []
        for alert in alerts:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO alerts (
                    alert_id, session_id, property_id, drone_id, event_type, severity,
                    timestamp, location_zone, x_m, y_m, lat, lon, confidence,
                    certainty_status, rule_id, rule_name, summary, entity_id, track_id,
                    supporting_frame_ids_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.session_id,
                    alert.property_id,
                    alert.drone_id,
                    alert.event_type.value,
                    alert.severity.value,
                    _iso_utc(alert.timestamp),
                    alert.location_zone,
                    alert.location_local.x_m,
                    alert.location_local.y_m,
                    alert.location_geo.lat if alert.location_geo else None,
                    alert.location_geo.lon if alert.location_geo else None,
                    alert.confidence,
                    alert.certainty_status.value,
                    alert.rule_id,
                    alert.rule_name,
                    alert.summary,
                    alert.entity_id,
                    alert.track_id,
                    json.dumps(alert.supporting_frame_ids),
                ),
            )
            for ev_frame_id in alert.supporting_frame_ids:
                # Only link frames already present in frames table to satisfy FK cleanly
                exists = self._conn.execute(
                    "SELECT 1 FROM frames WHERE frame_id = ?", (ev_frame_id,)
                ).fetchone()
                if exists:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO alert_evidence_frames (alert_id, frame_id) VALUES (?, ?)",
                        (alert.alert_id, ev_frame_id),
                    )
            alert_text_parts.append(
                f"{alert.event_type.value} {alert.severity.value} {alert.rule_id} {alert.summary}"
            )

        # Keep FTS5 synchronized with frame observations and alerts
        self._conn.execute("DELETE FROM frames_fts WHERE frame_id = ?", (ctx_frame.frame_id,))
        self._conn.execute(
            """
            INSERT INTO frames_fts (
                frame_id, property_id, drone_id, session_id, timestamp,
                camera_zone, scene_summary, detection_text, alert_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ctx_frame.frame_id,
                ctx_frame.property_id,
                ctx_frame.drone_id,
                ctx_frame.session_id,
                _iso_utc(ctx_frame.timestamp),
                zone,
                fa.scene_summary,
                " | ".join(det_text_parts),
                " | ".join(alert_text_parts),
            ),
        )

    def set_frame_image_path(self, frame_id: str, image_path: str | None) -> None:
        if not image_path:
            return
        self._conn.execute(
            "UPDATE frames SET image_path = ? WHERE frame_id = ?",
            (image_path, frame_id),
        )
        self._conn.commit()

    def save_frame_bundle(
        self,
        ctx_frame: ContextualizedFrame,
        alerts: list[SecurityAlert] | None = None,
        *,
        image_path: str | None = None,
    ) -> None:
        """Atomically persist one ContextualizedFrame, detections, entities, alerts, and FTS5 row."""
        try:
            with self._conn:
                self._insert_bundle_no_commit(ctx_frame, alerts or [])
                if image_path:
                    self._conn.execute(
                        "UPDATE frames SET image_path = ? WHERE frame_id = ?",
                        (image_path, ctx_frame.frame_id),
                    )
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to persist frame bundle '{ctx_frame.frame_id}': {exc}",
                details={"frame_id": ctx_frame.frame_id},
            ) from exc

    def save_frame_bundles_batch(
        self,
        bundles: list[tuple[ContextualizedFrame, list[SecurityAlert], str | None]],
    ) -> None:
        """Persist multiple frame bundles in a single atomic SQLite transaction."""
        try:
            with self._conn:
                for ctx_frame, alerts, image_path in bundles:
                    self._insert_bundle_no_commit(ctx_frame, alerts)
                    if image_path:
                        self._conn.execute(
                            "UPDATE frames SET image_path = ? WHERE frame_id = ?",
                            (image_path, ctx_frame.frame_id),
                        )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed batch persistence of {len(bundles)} bundles: {exc}") from exc

    def search_fts(
        self,
        query: str,
        *,
        property_id: str | None = None,
        drone_id: str | None = None,
        session_id: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        certainty_filter: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Full-text search across frames, detections, and alerts using SQLite FTS5."""
        fts_expr = _sanitize_fts_query(query)
        if not fts_expr:
            return []

        sql = [
            """
            SELECT
                f.frame_id, f.property_id, f.drone_id, f.session_id, f.timestamp,
                f.camera_zone, f.scene_summary, f.image_path,
                bm25(frames_fts) AS rank_score,
                snippet(frames_fts, 6, '[', ']', '...', 12) AS scene_snippet,
                snippet(frames_fts, 7, '[', ']', '...', 16) AS detection_snippet
            FROM frames_fts
            JOIN frames f ON f.frame_id = frames_fts.frame_id
            WHERE frames_fts MATCH ?
            """
        ]
        params: list[Any] = [fts_expr]

        if property_id:
            sql.append("AND f.property_id = ?")
            params.append(property_id)
        if drone_id:
            sql.append("AND f.drone_id = ?")
            params.append(drone_id)
        if session_id:
            sql.append("AND f.session_id = ?")
            params.append(session_id)
        if start_time:
            sql.append("AND f.timestamp >= ?")
            params.append(_iso_utc(start_time))
        if end_time:
            sql.append("AND f.timestamp <= ?")
            params.append(_iso_utc(end_time))
        if certainty_filter:
            sql.append(
                "AND EXISTS (SELECT 1 FROM detections d WHERE d.frame_id = f.frame_id AND d.certainty_status = ?)"
            )
            params.append(certainty_filter)

        sql.append("ORDER BY rank_score ASC, f.timestamp DESC LIMIT ?")
        params.append(max(1, limit))

        try:
            rows = self._conn.execute("\n".join(sql), params).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"FTS5 search failed for query '{query}': {exc}") from exc

    def query_frames(
        self,
        *,
        property_id: str | None = None,
        drone_id: str | None = None,
        session_id: str | None = None,
        camera_zone: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        sql = ["SELECT * FROM frames WHERE 1=1"]
        params: list[Any] = []
        if property_id:
            sql.append("AND property_id = ?")
            params.append(property_id)
        if drone_id:
            sql.append("AND drone_id = ?")
            params.append(drone_id)
        if session_id:
            sql.append("AND session_id = ?")
            params.append(session_id)
        if camera_zone:
            sql.append("AND camera_zone = ?")
            params.append(camera_zone)
        sql.append("ORDER BY timestamp ASC, frame_index ASC LIMIT ?")
        params.append(max(1, limit))
        return [dict(r) for r in self._conn.execute("\n".join(sql), params).fetchall()]

    def get_frame_details(self, frame_id: str) -> dict[str, Any] | None:
        frame_row = self._conn.execute(
            "SELECT * FROM frames WHERE frame_id = ?", (frame_id,)
        ).fetchone()
        if frame_row is None:
            return None
        det_rows = self._conn.execute(
            "SELECT * FROM detections WHERE frame_id = ? ORDER BY detection_id ASC",
            (frame_id,),
        ).fetchall()
        alert_rows = self._conn.execute(
            """
            SELECT a.* FROM alerts a
            JOIN alert_evidence_frames aef ON a.alert_id = aef.alert_id
            WHERE aef.frame_id = ?
            ORDER BY a.timestamp ASC
            """,
            (frame_id,),
        ).fetchall()
        data = dict(frame_row)
        data["detections"] = [dict(d) for d in det_rows]
        data["alerts"] = [dict(a) for a in alert_rows]
        return data

    def query_alerts(
        self,
        *,
        property_id: str | None = None,
        drone_id: str | None = None,
        session_id: str | None = None,
        severity: str | None = None,
        event_type: str | None = None,
        certainty_status: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        sql = ["SELECT * FROM alerts WHERE 1=1"]
        params: list[Any] = []
        if property_id:
            sql.append("AND property_id = ?")
            params.append(property_id)
        if drone_id:
            sql.append("AND drone_id = ?")
            params.append(drone_id)
        if session_id:
            sql.append("AND session_id = ?")
            params.append(session_id)
        if severity:
            sql.append("AND severity = ?")
            params.append(severity)
        if event_type:
            sql.append("AND event_type = ?")
            params.append(event_type)
        if certainty_status:
            sql.append("AND certainty_status = ?")
            params.append(certainty_status)
        if start_time:
            sql.append("AND timestamp >= ?")
            params.append(_iso_utc(start_time))
        if end_time:
            sql.append("AND timestamp <= ?")
            params.append(_iso_utc(end_time))
        sql.append("ORDER BY timestamp DESC LIMIT ?")
        params.append(max(1, limit))

        results: list[dict[str, Any]] = []
        for row in self._conn.execute("\n".join(sql), params).fetchall():
            item = dict(row)
            item["supporting_frame_ids"] = json.loads(item["supporting_frame_ids_json"])
            results.append(item)
        return results

    def get_entities(
        self,
        *,
        property_id: str | None = None,
        entity_id: str | None = None,
        category: str | None = None,
        dominant_color: str | None = None,
        limit: int = 100,
    ) -> list[EntityProfile]:
        sql = ["SELECT * FROM entities WHERE 1=1"]
        params: list[Any] = []
        if property_id:
            sql.append("AND property_id = ?")
            params.append(property_id)
        if entity_id:
            sql.append("AND entity_id = ?")
            params.append(entity_id)
        if category:
            sql.append("AND category = ?")
            params.append(category)
        if dominant_color:
            sql.append("AND LOWER(dominant_color) = LOWER(?)")
            params.append(dominant_color)
        sql.append("ORDER BY last_seen_ts DESC LIMIT ?")
        params.append(max(1, limit))

        profiles: list[EntityProfile] = []
        for row in self._conn.execute("\n".join(sql), params).fetchall():
            r = dict(row)
            from drone_security.schemas.telemetry import LocalPoint

            loc = (
                LocalPoint(x_m=r["last_x_m"], y_m=r["last_y_m"])
                if r["last_x_m"] is not None and r["last_y_m"] is not None
                else None
            )
            profiles.append(
                EntityProfile(
                    entity_id=r["entity_id"],
                    property_id=r["property_id"],
                    category=r["category"],
                    descriptive_label=r["descriptive_label"],
                    dominant_color=r["dominant_color"],
                    appearance_descriptors=json.loads(r["appearance_descriptors_json"]),
                    first_seen_ts=datetime.fromisoformat(r["first_seen_ts"]),
                    last_seen_ts=datetime.fromisoformat(r["last_seen_ts"]),
                    seen_by_drones=json.loads(r["seen_by_drones_json"]),
                    sighting_count=r["sighting_count"],
                    last_camera_zone=r["last_camera_zone"],
                    last_location_local=loc,
                    identity_confidence=r["identity_confidence"],
                    reid_status=r["reid_status"],
                    supporting_frame_ids=json.loads(r["supporting_frame_ids_json"]),
                )
            )
        return profiles

    def get_telemetry_summary(
        self,
        *,
        property_id: str | None = None,
        drone_id: str | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = [
            """
            SELECT
                property_id, drone_id,
                COUNT(*) AS frame_count,
                MIN(timestamp) AS first_ts,
                MAX(timestamp) AS last_ts,
                MIN(battery_pct) AS min_battery_pct,
                MAX(battery_pct) AS max_battery_pct,
                MAX(altitude_m) AS max_altitude_m,
                SUM(in_restricted_zone) AS restricted_zone_frames
            FROM frames WHERE 1=1
            """
        ]
        params: list[Any] = []
        if property_id:
            sql.append("AND property_id = ?")
            params.append(property_id)
        if drone_id:
            sql.append("AND drone_id = ?")
            params.append(drone_id)
        if session_id:
            sql.append("AND session_id = ?")
            params.append(session_id)
        sql.append("GROUP BY property_id, drone_id ORDER BY property_id, drone_id")
        return [dict(r) for r in self._conn.execute("\n".join(sql), params).fetchall()]

    def list_sessions(self, *, property_id: str | None = None) -> list[dict[str, Any]]:
        sql = ["SELECT * FROM sessions WHERE 1=1"]
        params: list[Any] = []
        if property_id:
            sql.append("AND property_id = ?")
            params.append(property_id)
        sql.append("ORDER BY started_at DESC")
        rows = [dict(r) for r in self._conn.execute("\n".join(sql), params).fetchall()]
        for r in rows:
            r["drone_ids"] = json.loads(r["drone_ids_json"])
        return rows
