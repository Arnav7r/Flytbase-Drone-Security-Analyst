"""SQLite database connection, multi-drone schema initialization, and FTS5 index setup."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from drone_security.exceptions import StorageError

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    property_id TEXT NOT NULL,
    drone_ids_json TEXT NOT NULL,
    scenario_id TEXT,
    provider_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    property_id TEXT NOT NULL,
    drone_id TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    elapsed_sec REAL NOT NULL,
    camera_zone TEXT NOT NULL,
    in_restricted_zone INTEGER NOT NULL DEFAULT 0,
    drone_state TEXT,
    dock_status TEXT,
    battery_pct REAL,
    altitude_m REAL,
    lat REAL,
    lon REAL,
    x_m REAL,
    y_m REAL,
    blur_laplacian_var REAL,
    brightness_mean REAL,
    is_blurry INTEGER NOT NULL DEFAULT 0,
    is_low_light INTEGER NOT NULL DEFAULT 0,
    image_path TEXT,
    scene_summary TEXT NOT NULL,
    sliding_window_summary TEXT NOT NULL,
    provider_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    telemetry_json TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    property_id TEXT NOT NULL,
    category TEXT NOT NULL,
    descriptive_label TEXT NOT NULL,
    dominant_color TEXT,
    appearance_descriptors_json TEXT NOT NULL,
    first_seen_ts TEXT NOT NULL,
    last_seen_ts TEXT NOT NULL,
    seen_by_drones_json TEXT NOT NULL,
    sighting_count INTEGER NOT NULL,
    last_camera_zone TEXT,
    last_x_m REAL,
    last_y_m REAL,
    identity_confidence REAL NOT NULL,
    reid_status TEXT NOT NULL,
    supporting_frame_ids_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (
    detection_id TEXT PRIMARY KEY,
    frame_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    property_id TEXT NOT NULL,
    drone_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    track_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    category TEXT NOT NULL,
    sub_label TEXT NOT NULL,
    dominant_color TEXT,
    appearance_descriptors_json TEXT NOT NULL,
    activity TEXT NOT NULL,
    bbox_json TEXT NOT NULL,
    confidence REAL NOT NULL,
    certainty_status TEXT NOT NULL,
    uncertainty_reason TEXT,
    reid_status TEXT NOT NULL,
    reid_confidence REAL NOT NULL,
    track_state TEXT NOT NULL,
    dwell_frames INTEGER NOT NULL,
    dwell_sec REAL NOT NULL,
    supporting_frame_ids_json TEXT NOT NULL,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE,
    FOREIGN KEY (entity_id) REFERENCES entities(entity_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    property_id TEXT NOT NULL,
    drone_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    location_zone TEXT NOT NULL,
    x_m REAL NOT NULL,
    y_m REAL NOT NULL,
    lat REAL,
    lon REAL,
    confidence REAL NOT NULL,
    certainty_status TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    summary TEXT NOT NULL,
    entity_id TEXT,
    track_id TEXT,
    supporting_frame_ids_json TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS alert_evidence_frames (
    alert_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    PRIMARY KEY (alert_id, frame_id),
    FOREIGN KEY (alert_id) REFERENCES alerts(alert_id) ON DELETE CASCADE,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    frame_id UNINDEXED,
    property_id UNINDEXED,
    drone_id UNINDEXED,
    session_id UNINDEXED,
    timestamp UNINDEXED,
    camera_zone,
    scene_summary,
    detection_text,
    alert_text,
    tokenize='porter unicode61'
);

CREATE INDEX IF NOT EXISTS idx_frames_prop_drone_ts ON frames(property_id, drone_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_session ON frames(session_id);
CREATE INDEX IF NOT EXISTS idx_detections_frame ON detections(frame_id);
CREATE INDEX IF NOT EXISTS idx_detections_entity ON detections(entity_id);
CREATE INDEX IF NOT EXISTS idx_detections_certainty ON detections(certainty_status);
CREATE INDEX IF NOT EXISTS idx_entities_prop ON entities(property_id);
CREATE INDEX IF NOT EXISTS idx_alerts_prop_drone_ts ON alerts(property_id, drone_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
"""


class SQLiteDatabase:
    """Manages SQLite WAL connection, schema creation, and FTS5 index lifecycle."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to initialize SQLite database at '{self._db_path}': {exc}",
                details={"db_path": str(self._db_path)},
            ) from exc

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        self._conn.close()
