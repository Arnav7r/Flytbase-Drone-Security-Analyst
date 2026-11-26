"""Cross-frame context, tracking, and multi-signal Re-ID modules (Phase 4)."""

from drone_security.context.manager import ContextManager
from drone_security.context.reid import ReIDConfig, VehicleAndObjectReIdentifier
from drone_security.context.tracker import ObjectTracker, TrackerConfig, TrackStateRecord

__all__ = [
    "ContextManager",
    "ObjectTracker",
    "ReIDConfig",
    "TrackStateRecord",
    "TrackerConfig",
    "VehicleAndObjectReIdentifier",
]
