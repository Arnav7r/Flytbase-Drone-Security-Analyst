"""Timestamp-based synchronization between extracted frames and multi-drone telemetry."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict

from drone_security.exceptions import SynchronizationError
from drone_security.logging_utils import get_logger
from drone_security.schemas.ingestion import ExtractedFrame, FramePacket, SyncStatus
from drone_security.schemas.telemetry import DroneTelemetry

logger = get_logger(__name__)


class TelemetrySynchronizer:
    """Aligns video frames to nearest telemetry per (property_id, drone_id) partition."""

    def synchronize(
        self,
        frames: list[ExtractedFrame],
        telemetry_records: list[DroneTelemetry],
        *,
        max_tolerance_sec: float = 2.0,
        allow_unmatched: bool = False,
    ) -> list[FramePacket]:
        """Match each frame with the closest telemetry record within max_tolerance_sec."""
        if max_tolerance_sec < 0.0:
            raise SynchronizationError(
                "max_tolerance_sec must be non-negative.",
                details={"max_tolerance_sec": max_tolerance_sec},
            )

        buckets: dict[tuple[str, str], list[DroneTelemetry]] = defaultdict(list)
        for record in telemetry_records:
            buckets[(record.property_id, record.drone_id)].append(record)

        sorted_buckets: dict[tuple[str, str], tuple[list[float], list[DroneTelemetry]]] = {}
        for key, group in buckets.items():
            ordered = sorted(group, key=lambda rec: rec.timestamp)
            timestamps = [rec.timestamp.timestamp() for rec in ordered]
            sorted_buckets[key] = (timestamps, ordered)

        packets: list[FramePacket] = []
        for frame in frames:
            key = (frame.property_id, frame.drone_id)
            bucket = sorted_buckets.get(key)
            if bucket is None or not bucket[1]:
                if not allow_unmatched:
                    raise SynchronizationError(
                        f"No telemetry stream available for ({frame.property_id}, {frame.drone_id}).",
                        details={
                            "frame_id": frame.frame_id,
                            "property_id": frame.property_id,
                            "drone_id": frame.drone_id,
                        },
                    )
                packets.append(
                    FramePacket(frame=frame, telemetry=None, sync_status=SyncStatus.UNMATCHED)
                )
                continue

            ts_list, ordered_records = bucket
            target_ts = frame.timestamp.timestamp()
            pos = bisect_left(ts_list, target_ts)

            candidates: list[DroneTelemetry] = []
            if pos < len(ordered_records):
                candidates.append(ordered_records[pos])
            if pos > 0:
                candidates.append(ordered_records[pos - 1])

            best_record = min(
                candidates,
                key=lambda rec: abs(rec.timestamp.timestamp() - target_ts),
            )
            offset_sec = best_record.timestamp.timestamp() - target_ts
            abs_offset_sec = abs(offset_sec)

            if abs_offset_sec > max_tolerance_sec:
                if not allow_unmatched:
                    raise SynchronizationError(
                        f"Nearest telemetry for frame '{frame.frame_id}' exceeds tolerance "
                        f"({abs_offset_sec:.3f}s > {max_tolerance_sec:.3f}s).",
                        details={
                            "frame_id": frame.frame_id,
                            "property_id": frame.property_id,
                            "drone_id": frame.drone_id,
                            "offset_sec": round(abs_offset_sec, 4),
                            "max_tolerance_sec": max_tolerance_sec,
                        },
                    )
                packets.append(
                    FramePacket(frame=frame, telemetry=None, sync_status=SyncStatus.UNMATCHED)
                )
                continue

            packets.append(
                FramePacket(
                    frame=frame,
                    telemetry=best_record,
                    sync_status=SyncStatus.MATCHED,
                    time_offset_ms=round(offset_sec * 1000.0, 2),
                )
            )

        logger.info(
            "Synchronized frames with telemetry",
            extra={
                "total_frames": len(frames),
                "matched": sum(1 for p in packets if p.sync_status == SyncStatus.MATCHED),
                "unmatched": sum(1 for p in packets if p.sync_status == SyncStatus.UNMATCHED),
            },
        )
        return packets
