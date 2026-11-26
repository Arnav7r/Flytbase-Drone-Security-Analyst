"""OpenCV video ingestion, configurable frame sampling, quality assessment, and crop helpers."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from drone_security.exceptions import VideoIngestionError
from drone_security.logging_utils import get_logger
from drone_security.schemas.ingestion import (
    ExtractedFrame,
    SamplingConfig,
    VideoFormat,
    VideoIngestionResult,
    VideoMetadata,
)
from drone_security.schemas.vision import BoundingBox, FrameQuality

logger = get_logger(__name__)

_SUPPORTED_EXTENSIONS: dict[str, VideoFormat] = {
    ".mp4": VideoFormat.MP4,
    ".avi": VideoFormat.AVI,
}


def resolve_video_format(video_path: Path) -> VideoFormat:
    """Validate and resolve the supported video container format."""
    fmt = _SUPPORTED_EXTENSIONS.get(video_path.suffix.lower())
    if fmt is None:
        raise VideoIngestionError(
            f"Unsupported video format '{video_path.suffix}'. Supported formats: .mp4, .avi.",
            details={"video_path": str(video_path), "supported": sorted(_SUPPORTED_EXTENSIONS)},
        )
    return fmt


def assess_frame_quality(
    frame_bgr: np.ndarray,
    *,
    blur_threshold: float = 55.0,
    low_light_threshold: float = 55.0,
) -> FrameQuality:
    """Compute Laplacian variance blur score and mean grayscale brightness."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        raise VideoIngestionError("Cannot assess quality of an empty or invalid frame array.")
    if frame_bgr.ndim == 2:
        gray = frame_bgr
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        raise VideoIngestionError(
            f"Unexpected frame array shape for quality assessment: {frame_bgr.shape}."
        )

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_mean = float(gray.mean())
    return FrameQuality(
        blur_laplacian_var=round(max(0.0, laplacian_var), 3),
        brightness_mean=round(max(0.0, min(255.0, brightness_mean)), 3),
        is_blurry=laplacian_var < blur_threshold,
        is_low_light=brightness_mean < low_light_threshold,
    )


def extract_bbox_crop(frame_bgr: np.ndarray, bbox: BoundingBox) -> np.ndarray:
    """Extract a safe pixel crop for a normalized BoundingBox."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        raise VideoIngestionError("Cannot crop from an empty or invalid frame.")
    height, width = frame_bgr.shape[:2]
    y1 = max(0, min(height - 1, int(round(bbox.ymin * height))))
    y2 = max(y1 + 1, min(height, int(round(bbox.ymax * height))))
    x1 = max(0, min(width - 1, int(round(bbox.xmin * width))))
    x2 = max(x1 + 1, min(width, int(round(bbox.xmax * width))))
    return frame_bgr[y1:y2, x1:x2]


def estimate_dominant_color(
    frame_bgr: np.ndarray, bbox: BoundingBox | None = None
) -> str:
    """Deterministically estimate normalized dominant color name via HSV statistics."""
    region = extract_bbox_crop(frame_bgr, bbox) if bbox is not None else frame_bgr
    if region.size == 0 or region.ndim != 3 or region.shape[2] < 3:
        return "unknown"

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    # Focus slightly toward the center of the crop to avoid background border bleed
    h_px, w_px = hsv.shape[:2]
    if h_px >= 6 and w_px >= 6:
        hsv = hsv[h_px // 6 : (5 * h_px) // 6, w_px // 6 : (5 * w_px) // 6]

    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    hue = hsv[:, :, 0].astype(np.float32)

    median_val = float(np.median(val))
    median_sat = float(np.median(sat))

    if median_val < 48:
        return "black"
    if median_sat < 38:
        if median_val > 190:
            return "white"
        return "gray"

    chromatic_mask = sat >= 38
    chromatic_hues = hue[chromatic_mask] if np.any(chromatic_mask) else hue.ravel()
    chromatic_vals = val[chromatic_mask] if np.any(chromatic_mask) else val.ravel()
    hist, _ = np.histogram(chromatic_hues, bins=18, range=(0.0, 180.0))
    dominant_hue = float(np.argmax(hist) * 10.0 + 5.0)
    mean_v = float(np.mean(chromatic_vals))

    if dominant_hue < 12 or dominant_hue >= 165:
        return "red"
    if dominant_hue < 22:
        return "orange"
    if dominant_hue < 36:
        return "yellow"
    if dominant_hue < 85:
        return "green"
    if dominant_hue < 130:
        return "dark_blue" if mean_v < 145 else "blue"
    return "purple"


def compute_hsv_histogram(
    frame_bgr: np.ndarray,
    bbox: BoundingBox | None = None,
    bins: tuple[int, int] = (16, 8),
) -> np.ndarray:
    """Compute an L2-normalized 2D Hue-Saturation histogram for downstream Re-ID."""
    region = extract_bbox_crop(frame_bgr, bbox) if bbox is not None else frame_bgr
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256])
    hist = hist.flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm > 0.0:
        hist /= norm
    return hist


class VideoProcessor:
    """Decodes MP4/AVI drone footage, samples frames, checks quality, and saves snapshots."""

    def probe_video(self, video_path: Path | str) -> VideoMetadata:
        """Inspect and validate container/stream metadata without extracting all frames."""
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise VideoIngestionError(
                f"Video file does not exist: {path}",
                details={"video_path": str(path)},
            )
        if path.stat().st_size == 0:
            raise VideoIngestionError(
                f"Video file is empty (0 bytes): {path}",
                details={"video_path": str(path)},
            )

        video_format = resolve_video_format(path)
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise VideoIngestionError(
                    f"Failed to open video stream (possibly corrupted): {path}",
                    details={"video_path": str(path)},
                )
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            if fps <= 0.0 or total_frames <= 0 or width <= 0 or height <= 0:
                raise VideoIngestionError(
                    f"Video stream has invalid metadata (fps={fps}, frames={total_frames}, "
                    f"size={width}x{height}): {path}",
                    details={
                        "video_path": str(path),
                        "fps": fps,
                        "total_frames": total_frames,
                        "width": width,
                        "height": height,
                    },
                )

            return VideoMetadata(
                video_path=path,
                video_format=video_format,
                fps=round(fps, 4),
                total_frames=total_frames,
                width=width,
                height=height,
                duration_sec=round(total_frames / fps, 4),
            )
        finally:
            cap.release()

    def extract_frames(
        self,
        video_path: Path | str,
        *,
        property_id: str,
        drone_id: str,
        session_id: str,
        start_time: datetime,
        sampling_config: SamplingConfig | None = None,
        output_dir: Path | str | None = None,
    ) -> VideoIngestionResult:
        """Extract sampled frames with timestamps, quality metrics, and optional disk snapshots."""
        config = sampling_config or SamplingConfig()
        metadata = self.probe_video(video_path)

        stride_frames: int | None = config.sample_every_n_frames
        if stride_frames is None and config.interval_sec is not None:
            stride_frames = max(1, int(round(config.interval_sec * metadata.fps)))

        target_dir: Path | None = None
        if config.save_frames:
            base_dir = Path(output_dir) if output_dir is not None else Path("./data/frames")
            target_dir = base_dir / property_id / drone_id / session_id
            target_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(metadata.video_path))
        if not cap.isOpened():
            raise VideoIngestionError(
                f"Failed to reopen video for extraction: {metadata.video_path}",
                details={"video_path": str(metadata.video_path)},
            )

        extracted: list[ExtractedFrame] = []
        skipped_corrupt = 0
        valid_frames_seen = 0
        prev_gray: np.ndarray | None = None

        try:
            for frame_idx in range(metadata.total_frames):
                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None or frame_bgr.size == 0:
                    if not config.skip_corrupt_frames:
                        raise VideoIngestionError(
                            f"Corrupted or unreadable frame at index {frame_idx}.",
                            details={"video_path": str(metadata.video_path), "frame_index": frame_idx},
                        )
                    skipped_corrupt += 1
                    logger.warning(
                        "Skipped corrupted video frame",
                        extra={
                            "property_id": property_id,
                            "drone_id": drone_id,
                            "session_id": session_id,
                            "frame_index": frame_idx,
                        },
                    )
                    continue

                valid_frames_seen += 1
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                motion_score = (
                    float(np.mean(cv2.absdiff(gray, prev_gray)))
                    if prev_gray is not None
                    else 0.0
                )
                prev_gray = gray

                stride_hit = stride_frames is not None and (frame_idx % stride_frames == 0)
                motion_hit = (
                    config.motion_threshold is not None
                    and motion_score >= config.motion_threshold
                )
                if not (stride_hit or motion_hit):
                    continue

                if frame_idx == 0 and stride_hit:
                    reason = "first_frame"
                elif motion_hit and not stride_hit:
                    reason = "motion"
                elif config.sample_every_n_frames is not None:
                    reason = "frame_stride"
                else:
                    reason = "interval"

                elapsed_sec = round(frame_idx / metadata.fps, 4)
                frame_ts = start_time + timedelta(seconds=elapsed_sec)
                frame_id = f"{session_id}-{drone_id}-F{frame_idx:05d}"

                quality = assess_frame_quality(
                    frame_bgr,
                    blur_threshold=config.blur_threshold,
                    low_light_threshold=config.low_light_threshold,
                )

                saved_path: Path | None = None
                if target_dir is not None:
                    saved_path = target_dir / f"{frame_id}.jpg"
                    ok = cv2.imwrite(
                        str(saved_path),
                        frame_bgr,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                    )
                    if not ok:
                        raise VideoIngestionError(
                            f"Failed to write extracted frame image to {saved_path}.",
                            details={"frame_id": frame_id, "image_path": str(saved_path)},
                        )

                extracted.append(
                    ExtractedFrame(
                        frame_id=frame_id,
                        property_id=property_id,
                        drone_id=drone_id,
                        session_id=session_id,
                        frame_index=frame_idx,
                        timestamp=frame_ts,
                        elapsed_sec=elapsed_sec,
                        width=int(frame_bgr.shape[1]),
                        height=int(frame_bgr.shape[0]),
                        image_path=saved_path,
                        quality=quality,
                        motion_score=round(motion_score, 3),
                        sampled_reason=reason,
                    )
                )

                if config.max_frames is not None and len(extracted) >= config.max_frames:
                    break
        finally:
            cap.release()

        if valid_frames_seen == 0:
            raise VideoIngestionError(
                f"Video stream yielded zero valid frames: {metadata.video_path}",
                details={"video_path": str(metadata.video_path)},
            )

        logger.info(
            "Video extraction completed",
            extra={
                "property_id": property_id,
                "drone_id": drone_id,
                "session_id": session_id,
                "extracted_count": len(extracted),
                "skipped_corrupt_frames": skipped_corrupt,
            },
        )
        return VideoIngestionResult(
            metadata=metadata,
            frames=extracted,
            skipped_corrupt_frames=skipped_corrupt,
        )
