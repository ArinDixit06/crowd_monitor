"""File-video runner that keeps source I/O separate from inference and verification."""

from __future__ import annotations

import csv
import json
from collections.abc import Generator, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from capacity.alerts import AlertBuilder, CapacityAlert
from capacity.verifier import CapacityVerifier
from inference.density import DistanceCalibration, people_per_square_meter
from inference.detector import PersonDetector
from inference.tracker import PersonTracker, TrackedPerson
from inference.zones import Zone, assign_detections_to_zones


@dataclass(frozen=True, slots=True)
class VideoFrame:
    image: np.ndarray
    frame_number: int
    timestamp: float
    fps: float


@dataclass(frozen=True, slots=True)
class VideoRunnerConfig:
    sampling_interval: int = 1
    output_fps: float | None = None

    def __post_init__(self) -> None:
        if self.sampling_interval < 1:
            raise ValueError("sampling_interval must be at least 1")

    @classmethod
    def full_mode(cls) -> "VideoRunnerConfig":
        return cls(sampling_interval=1)

    @classmethod
    def fast_mode(cls, every_nth_frame: int = 4) -> "VideoRunnerConfig":
        return cls(sampling_interval=every_nth_frame)


@dataclass(frozen=True, slots=True)
class VideoRunResult:
    annotated_video_path: Path
    csv_log_path: Path
    json_log_path: Path
    alerts: tuple[CapacityAlert, ...]
    transition_log: dict[str, list[dict[str, object]]]


def video_file_frames(video_path: str | Path) -> Generator[VideoFrame, None, None]:
    """Yield frames with video-time timestamps; replace this source for future RTSP use."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video source: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        capture.release()
        raise ValueError("Video source reports an invalid FPS")
    frame_number = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            yield VideoFrame(image, frame_number, frame_number / fps, fps)
            frame_number += 1
    finally:
        capture.release()


class VideoCapacityRunner:
    """Produces annotated video and auditable capacity samples from a frame generator."""

    def __init__(
        self,
        detector: PersonDetector,
        tracker: PersonTracker,
        zones: Iterable[Zone],
        verifier: CapacityVerifier,
        calibration: DistanceCalibration | None = None,
        alert_builder: AlertBuilder | None = None,
        config: VideoRunnerConfig | None = None,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.zones = tuple(zones)
        self.verifier = verifier
        self.calibration = calibration
        self.alert_builder = alert_builder or AlertBuilder()
        self.config = config or VideoRunnerConfig.full_mode()
        unknown = {zone.zone_id for zone in self.zones} - set(verifier.monitors)
        if unknown:
            raise ValueError(f"Missing capacity config for zones: {sorted(unknown)}")

    def run_file(
        self,
        video_path: str | Path,
        annotated_video_path: str | Path,
        csv_log_path: str | Path,
        json_log_path: str | Path,
    ) -> VideoRunResult:
        return self.run_frames(
            video_file_frames(video_path),
            annotated_video_path,
            csv_log_path,
            json_log_path,
        )

    def run_frames(
        self,
        frames: Iterable[VideoFrame],
        annotated_video_path: str | Path,
        csv_log_path: str | Path,
        json_log_path: str | Path,
    ) -> VideoRunResult:
        """Run any frame source that supplies monotonic video-time timestamps."""
        annotated_path = Path(annotated_video_path)
        csv_path = Path(csv_log_path)
        json_path = Path(json_log_path)
        for path in (annotated_path, csv_path, json_path):
            path.parent.mkdir(parents=True, exist_ok=True)

        writer: cv2.VideoWriter | None = None
        sample_rows: list[dict[str, object]] = []
        emitted_alerts: list[CapacityAlert] = []
        latest_tracks: list[TrackedPerson] = []

        try:
            for frame in frames:
                if writer is None:
                    writer = self._open_writer(annotated_path, frame)
                if frame.frame_number % self.config.sampling_interval == 0:
                    detections = self.detector.detect(frame.image)
                    frame_confidence = (
                        sum(item.confidence for item in detections) / len(detections)
                        if detections
                        else 0.0
                    )
                    latest_tracks = self.tracker.track(frame.image)
                    assigned = assign_detections_to_zones(latest_tracks, self.zones)
                    for zone in self.zones:
                        zone_tracks = assigned[zone.zone_id]
                        count = len(zone_tracks)
                        density = (
                            people_per_square_meter(count, zone, self.calibration)
                            if self.calibration is not None
                            else None
                        )
                        state = self.verifier.update(
                            zone.zone_id,
                            frame.timestamp,
                            count,
                            frame_confidence,
                            density,
                        )
                        sample_rows.append(
                            {
                                "timestamp": frame.timestamp,
                                "zone_id": zone.zone_id,
                                "raw_count": count,
                                "density": density,
                                "frame_confidence_avg": frame_confidence,
                                "state": state.value,
                            }
                        )
                        alert = self.alert_builder.build_if_due(
                            zone.zone_id,
                            self.verifier.monitors[zone.zone_id],
                            frame.timestamp,
                        )
                        if alert is not None:
                            emitted_alerts.append(alert)
                annotated = self._annotate(frame.image, latest_tracks)
                writer.write(annotated)
        finally:
            if writer is not None:
                writer.release()

        self._write_logs(csv_path, json_path, sample_rows)
        transition_log = {
            zone_id: [
                {
                    "timestamp": transition.timestamp,
                    "previous_state": transition.previous_state.value,
                    "current_state": transition.current_state.value,
                    "reason": transition.reason,
                }
                for transition in monitor.get_transition_log()
            ]
            for zone_id, monitor in self.verifier.monitors.items()
        }
        return VideoRunResult(
            annotated_path,
            csv_path,
            json_path,
            tuple(emitted_alerts),
            transition_log,
        )

    def _open_writer(self, path: Path, frame: VideoFrame) -> cv2.VideoWriter:
        height, width = frame.image.shape[:2]
        fps = self.config.output_fps or frame.fps
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise OSError(f"Could not create annotated video: {path}")
        return writer

    def _annotate(self, image: np.ndarray, tracks: Iterable[TrackedPerson]) -> np.ndarray:
        canvas = image.copy()
        for zone in self.zones:
            polygon = np.array(zone.polygon, dtype=np.int32)
            cv2.polylines(canvas, [polygon], True, (0, 220, 255), 2)
            monitor = self.verifier.monitors[zone.zone_id]
            count = monitor.smoothed_count if monitor.smoothed_count is not None else 0.0
            label = f"{zone.zone_id}: {monitor.state.value} {count:.1f}/{monitor.config.max_count}"
            origin = tuple(polygon[0])
            cv2.putText(
                canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2
            )
        for track in tracks:
            x1, y1, x2, y2 = map(int, track.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"person {track.track_id}" if track.track_id is not None else "person"
            cv2.putText(
                canvas, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 255, 0), 1,
            )
        return canvas

    @staticmethod
    def _write_logs(
        csv_path: Path, json_path: Path, rows: list[dict[str, object]]
    ) -> None:
        columns = [
            "timestamp",
            "zone_id",
            "raw_count",
            "density",
            "frame_confidence_avg",
            "state",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(rows, file, indent=2)
