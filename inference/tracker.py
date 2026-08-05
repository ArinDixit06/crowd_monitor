"""ByteTrack wrapper that exposes only short-lived aggregate tracking data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from inference.detector import Detection


@dataclass(frozen=True, slots=True)
class TrackedPerson(Detection):
    track_id: int | None = None


class PersonTracker:
    """Runs Ultralytics ByteTrack per frame; track IDs are never persisted externally."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.4,
        tracker_config: str = "bytetrack.yaml",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Install ultralytics before creating PersonTracker."
            ) from error
        self._model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.tracker_config = tracker_config

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
        result = self._model.track(
            frame,
            persist=True,
            classes=[0],
            conf=self.confidence_threshold,
            tracker=self.tracker_config,
            verbose=False,
        )[0]
        if result.boxes is None:
            return []
        xyxy = result.boxes.xyxy.cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        ids = (
            result.boxes.id.int().cpu().tolist()
            if result.boxes.id is not None
            else [None] * len(xyxy)
        )
        return [
            TrackedPerson(
                bbox=tuple(map(float, box)),
                confidence=float(confidence),
                track_id=track_id,
            )
            for box, confidence, track_id in zip(xyxy, confidences, ids)
        ]
