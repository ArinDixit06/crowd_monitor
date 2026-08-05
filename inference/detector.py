"""YOLOv8 person detector with no video-source responsibilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Detection:
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


class PersonDetector:
    """Runs YOLO inference and returns only COCO person detections."""

    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.4):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Install ultralytics before creating PersonDetector."
            ) from error
        self._model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self._model.predict(
            frame,
            classes=[0],
            conf=self.confidence_threshold,
            verbose=False,
        )[0]
        if result.boxes is None:
            return []
        xyxy = result.boxes.xyxy.cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        return [
            Detection(tuple(map(float, box)), float(confidence))
            for box, confidence in zip(xyxy, confidences)
        ]
