"""Polygon zone definitions and centroid-to-zone assignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from inference.detector import Detection

Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Zone:
    zone_id: str
    polygon: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.polygon) < 3:
            raise ValueError("A zone polygon needs at least three vertices")


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Return whether a point is inside a polygon, including its boundary."""
    x, y = point
    inside = False
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        on_edge = (x2 - x1) * (y - y1) == (y2 - y1) * (x - x1)
        if on_edge and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            return True
        if (y1 > y) != (y2 > y):
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x <= crossing_x:
                inside = not inside
    return inside


def zone_for_point(point: Point, zones: Iterable[Zone]) -> str | None:
    for zone in zones:
        if point_in_polygon(point, zone.polygon):
            return zone.zone_id
    return None


def assign_detections_to_zones(
    detections: Iterable[Detection], zones: Iterable[Zone]
) -> dict[str, list[Detection]]:
    zone_list = list(zones)
    assigned = {zone.zone_id: [] for zone in zone_list}
    for detection in detections:
        zone_id = zone_for_point(detection.centroid, zone_list)
        if zone_id is not None:
            assigned[zone_id].append(detection)
    return assigned
