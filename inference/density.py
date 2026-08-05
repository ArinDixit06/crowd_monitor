"""Pixel-to-metric area calibration utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from inference.zones import Point, Zone


@dataclass(frozen=True, slots=True)
class DistanceCalibration:
    """One measured scene distance used for a planar pixel-to-meter conversion."""

    known_distance_pixels: float
    known_distance_meters: float

    def __post_init__(self) -> None:
        if self.known_distance_pixels <= 0 or self.known_distance_meters <= 0:
            raise ValueError("Calibration distances must be positive")

    @property
    def meters_per_pixel(self) -> float:
        return self.known_distance_meters / self.known_distance_pixels


def polygon_area_pixels(polygon: Sequence[Point]) -> float:
    return abs(
        sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1])
        )
    ) / 2


def zone_area_square_meters(zone: Zone, calibration: DistanceCalibration) -> float:
    return polygon_area_pixels(zone.polygon) * calibration.meters_per_pixel**2


def people_per_square_meter(
    people_count: int, zone: Zone, calibration: DistanceCalibration
) -> float:
    area = zone_area_square_meters(zone, calibration)
    if area == 0:
        raise ValueError("Zone area must be non-zero")
    return people_count / area
