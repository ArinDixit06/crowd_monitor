"""Configuration models for zone capacity verification."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ZoneCapacityConfig:
    """Capacity and verification settings for one named polygonal zone."""

    zone_id: str
    max_count: int
    max_density: float | None = None
    watch_threshold_pct: float = 0.85
    clear_threshold_pct: float = 0.90
    min_dwell_seconds: float = 20.0
    smoothing_window_seconds: float = 10.0
    confidence_floor: float = 0.40

    def __post_init__(self) -> None:
        if not self.zone_id:
            raise ValueError("zone_id must not be empty")
        if self.max_count <= 0:
            raise ValueError("max_count must be positive")
        if self.max_density is not None and self.max_density <= 0:
            raise ValueError("max_density must be positive when provided")
        if not 0 < self.watch_threshold_pct < 1:
            raise ValueError("watch_threshold_pct must be between 0 and 1")
        if not 0 < self.clear_threshold_pct < 1:
            raise ValueError("clear_threshold_pct must be between 0 and 1")
        if self.clear_threshold_pct >= 1:
            raise ValueError("clear_threshold_pct must be lower than the trigger threshold")
        if self.clear_threshold_pct < self.watch_threshold_pct:
            raise ValueError(
                "clear_threshold_pct must be at least watch_threshold_pct "
                "so recovery does not skip the watch band"
            )
        if self.min_dwell_seconds <= 0 or self.smoothing_window_seconds <= 0:
            raise ValueError("dwell and smoothing windows must be positive")
        if not 0 <= self.confidence_floor <= 1:
            raise ValueError("confidence_floor must be between 0 and 1")
