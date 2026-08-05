"""Structured, video-time rate-limited capacity alert generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from capacity.state_machine import CapacityState, ZoneCapacityMonitor


@dataclass(frozen=True, slots=True)
class CapacityAlert:
    zone_id: str
    verified_at: float
    current_count: float
    capacity_limit: int
    overcapacity_pct: float
    sustained_duration_sec: float
    confidence_score: float
    recommended_action: str
    alert_kind: str

    def to_payload(self) -> dict[str, object]:
        """Return a JSON-ready alert payload for an operator-facing integration."""
        return asdict(self)


class AlertBuilder:
    def __init__(self, realert_interval_seconds: float = 60.0) -> None:
        if realert_interval_seconds <= 0:
            raise ValueError("realert_interval_seconds must be positive")
        self.realert_interval_seconds = realert_interval_seconds
        self._last_alert_at: dict[str, float] = {}

    def build_if_due(
        self, zone_id: str, monitor: ZoneCapacityMonitor, timestamp: float
    ) -> CapacityAlert | None:
        if monitor.state is not CapacityState.OVER_CAPACITY_VERIFIED:
            return None
        if monitor.verified_at is None or monitor.smoothed_count is None:
            return None
        previous = self._last_alert_at.get(zone_id)
        if previous is not None and timestamp - previous < self.realert_interval_seconds:
            return None
        self._last_alert_at[zone_id] = timestamp
        return CapacityAlert(
            zone_id=zone_id,
            verified_at=monitor.verified_at,
            current_count=monitor.smoothed_count,
            capacity_limit=monitor.config.max_count,
            overcapacity_pct=(monitor.smoothed_count / monitor.config.max_count - 1) * 100,
            sustained_duration_sec=timestamp - monitor.verified_at,
            confidence_score=monitor.smoothed_confidence or 0.0,
            recommended_action="Notify the human crowd-safety operator to assess this zone.",
            alert_kind="initial" if previous is None else "escalation",
        )
