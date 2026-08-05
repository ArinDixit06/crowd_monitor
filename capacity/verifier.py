"""Coordinates independent capacity monitors for all configured zones."""

from __future__ import annotations

from collections.abc import Iterable

from capacity.config import ZoneCapacityConfig
from capacity.state_machine import CapacityState, ZoneCapacityMonitor


class CapacityVerifier:
    def __init__(self, zone_configs: Iterable[ZoneCapacityConfig]) -> None:
        self.monitors = {
            config.zone_id: ZoneCapacityMonitor(config) for config in zone_configs
        }

    def update(
        self,
        zone_id: str,
        timestamp: float,
        raw_count: int,
        confidence: float,
        density: float | None = None,
    ) -> CapacityState:
        try:
            monitor = self.monitors[zone_id]
        except KeyError as error:
            raise KeyError(f"No capacity configuration exists for zone '{zone_id}'") from error
        return monitor.update(timestamp, raw_count, confidence, density)

    def check_all(self) -> list[str]:
        return [
            zone_id
            for zone_id, monitor in self.monitors.items()
            if monitor.state is CapacityState.OVER_CAPACITY_VERIFIED
        ]
