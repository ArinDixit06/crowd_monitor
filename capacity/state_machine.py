"""Noise-resistant per-zone overcapacity verification state machine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque

from capacity.config import ZoneCapacityConfig


class CapacityState(str, Enum):
    NORMAL = "NORMAL"
    WATCH = "WATCH"
    OVER_CAPACITY_PENDING = "OVER_CAPACITY_PENDING"
    OVER_CAPACITY_VERIFIED = "OVER_CAPACITY_VERIFIED"
    RECOVERING = "RECOVERING"


@dataclass(frozen=True, slots=True)
class CapacitySample:
    timestamp: float
    raw_count: int
    confidence: float
    density: float | None


@dataclass(frozen=True, slots=True)
class StateTransition:
    timestamp: float
    previous_state: CapacityState
    current_state: CapacityState
    reason: str


class ZoneCapacityMonitor:
    """Verifies a zone using confidence-filtered, video-time rolling averages."""

    def __init__(self, config: ZoneCapacityConfig) -> None:
        self.config = config
        self.state = CapacityState.NORMAL
        self._samples: Deque[CapacitySample] = deque()
        self._transitions: list[StateTransition] = []
        self._pending_since: float | None = None
        self._verified_at: float | None = None
        self._last_timestamp: float | None = None
        self.smoothed_count: float | None = None
        self.smoothed_density: float | None = None
        self.smoothed_confidence: float | None = None

    @property
    def verified_at(self) -> float | None:
        return self._verified_at

    @property
    def pending_since(self) -> float | None:
        return self._pending_since

    def update(
        self,
        timestamp: float,
        raw_count: int,
        confidence: float,
        density: float | None = None,
    ) -> CapacityState:
        """Ingest one video-time sample and return the current capacity state."""
        if raw_count < 0:
            raise ValueError("raw_count cannot be negative")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if density is not None and density < 0:
            raise ValueError("density cannot be negative")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("timestamps must be monotonic")
        self._last_timestamp = timestamp

        if confidence < self.config.confidence_floor:
            # Unreliable frames neither establish nor clear a safety condition.
            self._expire_samples(timestamp)
            self._refresh_smoothing()
            return self.state

        self._samples.append(CapacitySample(timestamp, raw_count, confidence, density))
        self._expire_samples(timestamp)
        self._refresh_smoothing()
        self._advance(timestamp)
        return self.state

    def get_transition_log(self) -> list[StateTransition]:
        """Return a copy of the timestamped state-change audit trail."""
        return list(self._transitions)

    def _expire_samples(self, timestamp: float) -> None:
        cutoff = timestamp - self.config.smoothing_window_seconds
        while self._samples and self._samples[0].timestamp < cutoff:
            self._samples.popleft()

    def _refresh_smoothing(self) -> None:
        if not self._samples:
            self.smoothed_count = None
            self.smoothed_density = None
            self.smoothed_confidence = None
            return
        weight_total = sum(sample.confidence for sample in self._samples)
        self.smoothed_count = sum(
            sample.raw_count * sample.confidence for sample in self._samples
        ) / weight_total
        density_samples = [sample for sample in self._samples if sample.density is not None]
        if density_samples:
            density_weight = sum(sample.confidence for sample in density_samples)
            self.smoothed_density = sum(
                sample.density * sample.confidence for sample in density_samples
            ) / density_weight
        else:
            self.smoothed_density = None
        self.smoothed_confidence = weight_total / len(self._samples)

    def _ratio(self) -> float:
        assert self.smoothed_count is not None
        ratios = [self.smoothed_count / self.config.max_count]
        if self.config.max_density is not None and self.smoothed_density is not None:
            ratios.append(self.smoothed_density / self.config.max_density)
        return max(ratios)

    def _advance(self, timestamp: float) -> None:
        if self.smoothed_count is None:
            return
        ratio = self._ratio()
        at_or_over_capacity = ratio >= 1.0
        in_watch_band = ratio >= self.config.watch_threshold_pct
        cleared = ratio < self.config.clear_threshold_pct

        if self.state is CapacityState.NORMAL:
            if at_or_over_capacity:
                self._enter_pending(timestamp)
            elif in_watch_band:
                self._transition(timestamp, CapacityState.WATCH, "entered watch threshold")
        elif self.state is CapacityState.WATCH:
            if at_or_over_capacity:
                self._enter_pending(timestamp)
            elif not in_watch_band:
                self._transition(timestamp, CapacityState.NORMAL, "left watch threshold")
        elif self.state is CapacityState.OVER_CAPACITY_PENDING:
            if not at_or_over_capacity:
                self._pending_since = None
                target = CapacityState.WATCH if in_watch_band else CapacityState.NORMAL
                self._transition(timestamp, target, "capacity no longer exceeded")
            elif self._pending_since is not None and (
                timestamp - self._pending_since >= self.config.min_dwell_seconds
            ):
                self._verified_at = timestamp
                self._transition(
                    timestamp,
                    CapacityState.OVER_CAPACITY_VERIFIED,
                    "overcapacity sustained for required dwell time",
                )
        elif self.state is CapacityState.OVER_CAPACITY_VERIFIED:
            if cleared:
                self._transition(
                    timestamp,
                    CapacityState.RECOVERING,
                    "below clear threshold",
                )
        elif self.state is CapacityState.RECOVERING:
            if at_or_over_capacity:
                self._enter_pending(timestamp)
            elif not in_watch_band:
                self._transition(timestamp, CapacityState.NORMAL, "recovered to normal")

    def _enter_pending(self, timestamp: float) -> None:
        self._pending_since = timestamp
        self._transition(
            timestamp,
            CapacityState.OVER_CAPACITY_PENDING,
            "capacity threshold exceeded",
        )

    def _transition(
        self, timestamp: float, new_state: CapacityState, reason: str
    ) -> None:
        if self.state is new_state:
            return
        self._transitions.append(
            StateTransition(timestamp, self.state, new_state, reason)
        )
        self.state = new_state
