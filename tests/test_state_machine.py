import unittest

from capacity.config import ZoneCapacityConfig
from capacity.state_machine import CapacityState, ZoneCapacityMonitor


def make_monitor() -> ZoneCapacityMonitor:
    return ZoneCapacityMonitor(
        ZoneCapacityConfig(
            zone_id="platform-a",
            max_count=10,
            watch_threshold_pct=0.85,
            clear_threshold_pct=0.90,
            min_dwell_seconds=5,
            smoothing_window_seconds=1,
            confidence_floor=0.5,
        )
    )


class ZoneCapacityMonitorTests(unittest.TestCase):
    def test_synthetic_sequence_requires_dwell_after_entering_pending(self) -> None:
        monitor = make_monitor()
        sequence = (
            (0, 9, 1.0),
            (1, 11, 1.0),
            (5.9, 11, 1.0),
            (6, 11, 1.0),
        )

        states = [
            monitor.update(timestamp, raw_count, confidence)
            for timestamp, raw_count, confidence in sequence
        ]

        self.assertEqual(
            states,
            [
                CapacityState.WATCH,
                CapacityState.OVER_CAPACITY_PENDING,
                CapacityState.OVER_CAPACITY_PENDING,
                CapacityState.OVER_CAPACITY_VERIFIED,
            ],
        )
        self.assertEqual(monitor.verified_at, 6)

    def test_single_frame_spike_is_not_verified(self) -> None:
        monitor = make_monitor()
        monitor.update(0, 5, 1.0)
        monitor.update(1, 12, 1.0)
        monitor.update(2, 5, 1.0)

        self.assertNotEqual(monitor.state, CapacityState.OVER_CAPACITY_VERIFIED)
        self.assertIsNone(monitor.verified_at)

    def test_sustained_overcapacity_requires_full_dwell_time(self) -> None:
        monitor = make_monitor()
        for timestamp in range(0, 5):
            monitor.update(timestamp, 12, 1.0)
            self.assertNotEqual(monitor.state, CapacityState.OVER_CAPACITY_VERIFIED)

        self.assertEqual(
            monitor.update(5, 12, 1.0), CapacityState.OVER_CAPACITY_VERIFIED
        )
        self.assertEqual(monitor.verified_at, 5)

    def test_threshold_flicker_does_not_flap_verified_state(self) -> None:
        monitor = make_monitor()
        for timestamp in range(6):
            monitor.update(timestamp, 12, 1.0)
        self.assertEqual(monitor.state, CapacityState.OVER_CAPACITY_VERIFIED)

        for timestamp, count in enumerate((9, 10, 9, 10), start=6):
            monitor.update(timestamp, count, 1.0)
        self.assertEqual(monitor.state, CapacityState.OVER_CAPACITY_VERIFIED)

        monitor.update(10, 7, 1.0)
        self.assertEqual(monitor.state, CapacityState.RECOVERING)

    def test_low_confidence_samples_neither_trigger_nor_clear(self) -> None:
        monitor = make_monitor()
        for timestamp in range(6):
            monitor.update(timestamp, 12, 1.0)
        self.assertEqual(monitor.state, CapacityState.OVER_CAPACITY_VERIFIED)

        monitor.update(6, 0, 0.2)
        self.assertEqual(monitor.state, CapacityState.OVER_CAPACITY_VERIFIED)

        quiet_monitor = make_monitor()
        for timestamp in range(7):
            quiet_monitor.update(timestamp, 20, 0.2)
        self.assertEqual(quiet_monitor.state, CapacityState.NORMAL)

    def test_confidence_weighting_reduces_uncertain_count_impact(self) -> None:
        monitor = make_monitor()
        monitor.update(0, 0, 0.5)
        monitor.update(0.5, 20, 1.0)

        self.assertAlmostEqual(monitor.smoothed_count, 40 / 3)
        self.assertAlmostEqual(monitor.smoothed_confidence, 0.75)
        self.assertEqual(monitor.state, CapacityState.OVER_CAPACITY_PENDING)

    def test_synthetic_sequence_uses_clear_hysteresis_before_recovering(self) -> None:
        monitor = make_monitor()
        for timestamp in range(6):
            monitor.update(timestamp, 12, 1.0)
        self.assertEqual(monitor.state, CapacityState.OVER_CAPACITY_VERIFIED)

        for timestamp, raw_count in ((6, 9), (7, 10), (8, 9)):
            self.assertEqual(
                monitor.update(timestamp, raw_count, 1.0),
                CapacityState.OVER_CAPACITY_VERIFIED,
            )

        self.assertEqual(
            monitor.update(9, 8, 1.0), CapacityState.RECOVERING
        )


if __name__ == "__main__":
    unittest.main()
