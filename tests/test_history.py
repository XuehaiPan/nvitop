"""Check history graphs with missing and non-finite metric readings."""  # noqa: INP001

from __future__ import annotations

import math
import unittest
from typing import TYPE_CHECKING
from unittest.mock import patch

from nvitop import NA
from nvitop.tui.library.history import BufferedHistoryGraph, HistoryGraph


if TYPE_CHECKING:
    from collections.abc import Iterator

    from nvitop import NaType


def _format_percent(value: float) -> str:
    return NA if value is NA else f'{value:.1f}%'  # type: ignore[comparison-overlap]


class _FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now: float = now

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> float:
        """Advance the clock by ``delta`` seconds."""
        self.now += delta
        return self.now


class TestHistoryGraph(unittest.TestCase):
    """Exercise ``HistoryGraph`` with ``NA`` and ``NaN`` inputs."""

    def test_nan_treated_like_na_without_crash_or_corrupting_max_value(self) -> None:
        """``NaN`` readings must act like ``NA`` and never wedge ``max_value``."""
        clock = _FakeClock(10.0)
        with patch('nvitop.tui.library.history.time.monotonic', side_effect=clock):
            graph = HistoryGraph(
                upperbound=100.0,
                width=2,
                height=4,
                baseline=0.0,
                dynamic_bound=True,
                format=_format_percent,
            )

            graph.add(50.0)
            assert graph.last_value == 50.0
            assert graph.max_value == 50.0
            assert str(graph) == '50.0%'

            for missing in (math.nan, float('nan'), float('-nan'), float(NA), NA / 1024):
                clock.now += 2.0
                graph.add(missing)
                assert not math.isnan(graph.last_value)
                assert not math.isnan(graph.max_value)
                assert not math.isnan(graph.bound)
                assert graph.last_value == graph.baseline - 0.1
                assert str(graph) == 'N/A'

            # After `maxlen` (5) missing entries, 50.0 has slid out of the window.
            assert graph.max_value == graph.baseline - 0.1
            assert graph.max_value_string() == 'N/A'

            # Subsequent valid values still update and evict `max_value` normally.
            clock.now += 2.0
            graph.add(40.0)
            assert graph.max_value == 40.0
            for _ in range(graph.maxlen):
                clock.now += 2.0
                graph.add(10.0)
            assert graph.max_value == 10.0

            # Resizing rebuilds internal queues from `history` without any `NaN`.
            graph.width = 4
            assert not math.isnan(graph.max_value)
            graph.width = 2
            assert graph.max_value == 10.0

    def test_initial_nan_does_not_wedge_dynamic_bound_or_blank_future_bars(self) -> None:
        """Starting with ``NaN`` readings must not poison ``bound`` or ``max_value``."""
        clock = _FakeClock(0.0)
        with patch('nvitop.tui.library.history.time.monotonic', side_effect=clock):
            graph = HistoryGraph(
                upperbound=100.0,
                width=2,
                height=4,
                baseline=0.0,
                dynamic_bound=True,
            )

            for _ in range(graph.maxlen + 1):
                clock.now += 2.0
                graph.add(math.nan)

            assert graph.max_value == graph.baseline - 0.1
            assert graph.bound == graph.min_bound

            clock.now += 2.0
            graph.add(80.0)
            assert graph.last_value == 80.0
            assert graph.max_value == 80.0
            assert graph.max_value_string() == '80.0'
            assert any(line.strip() for line in graph.graph)

    def test_hook_handles_nan_and_na_return_values(self) -> None:
        """Wrapped metric functions returning ``NaN`` or ``NA`` must not crash."""
        readings: Iterator[float | NaType] = iter((25.0, float(NA), NA))
        graph = HistoryGraph(
            upperbound=100.0,
            width=5,
            height=3,
            baseline=0.0,
            format=_format_percent,
        )
        wrapped = graph(lambda: next(readings))

        assert wrapped() == 25.0
        assert str(graph) == '25.0%'

        assert math.isnan(wrapped())
        assert str(graph) == 'N/A'
        assert graph.max_value == 25.0

        assert wrapped() is NA
        assert str(graph) == 'N/A'
        assert graph.max_value == 25.0


class TestBufferedHistoryGraph(unittest.TestCase):
    """Exercise ``BufferedHistoryGraph`` interval buffering with missing samples."""

    def test_transient_na_does_not_turn_zero_reading_into_na(self) -> None:
        """Mixing ``0.0`` and ``NA`` at ``baseline=0.0`` must preserve ``0.0``."""
        clock = _FakeClock(0.0)
        with patch('nvitop.tui.library.history.time.monotonic', side_effect=clock):
            graph = BufferedHistoryGraph(
                upperbound=100.0,
                width=5,
                height=3,
                baseline=0.0,
                interval=1.0,
                format=_format_percent,
            )

            graph.add(0.0)
            clock.now = 0.5
            graph.add(NA)

            # Before the first flush, `last_value` must remain 0.0 rather than -0.05.
            assert graph.last_value == 0.0
            assert str(graph) == '0.0%'

            clock.now = 1.0
            graph.add(0.0)
            assert graph[0] == 0.0
            assert graph.last_value == 0.0
            assert str(graph) == '0.0%'

    def test_mixed_valid_and_missing_samples_average_only_valid_readings(self) -> None:
        """Missing ``NA`` and ``NaN`` samples must not dilute valid samples in the buffer."""
        clock = _FakeClock(0.0)
        with patch('nvitop.tui.library.history.time.monotonic', side_effect=clock):
            graph = BufferedHistoryGraph(
                upperbound=100.0,
                width=5,
                height=3,
                baseline=0.0,
                interval=1.0,
            )

            # Interval [0.0, 1.0): [80.0, NA] -> 80.0 (not 39.95).
            graph.add(80.0)
            clock.now = 0.5
            graph.add(NA)
            assert graph.last_value == 80.0

            # Interval [1.0, 2.0): [NaN, 60.0, NA, 100.0] -> 80.0.
            clock.now = 1.0
            graph.add(math.nan)
            assert graph[0] == 80.0
            clock.now = 1.2
            graph.add(60.0)
            clock.now = 1.5
            graph.add(NA)
            clock.now = 1.8
            graph.add(100.0)

            clock.now = 2.0
            graph.add(NA)
            assert graph[0] == 80.0
            assert graph[1] == 80.0
            assert str(graph) == '80.0'

    def test_negative_baseline_mixed_with_na_preserves_valid_sample(self) -> None:
        """Valid samples above a negative ``baseline`` must not be averaged with ``NA``."""
        clock = _FakeClock(0.0)
        with patch('nvitop.tui.library.history.time.monotonic', side_effect=clock):
            graph = BufferedHistoryGraph(
                upperbound=100.0,
                width=5,
                height=3,
                baseline=-20.0,
                interval=1.0,
            )

            graph.add(NA)
            clock.now = 0.5
            graph.add(-10.0)
            assert graph.last_value == -10.0

            clock.now = 1.0
            graph.add(NA)
            assert graph[0] == -10.0
            assert str(graph) == '-10.0'

    def test_interval_with_only_missing_samples_flushes_sentinel_and_advances_time(self) -> None:
        """An elapsed interval with only ``NA`` or ``NaN`` must flush a missing reading."""
        clock = _FakeClock(0.0)
        with patch('nvitop.tui.library.history.time.monotonic', side_effect=clock):
            graph = BufferedHistoryGraph(
                upperbound=100.0,
                width=5,
                height=3,
                baseline=0.0,
                interval=1.0,
                format=_format_percent,
            )

            # Before first flush with only missing samples: reports 'N/A'.
            graph.add(NA)
            clock.now = 0.4
            graph.add(math.nan)
            assert graph.last_value == graph.baseline - 0.1
            assert str(graph) == 'N/A'

            # Flush [0.0, 1.0) missing interval when a valid reading arrives at t=1.0.
            clock.now = 1.0
            graph.add(80.0)
            assert graph[0] == graph.baseline - 0.1
            assert graph.last_update_time == 1.0
            assert graph.last_value == 80.0
            assert str(graph) == '80.0%'

            # Flush [1.0, 2.0) valid interval at t=2.0 when missing readings start.
            clock.now = 2.0
            graph.add(NA)
            assert graph[0] == 80.0
            assert graph.last_update_time == 2.0
            clock.now = 2.5
            graph.add(math.nan)

            # Flush [2.0, 3.0) missing-only interval at t=3.0.
            clock.now = 3.0
            graph.add(NA)
            assert graph[0] == graph.baseline - 0.1
            assert graph[1] == 80.0
            assert graph.last_update_time == 3.0
            assert graph.last_value == graph.baseline - 0.1
            assert str(graph) == 'N/A'
            assert graph.max_value == 80.0

            # A valid sample in [3.0, 4.0) immediately updates `last_value`.
            clock.now = 3.3
            graph.add(45.0)
            assert graph.last_value == 45.0
            assert str(graph) == '45.0%'

    def test_multi_interval_gap_interpolates_valid_values_not_missing_sentinel(self) -> None:
        """Multi-interval gaps interpolate valid values without using ``baseline - 0.1``."""
        clock = _FakeClock(0.0)
        with patch('nvitop.tui.library.history.time.monotonic', side_effect=clock):
            graph = BufferedHistoryGraph(
                upperbound=100.0,
                width=10,
                height=3,
                baseline=0.0,
                interval=1.0,
            )

            graph.add(20.0)
            clock.now = 1.0
            graph.add(80.0)
            assert graph[0] == 20.0

            # Jump 3 intervals with a valid buffered reading (20.0 -> 80.0): 40.0, 60.0, 80.0.
            clock.now = 4.0
            graph.add(NA)
            assert graph[0] == 80.0
            assert graph[1] == 60.0
            assert graph[2] == 40.0
            assert graph[3] == 20.0
            assert graph.last_update_time == 4.0

            # Jump 3 intervals with only missing readings: fills missing sentinels, not 53.3/26.6.
            clock.now = 7.0
            graph.add(NA)
            assert graph[0] == graph.baseline - 0.1
            assert graph[1] == graph.baseline - 0.1
            assert graph[2] == graph.baseline - 0.1
            assert graph[3] == 80.0
            assert graph.last_update_time == 7.0
