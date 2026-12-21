"""Check resource metric collection without requiring NVML or a GPU."""  # noqa: INP001

from __future__ import annotations

import contextlib
import gc
import math
import os
import threading
import time
import unittest
from unittest.mock import Mock, patch

import pytest

from nvitop import GiB, GpuProcess, MiB, ResourceMetricCollector, Snapshot
from nvitop.api.collector import _StatisticsMaintainer


def _make_device(
    index: int = 0,
    *,
    memory_used: int = 8 * GiB,
    memory_total: int = 24 * GiB,
    gpu_utilization: int = 40,
    memory_utilization: int = 25,
) -> Mock:
    """Create a mock ``Device`` with deterministic snapshot metrics."""
    memory_free = memory_total - memory_used
    memory_percent = round(100.0 * memory_used / memory_total, 1)
    device = Mock()
    device.index = index
    device.is_mig_device.return_value = False
    device.mig_devices.return_value = []
    device.memory_total.return_value = memory_total
    device.processes.return_value = {}
    device.as_snapshot.side_effect = lambda: Snapshot(
        device,
        index=index,
        physical_index=index,
        is_mig_device=False,
        memory_used=memory_used,
        memory_free=memory_free,
        memory_total=memory_total,
        memory_percent=memory_percent,
        gpu_utilization=gpu_utilization,
        memory_utilization=memory_utilization,
        fan_speed=35,
        temperature=55,
        power_usage=125_000,
        power_limit=300_000,
    )
    return device


def _wait_until(predicate: object, *, timeout: float = 1.0) -> bool:
    """Poll ``predicate`` until it returns ``True`` or ``timeout`` seconds elapse."""
    callable_predicate = predicate
    assert callable(callable_predicate)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if callable_predicate():
            return True
        time.sleep(0.005)
    return bool(callable_predicate())


class TestCollectorDaemonLifecycle(unittest.TestCase):
    """Verify background daemon restart across activation cycles and clean shutdown."""

    def test_daemon_restarts_across_multiple_activations(self) -> None:
        """Background daemon keeps collecting across sequential ``with collector(...):`` blocks."""
        gpu0 = _make_device(0, memory_used=8 * GiB)
        collector = ResourceMetricCollector(devices=[gpu0], root_pids=set(), interval=0.02)

        with collector(tag='train'):
            assert _wait_until(
                lambda: (
                    collector._metric_buffer is not None  # pylint: disable=protected-access
                    and len(collector._metric_buffer) >= 2  # pylint: disable=protected-access
                ),
            )
            train_metrics = collector.collect()
            assert train_metrics['train/gpu:0/memory_used (MiB)/last'] == 8192.0

        # Wait briefly to confirm the daemon pauses without terminating after deactivation.
        time.sleep(0.04)
        assert not collector._daemon_running.is_set()  # pylint: disable=protected-access
        assert collector._daemon.is_alive()  # pylint: disable=protected-access
        calls_while_inactive = gpu0.as_snapshot.call_count
        time.sleep(0.05)
        assert gpu0.as_snapshot.call_count == calls_while_inactive

        # Update device reading and enter a second collection block without manual snapshots.
        gpu1 = _make_device(0, memory_used=12 * GiB)
        gpu0.as_snapshot.side_effect = gpu1.as_snapshot.side_effect

        with collector(tag='val'):
            assert _wait_until(
                lambda: (
                    collector._metric_buffer is not None  # pylint: disable=protected-access
                    and len(collector._metric_buffer) >= 2  # pylint: disable=protected-access
                ),
            )
            val_metrics = collector.collect()
            assert val_metrics['val/gpu:0/memory_used (MiB)/last'] == 12288.0

        # Nested activation keeps the daemon active until the outermost tag is deactivated.
        collector.activate('outer')
        try:
            collector.activate('inner')
            collector.deactivate('inner')
            assert collector._daemon_running.is_set()  # pylint: disable=protected-access
            calls_after_inner = gpu0.as_snapshot.call_count
            assert _wait_until(lambda: gpu0.as_snapshot.call_count > calls_after_inner)
        finally:
            collector.deactivate('outer')
        assert not collector._daemon_running.is_set()  # pylint: disable=protected-access

    def test_daemon_shuts_down_cleanly_on_garbage_collection(self) -> None:
        """Dropping a collector terminates its background daemon without leaking threads."""
        with pytest.raises(ValueError, match='Invalid argument interval'):
            ResourceMetricCollector(devices=[], root_pids=set(), interval=0.0)

        gpu0 = _make_device(0)
        collector: ResourceMetricCollector | None = ResourceMetricCollector(
            devices=[gpu0],
            root_pids=set(),
            interval=5.0,
        )
        assert collector is not None
        with collector(tag='short'):
            assert _wait_until(lambda: gpu0.as_snapshot.call_count >= 1)
        daemon = collector._daemon  # pylint: disable=protected-access
        assert daemon.is_alive()

        collector = None
        gc.collect()
        daemon.join(timeout=0.5)
        assert not daemon.is_alive()

        active_collector: ResourceMetricCollector | None = ResourceMetricCollector(
            devices=[gpu0],
            root_pids=set(),
            interval=5.0,
        )
        assert active_collector is not None
        active_collector.activate('active')
        assert _wait_until(
            lambda: (
                active_collector is not None
                and active_collector._metric_buffer is not None  # pylint: disable=protected-access
                and len(active_collector._metric_buffer) >= 1  # pylint: disable=protected-access
            ),
        )
        time.sleep(0.01)
        active_daemon = active_collector._daemon  # pylint: disable=protected-access
        assert active_daemon.is_alive()

        active_collector = None
        gc.collect()
        active_daemon.join(timeout=0.5)
        assert not active_daemon.is_alive()


class TestCollectorTimerSchedule(unittest.TestCase):
    """Verify fixed-rate snapshot scheduling in ``ResourceMetricCollector._target``."""

    def test_target_preserves_snapshot_schedule_without_cumulative_drift(self) -> None:
        """Snapshot deadlines advance by ``interval`` instead of resetting from wake-up time."""
        gpu0 = _make_device(0)
        now = 100.0
        snapshot_times: list[float] = []
        snapshot_durations = iter([0.25, 0.20, 1.30, 0.10, 0.10])

        def fake_timer() -> float:
            return now

        with patch('nvitop.api.collector.timer', side_effect=fake_timer):
            collector = ResourceMetricCollector(devices=[gpu0], root_pids=set(), interval=1.0)
            with patch.object(collector._daemon, 'start'):  # pylint: disable=protected-access
                collector.activate('train')

            def fake_take_snapshots() -> tuple[list[Snapshot], list[Snapshot]]:
                nonlocal now
                snapshot_times.append(now)
                now += next(snapshot_durations)
                if len(snapshot_times) >= 5:
                    collector.deactivate()
                    collector.__del__()  # pylint: disable= unnecessary-dunder-call
                return ([], [])

            def advance_on_sleep(*args: object, **kwargs: object) -> bool:
                nonlocal now
                raw_delay = kwargs.get('timeout', args[-1] if args else None)
                if isinstance(raw_delay, (int, float)) and raw_delay > 0.0:
                    now += float(raw_delay) + 0.08
                return False

            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    patch.object(collector, 'take_snapshots', side_effect=fake_take_snapshots),
                )
                stack.enter_context(
                    patch('nvitop.api.collector.time.sleep', side_effect=advance_on_sleep),
                )
                stack.enter_context(
                    patch.object(threading.Condition, 'wait', side_effect=advance_on_sleep),
                )
                collector._target()  # pylint: disable=protected-access

        assert snapshot_times == pytest.approx([100.00, 101.08, 102.08, 103.38, 104.08])


class TestStatisticsMaintainerZeroDuration(unittest.TestCase):
    """Verify zero-duration handling in ``_StatisticsMaintainer.mean``."""

    def test_collect_on_same_clock_tick_as_activate_and_clear(self) -> None:
        """``collect()`` on the same monotonic clock tick returns ``last_value`` without error."""
        gpu0 = _make_device(0, memory_used=6 * GiB)

        with patch('nvitop.api.collector.timer', return_value=500.0):
            collector = ResourceMetricCollector(devices=[gpu0], root_pids=set(), interval=1.0)
            # pylint: disable-next=protected-access
            with patch.object(collector._daemon, 'start'), collector(tag='train'):
                metrics = collector.collect()
                assert metrics['train/duration (s)'] == 0.0
                assert metrics['train/gpu:0/memory_used (MiB)/mean'] == 6144.0
                assert metrics['train/gpu:0/memory_used (MiB)/last'] == 6144.0

                collector.clear()
                cleared_metrics = collector.collect()
                assert cleared_metrics['train/duration (s)'] == 0.0
                assert cleared_metrics['train/gpu:0/memory_used (MiB)/mean'] == 6144.0

    def test_mean_with_has_nan_after_zero_duration_sample(self) -> None:
        """``has_nan`` after a single tick at ``start_timestamp`` does not divide by zero."""
        stats = _StatisticsMaintainer(500.0)
        stats.add(42.0, timestamp=500.0)
        stats.add(math.nan, timestamp=501.0)
        assert stats.mean() == 42.0

        nan_only = _StatisticsMaintainer(500.0)
        nan_only.add(math.nan, timestamp=500.0)
        assert math.isnan(nan_only.mean())

        # End-to-end check: a GPU process present on the initial tick exits before the next tick.
        pid = os.getpid()
        gpu0 = _make_device(0)
        gpu_proc = GpuProcess(pid=pid, device=gpu0, gpu_memory=512 * MiB)
        now = 500.0

        with patch('nvitop.api.collector.timer', side_effect=lambda: now):
            collector = ResourceMetricCollector(devices=[gpu0], root_pids={pid}, interval=1.0)
            # pylint: disable-next=protected-access
            with patch.object(collector._daemon, 'start'), collector(tag='train'):
                gpu0.processes.return_value = {pid: gpu_proc}
                collector.take_snapshots()

                now = 501.0
                gpu0.processes.return_value = {}
                collector.take_snapshots()

                now = 502.0
                metrics = collector.collect()
                assert metrics[f'train/pid:{pid}/gpu:0/gpu_memory (MiB)/mean'] == 512.0
                assert metrics[f'train/pid:{pid}/gpu:0/gpu_memory (MiB)/last'] == 512.0
