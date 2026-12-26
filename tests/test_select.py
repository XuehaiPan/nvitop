"""Tests for selecting GPUs using recorded metric values."""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING
from unittest.mock import Mock

from nvitop.api import NA, Device, Snapshot
from nvitop.select import select_devices


if TYPE_CHECKING:
    from nvitop.api import NaType


def _device(index: int, **metrics: float | NaType) -> Device:
    device = Mock(spec=Device)
    defaults: dict[str, float | NaType] = {
        'memory_free': 8 << 30,
        'memory_used': 1 << 30,
        'gpu_utilization': 12,
        'memory_utilization': 7,
    }
    defaults.update(metrics)
    device.to_leaf_devices.return_value = [device]
    device.as_snapshot.return_value = Snapshot(
        device,
        index=index,
        physical_index=index,
        is_mig_device=False,
        **defaults,
    )
    return device


class SelectDevicesTests(unittest.TestCase):
    """Tests for the default GPU ranking."""

    def test_available_reading_outranks_missing_reading(self) -> None:
        """An unavailable measurement should not beat an actual reading."""
        for metric in ('memory_free', 'memory_used', 'gpu_utilization', 'memory_utilization'):
            for missing in (NA, float('nan')):
                with self.subTest(metric=metric, missing=missing):
                    devices = [_device(0, **{metric: missing}), _device(1)]
                    assert select_devices(devices, max_count=1) == [1]

    def test_missing_values_tie_and_next_metric_breaks_tie(self) -> None:
        """A missing first metric should allow the next metric to determine the order."""
        devices = [
            _device(1, memory_free=NA, memory_used=1 << 30),
            _device(0, memory_free=float('nan'), memory_used=2 << 30),
        ]
        assert select_devices(devices, max_count=1) == [0]

    def test_explicitly_unsorted_selection_keeps_input_order(self) -> None:
        """Unsorted selection should still respect the order supplied by the caller."""
        devices = [_device(0, memory_free=NA), _device(1)]
        assert select_devices(devices, sort=False, max_count=1) == [0]
