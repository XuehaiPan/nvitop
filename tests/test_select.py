"""Check device selection without requiring NVML or a GPU."""

import unittest
from unittest.mock import Mock

from nvitop import NA, Snapshot, select_devices


class TestSelectDevices(unittest.TestCase):
    """Exercise memory thresholds with unavailable readings."""

    def test_unknown_memory_does_not_satisfy_a_minimum(self) -> None:
        """An unknown reading must not displace a device at the requested threshold."""
        devices = []
        for index, memory in enumerate((NA, 8 << 30)):
            device = Mock()
            device.to_leaf_devices.return_value = [device]
            device.as_snapshot.return_value = Snapshot(
                device,
                index=index,
                physical_index=index,
                is_mig_device=False,
                memory_free=memory,
                memory_total=memory,
                memory_used=0,
                gpu_utilization=0,
                memory_utilization=0,
            )
            devices.append(device)

        assert select_devices(devices, min_free_memory='8GiB', max_count=1) == [1]
        assert select_devices(devices, min_total_memory='8GiB', tolerance=5) == [1]
        assert select_devices(devices, sort=False) == [0, 1]
