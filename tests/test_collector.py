"""Tests for process selection without requiring a GPU."""

import gc
import unittest
from unittest.mock import Mock, patch

from nvitop import GpuProcess, HostProcess, ResourceMetricCollector


class TestResourceMetricCollector(unittest.TestCase):
    """Check which GPU processes are passed to the snapshotter."""

    def test_root_survives_until_first_snapshot(self) -> None:
        """A process may start using the GPU after the collector is created."""
        collector = ResourceMetricCollector(devices=[])
        gc.collect()

        root = Mock(host=HostProcess())
        child = Mock()
        child.host.parent.return_value = root.host
        unrelated = Mock()
        unrelated.host.parent.return_value = None
        device = Mock()
        device.processes.return_value = {1: root, 2: child, 3: unrelated}
        collector.leaf_devices.append(device)

        with patch.object(GpuProcess, 'take_snapshots', return_value=[]) as snapshots:
            collector.take_snapshots()
            snapshots.assert_called_once_with([root, child], failsafe=True)
