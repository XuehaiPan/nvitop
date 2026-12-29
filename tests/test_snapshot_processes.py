"""Regression tests for process filters passed to take_snapshots."""  # noqa: INP001

from __future__ import annotations

from unittest.mock import Mock, patch

from nvitop import Device, take_snapshots


def test_empty_iterator_keeps_device_snapshots() -> None:
    """Filtering out every process must not also filter out every device."""
    device = Mock()
    with patch.object(Device, 'all', return_value=[device]):
        expected = take_snapshots(gpu_processes=[])
        result = take_snapshots(gpu_processes=iter(()))

    assert result.devices == expected.devices == [device.as_snapshot.return_value]
    assert result.gpu_processes == []
    device.processes.assert_not_called()


def test_process_generator_is_consumed_once() -> None:
    """A nonempty generator still selects only the processes' devices."""
    device = Mock()
    processes = [Mock(device=device), Mock(device=device)]
    result = take_snapshots(gpu_processes=(p for p in processes))

    assert result.devices == [device.as_snapshot.return_value]
    assert result.gpu_processes == [p.as_snapshot.return_value for p in processes]
    device.processes.assert_called_once_with()
