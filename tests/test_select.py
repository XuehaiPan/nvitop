"""Check device selection without requiring NVML or a GPU."""

from __future__ import annotations

import contextlib
import io
import math
import unittest
from unittest.mock import Mock, patch

from nvitop import NA, GiB, GpuProcess, NaType, Snapshot, host, select_devices
from nvitop.select import main as nvisel_main


def _make_process(username: str | NaType, gpu_memory: float | NaType) -> Mock:
    process = Mock()
    process.username.return_value = username
    process.gpu_memory.return_value = gpu_memory
    return process


def _make_device(
    index: int,
    *,
    memory_free: int | NaType,
    memory_used: int | NaType,
    memory_total: int | NaType = 24 * GiB,
    processes: list[object] | None = None,
) -> Mock:
    device = Mock()
    device.index = index
    device.is_mig_device.return_value = False
    device.memory_total.return_value = memory_total
    device.to_leaf_devices.return_value = [device]
    device.processes.return_value = dict(enumerate(processes or (), start=1000))
    device.as_snapshot.side_effect = lambda: Snapshot(
        device,
        index=index,
        physical_index=index,
        is_mig_device=False,
        memory_free=memory_free,
        memory_used=memory_used,
        memory_total=memory_total,
        gpu_utilization=0,
        memory_utilization=0,
    )
    return device


class TestSelectDevicesFreeAccounts(unittest.TestCase):
    """Exercise ``free_accounts`` / ``--account-as-free`` with unavailable readings."""

    def test_unavailable_process_gpu_memory_does_not_poison_device_free_memory(self) -> None:
        """Processes reporting ``NA`` or ``NaN`` GPU memory must not corrupt device memory."""
        gpu0 = _make_device(
            0,
            memory_free=16 * GiB,
            memory_used=8 * GiB,
            processes=[_make_process('alice', NA), _make_process('alice', math.nan)],
        )
        gpu1 = _make_device(
            1,
            memory_free=12 * GiB,
            memory_used=12 * GiB,
        )

        assert select_devices([gpu0], min_free_memory='8GiB', free_accounts=['alice']) == [0]
        assert select_devices(
            [gpu1, gpu0],
            min_free_memory='8GiB',
            max_count=1,
            free_accounts=['alice'],
        ) == [0]

    def test_mixed_known_and_unavailable_process_gpu_memory_reclaims_known_bytes(self) -> None:
        """Known process memory for ``free_accounts`` is still reclaimed alongside ``NA`` entries."""
        gpu0 = _make_device(
            0,
            memory_free=6 * GiB,
            memory_used=18 * GiB,
            processes=[
                _make_process('alice', 4 * GiB),
                _make_process('alice', NA),
                _make_process('bob', 8 * GiB),
            ],
        )
        gpu1 = _make_device(
            1,
            memory_free=8 * GiB,
            memory_used=16 * GiB,
        )

        assert select_devices(
            [gpu0, gpu1],
            min_free_memory='9GiB',
            free_accounts=['alice'],
        ) == [0]
        assert select_devices(
            [gpu0, gpu1],
            min_free_memory='11GiB',
            tolerance=10,
            free_accounts=['alice'],
        ) == [0]

    def test_unknown_device_memory_stays_unknown_with_free_accounts(self) -> None:
        """A device with ``NA`` free memory must remain excluded from ``min_free_memory``."""
        gpu0 = _make_device(
            0,
            memory_free=NA,
            memory_used=NA,
            processes=[_make_process('alice', 8 * GiB)],
        )
        gpu1 = _make_device(
            1,
            memory_free=8 * GiB,
            memory_used=16 * GiB,
        )

        assert select_devices(
            [gpu0, gpu1],
            min_free_memory='8GiB',
            max_count=1,
            free_accounts=['alice'],
        ) == [1]

    def test_failed_username_lookup_does_not_match_na_account(self) -> None:
        """An inaccessible or exited process whose username falls back to ``NA`` is not credited."""
        gpu0 = _make_device(0, memory_free=2 * GiB, memory_used=22 * GiB)
        exited_pid = max(host.pids()) + 10000
        gpu_proc = GpuProcess(pid=exited_pid, device=gpu0, gpu_memory=8 * GiB)
        gpu0.processes.return_value = {exited_pid: gpu_proc}

        assert select_devices([gpu0], min_free_memory='4GiB', free_accounts=['N/A']) == []

    def test_nvisel_cli_account_as_free_with_na_process_memory(self) -> None:
        """``nvisel --account-as-free`` succeeds when a matching process reports ``NA`` memory."""
        gpu0 = _make_device(
            0,
            memory_free=16 * GiB,
            memory_used=8 * GiB,
            processes=[_make_process('alice', NA)],
        )
        stdout = io.StringIO()
        stderr = io.StringIO()
        argv = ['nvisel', '--account-as-free', 'alice', '-f', '8GiB', '-n', '1']

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch('nvitop.select.Device.all', return_value=[gpu0]))
            stack.enter_context(patch('sys.argv', argv))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            exit_code = nvisel_main()

        assert exit_code == 0
        assert stdout.getvalue().strip() == '0'
