# ruff: noqa: INP001
"""Check process metrics screen rendering and formatting without a TTY or GPU."""

from __future__ import annotations

import contextlib
import unittest
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

from nvitop import NA, GiB, MiB, NaType, Snapshot, bytes2human
from nvitop.tui.library import HistoryGraph, host
from nvitop.tui.screens.metrics import ProcessMetricsScreen, get_yticks


if TYPE_CHECKING:
    from collections.abc import Iterator


def _make_device(
    *,
    display_index: str = '0',
    memory_total: int | NaType = 8 * GiB,
) -> Mock:
    device = Mock()
    device.display_index = display_index
    device.memory_total.return_value = memory_total
    device.snapshot = Snapshot(
        device,
        display_color='green',
        memory_display_color='green',
        gpu_display_color='green',
    )
    device.as_snapshot.return_value = device.snapshot
    return device


def _make_process(
    device: Mock,
    *,
    host_memory: int | NaType = 1 * GiB,
    gpu_memory: int | NaType = 1 * GiB,
    gpu_encoder_utilization: int | NaType = 17,
    gpu_decoder_utilization: int | NaType = 83,
) -> Mock:
    pid = 1234
    process = Mock()
    process.pid = pid
    process.device = device
    snapshot = Snapshot(
        process,
        pid=pid,
        type='C',
        username='alice',
        gpu_memory=gpu_memory,
        gpu_memory_human=bytes2human(gpu_memory),
        gpu_sm_utilization=45,
        gpu_memory_utilization=29,
        gpu_encoder_utilization=gpu_encoder_utilization,
        gpu_decoder_utilization=gpu_decoder_utilization,
        cpu_percent=12.5,
        cpu_percent_string='12.5%',
        host_memory=host_memory,
        memory_percent_string='6.2%' if host_memory is not NA else NA,
        running_time_human='01:23',
        command='python train.py',
        is_zombie=False,
        no_permissions=False,
        is_gone=False,
    )
    process.snapshot = snapshot
    process.as_snapshot.return_value = snapshot
    return process


@contextlib.contextmanager
def _headless_screen(
    *,
    width: int = 120,
    height: int = 30,
    total_host_memory: int | NaType = 16 * GiB,
) -> Iterator[tuple[ProcessMetricsScreen, dict[tuple[int, int], str], list[float]]]:
    drawn: dict[tuple[int, int], str] = {}

    def record_addstr(y: int, x: int, text: str, *_args: object) -> None:
        drawn[y, x] = str(text)

    win = Mock()
    win.getmaxyx.return_value = (height, width)
    win.addstr.side_effect = record_addstr

    root = Mock()
    root.x = 0
    root.y = 0
    root.width = width
    root.height = height
    root.readonly = False

    clock = [100.0]
    vm = host.VirtualMemory(
        total=total_host_memory,  # type: ignore[arg-type]
        available=total_host_memory,  # type: ignore[arg-type]
        percent=0,
        used=0,
        free=total_host_memory,  # type: ignore[arg-type]
    )

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(ProcessMetricsScreen, 'update_lines_cols'))
        stack.enter_context(
            patch.object(ProcessMetricsScreen, 'get_fg_bg_attr', return_value=0),
        )
        stack.enter_context(
            patch('nvitop.tui.screens.metrics.host.virtual_memory', return_value=vm),
        )
        stack.enter_context(
            patch('nvitop.tui.library.history.time.monotonic', side_effect=lambda: clock[0]),
        )
        stack.enter_context(patch('nvitop.tui.screens.metrics.threading.Thread'))
        screen = ProcessMetricsScreen(win=win, root=root)
        try:
            yield screen, drawn, clock
        finally:
            screen.destroy()


class TestProcessMetricsScreen(unittest.TestCase):
    """Verify ``ProcessMetricsScreen`` table columns, memory formatting, and tick bounds."""

    def test_draw_renders_decoder_utilization_in_dec_column(self) -> None:
        """The ``DEC%`` column must render ``gpu_decoder_utilization``, not encoder utilization."""
        device = _make_device()
        process = _make_process(
            device,
            gpu_encoder_utilization=17,
            gpu_decoder_utilization=83,
        )

        with _headless_screen() as (screen, drawn, _clock):
            screen.process = process
            screen.draw()

        header_row = drawn[screen.y + 2, screen.x + 1]
        values_row = drawn[screen.y + 4, screen.x + 1]

        enc_idx = header_row.index('ENC%')
        dec_idx = header_row.index('DEC%')
        assert values_row[enc_idx : enc_idx + 4].strip() == '17'
        assert values_row[dec_idx : dec_idx + 4].strip() == '83'

    def test_draw_renders_unavailable_decoder_utilization_independently_of_encoder(self) -> None:
        """An ``NA`` decoder reading must render ``N/A`` even when encoder utilization is active."""
        device = _make_device()
        process = _make_process(
            device,
            gpu_encoder_utilization=42,
            gpu_decoder_utilization=NA,
        )

        with _headless_screen() as (screen, drawn, _clock):
            screen.process = process
            screen.draw()

        header_row = drawn[screen.y + 2, screen.x + 1]
        values_row = drawn[screen.y + 4, screen.x + 1]

        enc_idx = header_row.index('ENC%')
        dec_idx = header_row.index('DEC%')
        assert values_row[enc_idx : enc_idx + 4].strip() == '42'
        assert values_row[dec_idx : dec_idx + 4].strip() == 'N/A'

    def test_zero_total_gpu_memory_does_not_divide_by_zero(self) -> None:
        """Zero ``memory_total`` must format current and peak GPU memory without raising."""
        device = _make_device(memory_total=0)
        process = _make_process(device, gpu_memory=512 * MiB)

        with _headless_screen() as (screen, _drawn, clock), patch.object(
            ProcessMetricsScreen,
            'TERM_256COLOR',
            True,
        ):
            screen.process = process
            clock[0] += 1.5
            screen.take_snapshots()
            screen.draw()

            assert screen.used_gpu_memory is not None
            assert str(screen.used_gpu_memory) == 'GPU-MEM: 512.0MiB (N/A)'
            assert screen.used_gpu_memory.max_value_string() == 'MAX GPU-MEM: 512.0MiB (N/A) / 0B'

    def test_zero_total_host_memory_does_not_divide_by_zero(self) -> None:
        """Zero host virtual memory total must format current and peak host memory safely."""
        device = _make_device(memory_total=8 * GiB)
        process = _make_process(device, host_memory=256 * MiB)

        with _headless_screen(total_host_memory=0) as (screen, _drawn, clock):
            screen.process = process
            clock[0] += 1.5
            screen.take_snapshots()
            screen.draw()

            assert screen.used_host_memory is not None
            assert str(screen.used_host_memory) == 'HOST-MEM: 256.0MiB (N/A)'
            assert screen.used_host_memory.max_value_string() == 'MAX HOST-MEM: 256.0MiB (N/A) / 0B'

    def test_unavailable_total_memories_preserve_human_sizes(self) -> None:
        """``NA`` total host or GPU memory must format human byte sizes without ``NaN`` bounds."""
        device = _make_device(memory_total=NA)
        process = _make_process(
            device,
            host_memory=256 * MiB,
            gpu_memory=512 * MiB,
        )

        with _headless_screen(total_host_memory=NA) as (screen, _drawn, clock):
            screen.process = process
            clock[0] += 1.5
            screen.take_snapshots()
            screen.draw()

            assert screen.used_host_memory is not None
            assert screen.used_gpu_memory is not None
            assert str(screen.used_host_memory) == 'HOST-MEM: 256.0MiB (N/A)'
            assert (
                screen.used_host_memory.max_value_string() == 'MAX HOST-MEM: 256.0MiB (N/A) / N/A'
            )
            assert str(screen.used_gpu_memory) == 'GPU-MEM: 512.0MiB (N/A)'
            assert screen.used_gpu_memory.max_value_string() == 'MAX GPU-MEM: 512.0MiB (N/A) / N/A'

    def test_unavailable_process_memories_render_na(self) -> None:
        """``NA`` per-process memory samples must still render ``N/A`` labels."""
        device = _make_device(memory_total=0)
        process = _make_process(
            device,
            host_memory=NA,
            gpu_memory=NA,
        )

        with _headless_screen(total_host_memory=0) as (screen, _drawn, clock):
            screen.process = process
            clock[0] += 1.5
            screen.take_snapshots()
            screen.draw()

            assert screen.used_host_memory is not None
            assert screen.used_gpu_memory is not None
            assert str(screen.used_host_memory) == 'HOST-MEM: N/A'
            assert screen.used_host_memory.max_value_string() == 'MAX HOST-MEM: N/A'
            assert str(screen.used_gpu_memory) == 'GPU-MEM: N/A'
            assert screen.used_gpu_memory.max_value_string() == 'MAX GPU-MEM: N/A'

    def test_positive_total_memories_format_percentages(self) -> None:
        """Positive host and GPU memory totals must continue to display rounded percentages."""
        device = _make_device(memory_total=40 * GiB)
        process = _make_process(device, host_memory=25 * GiB, gpu_memory=25 * GiB)

        with _headless_screen(total_host_memory=100 * GiB) as (screen, _drawn, clock):
            screen.process = process
            clock[0] += 1.5
            screen.take_snapshots()
            screen.draw()

            assert screen.used_host_memory is not None
            assert screen.used_gpu_memory is not None
            assert str(screen.used_host_memory) == 'HOST-MEM: 25.00GiB (25.0%)'
            assert (
                screen.used_host_memory.max_value_string()
                == 'MAX HOST-MEM: 25.00GiB (25.0%) / 100.0GiB'
            )
            assert str(screen.used_gpu_memory) == 'GPU-MEM: 25.00GiB (62.5%)'
            assert (
                screen.used_gpu_memory.max_value_string()
                == 'MAX GPU-MEM: 25.00GiB (62.5%) / 40.00GiB'
            )

    def test_get_yticks_handles_degenerate_bounds(self) -> None:
        """``get_yticks`` must return an empty list when ``bound <= baseline``."""
        graph = HistoryGraph(upperbound=100.0, width=20, height=10, baseline=0.0)
        graph.scale = 1.0  # type: ignore[attr-defined]
        assert len(get_yticks(graph, y_offset=6)) > 0

        graph.bound = graph.baseline
        assert get_yticks(graph, y_offset=6) == []

        graph.bound = graph.baseline - 1.0
        assert get_yticks(graph, y_offset=6) == []

        graph.bound = 50.0
        graph.max_bound = graph.baseline
        assert get_yticks(graph, y_offset=6) == []
