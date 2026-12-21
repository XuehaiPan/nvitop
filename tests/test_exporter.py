"""Check ``nvitop-exporter`` metrics collection and CLI argument validation offline."""  # noqa: INP001,RUF100

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import patch

from prometheus_client import CollectorRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]
for _import_root in (REPO_ROOT / 'nvitop-exporter', REPO_ROOT):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

# pylint: disable=import-error,wrong-import-position
from nvitop import MiB  # noqa: E402
from nvitop_exporter import PrometheusExporter  # noqa: E402
from nvitop_exporter.cli import parse_arguments  # noqa: E402


# pylint: enable=import-error,wrong-import-position

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence


class _MemoryStats(NamedTuple):
    total: int
    used: int
    free: int
    percent: float


class _NetIOCounters(NamedTuple):
    bytes_sent: int
    bytes_recv: int
    packets_sent: int
    packets_recv: int


class _DiskIOCounters(NamedTuple):
    read_bytes: int
    write_bytes: int


class _DiskPartition(NamedTuple):
    mountpoint: str


class _DiskUsage(NamedTuple):
    total: int
    used: int
    free: int
    percent: float


def _create_exporter(hostname: str = 'gpu-node-01') -> tuple[PrometheusExporter, CollectorRegistry]:
    """Instantiate ``PrometheusExporter`` with an isolated registry and mocked NVML queries."""
    registry = CollectorRegistry()
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch('nvitop_exporter.exporter.Device.count', return_value=0))
        stack.enter_context(
            patch('nvitop_exporter.exporter.Device.driver_version', return_value='550.54.15'),
        )
        stack.enter_context(
            patch('nvitop_exporter.exporter.Device.cuda_driver_version', return_value='12.4'),
        )
        exporter = PrometheusExporter([], hostname=hostname, registry=registry)
    return exporter, registry


@contextlib.contextmanager
def _patched_host(
    *,
    net_io: Mapping[str, _NetIOCounters] | None,
    disk_io: Mapping[str, _DiskIOCounters] | None,
    partitions: Sequence[_DiskPartition],
    usages: Mapping[str, _DiskUsage | Exception],
) -> Iterator[None]:
    """Patch ``nvitop.host`` queries accessed by ``PrometheusExporter.update_host``."""

    def _fake_disk_usage(mountpoint: str) -> _DiskUsage:
        entry = usages[mountpoint]
        if isinstance(entry, Exception):
            raise entry
        return entry

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch('nvitop_exporter.exporter.host.load_average', return_value=(1.0, 0.5, 0.25)),
        )
        stack.enter_context(patch('nvitop_exporter.exporter.host.uptime', return_value=3600.0))
        stack.enter_context(patch('nvitop_exporter.exporter.host.cpu_percent', return_value=12.5))
        stack.enter_context(
            patch(
                'nvitop_exporter.exporter.host.virtual_memory',
                return_value=_MemoryStats(16384 * MiB, 4096 * MiB, 12288 * MiB, 25.0),
            ),
        )
        stack.enter_context(
            patch(
                'nvitop_exporter.exporter.host.swap_memory',
                return_value=_MemoryStats(4096 * MiB, 512 * MiB, 3584 * MiB, 12.5),
            ),
        )
        stack.enter_context(
            patch(
                'nvitop_exporter.exporter.host.net_io_counters',
                return_value=dict(net_io) if net_io is not None else None,
            ),
        )
        stack.enter_context(
            patch(
                'nvitop_exporter.exporter.host.disk_io_counters',
                return_value=dict(disk_io) if disk_io is not None else None,
            ),
        )
        stack.enter_context(
            patch(
                'nvitop_exporter.exporter.host.disk_partitions',
                return_value=list(partitions),
            ),
        )
        stack.enter_context(
            patch('nvitop_exporter.exporter.host.disk_usage', side_effect=_fake_disk_usage),
        )
        yield


class TestPrometheusExporterHostMetrics(unittest.TestCase):
    """Verify host I/O ``None`` handling and stale metric cleanup in ``PrometheusExporter``."""

    def test_update_host_handles_none_net_and_disk_io_counters(self) -> None:
        """``update_host`` treats ``None`` from ``net_io_counters`` or ``disk_io_counters`` as empty."""
        exporter, registry = _create_exporter('node-a')

        with _patched_host(
            net_io=None,
            disk_io={'sda': _DiskIOCounters(32 * MiB, 16 * MiB)},
            partitions=[_DiskPartition('/')],
            usages={'/': _DiskUsage(1000 * MiB, 400 * MiB, 600 * MiB, 40.0)},
        ):
            exporter.update_host()

        assert (
            registry.get_sample_value(
                'host_disk_io_read_data_MiB',
                {'hostname': 'node-a', 'partition': 'sda'},
            )
            == 32.0
        )
        assert exporter.alive_interfaces == set()
        assert exporter.alive_partitions == {'sda'}

        with _patched_host(
            net_io={'eth0': _NetIOCounters(8 * MiB, 4 * MiB, 10, 20)},
            disk_io=None,
            partitions=[_DiskPartition('/')],
            usages={'/': _DiskUsage(1000 * MiB, 400 * MiB, 600 * MiB, 40.0)},
        ):
            exporter.update_host()

        assert registry.get_sample_value('host_uptime_Second', {'hostname': 'node-a'}) == 3600.0
        assert (
            registry.get_sample_value('host_cpu_percent_Percentage', {'hostname': 'node-a'}) == 12.5
        )
        assert (
            registry.get_sample_value(
                'host_net_io_tx_data_MiB',
                {'hostname': 'node-a', 'interface': 'eth0'},
            )
            == 8.0
        )
        assert (
            registry.get_sample_value(
                'host_disk_io_read_data_MiB',
                {'hostname': 'node-a', 'partition': 'sda'},
            )
            is None
        )
        assert exporter.alive_interfaces == {'eth0'}
        assert exporter.alive_partitions == set()

    def test_update_host_clears_previous_io_series_when_counters_become_none(self) -> None:
        """Previously recorded interface and partition gauges are removed if counters return ``None``."""
        exporter, registry = _create_exporter('node-b')

        with _patched_host(
            net_io={'eth0': _NetIOCounters(64 * MiB, 128 * MiB, 100, 200)},
            disk_io={'nvme0n1': _DiskIOCounters(256 * MiB, 512 * MiB)},
            partitions=[],
            usages={},
        ):
            exporter.update_host()

        assert (
            registry.get_sample_value(
                'host_net_io_tx_data_MiB',
                {'hostname': 'node-b', 'interface': 'eth0'},
            )
            == 64.0
        )
        assert (
            registry.get_sample_value(
                'host_disk_io_read_data_MiB',
                {'hostname': 'node-b', 'partition': 'nvme0n1'},
            )
            == 256.0
        )

        with _patched_host(net_io=None, disk_io=None, partitions=[], usages={}):
            exporter.update_host()

        for sample_name in (
            'host_net_io_tx_data_MiB',
            'host_net_io_rx_data_MiB',
            'host_net_io_tx_packets_Packet',
            'host_net_io_rx_packets_Packet',
        ):
            assert (
                registry.get_sample_value(
                    sample_name,
                    {'hostname': 'node-b', 'interface': 'eth0'},
                )
                is None
            )
        for sample_name in ('host_disk_io_read_data_MiB', 'host_disk_io_write_data_MiB'):
            assert (
                registry.get_sample_value(
                    sample_name,
                    {'hostname': 'node-b', 'partition': 'nvme0n1'},
                )
                is None
            )

    def test_update_host_removes_disappeared_disk_partitions(self) -> None:
        """Detached block partitions are pruned from ``host_disk_io_*`` gauges on the next update."""
        exporter, registry = _create_exporter('node-c')

        with _patched_host(
            net_io={},
            disk_io={
                'sda': _DiskIOCounters(100 * MiB, 50 * MiB),
                'loop0': _DiskIOCounters(10 * MiB, 5 * MiB),
            },
            partitions=[],
            usages={},
        ):
            exporter.update_host()

        assert (
            registry.get_sample_value(
                'host_disk_io_read_data_MiB',
                {'hostname': 'node-c', 'partition': 'loop0'},
            )
            == 10.0
        )

        with _patched_host(
            net_io={},
            disk_io={'sda': _DiskIOCounters(120 * MiB, 60 * MiB)},
            partitions=[],
            usages={},
        ):
            exporter.update_host()

        assert (
            registry.get_sample_value(
                'host_disk_io_read_data_MiB',
                {'hostname': 'node-c', 'partition': 'sda'},
            )
            == 120.0
        )
        assert (
            registry.get_sample_value(
                'host_disk_io_write_data_MiB',
                {'hostname': 'node-c', 'partition': 'sda'},
            )
            == 60.0
        )
        for sample_name in ('host_disk_io_read_data_MiB', 'host_disk_io_write_data_MiB'):
            assert (
                registry.get_sample_value(
                    sample_name,
                    {'hostname': 'node-c', 'partition': 'loop0'},
                )
                is None
            )

    def test_update_host_removes_unmounted_and_inaccessible_mount_points(self) -> None:
        """Unmounted or unreadable mount points are pruned from ``host_disk_usage_*`` gauges."""
        exporter, registry = _create_exporter('node-d')
        usage_metrics = (
            'host_disk_usage_total_MiB',
            'host_disk_usage_used_MiB',
            'host_disk_usage_free_MiB',
            'host_disk_usage_percent_Percentage',
        )

        with _patched_host(
            net_io={},
            disk_io={},
            partitions=[
                _DiskPartition('/'),
                _DiskPartition('/mnt/data'),
                _DiskPartition('/mnt/overlay'),
            ],
            usages={
                '/': _DiskUsage(1000 * MiB, 300 * MiB, 700 * MiB, 30.0),
                '/mnt/data': _DiskUsage(2000 * MiB, 500 * MiB, 1500 * MiB, 25.0),
                '/mnt/overlay': _DiskUsage(500 * MiB, 100 * MiB, 400 * MiB, 20.0),
            },
        ):
            exporter.update_host()

        for mount_point in ('/', '/mnt/data', '/mnt/overlay'):
            for sample_name in usage_metrics:
                assert (
                    registry.get_sample_value(
                        sample_name,
                        {'hostname': 'node-d', 'mountpoint': mount_point},
                    )
                    is not None
                )

        # Simulate `/mnt/overlay` being unmounted and a stale mount at `/mnt/data`.
        with _patched_host(
            net_io={},
            disk_io={},
            partitions=[_DiskPartition('/'), _DiskPartition('/mnt/data')],
            usages={
                '/': _DiskUsage(1000 * MiB, 350 * MiB, 650 * MiB, 35.0),
                '/mnt/data': OSError('Stale file handle'),
            },
        ):
            exporter.update_host()

        assert (
            registry.get_sample_value(
                'host_disk_usage_used_MiB',
                {'hostname': 'node-d', 'mountpoint': '/'},
            )
            == 350.0
        )
        for stale_mount in ('/mnt/data', '/mnt/overlay'):
            for sample_name in usage_metrics:
                assert (
                    registry.get_sample_value(
                        sample_name,
                        {'hostname': 'node-d', 'mountpoint': stale_mount},
                    )
                    is None
                )

        # `/mnt/data` recovers on a subsequent scrape.
        with _patched_host(
            net_io={},
            disk_io={},
            partitions=[_DiskPartition('/'), _DiskPartition('/mnt/data')],
            usages={
                '/': _DiskUsage(1000 * MiB, 360 * MiB, 640 * MiB, 36.0),
                '/mnt/data': _DiskUsage(2000 * MiB, 600 * MiB, 1400 * MiB, 30.0),
            },
        ):
            exporter.update_host()

        assert (
            registry.get_sample_value(
                'host_disk_usage_used_MiB',
                {'hostname': 'node-d', 'mountpoint': '/mnt/data'},
            )
            == 600.0
        )


class TestExporterCliPortValidation(unittest.TestCase):
    """Verify ``--port`` range validation in ``nvitop_exporter.cli.parse_arguments``."""

    def test_parse_arguments_accepts_valid_ports(self) -> None:
        """Default and in-range server ports ``1..65535`` are accepted."""
        with patch('sys.argv', ['nvitop-exporter']):
            assert parse_arguments().port == 8000

        for flag in ('--port', '-p'):
            for port in (1, 80, 5050, 8000, 65535):
                with patch('sys.argv', ['nvitop-exporter', flag, str(port)]):
                    assert parse_arguments().port == port

    def test_parse_arguments_rejects_invalid_ports(self) -> None:
        """Ports outside ``1..65535`` and non-integer port strings exit with status code 2."""
        for flag in ('--port', '-p'):
            for invalid_port in ('0', '-1', '-8000', '65536', '70000', 'abc'):
                stderr = io.StringIO()
                exit_code: int | str | None = None
                with contextlib.ExitStack() as stack:
                    stack.enter_context(
                        patch('sys.argv', ['nvitop-exporter', flag, invalid_port]),
                    )
                    stack.enter_context(contextlib.redirect_stderr(stderr))
                    try:
                        parse_arguments()
                    except SystemExit as ex:
                        exit_code = ex.code

                assert exit_code == 2
                assert 'port' in stderr.getvalue().lower()


if __name__ == '__main__':
    unittest.main()
