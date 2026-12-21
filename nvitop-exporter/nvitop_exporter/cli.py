# This file is part of nvitop, the interactive NVIDIA-GPU process viewer.
#
# Copyright 2021-2026 Xuehai Pan. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Prometheus exporter built on top of ``nvitop``."""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import TextIO

from prometheus_client import start_wsgi_server

import nvitop
from nvitop import Device, colored, libnvml
from nvitop_exporter.exporter import PrometheusExporter
from nvitop_exporter.utils import get_ip_address
from nvitop_exporter.version import __version__


def cprint(text: str = '', *, file: TextIO | None = None) -> None:
    """Print a line, applying a bold color to any leading log-level prefix."""
    for prefix, color in (
        ('INFO: ', 'green'),
        ('WARNING: ', 'yellow'),
        ('ERROR: ', 'red'),
        ('NVML ERROR: ', 'red'),
    ):
        if text.startswith(prefix):
            text = text.replace(
                prefix.rstrip(),
                colored(prefix.rstrip(), color=color, attrs=('bold',)),  # type: ignore[arg-type]
                1,
            )
            break
    print(text, file=file)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for ``nvitop-exporter``."""

    def posfloat(argstring: str) -> float:
        num = float(argstring)
        if not math.isfinite(num) or num <= 0:
            raise ValueError
        return num

    posfloat.__name__ = 'positive float'

    parser = argparse.ArgumentParser(
        prog='nvitop-exporter',
        description='Prometheus exporter built on top of `nvitop`.',
        formatter_class=argparse.RawTextHelpFormatter,
        add_help=False,
    )
    parser.add_argument(
        '--help',
        '-h',
        dest='help',
        action='help',
        default=argparse.SUPPRESS,
        help='Show this help message and exit.',
    )
    parser.add_argument(
        '--version',
        '-V',
        dest='version',
        action='version',
        version=f'%(prog)s {__version__} (nvitop {nvitop.__version__})',
        help="Show %(prog)s's version number and exit.",
    )

    parser.add_argument(
        '--hostname',
        '--host',
        '-H',
        dest='hostname',
        type=str,
        default=get_ip_address(),
        metavar='HOSTNAME',
        help='Hostname to display in the exporter. (default: %(default)s)',
    )
    parser.add_argument(
        '--bind-address',
        '--bind',
        '-B',
        dest='bind_address',
        type=str,
        default='127.0.0.1',
        metavar='ADDRESS',
        help='Local address to bind to. (default: %(default)s)',
    )
    parser.add_argument(
        '--port',
        '-p',
        type=int,
        default=8000,
        help='Port to listen on. (default: %(default)d)',
    )
    parser.add_argument(
        '--interval',
        dest='interval',
        type=posfloat,
        default=1.0,
        metavar='SEC',
        help='Interval between updates in seconds. (default: %(default)s)',
    )

    tls_group = parser.add_argument_group('TLS / mTLS options')
    tls_group.add_argument(
        '--certfile',
        dest='certfile',
        type=str,
        default=None,
        metavar='PATH',
        help=(
            'Path to the TLS certificate file (PEM).\n'
            'Enables HTTPS when set together with `--keyfile`.'
        ),
    )
    tls_group.add_argument(
        '--keyfile',
        dest='keyfile',
        type=str,
        default=None,
        metavar='PATH',
        help='Path to the TLS private key file (PEM).\nRequired if `--certfile` is set.',
    )
    tls_group.add_argument(
        '--client-cafile',
        dest='client_cafile',
        type=str,
        default=None,
        metavar='PATH',
        help=(
            'Path to a PEM bundle of trusted client CA certificates for mutual TLS.\n'
            'Requires `--client-auth-required` to actually verify client certificates.'
        ),
    )
    tls_group.add_argument(
        '--client-capath',
        dest='client_capath',
        type=str,
        default=None,
        metavar='PATH',
        help=(
            'Path to a directory of trusted client CA certificates for mutual TLS.\n'
            'Requires `--client-auth-required` to actually verify client certificates.'
        ),
    )
    tls_group.add_argument(
        '--client-auth-required',
        dest='client_auth_required',
        action='store_true',
        help=(
            'Require clients to present a valid certificate (mutual TLS).\n'
            'Requires `--client-cafile` or `--client-capath`.'
        ),
    )

    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error(f'`--port` must be between 1 and 65535, got {args.port}.')
    if args.interval < 0.25:
        parser.error(
            f'the interval {args.interval:0.2g}s is too short, which may cause performance issues. '
            f'Expected 1/4 or higher.',
        )

    if (args.certfile is None) != (args.keyfile is None):
        parser.error('`--certfile` and `--keyfile` must be specified together.')
    if args.certfile is not None and not os.path.isfile(args.certfile):
        parser.error(f'`--certfile` not found: {args.certfile}')
    if args.keyfile is not None and not os.path.isfile(args.keyfile):
        parser.error(f'`--keyfile` not found: {args.keyfile}')
    if args.client_cafile is not None and not os.path.isfile(args.client_cafile):
        parser.error(f'`--client-cafile` not found: {args.client_cafile}')
    if args.client_capath is not None and not os.path.isdir(args.client_capath):
        parser.error(f'`--client-capath` not a directory: {args.client_capath}')
    ca_provided = args.client_cafile is not None or args.client_capath is not None
    if (ca_provided or args.client_auth_required) and args.certfile is None:
        parser.error('Mutual TLS options require `--certfile` and `--keyfile`.')
    if ca_provided != args.client_auth_required:
        parser.error(
            '`--client-cafile` / `--client-capath` and `--client-auth-required` must be '
            'specified together to enable mutual TLS.',
        )

    return args


def main() -> int:  # pylint: disable=too-many-locals,too-many-statements
    """Main function for ``nvitop-exporter`` CLI."""
    args = parse_arguments()
    scheme = 'https' if args.certfile is not None else 'http'

    try:
        device_count = Device.count()
    except libnvml.NVMLError_LibraryNotFound:
        return 1
    except libnvml.NVMLError as ex:
        cprint(f'NVML ERROR: {ex}', file=sys.stderr)
        return 1

    if device_count == 0:
        cprint('NVML ERROR: No NVIDIA devices found.', file=sys.stderr)
        return 1

    physical_devices = Device.from_indices(range(device_count))
    mig_devices = []
    for device in physical_devices:
        mig_devices.extend(device.mig_devices())
    cprint(
        'INFO: Found {}{}.'.format(
            colored(str(device_count), color='green', attrs=('bold',)),
            (
                ' physical device(s) and {} MIG device(s)'.format(
                    colored(str(len(mig_devices)), color='blue', attrs=('bold',)),
                )
                if mig_devices
                else ' device(s)'
            ),
        ),
        file=sys.stderr,
    )

    devices = sorted(
        physical_devices + mig_devices,
        key=lambda d: (d.index,) if isinstance(d.index, int) else d.index,
    )
    for device in devices:
        name = device.name()
        uuid = device.uuid()
        if device.is_mig_device():
            name = name.rpartition(' ')[-1]
            cprint(
                f'INFO:   MIG {name:<11} Device {device.mig_index:>2d}: (UUID: {uuid})',
                file=sys.stderr,
            )
        else:
            cprint(f'INFO: GPU {device.index}: {name} (UUID: {uuid})', file=sys.stderr)

    exporter = PrometheusExporter(devices, hostname=args.hostname, interval=args.interval)

    try:
        start_wsgi_server(
            port=args.port,
            addr=args.bind_address,
            certfile=args.certfile,
            keyfile=args.keyfile,
            client_cafile=args.client_cafile,
            client_capath=args.client_capath,
            client_auth_required=args.client_auth_required,
        )
    except OSError as ex:
        if 'address already in use' in str(ex).lower():
            cprint(
                (
                    'ERROR: Address {} is already in use. '
                    'Please specify a different port via `--port <PORT>`.'
                ).format(
                    colored(
                        f'{scheme}://{args.bind_address}:{args.port}',
                        color='blue',
                        attrs=('bold', 'underline'),
                    ),
                ),
                file=sys.stderr,
            )
        elif 'cannot assign requested address' in str(ex).lower():
            cprint(
                (
                    'ERROR: Cannot assign requested address at {}. '
                    'Please specify a different address via `--bind-address <ADDRESS>`.'
                ).format(
                    colored(
                        f'{scheme}://{args.bind_address}:{args.port}',
                        color='blue',
                        attrs=('bold', 'underline'),
                    ),
                ),
                file=sys.stderr,
            )
        else:
            cprint(f'ERROR: {ex}', file=sys.stderr)
        return 1

    cprint(
        'INFO: Start the exporter on {} at {}.'.format(
            colored(args.hostname, color='magenta', attrs=('bold',)),
            colored(
                f'{scheme}://{args.bind_address}:{args.port}/metrics',
                color='green',
                attrs=('bold', 'underline'),
            ),
        ),
        file=sys.stderr,
    )

    try:
        exporter.collect()
    except KeyboardInterrupt:
        cprint(file=sys.stderr)
        cprint('INFO: Interrupted by user.', file=sys.stderr)

    return 0


if __name__ == '__main__':
    sys.exit(main())
