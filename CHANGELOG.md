# Changelog

<!-- markdownlint-disable no-duplicate-header -->

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

------

## [Unreleased]

### Added

- Add `Device.memory_temperature()` and include GPU memory temperature in device snapshots by [@dansolombrino](https://github.com/dansolombrino) in [#209](https://github.com/XuehaiPan/nvitop/pull/209).
- Add `nvidia-ml-py` 13.620.70 to support list by [@XuehaiPan](https://github.com/XuehaiPan).
- Add `--force` to `install-nvidia-driver.sh` to allow driver changes despite failures during GPU process inspection, termination, or kernel module removal by [@XuehaiPan](https://github.com/XuehaiPan).

### Changed

- Compact the process panel before the host panel in the TUI's `auto` mode to keep host graphs visible in shorter terminals by [@XuehaiPan](https://github.com/XuehaiPan).
- Use percentage suffixes in TUI and Grafana column headers, such as `CPU%` and `GMBW%` rather than `%CPU` and `%GMBW` by [@XuehaiPan](https://github.com/XuehaiPan).
- Require Grafana 12.3 or later for the `nvitop-exporter` dashboard by [@XuehaiPan](https://github.com/XuehaiPan) in [#245](https://github.com/XuehaiPan/nvitop/pull/245).

### Fixed

- Skip processes with unknown owners or GPU memory usage when calculating free memory in `nvisel --account-as-free` and `select_devices(..., free_accounts=...)` by [@chuanfeng-he](https://github.com/chuanfeng-he) in [#246](https://github.com/XuehaiPan/nvitop/pull/246).
- Skip GPUs with unknown free or total memory when applying the corresponding minimum in `nvisel` and `select_devices()` by [@Chorispora](https://github.com/Chorispora) in [#244](https://github.com/XuehaiPan/nvitop/pull/244).
- Fix missing GPU process metrics when no other code holds the root `HostProcess` objects used by `ResourceMetricCollector` by [@Chorispora](https://github.com/Chorispora) in [#243](https://github.com/XuehaiPan/nvitop/pull/243).
- Reduce spurious zero CPU utilization readings in the process-metrics screen and treeview by [@arinawang11](https://github.com/arinawang11) in [#237](https://github.com/XuehaiPan/nvitop/pull/237).
- Fix driver detection in `install-nvidia-driver.sh` for partial installations and transitional packages (e.g., `nvidia-driver-620` → `nvidia-driver-620-open`) by [@XuehaiPan](https://github.com/XuehaiPan).
- Show a full red `N/A` gauge in the Grafana overview when a metric has no samples in the final 60 seconds of the selected time range by [@XuehaiPan](https://github.com/XuehaiPan) in [#245](https://github.com/XuehaiPan/nvitop/pull/245).
- Scale process RSS bars to each host's RAM and GPU memory bars to each device's VRAM in Grafana by [@XuehaiPan](https://github.com/XuehaiPan) in [#245](https://github.com/XuehaiPan/nvitop/pull/245).
- Fix missing GPU processes when the Grafana dashboard uses a non-default Prometheus data source by [@XuehaiPan](https://github.com/XuehaiPan) in [#245](https://github.com/XuehaiPan/nvitop/pull/245).
- Remove stale network metrics from `nvitop-exporter` when interfaces disappear, preventing stale series from accumulating by [@myl7](https://github.com/myl7) in [#239](https://github.com/XuehaiPan/nvitop/pull/239).

### Removed

-

------

## [1.7.2] - 2026-10-26

### Added

- Add `nvidia-ml-py` 13.610.43 to support list by [@XuehaiPan](https://github.com/XuehaiPan).
- Add `nvidia-ml-py` 13.615.71 to support list by [@XuehaiPan](https://github.com/XuehaiPan).
- Add a responsive Rich GPU dashboard example with host metrics, MIG support, and GPU process snapshots by [@XuehaiPan](https://github.com/XuehaiPan) in [#231](https://github.com/XuehaiPan/nvitop/pull/231).

### Fixed

- Guard NVML field queries against a buffer overrun in NVIDIA driver 595.91.07 that can crash `nvitop-exporter` while collecting NVLink throughput by [@XuehaiPan](https://github.com/XuehaiPan) in [#232](https://github.com/XuehaiPan/nvitop/pull/232).
- Fix shared-memory accounting on unified-memory devices (e.g., NVIDIA DGX Spark and RTX Spark N1X) to include reclaimable cache in free memory and calculate used memory from available capacity by [@johnnynunez](https://github.com/johnnynunez) in [#234](https://github.com/XuehaiPan/nvitop/pull/234).

------

## [1.7.1] - 2026-07-10

### Added

- Add a minimal stdlib HTTP(S) GPU dashboard built on `nvitop.collect_in_background` by [@XuehaiPan](https://github.com/XuehaiPan) in [#218](https://github.com/XuehaiPan/nvitop/pull/218).
- Add inline script metadata (PEP 723) to the runnable `examples/` scripts so each runs directly from its URL with `uv run` without cloning the repository by [@XuehaiPan](https://github.com/XuehaiPan) in [#224](https://github.com/XuehaiPan/nvitop/pull/224).

### Fixed

- Fix an intermittent `SIGSEGV` at interpreter exit where the `atexit` `nvmlShutdown()` raced in-flight NVML queries from background threads by [@XuehaiPan](https://github.com/XuehaiPan) in [#223](https://github.com/XuehaiPan/nvitop/pull/223). Issued by [@zengchang233](https://github.com/zengchang233) in [#222](https://github.com/XuehaiPan/nvitop/issues/222).

------

## [1.7.0] - 2026-05-16

### Added

- Add `nvidia-ml-py` 13.595.45 to support list by [@XuehaiPan](https://github.com/XuehaiPan).
- Add support for open kernel-module driver packages (e.g., `nvidia-driver-595-open`) in `install-nvidia-driver.sh` with new `--proprietary` and `--open` flags by [@XuehaiPan](https://github.com/XuehaiPan).
- Add TLS and mutual TLS (mTLS) support for `nvitop-exporter` via new `--certfile`, `--keyfile`, `--client-cafile`, `--client-capath`, and `--client-auth-required` CLI flags by [@XuehaiPan](https://github.com/XuehaiPan) in [#213](https://github.com/XuehaiPan/nvitop/pull/213). Issued by [@StefanSander3](https://github.com/StefanSander3) in [#131](https://github.com/XuehaiPan/nvitop/issues/131).
- Add `--readonly` CLI flag (and equivalent `NVITOP_MONITOR_MODE="readonly"` env token) for monitor mode that disables all process-mutating shortcuts (`Ctrl-c` / `T` / `K` / `I` / `k`) by [@XuehaiPan](https://github.com/XuehaiPan) in [#214](https://github.com/XuehaiPan/nvitop/pull/214).
- Add `examples/` directory with self-contained runnable scripts by [@XuehaiPan](https://github.com/XuehaiPan) in [#216](https://github.com/XuehaiPan/nvitop/pull/216).

### Changed

- Bump minimum `prometheus-client` version to `0.19.0` for `nvitop-exporter` (required for TLS support) by [@XuehaiPan](https://github.com/XuehaiPan) in [#213](https://github.com/XuehaiPan/nvitop/pull/213).

### Fixed

- Propagate `need_redraw=True` to parent if `self.need_redraw` has been already updated to `True` to avoid missing redraws by [@XuehaiPan](https://github.com/XuehaiPan).

### Removed

- Relocate the `nvitop.callbacks` subpackage (Keras / Lightning / TensorBoard `GpuStatsLogger` and `add_scalar_dict`) to [`examples/ml-framework-callbacks/`](./examples/ml-framework-callbacks/) by [@XuehaiPan](https://github.com/XuehaiPan) in [#216](https://github.com/XuehaiPan/nvitop/pull/216).

------

## [1.6.2] - 2026-01-28

### Added

- Add `nvidia-ml-py` 13.580.126 and 13.590.44 and 13.590.48 to support list by [@XuehaiPan](https://github.com/XuehaiPan).

### Fixed

- Fix TUI column alignment for device with power limit >= 1000W by [@XuehaiPan](https://github.com/XuehaiPan).
- Fix grammar and typos in documentation by [@XuehaiPan](https://github.com/XuehaiPan).

------

## [1.6.1] - 2025-12-08

### Added

- Support devices with unified memory (e.g., NVIDIA Spark) by [@XuehaiPan](https://github.com/XuehaiPan) in [#195](https://github.com/XuehaiPan/nvitop/pull/195). Issued by [@FlorinAndrei](https://github.com/FlorinAndrei).

------

## [1.6.0] - 2025-11-11

### Added

- Add `nvidia-ml-py` 13.580.82 to support list for NVIDIA Spark/Thor by [@johnnynunez](https://github.com/johnnynunez) in [#186](https://github.com/XuehaiPan/nvitop/pull/186).
- Add bar charts for memory bandwidth and power usage in the main screen by [@XuehaiPan](https://github.com/XuehaiPan) in [#190](https://github.com/XuehaiPan/nvitop/pull/190).
- Add workflow to build and publish Docker images to GitHub Container Registry by [@XuehaiPan](https://github.com/XuehaiPan) in [#190](https://github.com/XuehaiPan/nvitop/pull/190). Issued by [@ntheanh201](https://github.com/ntheanh201).

------

## [1.5.3] - 2025-08-16

### Added

- Add CUDA-13 NVML API support by [@XuehaiPan](https://github.com/XuehaiPan) in [#178](https://github.com/XuehaiPan/nvitop/pull/178).

### Changed

- Draw network and disk I/O graphs with centered symmetric zero in Grafana dashboard by [@XuehaiPan](https://github.com/XuehaiPan).

### Fixed

- Fix `device.pcie_tx_throughput()` returns PCIe RX throughput due to a typo in argument by [@kyet](https://github.com/kyet) in [#176](https://github.com/XuehaiPan/nvitop/pull/176).

### Removed

- Remove per-version install extras for `nvidia-ml-py` and prefer `nvitop[cudaXX]` instead by [@XuehaiPan](https://github.com/XuehaiPan) in [#179](https://github.com/XuehaiPan/nvitop/pull/179).

------

## [1.5.2] - 2025-07-25

### Changed

- Minor tweak display for device name in TUI by [@XuehaiPan](https://github.com/XuehaiPan).

### Fixed

- Fix snapshot cache for GPU processes with shared host process by [@XuehaiPan](https://github.com/XuehaiPan) in [#172](https://github.com/XuehaiPan/nvitop/pull/172).

------

## [1.5.1] - 2025-05-26

### Added

- Add `docker-compose` template for `nvitop-exporter` by [@gianfranco-s](https://github.com/gianfranco-s) in [#159](https://github.com/XuehaiPan/nvitop/pull/159).

### Fixed

- Fix one-time output rendering on exit for TUI by [@XuehaiPan](https://github.com/XuehaiPan).

------

## [1.5.0] - 2025-04-25

### Added

- Show `GMBW%` in main screen by [@XuehaiPan](https://github.com/XuehaiPan) in [#156](https://github.com/XuehaiPan/nvitop/pull/156).
- Add doctests and add type annotations in `nvitop.tui` by [@XuehaiPan](https://github.com/XuehaiPan) in [#164](https://github.com/XuehaiPan/nvitop/pull/164).

### Changed

- Deprecate `nvitop.callbacks` as officially unmaintained by [@XuehaiPan](https://github.com/XuehaiPan) in [#157](https://github.com/XuehaiPan/nvitop/pull/157).

### Fixed

- Ignore errors when collecting host metrics for host panel by [@XuehaiPan](https://github.com/XuehaiPan) in [#163](https://github.com/XuehaiPan/nvitop/pull/163).

### Removed

- Drop Python 3.7 support by [@XuehaiPan](https://github.com/XuehaiPan) in [#150](https://github.com/XuehaiPan/nvitop/pull/150).

------

## [1.4.2] - 2025-01-27

### Removed

- Vendor third-party dependency `termcolor` by [@XuehaiPan](https://github.com/XuehaiPan) in [#148](https://github.com/XuehaiPan/nvitop/pull/148).
- Remove third-party dependency `cachetools` by [@XuehaiPan](https://github.com/XuehaiPan) in [#147](https://github.com/XuehaiPan/nvitop/pull/147).

------

## [1.4.1] - 2025-01-13

### Fixed

- Fix passing invalid device handle (e.g., GPU is lost) to NVML functions by [@XuehaiPan](https://github.com/XuehaiPan) in [#146](https://github.com/XuehaiPan/nvitop/pull/146).
- Fix CUDA device selection tool `nvisel` by [@XuehaiPan](https://github.com/XuehaiPan).

------

## [1.4.0] - 2024-12-29

### Added

- Add Grafana dashboard for `nvitop-exporter` by [@XuehaiPan](https://github.com/XuehaiPan) in [#138](https://github.com/XuehaiPan/nvitop/pull/138).
- Handle exceptions for function `getpass.getuser()` by [@XuehaiPan](https://github.com/XuehaiPan) in [#130](https://github.com/XuehaiPan/nvitop/pull/130). Issued by [@landgraf](https://github.com/landgraf).

### Changed

- Refactor setup scripts by [@XuehaiPan](https://github.com/XuehaiPan).

### Fixed

- Fix documentation for the `ResourceMetricCollector.clear()` method by [@MyGodItsFull0fStars](https://github.com/MyGodItsFull0fStars) in [#132](https://github.com/XuehaiPan/nvitop/pull/132).
- Gracefully ignore UTF-8 decoding errors by [@XuehaiPan](https://github.com/XuehaiPan).

------

## [1.3.2] - 2023-10-17

### Added

- Add separate implementation for `GpuStatsLogger` callback for `lightning` by [@XuehaiPan](https://github.com/XuehaiPan) in [#114](https://github.com/XuehaiPan/nvitop/pull/114).
- Remove metrics if process is gone in `nvitop-exporter` by [@XuehaiPan](https://github.com/XuehaiPan) in [#107](https://github.com/XuehaiPan/nvitop/pull/107).

------

## [1.3.1] - 2023-10-05

### Added

- Add Python 3.12 classifiers by [@XuehaiPan](https://github.com/XuehaiPan) in [#101](https://github.com/XuehaiPan/nvitop/pull/101).

### Fixed

- Fix `libcuda.cuDeviceGetUuid()` when the UUID contains `0x00` by [@XuehaiPan](https://github.com/XuehaiPan) in [#100](https://github.com/XuehaiPan/nvitop/pull/100).

------

## [1.3.0] - 2023-08-27

### Added

- Add Prometheus exporter by [@XuehaiPan](https://github.com/XuehaiPan) in [#92](https://github.com/XuehaiPan/nvitop/pull/92).
- Add device APIs to query PCIe and NVLink throughput by [@XuehaiPan](https://github.com/XuehaiPan) in [#87](https://github.com/XuehaiPan/nvitop/pull/87).

### Changed

- Use recent timestamp for GPU process utilization query for more accurate per-process GPU usage by [@XuehaiPan](https://github.com/XuehaiPan) in [#85](https://github.com/XuehaiPan/nvitop/pull/85). We extend our heartfelt gratitude to [@2581543189](https://github.com/2581543189) for their invaluable assistance. Their timely comments and comprehensive feedback have greatly contributed to the improvement of this project.

### Fixed

- Fix upstream changes for process info v3 APIs on 535.104.05 driver by [@XuehaiPan](https://github.com/XuehaiPan) in [#94](https://github.com/XuehaiPan/nvitop/pull/94).
- Fix removal for process info v3 APIs on the upstream 535.98 driver by [@XuehaiPan](https://github.com/XuehaiPan) in [#89](https://github.com/XuehaiPan/nvitop/pull/89).

------

## [1.2.0] - 2023-07-24

### Added

- Include last snapshot metrics in the log results for `ResourceMetricCollector` by [@XuehaiPan](https://github.com/XuehaiPan) in [#80](https://github.com/XuehaiPan/nvitop/pull/80).
- Add `mypy` integration and update type annotations by [@XuehaiPan](https://github.com/XuehaiPan) in [#73](https://github.com/XuehaiPan/nvitop/pull/73).

### Fixed

- Fix process info support for NVIDIA R535 driver (CUDA 12.2+) by [@XuehaiPan](https://github.com/XuehaiPan) in [#79](https://github.com/XuehaiPan/nvitop/pull/79).
- Fix inappropriate exception catching in function `libcuda.cuDeviceGetUuid` by [@XuehaiPan](https://github.com/XuehaiPan).

------

## [1.1.2] - 2023-04-11

### Fixed

- Further isolate the `CUDA_VISIBLE_DEVICES` parser in a subprocess by [@XuehaiPan](https://github.com/XuehaiPan) in [#70](https://github.com/XuehaiPan/nvitop/pull/70).

------

## [1.1.1] - 2023-04-07

### Fixed

- Fix MIG device support by [@XuehaiPan](https://github.com/XuehaiPan).

------

## [1.1.0] - 2023-04-07

### Added

- Support float number as snapshot interval that >= 0.25s by [@XuehaiPan](https://github.com/XuehaiPan) in [#67](https://github.com/XuehaiPan/nvitop/pull/67).
- Show more host metrics (e.g., used virtual memory, uptime) in CLI by [@XuehaiPan](https://github.com/XuehaiPan) in [#59](https://github.com/XuehaiPan/nvitop/pull/59).

### Changed

- Move `TTLCache` usage to CLI-only by [@XuehaiPan](https://github.com/XuehaiPan) in [#66](https://github.com/XuehaiPan/nvitop/pull/66).

### Fixed

- Respect `FORCE_COLOR` and `NO_COLOR` environment variables by [@XuehaiPan](https://github.com/XuehaiPan).

### Removed

- Drop Python 3.6 support by [@XuehaiPan](https://github.com/XuehaiPan) in [#56](https://github.com/XuehaiPan/nvitop/pull/56).

------

## [1.0.0] - 2023-02-01

### Added

- The first stable release of `nvitop` by [@XuehaiPan](https://github.com/XuehaiPan).

------

[Unreleased]: https://github.com/XuehaiPan/nvitop/compare/v1.7.2...HEAD
[1.7.2]: https://github.com/XuehaiPan/nvitop/compare/v1.7.1...v1.7.2
[1.7.1]: https://github.com/XuehaiPan/nvitop/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/XuehaiPan/nvitop/compare/v1.6.2...v1.7.0
[1.6.2]: https://github.com/XuehaiPan/nvitop/compare/v1.6.1...v1.6.2
[1.6.1]: https://github.com/XuehaiPan/nvitop/compare/v1.6.0...v1.6.1
[1.6.0]: https://github.com/XuehaiPan/nvitop/compare/v1.5.3...v1.6.0
[1.5.3]: https://github.com/XuehaiPan/nvitop/compare/v1.5.2...v1.5.3
[1.5.2]: https://github.com/XuehaiPan/nvitop/compare/v1.5.1...v1.5.2
[1.5.1]: https://github.com/XuehaiPan/nvitop/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/XuehaiPan/nvitop/compare/v1.4.2...v1.5.0
[1.4.2]: https://github.com/XuehaiPan/nvitop/compare/v1.4.1...v1.4.2
[1.4.1]: https://github.com/XuehaiPan/nvitop/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/XuehaiPan/nvitop/compare/v1.3.2...v1.4.0
[1.3.2]: https://github.com/XuehaiPan/nvitop/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/XuehaiPan/nvitop/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/XuehaiPan/nvitop/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/XuehaiPan/nvitop/compare/v1.1.2...v1.2.0
[1.1.2]: https://github.com/XuehaiPan/nvitop/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/XuehaiPan/nvitop/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/XuehaiPan/nvitop/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/XuehaiPan/nvitop/releases/tag/v1.0.0
