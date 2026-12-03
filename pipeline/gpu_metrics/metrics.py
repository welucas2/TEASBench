"""The metrics a GPU backend can report, under vendor-neutral names.

Every backend reports in the units given here, whatever its native units, so a
column means the same thing whichever vendor produced it. The unit is part of
the name, so a samples file reads unambiguously without its metadata.

Kinds:
  counter  cumulative since some origin (driver load, boot); only differences
           between two rows are meaningful, e.g. energy over an interval.
  gauge    a level at the time of the row. Some gauges are averages the
           driver keeps over a window that ends at (or shortly before) that
           time; the description says so where it matters.
  flags    a bitmask, recorded as the integer.

cross_vendor marks the metrics whose meaning is the same on every backend, so
that results from different hardware can be compared on them: only the energy
counter, and even then each backend states its counter's scope (whole board,
socket, with or without memory) in metric_sources(). Everything else is
recorded under the shared name and unit, but vendors define it differently
(averaging windows, what counts as busy), so it describes one run rather than
comparing hardware.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

COUNTER = "counter"
GAUGE = "gauge"
FLAGS = "flags"


@dataclass(frozen=True)
class Metric:
    name: str
    unit: str
    kind: str
    description: str
    cross_vendor: bool = False
    # True if a reading is an average over a period ending when it is taken
    # (so it describes the time before the row, not after).
    averaged: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


# Catalogue order is column order in the samples file. Energy comes first, and
# backends read it first.
CATALOGUE = {
    m.name: m
    for m in (
        Metric("energy_mj", "mJ", COUNTER,
               "Total energy consumed by the GPU. The backend's metric_sources() "
               "says what it covers.", cross_vendor=True),
        Metric("power_mw", "mW", GAUGE,
               "Board power draw as the driver's default power reading "
               "reports it. On NVIDIA Ampere (except GA100) and newer this is "
               "a 1 s average; on older parts it is instantaneous.", averaged=True),
        Metric("power_instant_mw", "mW", GAUGE,
               "Instantaneous board power draw."),
        Metric("util_gpu_pct", "%", GAUGE,
               "Share of the driver's last sample period (NVIDIA: 1/6 s to "
               "1 s, product dependent) during which one or more kernels was "
               "running. A busy-time measure: it does not say how many SMs "
               "were in use.", averaged=True),
        Metric("util_mem_pct", "%", GAUGE,
               "Share of the driver's last sample period during which device "
               "memory was being read or written. A busy-time measure, not a "
               "bandwidth.", averaged=True),
        Metric("mem_used_bytes", "B", GAUGE,
               "Device memory allocated."),
        Metric("clock_sm_mhz", "MHz", GAUGE,
               "SM (compute) clock."),
        Metric("clock_mem_mhz", "MHz", GAUGE,
               "Memory clock."),
        Metric("temp_gpu_c", "C", GAUGE,
               "GPU core temperature."),
        Metric("temp_mem_c", "C", GAUGE,
               "Memory (HBM) temperature."),
        Metric("pstate", "", GAUGE,
               "Performance state, 0 (maximum) to 15 (minimum)."),
        Metric("clocks_event_reasons", "", FLAGS,
               "NVIDIA nvmlClocksEventReason bitmask: why clocks are below "
               "their maximum (0x4 software power cap, 0x8 hardware slowdown, "
               "0x20/0x40 software/hardware thermal, 0x80 power brake)."),
        Metric("violation_power_ns", "ns", COUNTER,
               "Time the clocks have been held down by the power policy."),
        Metric("violation_thermal_ns", "ns", COUNTER,
               "Time the clocks have been held down by the thermal policy."),
        Metric("pcie_tx_bytes", "B", COUNTER,
               "Bytes sent by the GPU over PCIe."),
        Metric("pcie_rx_bytes", "B", COUNTER,
               "Bytes received by the GPU over PCIe."),
        Metric("nvlink_tx_kib", "KiB", COUNTER,
               "NVLink data sent, summed over all links (excludes protocol "
               "overhead)."),
        Metric("nvlink_rx_kib", "KiB", COUNTER,
               "NVLink data received, summed over all links (excludes "
               "protocol overhead)."),
        # Activity measured by the GPU's performance monitors (NVIDIA GPM,
        # Hopper and newer), each an average since the previous reading.
        Metric("sm_active_pct", "%", GAUGE,
               "Share of SMs busy, averaged over the time since the previous "
               "reading: how much of the GPU was in use, unlike util_gpu_pct.",
               averaged=True),
        Metric("sm_occupancy_pct", "%", GAUGE,
               "Active warps as a share of the SMs' maximum, averaged over the "
               "time since the previous reading.", averaged=True),
        Metric("tensor_active_pct", "%", GAUGE,
               "Share of time the SMs' tensor cores were busy with any tensor "
               "operation, averaged over the time since the previous reading.",
               averaged=True),
        Metric("dram_bw_pct", "%", GAUGE,
               "Device memory bandwidth used, as a share of the maximum, "
               "averaged over the time since the previous reading.", averaged=True),
        Metric("pcie_tx_mib_s", "MiB/s", GAUGE,
               "PCIe data sent by the GPU, averaged over the time since the "
               "previous reading. Unlike pcie_tx_bytes it cannot wrap.", averaged=True),
        Metric("pcie_rx_mib_s", "MiB/s", GAUGE,
               "PCIe data received by the GPU, averaged over the time since the "
               "previous reading.", averaged=True),
        Metric("nvlink_tx_mib_s", "MiB/s", GAUGE,
               "NVLink data sent, all links, averaged over the time since the "
               "previous reading.", averaged=True),
        Metric("nvlink_rx_mib_s", "MiB/s", GAUGE,
               "NVLink data received, all links, averaged over the time since the "
               "previous reading.", averaged=True),
        # The host, from the host backend.
        Metric("cpu_util_pct", "%", GAUGE,
               "Share of the host's CPU time not idle, over all CPUs, averaged "
               "over the time since the previous reading.", averaged=True),
        Metric("host_mem_used_bytes", "B", GAUGE,
               "Host memory in use (total less available)."),
    )
}

# All-ones 32- and 64-bit integers: what monitoring libraries commonly return
# for "not available" (NVML_VALUE_NOT_AVAILABLE, AMD SMI's max-uint values).
NOT_AVAILABLE_SENTINELS = frozenset({2**32 - 1, 2**64 - 1})


def invalid_reason(value, kind: Optional[str] = None) -> Optional[str]:
    """Why a value a backend returned cannot be recorded, or None if it can.

    Applies to every metric from every backend, so a library that reports
    "not available" as None, a string, NaN, a negative number or an all-ones
    sentinel has that value treated as missing, never written as a reading.
    Every metric in the catalogue is a non-negative number.

    A counter is 64 bits wide and legitimately passes 2**32 - 1 (energy does
    after about 1.7 hours at 700 W), so for counters only the 64-bit all-ones
    value counts as "not available".
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"not a number: {value!r}"
    if isinstance(value, float) and not math.isfinite(value):
        return f"not finite: {value!r}"
    if value < 0:
        return f"negative: {value!r}"
    sentinels = {2**64 - 1} if kind == COUNTER else NOT_AVAILABLE_SENTINELS
    if value in sentinels:
        return f"'not available' sentinel: {int(value):#x}"
    return None
