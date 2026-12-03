"""NVIDIA GPUs via NVML, through the nvidia-ml-py bindings (import pynvml).

Each metric comes from one NVML query. Queries that return several metrics at
once (utilisation, field values) are made once per read for all of them. Energy
is read first. The sampler stamps each row at the midpoint of the whole read
(about 9.5 ms for every metric on H200), so energy alone (--metrics energy_mj)
is the choice when a stage's boundaries need to be placed more precisely.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..metrics import CATALOGUE, Metric
from .base import Backend, BackendUnavailable, ReadResult

# NVML field IDs, as numbers so that an older pynvml without the named
# constants still works. scopeId UINT_MAX on an NVLink throughput field asks
# for the total over all links.
UINT_MAX = 0xFFFFFFFF
FIELDS = {
    "power_instant_mw": (186, 0),      # NVML_FI_DEV_POWER_INSTANT
    "temp_mem_c": (82, 0),             # NVML_FI_DEV_MEMORY_TEMP
    "pcie_tx_bytes": (197, 0),         # NVML_FI_DEV_PCIE_COUNT_TX_BYTES
    "pcie_rx_bytes": (198, 0),         # NVML_FI_DEV_PCIE_COUNT_RX_BYTES
    "nvlink_tx_kib": (138, UINT_MAX),  # NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX
    "nvlink_rx_kib": (139, UINT_MAX),  # NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX
}

# nvmlFieldValue_t.valueType -> the c_nvmlValue_t union member holding it.
VALUE_MEMBERS = {
    0: "dVal",
    1: "uiVal",
    2: "ulVal",
    3: "ullVal",
    4: "sllVal",
    5: "siVal",
    6: "usVal",
}

NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_TEMPERATURE_GPU = 0
NVML_PERF_POLICY_POWER = 0
NVML_PERF_POLICY_THERMAL = 1

# GPM (GPU performance monitoring, Hopper and newer) metric IDs:
# NVML_GPM_METRIC_SM_UTIL, _SM_OCCUPANCY, _ANY_TENSOR_UTIL, _DRAM_BW_UTIL,
# _PCIE_TX_PER_SEC, _PCIE_RX_PER_SEC, _NVLINK_TOTAL_TX_PER_SEC, _..._RX_PER_SEC.
GPM_METRICS = {
    "sm_active_pct": 2,
    "sm_occupancy_pct": 3,
    "tensor_active_pct": 5,
    "dram_bw_pct": 10,
    "pcie_tx_mib_s": 20,
    "pcie_rx_mib_s": 21,
    "nvlink_tx_mib_s": 61,
    "nvlink_rx_mib_s": 60,
}
NVML_GPM_METRICS_GET_VERSION = 1
# GPM metrics are rates and shares over the time between two samples. Two
# samples a few milliseconds apart gave NaN for every metric on an H100
# (driver 570), so samples closer than this are not compared: opening waits
# this long after the first sample, and a read that comes sooner reports the
# GPM metrics as errors and keeps the older sample for the next read.
GPM_MIN_INTERVAL_S = 0.2
NVML_VOLATILE_ECC = 0
NVML_MEMORY_ERROR_TYPE_CORRECTED = 0
NVML_MEMORY_ERROR_TYPE_UNCORRECTED = 1

# Where each metric comes from and what it covers, as NVML documents it.
SOURCES = {
    "energy_mj": "nvmlDeviceGetTotalEnergyConsumption: the GPU's total energy since "
                 "the driver was last loaded, for the whole board as NVML defines it. "
                 "Updates about every 100 ms on H100 and H200.",
    "power_mw": "nvmlDeviceGetPowerUsage: a 1 s average on Ampere (except GA100) and "
                "newer, instantaneous on older GPUs.",
    "power_instant_mw": "field NVML_FI_DEV_POWER_INSTANT (186): a short-window reading, "
                        "updated about every 100 ms on H200 and trailing the load by "
                        "about 75 ms there (the energy counter itself showed no lag).",
    "util_gpu_pct": "nvmlDeviceGetUtilizationRates().gpu: share of the last sample period "
                    "(1/6 s to 1 s) with a kernel running.",
    "util_mem_pct": "nvmlDeviceGetUtilizationRates().memory: share of the last sample period "
                    "with device memory being read or written.",
    "mem_used_bytes": "nvmlDeviceGetMemoryInfo().used",
    "clock_sm_mhz": "nvmlDeviceGetClockInfo(NVML_CLOCK_SM)",
    "clock_mem_mhz": "nvmlDeviceGetClockInfo(NVML_CLOCK_MEM)",
    "temp_gpu_c": "nvmlDeviceGetTemperature(NVML_TEMPERATURE_GPU)",
    "temp_mem_c": "field NVML_FI_DEV_MEMORY_TEMP (82)",
    "pstate": "nvmlDeviceGetPerformanceState",
    "clocks_event_reasons": "nvmlDeviceGetCurrentClocksEventReasons (or ...ThrottleReasons "
                            "on older drivers)",
    "violation_power_ns": "nvmlDeviceGetViolationStatus(NVML_PERF_POLICY_POWER)",
    "violation_thermal_ns": "nvmlDeviceGetViolationStatus(NVML_PERF_POLICY_THERMAL)",
    "pcie_tx_bytes": "field NVML_FI_DEV_PCIE_COUNT_TX_BYTES (197); wraps at 2**32 bytes "
                     "(seen on A100, driver 570), which the summary undoes if it is read "
                     "at least once per 4 GiB moved",
    "pcie_rx_bytes": "field NVML_FI_DEV_PCIE_COUNT_RX_BYTES (198); wraps at 2**32 bytes, "
                     "as pcie_tx_bytes",
    "nvlink_tx_kib": "field NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX (138), all links",
    "nvlink_rx_kib": "field NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX (139), all links",
    "sm_active_pct": "GPM NVML_GPM_METRIC_SM_UTIL between this read and the previous",
    "sm_occupancy_pct": "GPM NVML_GPM_METRIC_SM_OCCUPANCY between this read and the previous",
    "tensor_active_pct": "GPM NVML_GPM_METRIC_ANY_TENSOR_UTIL between this read and the previous",
    "dram_bw_pct": "GPM NVML_GPM_METRIC_DRAM_BW_UTIL between this read and the previous",
    "pcie_tx_mib_s": "GPM NVML_GPM_METRIC_PCIE_TX_PER_SEC between this read and the previous",
    "pcie_rx_mib_s": "GPM NVML_GPM_METRIC_PCIE_RX_PER_SEC between this read and the previous",
    "nvlink_tx_mib_s": "GPM NVML_GPM_METRIC_NVLINK_TOTAL_TX_PER_SEC between this read and the previous",
    "nvlink_rx_mib_s": "GPM NVML_GPM_METRIC_NVLINK_TOTAL_RX_PER_SEC between this read and the previous",
}

# A source makes one NVML query for the metrics it provides that were asked for.
Source = Tuple[Tuple[str, ...], Callable[[object, List[str]], ReadResult]]


def _text(value) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else str(value)


class NvmlBackend(Backend):
    name = "nvml"

    def __init__(self, nvml=None, monotonic=time.monotonic, sleep=time.sleep):
        # Tests pass a stand-in for the pynvml module, and for the clock.
        self._nvml = nvml
        self._monotonic, self._sleep = monotonic, sleep
        self._handles: list = []
        self._sources: List[Source] = []
        # Per device index: [previous GPM sample, spare sample], if supported,
        # and when the previous sample was taken.
        self._gpm: Dict[int, list] = {}
        self._gpm_taken: Dict[int, float] = {}
        self._index: Dict[int, int] = {}

    # -- lifecycle ----------------------------------------------------------

    def open(self) -> None:
        if self._nvml is None:
            try:
                import pynvml
            except ImportError as e:
                raise BackendUnavailable(
                    f"pynvml is not importable (pip install nvidia-ml-py): {e}")
            self._nvml = pynvml
        n = self._nvml
        try:
            n.nvmlInit()
        except Exception as e:
            raise BackendUnavailable(f"nvmlInit failed: {e}")
        try:
            count = n.nvmlDeviceGetCount()
            self._handles = [n.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
        except Exception as e:
            self.close()
            raise BackendUnavailable(f"NVML could not list devices: {e}")
        if not self._handles:
            self.close()
            raise BackendUnavailable("NVML sees no GPUs")
        self._index = {id(h): i for i, h in enumerate(self._handles)}
        try:
            self._sources = self._build_sources()
        except Exception as e:
            self.close()
            raise BackendUnavailable(f"this pynvml lacks a call the backend needs: {e}")
        self._open_gpm()

    def _open_gpm(self) -> None:
        """Take a first GPM sample on each device that supports GPM, so the
        first read has a previous sample to measure from, and wait long
        enough that the first read can be compared with it."""
        n = self._nvml
        if not all(hasattr(n, f) for f in ("nvmlGpmQueryDeviceSupport", "nvmlGpmSampleAlloc",
                                           "nvmlGpmSampleGet", "nvmlGpmMetricsGet")):
            return
        for i, h in enumerate(self._handles):
            try:
                if not n.nvmlGpmQueryDeviceSupport(h).isSupportedDevice:
                    continue
                first, spare = n.nvmlGpmSampleAlloc(), n.nvmlGpmSampleAlloc()
                n.nvmlGpmSampleGet(h, first)
                self._gpm[i] = [first, spare]
                self._gpm_taken[i] = self._monotonic()
            except Exception:
                continue
        if self._gpm:
            self._sleep(GPM_MIN_INTERVAL_S)

    def close(self) -> None:
        for samples in self._gpm.values():
            for sample in samples:
                try:
                    self._nvml.nvmlGpmSampleFree(sample)
                except Exception:
                    pass
        self._gpm, self._gpm_taken = {}, {}
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass

    # -- description --------------------------------------------------------

    def info(self) -> dict:
        n = self._nvml
        out = {}
        for key, fn in (("driver_version", "nvmlSystemGetDriverVersion"),
                        ("nvml_version", "nvmlSystemGetNVMLVersion"),
                        ("cuda_driver_version", "nvmlSystemGetCudaDriverVersion")):
            out[key] = self._best_effort(lambda fn=fn: getattr(n, fn)())
        try:
            from importlib.metadata import version
            out["nvidia_ml_py_version"] = version("nvidia-ml-py")
        except Exception:
            out["nvidia_ml_py_version"] = None
        return {k: (_text(v) if isinstance(v, bytes) else v) for k, v in out.items()}

    def devices(self) -> List[dict]:
        n = self._nvml
        out = []
        for i, h in enumerate(self._handles):
            get = self._best_effort
            cc = get(lambda: n.nvmlDeviceGetCudaComputeCapability(h))
            out.append({
                "index": i,
                "name": get(lambda: _text(n.nvmlDeviceGetName(h))),
                "uuid": get(lambda: _text(n.nvmlDeviceGetUUID(h))),
                "pci_bus_id": get(lambda: _text(n.nvmlDeviceGetPciInfo(h).busId)),
                "compute_capability": f"{cc[0]}.{cc[1]}" if cc else None,
                "memory_total_bytes": get(lambda: n.nvmlDeviceGetMemoryInfo(h).total),
                "power_limit_mw": get(lambda: n.nvmlDeviceGetEnforcedPowerLimit(h)),
                "clock_sm_max_mhz": get(lambda: n.nvmlDeviceGetMaxClockInfo(h, NVML_CLOCK_SM)),
                "clock_mem_max_mhz": get(lambda: n.nvmlDeviceGetMaxClockInfo(h, NVML_CLOCK_MEM)),
                # Configuration that changes what a run measures.
                "power_limit_default_mw": get(lambda: n.nvmlDeviceGetPowerManagementDefaultLimit(h)),
                "persistence_mode": get(lambda: n.nvmlDeviceGetPersistenceMode(h)),
                "compute_mode": get(lambda: n.nvmlDeviceGetComputeMode(h)),
                "ecc_mode": get(lambda: n.nvmlDeviceGetEccMode(h)[0]),
                "mig_mode": get(lambda: n.nvmlDeviceGetMigMode(h)[0]),
                "gpm_supported": i in self._gpm,
            })
        return out

    def processes(self, device: int) -> Optional[List[dict]]:
        n = self._nvml
        procs = n.nvmlDeviceGetComputeRunningProcesses(self._handles[device])
        out = []
        for p in procs:
            used = getattr(p, "usedGpuMemory", None)
            out.append({
                "pid": p.pid,
                # NVML reports "not available" (e.g. under some containers) as None
                # or an all-ones value.
                "used_memory_bytes": used if isinstance(used, int) and used < 2**64 - 1 else None,
                "name": self._best_effort(lambda: _text(n.nvmlSystemGetProcessName(p.pid))),
            })
        return out

    def health(self, device: int) -> Dict[str, object]:
        n, h = self._nvml, self._handles[device]
        get = self._best_effort
        out = {
            "ecc_corrected_volatile": get(lambda: n.nvmlDeviceGetTotalEccErrors(
                h, NVML_MEMORY_ERROR_TYPE_CORRECTED, NVML_VOLATILE_ECC)),
            "ecc_uncorrected_volatile": get(lambda: n.nvmlDeviceGetTotalEccErrors(
                h, NVML_MEMORY_ERROR_TYPE_UNCORRECTED, NVML_VOLATILE_ECC)),
            "pcie_replays": get(lambda: n.nvmlDeviceGetPcieReplayCounter(h)),
        }
        rows = get(lambda: n.nvmlDeviceGetRemappedRows(h))
        if rows is not None:
            out.update(remapped_rows_corrected=rows[0], remapped_rows_uncorrected=rows[1],
                       remap_pending=rows[2], remap_failure=rows[3])
        return {k: v for k, v in out.items() if v is not None}

    def metric_sources(self) -> Dict[str, str]:
        provided = {m.name for m in self.metrics()}
        return {name: text for name, text in SOURCES.items() if name in provided}

    def metrics(self) -> List[Metric]:
        provided = {name for names, _ in self._sources for name in names}
        return [m for name, m in CATALOGUE.items() if name in provided]

    # -- reading ------------------------------------------------------------

    def read(self, device: int, names: Sequence[str]) -> ReadResult:
        handle = self._handles[device]
        wanted = set(names)
        values: Dict[str, object] = {}
        errors: Dict[str, str] = {}
        for provides, query in self._sources:
            asked = [name for name in provides if name in wanted]
            if not asked:
                continue
            try:
                got, failed = query(handle, asked)
            except Exception as e:
                failed, got = {name: self._describe(e) for name in asked}, {}
            for name in asked:
                if name in got:
                    values[name] = got[name]
                else:
                    errors[name] = failed.get(name, "no value returned")
        return values, errors

    def _build_sources(self) -> List[Source]:
        n = self._nvml

        def one(name, fn):
            return (name,), lambda h, asked: ({name: fn(h)}, {})

        def utilisation(h, asked):
            u = n.nvmlDeviceGetUtilizationRates(h)
            return {"util_gpu_pct": u.gpu, "util_mem_pct": u.memory}, {}

        # nvmlDeviceGetCurrentClocksEventReasons replaced ...ThrottleReasons;
        # a driver too old for the new name gets the old one.
        reason_fns = [fn for fn in (getattr(n, "nvmlDeviceGetCurrentClocksEventReasons", None),
                                    getattr(n, "nvmlDeviceGetCurrentClocksThrottleReasons", None))
                      if fn is not None]

        def clocks_event_reasons(h):
            while True:
                try:
                    return reason_fns[0](h)
                except Exception as e:
                    not_found = getattr(n, "NVMLError_FunctionNotFound", ())
                    if isinstance(e, not_found) and len(reason_fns) > 1:
                        reason_fns.pop(0)
                        continue
                    raise

        def fields(h, asked):
            results = n.nvmlDeviceGetFieldValues(h, [FIELDS[name] for name in asked])
            got, failed = {}, {}
            for name, r in zip(asked, results):
                if r.nvmlReturn != 0:
                    failed[name] = self._error_string(r.nvmlReturn)
                elif r.valueType not in VALUE_MEMBERS:
                    failed[name] = f"unknown NVML value type {r.valueType}"
                else:
                    got[name] = getattr(r.value, VALUE_MEMBERS[r.valueType])
            return got, failed

        def gpm(h, asked):
            i = self._index[id(h)]
            if i not in self._gpm:
                raise RuntimeError("GPM not supported on this GPU")
            previous, spare = self._gpm[i]
            now = self._monotonic()
            gap = now - self._gpm_taken[i]
            if gap < GPM_MIN_INTERVAL_S:
                why = (f"GPM samples need {1000 * GPM_MIN_INTERVAL_S:.0f} ms between them; "
                       f"this read came {1000 * gap:.0f} ms after the last")
                return {}, {name: why for name in asked}
            n.nvmlGpmSampleGet(h, spare)
            request = n.c_nvmlGpmMetricsGet_t()
            request.version = NVML_GPM_METRICS_GET_VERSION
            request.numMetrics = len(asked)
            request.sample1, request.sample2 = previous, spare
            for k, name in enumerate(asked):
                request.metrics[k].metricId = GPM_METRICS[name]
            n.nvmlGpmMetricsGet(request)
            self._gpm[i] = [spare, previous]  # this sample is the next read's previous
            self._gpm_taken[i] = now
            got, failed = {}, {}
            for k, name in enumerate(asked):
                m = request.metrics[k]
                if m.nvmlReturn != 0:
                    failed[name] = self._error_string(m.nvmlReturn)
                elif not math.isfinite(m.value):
                    failed[name] = f"GPM gave {m.value} over {1000 * gap:.0f} ms between samples"
                else:
                    got[name] = m.value
            return got, failed

        sources = [
            one("energy_mj", n.nvmlDeviceGetTotalEnergyConsumption),
            one("power_mw", n.nvmlDeviceGetPowerUsage),
            (("util_gpu_pct", "util_mem_pct"), utilisation),
            one("mem_used_bytes", lambda h: n.nvmlDeviceGetMemoryInfo(h).used),
            one("clock_sm_mhz", lambda h: n.nvmlDeviceGetClockInfo(h, NVML_CLOCK_SM)),
            one("clock_mem_mhz", lambda h: n.nvmlDeviceGetClockInfo(h, NVML_CLOCK_MEM)),
            one("temp_gpu_c", lambda h: n.nvmlDeviceGetTemperature(h, NVML_TEMPERATURE_GPU)),
            one("pstate", n.nvmlDeviceGetPerformanceState),
            one("clocks_event_reasons", clocks_event_reasons),
            one("violation_power_ns",
                lambda h: n.nvmlDeviceGetViolationStatus(h, NVML_PERF_POLICY_POWER).violationTime),
            one("violation_thermal_ns",
                lambda h: n.nvmlDeviceGetViolationStatus(h, NVML_PERF_POLICY_THERMAL).violationTime),
            (tuple(FIELDS), fields),
        ]
        if hasattr(n, "nvmlGpmMetricsGet") and hasattr(n, "c_nvmlGpmMetricsGet_t"):
            sources.append((tuple(GPM_METRICS), gpm))
        return sources

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _best_effort(fn):
        try:
            return fn()
        except Exception:
            return None

    def _error_string(self, code) -> str:
        try:
            return _text(self._nvml.nvmlErrorString(code))
        except Exception:
            return f"NVML error {code}"

    @staticmethod
    def _describe(e: Exception) -> str:
        return str(e) or type(e).__name__
