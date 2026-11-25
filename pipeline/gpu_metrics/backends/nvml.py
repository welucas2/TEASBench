"""NVIDIA GPUs via NVML, through the nvidia-ml-py bindings (import pynvml).

Each metric comes from one NVML query. Queries that return several metrics at
once (utilisation, field values) are made once per read for all of them. Energy
is read first, so it is the value closest to the row's timestamp.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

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

# A source makes one NVML query for the metrics it provides that were asked for.
Source = Tuple[Tuple[str, ...], Callable[[object, List[str]], ReadResult]]


def _text(value) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else str(value)


class NvmlBackend(Backend):
    name = "nvml"

    def __init__(self, nvml=None):
        # Tests pass a stand-in for the pynvml module.
        self._nvml = nvml
        self._handles: list = []
        self._sources: List[Source] = []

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
        self._sources = self._build_sources()

    def close(self) -> None:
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
            })
        return out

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

        return [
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
