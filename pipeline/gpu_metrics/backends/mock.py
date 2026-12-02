"""Synthetic GPUs, for exercising the sampler and pipeline wiring without one.

Never chosen by "auto": only by asking for it by name. Each device draws a
constant power (300 W, plus 10 W per device index), and its energy counter
advances in 100 ms steps, as real counters update less often than they are
polled.
"""

from __future__ import annotations

import time
from typing import List, Sequence

from ..metrics import CATALOGUE, Metric
from .base import Backend, ReadResult

COUNTER_STEP_S = 0.1


class MockBackend(Backend):
    name = "mock"
    METRICS = ("energy_mj", "power_mw", "util_gpu_pct", "mem_used_bytes")

    def __init__(self, num_devices: int = 2, clock=time.time):
        self._num_devices = num_devices
        self._clock = clock
        self._t0 = None

    def open(self) -> None:
        self._t0 = self._clock()

    def info(self) -> dict:
        return {"note": "synthetic data"}

    def devices(self) -> List[dict]:
        return [{"index": i, "name": "Mock GPU", "uuid": f"MOCK-{i}"}
                for i in range(self._num_devices)]

    def metrics(self) -> List[Metric]:
        return [CATALOGUE[name] for name in self.METRICS]

    def metric_sources(self):
        return {name: "synthetic" for name in self.METRICS}

    def power_mw(self, device: int) -> int:
        return 300_000 + 10_000 * device

    def read(self, device: int, names: Sequence[str]) -> ReadResult:
        elapsed = self._clock() - self._t0
        stepped = int(elapsed / COUNTER_STEP_S) * COUNTER_STEP_S
        values = {
            "energy_mj": round(self.power_mw(device) * stepped),
            "power_mw": self.power_mw(device),
            "util_gpu_pct": 100,
            "mem_used_bytes": 70 * 2**30,
        }
        return ({name: values[name] for name in names if name in values},
                {name: "not provided by the mock backend"
                 for name in names if name not in values})
