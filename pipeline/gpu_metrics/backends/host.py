"""The host: CPU load and memory in use, from /proc (Linux).

Run as its own sampler beside the GPU one (`--backend host`); it is never
chosen by "auto". It has one device, the host itself. /proc/stat and
/proc/meminfo describe the whole host, not one container, so on a shared node
they include other jobs.

It reports no energy. CPU energy from RAPL (/sys/class/powercap) was tried and
set aside: container runtimes hide it from unprivileged pods, as on EIDF.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence

from ..metrics import CATALOGUE, Metric
from .base import Backend, BackendUnavailable, ReadResult


def _cpu_times(text: str):
    """(busy, total) jiffies from /proc/stat's aggregate cpu line."""
    for line in text.splitlines():
        if line.startswith("cpu "):
            fields = [int(x) for x in line.split()[1:]]
            # user nice system idle iowait irq softirq steal (guest is in user)
            fields = (fields + [0] * 8)[:8]
            idle = fields[3] + fields[4]
            return sum(fields) - idle, sum(fields)
    raise ValueError("no aggregate cpu line in /proc/stat")


class HostBackend(Backend):
    name = "host"

    def __init__(self, root: str = "/"):
        self.root = Path(root)
        self._cpu_last = None

    def open(self) -> None:
        stat = self.root / "proc" / "stat"
        if not stat.exists():
            raise BackendUnavailable("no /proc/stat: the host backend needs Linux")
        self._cpu_last = _cpu_times(stat.read_text())

    def info(self) -> dict:
        return {"kernel": " ".join(os.uname()[2:4]) if hasattr(os, "uname") else None}

    def devices(self) -> List[dict]:
        return [{"index": 0, "name": "host", "kind": "host", "in_total": False}]

    def metrics(self) -> List[Metric]:
        return [CATALOGUE[n] for n in ("cpu_util_pct", "host_mem_used_bytes")]

    def metric_sources(self) -> Dict[str, str]:
        return {
            "cpu_util_pct": "/proc/stat: share of all the host's CPU time not idle or in "
                            "iowait, since the previous read",
            "host_mem_used_bytes": "/proc/meminfo: MemTotal - MemAvailable, the whole host",
        }

    def read(self, device: int, names: Sequence[str]) -> ReadResult:
        values: Dict[str, object] = {}
        errors: Dict[str, str] = {}
        for name in names:
            try:
                if name == "cpu_util_pct":
                    busy, total = _cpu_times((self.root / "proc" / "stat").read_text())
                    b0, t0 = self._cpu_last
                    self._cpu_last = (busy, total)
                    if total > t0:
                        values[name] = 100.0 * (busy - b0) / (total - t0)
                    else:
                        errors[name] = "no CPU time passed since the previous read"
                elif name == "host_mem_used_bytes":
                    info = {}
                    for line in (self.root / "proc" / "meminfo").read_text().splitlines():
                        key, _, rest = line.partition(":")
                        info[key] = int(rest.split()[0]) * 1024
                    values[name] = info["MemTotal"] - info["MemAvailable"]
                else:
                    errors[name] = "the host backend reports CPU load and memory only"
            except (OSError, ValueError, KeyError, IndexError) as e:
                errors[name] = f"{type(e).__name__}: {e}"
        return values, errors
