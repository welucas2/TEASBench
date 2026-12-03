"""The host: CPU energy from RAPL, and CPU load and memory from /proc (Linux).

Run as its own sampler beside the GPU one (`--backend host`); it is never
chosen by "auto". Device 0 is the host itself (CPU load, memory in use); each
readable RAPL zone under /sys/class/powercap is a further device reporting
energy_mj, kept monotonic across the counter's wraps.

Which zones count toward the host's energy total (description "in_total"):
CPU packages and their DRAM zones do. Zones inside a package (cores, uncore)
and the platform zone (psys, which overlaps the packages) are recorded but
not added, so nothing is counted twice. RAPL covers the CPU and memory only,
not the rest of the node, and is an estimate the CPU makes, not a meter.

Many systems make energy_uj readable only by root; a zone that cannot be
read is reported unsupported, and the host's load and memory are still
sampled. /proc/stat and /proc/meminfo describe the whole host, not one
container.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence

from ..metrics import CATALOGUE, Metric
from .base import Backend, BackendUnavailable, ReadResult

POWERCAP = "sys/class/powercap"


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
        self._zones: List[dict] = []
        self._cpu_last = None

    def open(self) -> None:
        stat = self.root / "proc" / "stat"
        if not stat.exists():
            raise BackendUnavailable("no /proc/stat: the host backend needs Linux")
        self._cpu_last = _cpu_times(stat.read_text())
        self._zones = []
        base = self.root / POWERCAP
        if base.is_dir():
            for zone in sorted(base.iterdir()):
                if not zone.name.startswith("intel-rapl:") or not (zone / "energy_uj").exists():
                    continue
                try:
                    name = (zone / "name").read_text().strip()
                except OSError:
                    name = zone.name
                nested = zone.name.count(":") > 1
                if nested:
                    role = "dram" if name == "dram" else "subzone"
                else:
                    role = "platform" if name == "psys" else "package"
                try:
                    wrap = int((zone / "max_energy_range_uj").read_text())
                except (OSError, ValueError):
                    wrap = None
                self._zones.append({"path": zone, "zone": zone.name, "name": name, "role": role,
                                    "in_total": role in ("package", "dram"), "wrap_uj": wrap,
                                    "last_uj": None, "offset_uj": 0})

    def info(self) -> dict:
        """Versions, and what /sys/class/powercap holds, so a run without RAPL
        energy says why: nothing there (container runtimes hide
        /sys/devices/virtual/powercap from unprivileged containers), zones
        that cannot be read (energy_uj is often root-only), or no RAPL on this
        host."""
        base = self.root / POWERCAP
        if not base.is_dir():
            powercap = "absent"
        else:
            try:
                powercap = sorted(p.name for p in base.iterdir())[:20]
            except OSError as e:
                powercap = f"unreadable: {type(e).__name__}: {e}"
        readable = []
        for z in self._zones:
            try:
                int((z["path"] / "energy_uj").read_text())
                readable.append(z["zone"])
            except (OSError, ValueError):
                pass
        return {"kernel": " ".join(os.uname()[2:4]) if hasattr(os, "uname") else None,
                "rapl_zones": len(self._zones), "rapl_zones_readable": len(readable),
                "powercap": powercap, "uid": os.getuid() if hasattr(os, "getuid") else None}

    def devices(self) -> List[dict]:
        out = [{"index": 0, "name": "host", "kind": "host", "in_total": False}]
        for i, z in enumerate(self._zones, start=1):
            out.append({"index": i, "name": f"RAPL {z['name']}", "kind": "rapl",
                        "zone": z["zone"], "role": z["role"], "in_total": z["in_total"]})
        return out

    def metrics(self) -> List[Metric]:
        return [CATALOGUE[n] for n in ("energy_mj", "cpu_util_pct", "host_mem_used_bytes")]

    def metric_sources(self) -> Dict[str, str]:
        return {
            "energy_mj": "RAPL powercap energy_uj of the zone, kept monotonic across wraps: "
                         "the CPU's own estimate for a CPU package or its DRAM, not the node",
            "cpu_util_pct": "/proc/stat: share of all the host's CPU time not idle or in "
                            "iowait, since the previous read",
            "host_mem_used_bytes": "/proc/meminfo: MemTotal - MemAvailable, the whole host",
        }

    def read(self, device: int, names: Sequence[str]) -> ReadResult:
        values: Dict[str, object] = {}
        errors: Dict[str, str] = {}
        if device == 0:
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
                        errors[name] = "the host reports CPU energy per RAPL zone"
                except (OSError, ValueError, KeyError, IndexError) as e:
                    errors[name] = f"{type(e).__name__}: {e}"
            return values, errors

        zone = self._zones[device - 1]
        for name in names:
            if name != "energy_mj":
                errors[name] = "a RAPL zone reports energy only"
                continue
            try:
                raw = int((zone["path"] / "energy_uj").read_text())
            except (OSError, ValueError) as e:  # often root-only
                errors[name] = f"{type(e).__name__}: {e}"
                continue
            last = zone["last_uj"]
            if last is not None and raw < last and zone["wrap_uj"]:
                zone["offset_uj"] += zone["wrap_uj"]
            zone["last_uj"] = raw
            values[name] = (raw + zone["offset_uj"]) // 1000
        return values, errors
