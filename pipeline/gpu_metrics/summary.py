"""Summarise a run's GPU (and host) metrics over its stages.

    python3 -m gpu_metrics.summary --samples gpu_metrics.csv.gz [--samples host.csv.gz] \\
        --stages stages.jsonl [--baseline idle [--loaded-baseline ready]] --out summary.json

For every stage (gpu_metrics.stages) and every device in the samples:

- Energy, from the energy counter: the counter's value at each end of the
  stage is interpolated between the readings either side, and the stage's
  energy is the difference. Because the counter only changes when read, the
  readings either side also bound it, and those bounds are reported with it.
  Mean power is energy over duration.
- Other counters (bytes moved, time held down by power or thermal limits):
  the change over the stage and its rate; for a counter of nanoseconds, the
  share of the stage it covers.
- Gauges (clocks, temperatures, utilisation, activity): the time-weighted
  mean, minimum and maximum. A reading holds until the next one; a reading
  that is an average over the time before it (utilisation, GPM activity, CPU
  load, NVIDIA's 1 s power) is taken to describe the poll interval before
  it, not after.
- Bit flags (why clocks were held down): the share of the stage each bit was
  set.
- Coverage: the share of the stage the samples cover, less any stretch the
  sampler recorded as not polled.

Totals per backend add the energy of every device that counts toward it (GPUs;
for the host, CPU packages and memory, not zones nested inside them). With
--baseline STAGE, each device's mean power in that stage (say, idle before the
server starts) splits every stage's energy into static (that power for the
stage's duration) and dynamic (the rest). With --loaded-baseline STAGE too,
each device's mean power in that stage (say, the server loaded and waiting
before the benchmark) splits the dynamic energy of that stage and every later
one further: held (the loaded server's power above the baseline, for the
stage's duration) and active (the rest, the energy of the work itself), so
static + held + active = energy. Holding a model costs power with no work done
(on an H100, about 130 W loaded and waiting against 77 W with nothing on it),
and without this split that cost reads as dynamic energy.

Each device's configuration, health counters at the start and end of
sampling, and the processes seen using it are copied from the sampler's
metadata, with warnings for anything that changed or should not be there.
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import stages as stages_mod
from .metrics import CATALOGUE, COUNTER, FLAGS
from .samples import load_samples, meta_path_for

SCHEMA = "teasbench.gpu_metrics_summary.v1"
LOW_COVERAGE = 0.95
# NVIDIA clock event reason bits (nvmlClocksEventReason*), for readable output.
NVML_CLOCK_REASONS = {
    0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap",
    0x8: "hw_slowdown", 0x10: "sync_boost", 0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown", 0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}


class Series:
    """One metric on one device: readings (t, value), sorted by time."""

    def __init__(self, points: List[Tuple[float, float]], kind: str, unit: str,
                 averaged: bool, poll_s: float, gaps: List[Tuple[float, float]], source: str):
        self.kind, self.unit, self.averaged = kind, unit, averaged
        self.poll_s, self.gaps, self.source = poll_s, gaps, source
        self.wraps: List[float] = []
        self.resets: List[float] = []
        # Times of readings that moved by half a 32-bit range or more since the
        # one before: near enough to a wrap per reading that one may have been
        # missed.
        self.wrap_risks: List[float] = []
        if kind == COUNTER:
            points = self._unwrap(points)
        self.points = points
        self.times = [t for t, _ in points]

    def _unwrap(self, points):
        """Undo counter wraps. Some counters are kept in 32 bits even when the
        library returns 64 (NVML's PCIe byte counters do, on A100 with driver
        570), so a drop from the top half of a 32- or 64-bit range back toward
        zero is a wrap, and the readings after it are carried on from where it
        left off. Any other drop is a reset (a driver reload), recorded so a
        stage spanning it is not given a change. A counter that wraps more than
        once between readings cannot be recovered; only readings often enough
        prevent that."""
        out, offset, prev = [], 0, None
        for t, v in points:
            if prev is not None and v < prev:
                width = next((w for w in (2**32, 2**64) if w // 2 <= prev < w), None)
                if width is not None:
                    offset += width
                    self.wraps.append(t)
                else:
                    self.resets.append(t)
            prev = v
            if out and v + offset - out[-1][1] >= 2**31 and max(v, out[-1][1] - offset) < 2**32:
                self.wrap_risks.append(t)
            out.append((t, v + offset))
        return out

    # -- counters ---------------------------------------------------------------

    def counter_at(self, t: float) -> Optional[Tuple[float, float, float]]:
        """(interpolated, lower bound, upper bound) of the counter at t, or
        None if t is outside the readings."""
        i = bisect.bisect_right(self.times, t) - 1
        if i < 0 or i >= len(self.points) - 1:
            if i == len(self.points) - 1 and self.times[i] == t:
                v = self.points[i][1]
                return v, v, v
            return None
        (ta, va), (tb, vb) = self.points[i], self.points[i + 1]
        est = va + (vb - va) * (t - ta) / (tb - ta) if tb > ta else vb
        return est, va, vb

    def counter_delta(self, start: float, end: float):
        """(delta, (low, high)) over [start, end], or a reason it can't be had."""
        a, b = self.counter_at(start), self.counter_at(end)
        if a is None or b is None:
            return "the readings do not cover the stage"
        lo = self.times[max(0, bisect.bisect_left(self.times, start) - 1)]
        hi = self.times[min(len(self.times) - 1, bisect.bisect_right(self.times, end))]
        if any(lo < t <= hi for t in self.resets):
            return "the counter went backwards during the stage (a driver reload?)"
        return b[0] - a[0], (b[1] - a[2], b[2] - a[1])

    def wraps_in(self, start: float, end: float) -> int:
        return sum(1 for t in self.wraps if start < t <= end)

    # -- gauges and flags ------------------------------------------------------------

    def segments(self, start: float, end: float):
        """(from, to, value) pieces of [start, end] that readings describe. A
        reading holds until the next; an averaged one is moved back one poll
        interval, since it describes the interval before it."""
        shift = self.poll_s if self.averaged else 0.0
        out = []
        for i, (t, v) in enumerate(self.points):
            a = t - shift
            b = (self.points[i + 1][0] - shift) if i + 1 < len(self.points) else t
            lo, hi = max(a, start), min(b, end)
            if hi > lo:
                out.append((lo, hi, v))
        return out

    def gauge_stats(self, start: float, end: float) -> Optional[dict]:
        segs = self.segments(start, end)
        covered = sum(b - a for a, b, _ in segs)
        if covered <= 0:
            return None
        values = [v for _, _, v in segs]
        return {"mean": sum((b - a) * v for a, b, v in segs) / covered,
                "min": min(values), "max": max(values)}

    def flag_shares(self, start: float, end: float, names: Dict[int, str]) -> Optional[dict]:
        segs = self.segments(start, end)
        covered = sum(b - a for a, b, _ in segs)
        if covered <= 0:
            return None
        shares: Dict[int, float] = {}
        for a, b, v in segs:
            v = int(v)
            bit = 1
            while bit <= v:
                if v & bit:
                    shares[bit] = shares.get(bit, 0.0) + (b - a) / covered
                bit <<= 1
        return {names.get(bit, f"{bit:#x}"): round(share, 6) for bit, share in sorted(shares.items())}

    def coverage(self, start: float, end: float) -> float:
        if end <= start or not self.points:
            return 0.0
        a, b = max(start, self.times[0]), min(end, self.times[-1])
        covered = max(0.0, b - a)
        for ga, gb in self.gaps:
            covered -= max(0.0, min(gb, b) - max(ga, a))
        return max(0.0, covered) / (end - start)


class Device:
    def __init__(self, key: str, backend: str, index: int, description: dict, in_total: bool):
        self.key, self.backend, self.index = key, backend, index
        self.description = description
        self.in_total = in_total
        self.series: Dict[str, Series] = {}
        self.metadata: dict = {}


def load_devices(paths: Sequence) -> Tuple[Dict[str, Device], List[dict], List[str]]:
    """Every device's metric series from one or more samples files. A device
    may appear in several files (say, a fast energy-only sampler beside a slow
    one); each metric is taken from the file that polled it most often."""
    devices: Dict[str, Device] = {}
    files, warnings = [], []
    for path in paths:
        if not Path(path).exists():
            meta_path = meta_path_for(path)
            if not meta_path.exists():
                raise ValueError(f"{path}: no such samples file, and no metadata beside it")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            reasons = meta.get("error") or "; ".join(
                f"{a.get('backend')}: {a.get('error')}" for a in meta.get("backend_attempts") or [])
            warnings.append(f"{path}: the sampler wrote no samples (status "
                            f"{meta.get('status')!r}: {reasons})")
            files.append({"path": str(path), "backend": meta.get("backend"),
                          "status": meta.get("status"), "error": reasons})
            continue
        report: dict = {}
        meta, rows = load_samples(path, report=report)
        if meta is None:
            raise ValueError(f"{path}: no metadata beside it (<stem>.meta.json)")
        backend = meta.get("backend") or "unknown"
        settings, stats = meta.get("settings") or {}, meta.get("stats") or {}
        poll_s = max(settings.get("interval_s") or 0.0, stats.get("tick_s_mean") or 0.0)
        gaps = [tuple(g) for g in stats.get("gaps") or []]
        metrics = {m["name"]: m for m in meta.get("metrics") or []}
        files.append({"path": str(path), "backend": backend, "status": meta.get("status"),
                      "error": meta.get("error"), "poll_s": poll_s,
                      "truncated": report["truncated"],
                      "stats": {k: stats.get(k) for k in ("ticks", "missed_ticks", "tick_s_mean",
                                                          "read_s", "gap_count")}})
        if report["truncated"]:
            warnings.append(f"{path}: its last line was cut short and was skipped")
        if meta.get("status") not in ("stopped", "running"):
            warnings.append(f"{path}: the sampler ended with status {meta.get('status')!r}"
                            + (f": {meta['error']}" if meta.get("error") else ""))
        elif meta.get("error"):
            warnings.append(f"{path}: {meta['error']}")

        by_device: Dict[int, Dict[str, List[Tuple[float, float]]]] = {}
        for r in rows:
            cols = by_device.setdefault(r["gpu"], {})
            for name, v in r.items():
                if name not in ("t", "gpu") and v is not None:
                    cols.setdefault(name, []).append((r["t"], v))
        descriptions = {d.get("index"): d for d in meta.get("devices") or []}
        for index, cols in by_device.items():
            key = f"{backend}{index}"
            desc = descriptions.get(index, {"index": index})
            dev = devices.get(key) or Device(key, backend, index, desc, desc.get("in_total", True))
            devices[key] = dev
            for section in ("health", "processes"):
                part = (meta.get(section) or {}).get(str(index))
                if part is not None:
                    dev.metadata[section] = part
            for name, points in cols.items():
                m = metrics.get(name) or (CATALOGUE[name].as_dict() if name in CATALOGUE else
                                          {"kind": "gauge", "unit": "", "averaged": False})
                series = Series(sorted(points), m["kind"], m["unit"], bool(m.get("averaged")),
                                poll_s, gaps, str(path))
                old = dev.series.get(name)
                if old is None or (series.poll_s, -len(points)) < (old.poll_s, -len(old.points)):
                    dev.series[name] = series
    return devices, files, warnings


def summarise_device(dev: Device, start: float, end: float) -> dict:
    out: dict = {"metrics": {}}
    names = NVML_CLOCK_REASONS if dev.backend == "nvml" else {}
    coverages = []
    for name, series in sorted(dev.series.items()):
        coverages.append(series.coverage(start, end))
        if series.kind == COUNTER:
            got = series.counter_delta(start, end)
            if isinstance(got, str):
                out["metrics"][name] = {"unavailable": got}
                continue
            delta, (lo, hi) = got
            entry = {"delta": delta, "delta_bounds": [lo, hi], "rate_per_s": delta / (end - start)}
            if series.wraps_in(start - series.poll_s, end + series.poll_s):
                entry["wraps"] = series.wraps_in(start - series.poll_s, end + series.poll_s)
            if any(start - series.poll_s < t <= end + series.poll_s for t in series.wrap_risks):
                entry["may_have_missed_wraps"] = True
            if series.unit == "ns":
                entry["share_of_time"] = delta / 1e9 / (end - start)
            if name == "energy_mj":
                out["energy_j"] = delta / 1000.0
                out["energy_j_bounds"] = [lo / 1000.0, hi / 1000.0]
                out["power_w"] = delta / 1000.0 / (end - start)
            out["metrics"][name] = entry
        elif series.kind == FLAGS:
            shares = series.flag_shares(start, end, names)
            out["metrics"][name] = {"share_of_time_set": shares} if shares is not None else \
                {"unavailable": "no readings in the stage"}
        else:
            stats = series.gauge_stats(start, end)
            out["metrics"][name] = stats if stats is not None else \
                {"unavailable": "no readings in the stage"}
    out["coverage"] = min(coverages) if coverages else 0.0
    return out


def summarise(samples_paths: Sequence, stages_path, baseline: Optional[str] = None,
              loaded_baseline: Optional[str] = None) -> dict:
    devices, files, warnings = load_devices(samples_paths)
    if not devices:
        raise ValueError("no device readings in the samples")
    spans = stages_mod.load(stages_path)
    if not spans:
        raise ValueError(f"{stages_path}: no stages")
    last_reading = max(s.times[-1] for d in devices.values() for s in d.series.values() if s.points)

    stage_out = []
    for name, start, end in spans:
        if end is None:
            end = last_reading
            warnings.append(f"stage {name!r} has no end mark; it runs to the last reading")
        if end <= start:
            warnings.append(f"stage {name!r} is empty and was skipped")
            continue
        entry = {"name": name, "start": start, "end": end, "duration_s": end - start,
                 "devices": {}, "totals": {}}
        for key, dev in sorted(devices.items()):
            d = summarise_device(dev, start, end)
            entry["devices"][key] = d
            for metric, m in d["metrics"].items():
                if m.get("may_have_missed_wraps"):
                    warnings.append(f"stage {name!r}: {key} {metric} moved half its 32-bit range "
                                    "or more between readings, so wraps may have been missed and "
                                    "its change understated; read more often to be sure")
            if d["coverage"] < LOW_COVERAGE:
                warnings.append(f"stage {name!r}: {key} readings cover only "
                                f"{100 * d['coverage']:.0f}% of it")
            if "energy_j" in d and dev.in_total:
                tot = entry["totals"].setdefault(dev.backend, {"energy_j": 0.0,
                                                               "energy_j_bounds": [0.0, 0.0],
                                                               "devices": []})
                tot["energy_j"] += d["energy_j"]
                tot["energy_j_bounds"][0] += d["energy_j_bounds"][0]
                tot["energy_j_bounds"][1] += d["energy_j_bounds"][1]
                tot["devices"].append(key)
        for tot in entry["totals"].values():
            tot["power_w"] = tot["energy_j"] / entry["duration_s"]
        stage_out.append(entry)

    if baseline is not None:
        base = [s for s in stage_out if s["name"] == baseline]
        if not base:
            raise ValueError(f"no stage named {baseline!r} for the baseline")
        idle = {k: d["power_w"] for k, d in base[0]["devices"].items() if "power_w" in d}
        for s in stage_out:
            for key, d in s["devices"].items():
                if key in idle and "energy_j" in d:
                    d["static_energy_j"] = idle[key] * s["duration_s"]
                    d["dynamic_energy_j"] = d["energy_j"] - d["static_energy_j"]
            for backend, tot in s["totals"].items():
                static = sum(idle.get(k, 0.0) for k in tot["devices"]) * s["duration_s"]
                tot["static_energy_j"] = static
                tot["dynamic_energy_j"] = tot["energy_j"] - static

    if loaded_baseline is not None:
        loaded_stage = [s for s in stage_out if s["name"] == loaded_baseline]
        if baseline is None:
            raise ValueError("a loaded baseline needs a baseline too")
        if not loaded_stage:
            # Not fatal: the stage is only marked once the server is up.
            warnings.append(f"no stage named {loaded_baseline!r} for the loaded baseline, "
                            "so no held and active energy")
        else:
            loaded = {k: d["power_w"] for k, d in loaded_stage[0]["devices"].items()
                      if "power_w" in d}
            for s in stage_out:
                if s["start"] < loaded_stage[0]["start"]:
                    continue  # before the server was loaded and waiting
                for key, d in s["devices"].items():
                    if key in loaded and key in idle and "energy_j" in d:
                        d["held_energy_j"] = (loaded[key] - idle[key]) * s["duration_s"]
                        d["active_energy_j"] = d["energy_j"] - loaded[key] * s["duration_s"]
                for backend, tot in s["totals"].items():
                    keys = [k for k in tot["devices"] if k in loaded and k in idle]
                    if len(keys) != len(tot["devices"]):
                        continue
                    tot["held_energy_j"] = sum(loaded[k] - idle[k] for k in keys) * s["duration_s"]
                    tot["active_energy_j"] = (tot["energy_j"]
                                              - sum(loaded[k] for k in keys) * s["duration_s"])

    device_out = {}
    for key, dev in sorted(devices.items()):
        device_out[key] = {"backend": dev.backend, "description": dev.description,
                           "in_total": dev.in_total,
                           "metric_sources": {n: s.source for n, s in dev.series.items()},
                           **dev.metadata}
        health = dev.metadata.get("health") or {}
        if health.get("changes"):
            warnings.append(f"{key}: health counters changed during the run: {health['changes']}")
        procs = dev.metadata.get("processes") or {}
        if procs.get("at_start"):
            warnings.append(f"{key}: {len(procs['at_start'])} process(es) were already using it "
                            "when sampling began")

    return {"schema": SCHEMA, "inputs": {"samples": files, "stages": str(stages_path)},
            "baseline": baseline, "loaded_baseline": loaded_baseline, "stages": stage_out, "devices": device_out,
            "warnings": warnings}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m gpu_metrics.summary",
                                     description="Summarise GPU metrics over a run's stages.")
    parser.add_argument("--samples", required=True, action="append",
                        help="samples file (repeat for several samplers)")
    parser.add_argument("--stages", required=True, help="marks file from gpu_metrics.stages")
    parser.add_argument("--baseline", help="stage whose mean power is each device's static power")
    parser.add_argument("--loaded-baseline",
                        help="stage whose mean power is each device's power with the server "
                             "loaded and waiting; splits later stages' dynamic energy into "
                             "held and active (needs --baseline)")
    parser.add_argument("--out", required=True, help="summary.json to write")
    args = parser.parse_args(argv)
    try:
        result = summarise(args.samples, args.stages, args.baseline, args.loaded_baseline)
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    except Exception as e:
        print(f"[gpu_metrics.summary] {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    for s in result["stages"]:
        parts = [f"{b} {t['energy_j']:.0f} J ({t['power_w']:.0f} W"
                 + (f", {t['active_energy_j']:.0f} J active" if "active_energy_j" in t else "")
                 + ")" for b, t in s["totals"].items()]
        print(f"[gpu_metrics.summary] {s['name']}: {s['duration_s']:.1f} s; "
              + (", ".join(parts) or "no energy"), file=sys.stderr)
    for w in result["warnings"]:
        print(f"[gpu_metrics.summary] warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
