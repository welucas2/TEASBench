"""Summarise a run's GPU (and host) metrics over its stages.

    python3 -m gpu_metrics.summary --samples gpu_samples.csv.gz [--samples host_samples.csv.gz] \\
        --stages stages.jsonl [--idle-baseline-stage idle_baseline \\
        [--loaded-baseline-stage loaded_baseline_before
         [--other-baseline-stage loaded_baseline_after]]] [--active-stage benchmark] \\
        [--timeline gpu_power_timeline.csv] [--source URL] [--node NAME] \\
        --out hardware_metrics_detailed.json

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

Devices are keyed by kind, not vendor library, so summaries from different
hardware read alike: GPUs are gpu0, gpu1, ... whatever their backend (which
each device records), and the host is host. One summary takes one GPU backend.
Totals per kind (totals.gpu) add the energy of every device that counts toward
them (a device whose description sets in_total false is left out); the
summary's top-level totals add up the stages.

With --idle-baseline-stage STAGE, each device's power in that stage (a pause
before the server starts, with nothing on the GPU) gives every stage its idle
energy: that power for the stage's duration. With --loaded-baseline-stage
STAGE too (a pause with the model loaded and the server waiting, just before
the benchmark), each device's power in that stage is its loaded power, which
splits the rest of the energy of that stage and every later one into loaded
energy (the loaded power above idle, for the stage's duration: the cost of
keeping the model loaded) and active energy (the rest: serving requests), so
idle + loaded + active = energy. Keeping a model loaded costs power with no
work done (on an H100, about 122 W loaded and waiting against 71 W with
nothing on it); without the split, that cost would read as work.

Each --other-baseline-stage STAGE (say, a second loaded pause after the
benchmark) is measured the same way and reported in baseline_power_w, but not
used: whether it matches the loaded baseline, and what to make of it if not,
is left to whoever reads the summary.

With --active-stage STAGE (the benchmark), that stage also gets its active
period: from the reading before the first one in which any GPU reported a
kernel running, to the last such reading. The time before and after it is
waiting (the client starting, say). Over the active period the summary gives
mean and peak power, how much of it the GPUs were busy, how much of it they
were held down by power or thermal limits, and mean activity.

Each device's configuration, health counters at the start and end of
sampling, and the processes seen using it are copied from the sampler's
metadata, with warnings for anything that changed or should not be there.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import stages as stages_mod
from .metrics import CATALOGUE, COUNTER, FLAGS
from .samples import load_samples, meta_path_for

SCHEMA = "teasbench.hardware_metrics_detailed.v1"  # was gpu_metrics_summary.v3
LOW_COVERAGE = 0.95
# A baseline stage's power is measured after this long into it, leaving out
# the stage before it (smeared across the boundary by up to a reading's
# spacing) and anything still settling: the tail of the benchmark, say.
BASELINE_SETTLE_S = 5.0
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
                 averaged: bool, poll_s: float, gaps: List[Tuple[float, float]], source: str,
                 call: Optional[str] = None):
        self.kind, self.unit, self.averaged = kind, unit, averaged
        # source: the samples file it came from; call: what the backend read it with.
        self.poll_s, self.gaps, self.source, self.call = poll_s, gaps, source, call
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


def warning(code: str, text: str, stage: Optional[str] = None,
            device: Optional[str] = None) -> dict:
    """One warning: a stable code to filter on, the stage and device it is
    about (if any), and a sentence for people."""
    return {"code": code, "stage": stage, "device": device, "text": text}


def kind_of(backend: str) -> str:
    """The kind of device a backend reports: the host, or GPUs."""
    return "host" if backend == "host" else "gpu"


def device_key(backend: str, index: int) -> str:
    kind = kind_of(backend)
    return "host" if kind == "host" and index == 0 else f"{kind}{index}"


def relative(path, base: Optional[Path]) -> str:
    """path relative to base if it lies inside it, as given otherwise."""
    if base is not None:
        try:
            return str(Path(path).resolve().relative_to(base.resolve()))
        except ValueError:
            pass
    return str(path)


def load_devices(paths: Sequence, base: Optional[Path] = None
                 ) -> Tuple[Dict[str, Device], List[dict], List[dict]]:
    """Every device's metric series from one or more samples files. A device
    may appear in several files (say, a fast energy-only sampler beside a slow
    one); each metric is taken from the file that polled it most often."""
    devices: Dict[str, Device] = {}
    backends: Dict[str, str] = {}  # kind -> the one backend providing it
    files, warnings = [], []
    for path in paths:
        path = Path(path)
        if not path.exists():
            meta_path = meta_path_for(path)
            if not meta_path.exists():
                raise ValueError(f"{path}: no such samples file, and no metadata beside it")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            # A sampler asked for .csv.gz writes plain CSV and compresses it
            # only when it stops; one killed without warning leaves the plain
            # file, which its metadata still names. Read that instead.
            plain = path.with_name(meta.get("samples_file") or path.name)
            if plain != path and plain.exists():
                path = plain
        fname = relative(path, base)
        if not path.exists():
            reasons = meta.get("error") or "; ".join(
                f"{a.get('backend')}: {a.get('error')}" for a in meta.get("backend_attempts") or [])
            warnings.append(warning("sampler_no_samples", f"{fname}: the sampler wrote no samples "
                                    f"(status {meta.get('status')!r}: {reasons})"))
            files.append({"path": fname, "backend": meta.get("backend"),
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
        files.append({"path": fname, "backend": backend, "status": meta.get("status"),
                      "error": meta.get("error"), "poll_s": poll_s,
                      "truncated": report["truncated"],
                      "stats": {k: stats.get(k) for k in ("ticks", "missed_ticks", "tick_s_mean",
                                                          "read_s", "gap_count")}})
        if report["truncated"]:
            warnings.append(warning("samples_truncated",
                                    f"{fname}: its last line was cut short and was skipped"))
        if meta.get("status") not in ("stopped", "running"):
            warnings.append(warning("sampler_failed",
                                    f"{fname}: the sampler ended with status {meta.get('status')!r}"
                                    + (f": {meta['error']}" if meta.get("error") else "")))
        elif meta.get("status") == "running":
            warnings.append(warning("sampler_unfinished",
                                    f"{fname}: the sampler never recorded its end (status "
                                    "'running'), so it was killed or is still running; its "
                                    "readings up to then are used"))
        elif meta.get("error"):
            warnings.append(warning("sampler_error", f"{fname}: {meta['error']}"))
        if backends.setdefault(kind_of(backend), backend) != backend:
            raise ValueError(f"{path}: {backend} samples beside {backends[kind_of(backend)]} "
                             "samples; one summary takes one GPU backend")
        calls = meta.get("metric_sources") or {}

        by_device: Dict[int, Dict[str, List[Tuple[float, float]]]] = {}
        for r in rows:
            cols = by_device.setdefault(r["gpu"], {})
            for name, v in r.items():
                if name not in ("t", "gpu") and v is not None:
                    cols.setdefault(name, []).append((r["t"], v))
        descriptions = {d.get("index"): d for d in meta.get("devices") or []}
        for index, cols in by_device.items():
            key = device_key(backend, index)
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
                                poll_s, gaps, fname, calls.get(name) if isinstance(calls, dict) else None)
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


def parse_source(url: Optional[str]) -> Optional[dict]:
    """The repository and commit of a GitHub archive URL (as the EIDF job
    fetches gpu_metrics from), with the URL itself."""
    if not url:
        return None
    m = re.match(r"^(https://github\.com/[^/]+/[^/]+)/archive/([0-9a-f]{7,40})\.tar\.gz$", url)
    return {"url": url, "repo": m.group(1), "commit": m.group(2)} if m else {"url": url}


SPLIT = ("idle_energy_j", "loaded_energy_j", "active_energy_j")
TIMELINE_STEP_S = 5.0


def timeline(devices: Dict[str, Device], stage_out: List[dict], step_s: float = TIMELINE_STEP_S):
    """GPU energy through the run, from the energy counter: each stage cut into
    equal intervals of about step_s, so no interval spans two stages and a
    stage's intervals add up to its energy. Returns (columns, rows, complete):
    per interval its start and end (Unix seconds), seconds since the first
    stage began, the stage, the energy and mean power of the GPUs counted in
    totals.gpu, and each GPU's own. complete is False if some interval has no
    energy for a counted GPU (readings missing, or the counter reset)."""
    gpus = sorted(k for k, d in devices.items()
                  if kind_of(d.backend) == "gpu" and "energy_mj" in d.series)
    counted = [k for k in gpus if devices[k].in_total]
    columns = ["t_start", "t_end", "elapsed_s", "stage", "gpu_energy_j", "gpu_power_w"]
    columns += [f"{k}_{f}" for k in gpus for f in ("energy_j", "power_w")]
    rows, complete = [], True
    if not stage_out:
        return columns, rows, complete
    t0 = stage_out[0]["start"]
    for s in stage_out:
        n = max(1, round(s["duration_s"] / step_s))
        edges = [s["start"] + s["duration_s"] * i / n for i in range(n)] + [s["end"]]
        for a, b in zip(edges, edges[1:]):
            row = {"t_start": a, "t_end": b, "elapsed_s": a - t0, "stage": s["name"]}
            total, whole = 0.0, bool(counted)
            for k in gpus:
                got = devices[k].series["energy_mj"].counter_delta(a, b)
                if isinstance(got, str):
                    whole = whole and k not in counted
                    continue
                energy = got[0] / 1000.0
                row[f"{k}_energy_j"], row[f"{k}_power_w"] = energy, energy / (b - a)
                if k in counted:
                    total += energy
            if whole:
                row["gpu_energy_j"], row["gpu_power_w"] = total, total / (b - a)
            complete = complete and (whole or not counted)
            rows.append(row)
    return columns, rows, complete


ACTIVITY = {"gpu_util": "util_gpu_pct", "sm_active": "sm_active_pct",
            "dram_bandwidth": "dram_bw_pct", "tensor_cores": "tensor_active_pct"}


def active_period(devices: Dict[str, Device], stage: dict, counted: List[str]) -> Optional[dict]:
    """The part of a stage in which the GPUs were working: from the reading
    before the first in which any GPU reported a kernel running (utilisation
    is an average over the time before each reading) to the last such reading.
    None if no GPU reports utilisation, or none was busy. Over that period:
    the counted GPUs' energy and mean power, their highest power over any one
    second, the share of it they were busy and held down by power or thermal
    limits, and their mean activity (each averaged over the GPUs)."""
    gpus = [k for k, d in sorted(devices.items())
            if kind_of(d.backend) == "gpu" and "util_gpu_pct" in d.series]
    starts, ends = [], []
    for k in gpus:
        pts = devices[k].series["util_gpu_pct"].points
        busy = [i for i, (t, v) in enumerate(pts) if stage["start"] < t <= stage["end"] and v > 0]
        if busy:
            before = pts[busy[0] - 1][0] if busy[0] > 0 else stage["start"]
            starts.append(max(stage["start"], before))
            ends.append(min(stage["end"], pts[busy[-1]][0]))
    if not starts:
        return None
    a, b = min(starts), max(ends)
    if b <= a:
        return None

    def energy(x, y):
        total = 0.0
        for k in counted:
            ser = devices[k].series.get("energy_mj")
            got = ser.counter_delta(x, y) if ser is not None else "no energy readings"
            if isinstance(got, str):
                return None
            total += got[0] / 1000.0
        return total

    def mean_over_gpus(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    out = {"start": a, "end": b, "duration_s": b - a}
    e = energy(a, b) if counted else None
    out["energy_j"] = e
    out["mean_power_w"] = e / (b - a) if e is not None else None
    n = max(1, round(b - a))
    edges = [a + (b - a) * i / n for i in range(n)] + [b]
    powers = [energy(x, y) for x, y in zip(edges, edges[1:])]
    out["peak_1s_power_w"] = (max(p / ((b - a) / n) for p in powers)
                              if powers and None not in powers else None)

    def busy_share(k):
        segs = devices[k].series["util_gpu_pct"].segments(a, b)
        covered = sum(y - x for x, y, _ in segs)
        return sum(y - x for x, y, v in segs if v > 0) / covered if covered > 0 else None

    def capped_share(k, name):
        ser = devices[k].series.get(name)
        got = ser.counter_delta(a, b) if ser is not None else "not read"
        return None if isinstance(got, str) else got[0] / 1e9 / (b - a)

    def activity(k, name):
        ser = devices[k].series.get(name)
        stats = ser.gauge_stats(a, b) if ser is not None else None
        return stats["mean"] if stats else None

    out["gpu_busy_share"] = mean_over_gpus(busy_share(k) for k in gpus)
    out["power_capped_share"] = mean_over_gpus(capped_share(k, "violation_power_ns") for k in gpus)
    out["thermal_capped_share"] = mean_over_gpus(capped_share(k, "violation_thermal_ns") for k in gpus)
    out["mean_activity_pct"] = {label: mean_over_gpus(activity(k, name) for k in gpus)
                                for label, name in ACTIVITY.items()}
    return out


def write_timeline(path, columns: List[str], rows: List[dict]) -> None:
    def cell(name, v):
        if v is None:
            return ""
        if isinstance(v, float):
            return f"{v:.3f}" if name in ("t_start", "t_end", "elapsed_s") or name.endswith("_energy_j") \
                else f"{v:.2f}"
        return str(v)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([cell(c, r.get(c)) for c in columns])


def summarise(samples_paths: Sequence, stages_path, idle_baseline_stage: Optional[str] = None,
              loaded_baseline_stage: Optional[str] = None, source: Optional[str] = None,
              node: Optional[str] = None, base_dir=None, timeline_path=None,
              timeline_step_s: float = TIMELINE_STEP_S, active_stage: Optional[str] = None,
              baseline_settle_s: float = BASELINE_SETTLE_S,
              other_baseline_stages: Sequence[str] = ()) -> dict:
    """The summary (schema v2). base_dir, if given (the run directory), makes
    the file paths in it relative to that directory. timeline_path, if given,
    is where to write the energy timeline (timeline())."""
    base = Path(base_dir) if base_dir is not None else None
    devices, files, warnings = load_devices(samples_paths, base)
    if not devices:
        raise ValueError("no device readings in the samples")
    if loaded_baseline_stage is not None and idle_baseline_stage is None:
        raise ValueError("a loaded baseline stage needs an idle baseline stage too")
    spans = stages_mod.load(stages_path)
    if not spans:
        raise ValueError(f"{stages_path}: no stages")
    last_reading = max(s.times[-1] for d in devices.values() for s in d.series.values() if s.points)

    stage_out = []
    for name, start, end in spans:
        if end is None:
            end = last_reading
            warnings.append(warning("no_end_mark", f"stage {name!r} has no end mark; it runs "
                                    "to the last reading", stage=name))
        if end <= start:
            warnings.append(warning("empty_stage", f"stage {name!r} is empty and was skipped",
                                    stage=name))
            continue
        entry = {"name": name, "start": start, "end": end, "duration_s": end - start,
                 "devices": {}, "totals": {}}
        for key, dev in sorted(devices.items()):
            d = summarise_device(dev, start, end)
            entry["devices"][key] = d
            for metric, m in d["metrics"].items():
                if m.get("may_have_missed_wraps"):
                    warnings.append(warning(
                        "may_have_missed_wraps", f"stage {name!r}: {key} {metric} moved half its "
                        "32-bit range or more between readings, so wraps may have been missed and "
                        "its change understated; read more often to be sure", stage=name, device=key))
            if d["coverage"] < LOW_COVERAGE:
                warnings.append(warning("low_coverage", f"stage {name!r}: {key} readings cover only "
                                        f"{100 * d['coverage']:.0f}% of it", stage=name, device=key))
            if "energy_j" in d and dev.in_total:
                tot = entry["totals"].setdefault(kind_of(dev.backend), {
                    "backend": dev.backend, "energy_j": 0.0, "energy_j_bounds": [0.0, 0.0],
                    "devices": []})
                tot["energy_j"] += d["energy_j"]
                tot["energy_j_bounds"][0] += d["energy_j_bounds"][0]
                tot["energy_j_bounds"][1] += d["energy_j_bounds"][1]
                tot["devices"].append(key)
        for tot in entry["totals"].values():
            tot["power_w"] = tot["energy_j"] / entry["duration_s"]
        stage_out.append(entry)

    baseline_power: Dict[str, dict] = {}

    def power_in(stage_name):
        """A baseline stage's power per device, from the energy counter, over
        the stage less its first baseline_settle_s (so the stage before it,
        smeared across the boundary by the readings' spacing, and anything
        still winding down, are left out), or over all of it if it is too
        short to spare that. Recorded in baseline_power."""
        found = [s for s in stage_out if s["name"] == stage_name]
        if not found:
            return None, None
        st = found[0]
        start = st["start"] + baseline_settle_s if st["duration_s"] > 2 * baseline_settle_s \
            else st["start"]
        powers = {}
        for key, d in st["devices"].items():
            ser = devices[key].series.get("energy_mj")
            got = ser.counter_delta(start, st["end"]) if ser is not None and "energy_j" in d else None
            if got is not None and not isinstance(got, str):
                powers[key] = got[0] / 1000.0 / (st["end"] - start)
        entry = dict(sorted(powers.items()))
        for kind, tot in st["totals"].items():
            if all(k in powers for k in tot["devices"]):
                entry[kind] = sum(powers[k] for k in tot["devices"])
        entry["settled_from_s"] = start - st["start"]
        baseline_power[stage_name] = entry
        return st, powers

    idle = loaded = {}
    if idle_baseline_stage is not None:
        found, idle = power_in(idle_baseline_stage)
        if found is None:
            raise ValueError(f"no stage named {idle_baseline_stage!r} for the idle baseline")
        for s in stage_out:
            for key, d in s["devices"].items():
                if key in idle and "energy_j" in d:
                    d["idle_energy_j"] = idle[key] * s["duration_s"]
            for tot in s["totals"].values():
                tot["idle_energy_j"] = sum(idle.get(k, 0.0) for k in tot["devices"]) * s["duration_s"]
    # Loaded power: each device's power in the loaded baseline stage, applied
    # from that stage on.
    loaded_found = None
    if loaded_baseline_stage is not None:
        loaded_found, loaded = power_in(loaded_baseline_stage)
        if loaded_found is None:
            # Not fatal: the stage is only marked once the server is up.
            loaded = {}
            warnings.append(warning("no_loaded_baseline_stage", f"no stage named "
                                    f"{loaded_baseline_stage!r} for the loaded baseline, so no "
                                    "loaded and active energy", stage=loaded_baseline_stage))
    if loaded_found is not None:
        for s in stage_out:
            if s["start"] < loaded_found["start"]:
                continue  # before the server was loaded and waiting
            for key, d in s["devices"].items():
                if key in loaded and key in idle and "energy_j" in d:
                    d["loaded_energy_j"] = (loaded[key] - idle[key]) * s["duration_s"]
                    d["active_energy_j"] = d["energy_j"] - loaded[key] * s["duration_s"]
            for tot in s["totals"].values():
                keys = [k for k in tot["devices"] if k in loaded and k in idle]
                if len(keys) != len(tot["devices"]):
                    continue
                tot["loaded_energy_j"] = sum(loaded[k] - idle[k] for k in keys) * s["duration_s"]
                tot["active_energy_j"] = (tot["energy_j"]
                                          - sum(loaded[k] for k in keys) * s["duration_s"])
    # Other baselines: measured and reported, not used.
    others = []
    for name in other_baseline_stages or ():
        found, _ = power_in(name)
        if found is None:
            warnings.append(warning("no_other_baseline_stage", f"no stage named {name!r} for "
                                    "another baseline", stage=name))
        else:
            others.append(name)

    # The whole job: each kind's totals added up over the stages. Loaded and
    # active energy only exist from the loaded baseline on, so theirs add up those.
    job: Dict[str, dict] = {}
    for s in stage_out:
        for kind, tot in s["totals"].items():
            j = job.setdefault(kind, {"backend": tot["backend"], "duration_s": 0.0, "energy_j": 0.0,
                                      "energy_j_bounds": [0.0, 0.0], "devices": []})
            j["duration_s"] += s["duration_s"]
            j["energy_j"] += tot["energy_j"]
            j["energy_j_bounds"] = [a + b for a, b in zip(j["energy_j_bounds"], tot["energy_j_bounds"])]
            j["devices"] = sorted(set(j["devices"]) | set(tot["devices"]))
            for field in SPLIT:
                if field in tot:
                    j[field] = j.get(field, 0.0) + tot[field]
    for j in job.values():
        j["power_w"] = j["energy_j"] / j["duration_s"] if j["duration_s"] else None

    device_out = {}
    for key, dev in sorted(devices.items()):
        device_out[key] = {"backend": dev.backend, "description": dev.description,
                           "in_total": dev.in_total,
                           "metric_files": {n: s.source for n, s in sorted(dev.series.items())},
                           "metric_sources": {n: s.call for n, s in sorted(dev.series.items()) if s.call},
                           **dev.metadata}
        health = dev.metadata.get("health") or {}
        if health.get("changes"):
            warnings.append(warning("health_changed", f"{key}: health counters changed during the "
                                    f"run: {health['changes']}", device=key))
        procs = dev.metadata.get("processes") or {}
        if procs.get("at_start"):
            warnings.append(warning("processes_at_start", f"{key}: {len(procs['at_start'])} "
                                    "process(es) were already using it when sampling began",
                                    device=key))

    if active_stage is not None:
        found = [s for s in stage_out if s["name"] == active_stage]
        if not found:
            warnings.append(warning("no_active_stage", f"no stage named {active_stage!r} to find "
                                    "the active period in"))
        else:
            counted = (found[0]["totals"].get("gpu") or {}).get("devices", [])
            period = active_period(devices, found[0], counted)
            found[0]["active_period"] = period
            if period is None:
                warnings.append(warning("no_active_period", f"stage {active_stage!r}: no GPU "
                                        "reported a kernel running, so it has no active period",
                                        stage=active_stage))

    timeline_out = None
    if timeline_path is not None:
        columns, rows, complete = timeline(devices, stage_out, timeline_step_s)
        write_timeline(timeline_path, columns, rows)
        timeline_out = {"file": relative(timeline_path, base), "step_s": timeline_step_s,
                        "rows": len(rows), "columns": columns}
        if not complete:
            warnings.append(warning("timeline_gaps", "some intervals of the energy timeline have "
                                    "no GPU energy (readings missing, or the counter reset)"))

    return {"schema": SCHEMA, "source": parse_source(source), "node": node or None,
            "inputs": {"samples": files, "stages": relative(stages_path, base)},
            "idle_baseline_stage": idle_baseline_stage,
            "loaded_baseline_stage": loaded_baseline_stage if loaded_found else None,
            "other_baseline_stages": others,
            "baseline_settle_s": baseline_settle_s, "baseline_power_w": baseline_power,
            "totals": job, "timeline": timeline_out, "stages": stage_out, "devices": device_out,
            "warnings": warnings}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m gpu_metrics.summary",
                                     description="Summarise GPU metrics over a run's stages.")
    parser.add_argument("--samples", required=True, action="append",
                        help="samples file (repeat for several samplers)")
    parser.add_argument("--stages", required=True, help="marks file from gpu_metrics.stages")
    parser.add_argument("--idle-baseline-stage",
                        help="stage whose mean power is each device's idle power, giving every "
                             "stage its idle energy")
    parser.add_argument("--loaded-baseline-stage",
                        help="stage with the model loaded and the server waiting, before the "
                             "benchmark: its power splits it and later stages into idle, loaded "
                             "and active energy (needs --idle-baseline-stage)")
    parser.add_argument("--other-baseline-stage", action="append", default=[],
                        help="a further baseline stage (say, loaded again after the benchmark) "
                             "whose power is reported in baseline_power_w but not used; repeatable")
    parser.add_argument("--source", help="where the gpu_metrics code came from (the job's "
                                          "GitHub archive URL), recorded in the summary")
    parser.add_argument("--node", help="the machine the run was on, recorded in the summary")
    parser.add_argument("--active-stage", help="stage to find the active period in (the benchmark)")
    parser.add_argument("--baseline-settle", type=float, default=BASELINE_SETTLE_S,
                        help="seconds at the start of each baseline stage left out of its power "
                             f"(default {BASELINE_SETTLE_S:g}; all of it if the stage is under twice this)")
    parser.add_argument("--timeline", help="also write the energy timeline (CSV) here")
    parser.add_argument("--timeline-step", type=float, default=TIMELINE_STEP_S,
                        help=f"its interval in seconds, about (default {TIMELINE_STEP_S:g})")
    parser.add_argument("--out", required=True, help="summary.json to write")
    args = parser.parse_args(argv)
    if not args.timeline_step > 0:
        parser.error("--timeline-step must be above zero")
    try:
        result = summarise(args.samples, args.stages, args.idle_baseline_stage,
                           args.loaded_baseline_stage,
                           args.source, args.node, base_dir=Path(args.out).parent,
                           timeline_path=args.timeline, timeline_step_s=args.timeline_step,
                           active_stage=args.active_stage, baseline_settle_s=args.baseline_settle,
                           other_baseline_stages=args.other_baseline_stage)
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
        print(f"[gpu_metrics.summary] warning ({w['code']}): {w['text']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
