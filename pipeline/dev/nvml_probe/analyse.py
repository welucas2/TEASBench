#!/usr/bin/env python3
"""Summarise a probe.py output directory into report.json and report.txt.

    python3 analyse.py DIR

Standard library only (plus gpu_metrics, to read the samples files), so it
runs in the job's container and on a laptop alike.
"""

import bisect
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _root in (HERE, HERE.parents[1]):
    if (_root / "gpu_metrics").is_dir():
        sys.path.insert(0, str(_root))
        break

from gpu_metrics.samples import load_samples  # noqa: E402

SAMPLER_PHASES = ("idle_fast", "load_fast", "load_slow", "square_fast")
LAG_STEP_S = 0.005
# The load is periodic, so a lag is only identifiable modulo the period: the
# search covers one period, from slightly negative (a sanity check) upwards.
LAG_SEARCH_FROM_S = -0.1


def _pct(values, q):
    v = sorted(values)
    return v[int(q * (len(v) - 1))] if v else None


def _spread(values, scale=1.0, digits=2):
    if not values:
        return None
    v = [x * scale for x in values]
    return {"n": len(v), "median": round(statistics.median(v), digits),
            "p10": round(_pct(v, 0.1), digits), "p90": round(_pct(v, 0.9), digits),
            "min": round(min(v), digits), "max": round(max(v), digits)}


def change_points(rows, gpu, metric):
    """(t, value) at the first row of each new value of metric on gpu."""
    points, last = [], None
    for r in rows:
        if r["gpu"] != gpu or r.get(metric) is None:
            continue
        if r[metric] != last:
            points.append((r["t"], r[metric]))
            last = r[metric]
    return points


def step_series(points):
    """Counter change points -> [(t_from, t_to, watts)]: the energy reported at
    each update, spread over the interval since the previous one."""
    return [(t0, t1, (e1 - e0) / (t1 - t0) / 1000.0)
            for (t0, e0), (t1, e1) in zip(points, points[1:]) if t1 > t0]


def time_weighted_mean(points, t_end):
    """Mean of a gauge held at each change point until the next."""
    total = duration = 0.0
    for (t0, v), (t1, _) in zip(points, points[1:] + [(t_end, None)]):
        total += v * (t1 - t0)
        duration += t1 - t0
    return total / duration if duration else None


def sampler_phase(out, name):
    path = out / f"{name}.csv"
    if not path.exists() and not path.with_name(path.name + ".gz").exists():
        return None
    meta, rows = load_samples(path)
    gpus = sorted({r["gpu"] for r in rows})
    t_end = max(r["t"] for r in rows)
    result = {"stats": meta.get("stats"), "unsupported": meta.get("unsupported"), "gpus": {}}
    for g in gpus:
        energy = change_points(rows, g, "energy_mj")
        entry = {}
        for metric in ("energy_mj", "power_instant_mw", "power_mw"):
            pts = change_points(rows, g, metric)
            entry[f"{metric}_update_interval_ms"] = _spread(
                [b[0] - a[0] for a, b in zip(pts, pts[1:])], 1000)
        if len(energy) > 1:
            (t0, e0), (t1, e1) = energy[0], energy[-1]
            entry["energy_mean_power_w"] = round((e1 - e0) / (t1 - t0) / 1000.0, 2)
            entry["energy_step_j"] = _spread([(b[1] - a[1]) / 1000.0 for a, b in zip(energy, energy[1:])])
        for metric in ("power_instant_mw", "power_mw"):
            pts = change_points(rows, g, metric)
            if pts:
                entry[f"{metric}_mean_w"] = round(time_weighted_mean(pts, t_end) / 1000.0, 2)
        result["gpus"][g] = entry
    return result, rows


def fields(out):
    path = out / "fields.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {}
    for g in sorted({r["gpu"] for r in rows}):
        mine = [r for r in rows if r["gpu"] == g]
        result[g] = {}
        for key in ("energy", "power_instant"):
            prev = None
            both = ts_only = value_only = 0
            ts_changes, ages = [], []
            for r in mine:
                cur = r[key]
                ages.append(r["t_query"] - cur["ts_us"] / 1e6)
                if prev is not None:
                    ts_moved = cur["ts_us"] != prev["ts_us"]
                    value_moved = cur["value"] != prev["value"]
                    both += ts_moved and value_moved
                    ts_only += ts_moved and not value_moved
                    value_only += value_moved and not ts_moved
                    if ts_moved:
                        ts_changes.append((cur["ts_us"] - prev["ts_us"]) / 1000.0)
                prev = cur
            result[g][key] = {
                "changes_ts_and_value": both, "changes_ts_only": ts_only,
                "changes_value_only": value_only,
                "ts_step_ms": _spread(ts_changes),
                "query_minus_ts_ms": _spread(ages, 1000),
                "latency_us": _spread([r[key]["latency_us"] for r in mine]),
            }
    return result


def get_samples(out):
    path = out / "get_samples.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    result = {}
    for g, kinds in data.items():
        result[g] = {}
        for name, d in kinds.items():
            if "error" in d:
                result[g][name] = {"error": d["error"]}
                continue
            ts = sorted(s[0] for s in d["samples"])
            result[g][name] = {
                "count": len(ts),
                "spacing_ms": _spread([(b - a) / 1000.0 for a, b in zip(ts, ts[1:])]),
                "span_s": round((ts[-1] - ts[0]) / 1e6, 3) if ts else None,
                "newest_age_ms": round(d["fetched_at"] * 1000 - ts[-1] / 1000.0, 1) if ts else None,
                "values": _spread([s[1] for s in d["samples"]]),
            }
    return result


def _load_on(intervals, t):
    for a, b in intervals:
        if a <= t < b:
            return 1.0
    return 0.0


def best_lag(load_intervals, series_at, t0, t1, period):
    """Lag (s) maximising the correlation of the load square wave with a
    measured series; positive means the measurement trails the load. Only
    lags within one period are searched: a longer lag would be reported
    modulo the period."""
    n = int((t1 - t0) / LAG_STEP_S)
    grid = [t0 + i * LAG_STEP_S for i in range(n)]
    load = [_load_on(load_intervals, t) for t in grid]
    mean = sum(load) / len(load)
    load = [x - mean for x in load]
    best = None
    lag = LAG_SEARCH_FROM_S
    while lag < LAG_SEARCH_FROM_S + period - 1e-9:
        measured = [series_at(t + lag) for t in grid]
        valid = [(l, m) for l, m in zip(load, measured) if m is not None]
        if len(valid) > n // 2:
            mm = sum(m for _, m in valid) / len(valid)
            score = sum(l * (m - mm) for l, m in valid)
            if best is None or score > best[1]:
                best = (lag, score)
        lag += LAG_STEP_S
    return round(best[0], 3) if best else None


def square_intervals(out, g):
    """[(on, off)] busy halves of the square-wave load on gpu g."""
    path = out / f"square_gpu{g}.jsonl"
    if not path.exists():
        return []
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    intervals, on_at = [], None
    for e in events:
        if e["state"] == "on":
            on_at = e["t"]
        elif on_at is not None:
            intervals.append((on_at, e["t"]))
            on_at = None
    return intervals


def _on_time(intervals, starts, a, b):
    """Seconds of [a, b] inside the load's busy halves."""
    total = 0.0
    i = max(0, bisect.bisect_right(starts, a) - 1)
    while i < len(intervals) and intervals[i][0] < b:
        lo, hi = intervals[i]
        total += max(0.0, min(b, hi) - max(a, lo))
        i += 1
    return total


def counter_lag_fit(intervals, points, t0, t1, period, shift=0.0):
    """Lag (s) of the energy counter behind the load: for each candidate lag,
    fit each step's energy as on-power x busy time + off-power x idle time
    over the interval since the previous step (moved back by the lag), and
    keep the lag with the smallest residual. Steps are placed shift seconds
    before the row that saw them (half the poll interval), so the result is
    the counter's own lag, net of polling. Searched over one period; a longer
    lag would be reported modulo the period.

    Returns (lag, on-power W, off-power W, steps) or None."""
    pts = [(t - shift, e) for t, e in points if t0 <= t <= t1]
    steps = [(a, b, (eb - ea) / 1000.0) for (a, ea), (b, eb) in zip(pts, pts[1:]) if b > a]
    if len(steps) < 10:
        return None
    starts = [a for a, _ in intervals]
    best = None
    lag = LAG_SEARCH_FROM_S
    while lag < LAG_SEARCH_FROM_S + period - 1e-9:
        soo = sof = sff = soy = sfy = yy = 0.0
        for a, b, y in steps:
            on = _on_time(intervals, starts, a - lag, b - lag)
            off = (b - a) - on
            soo += on * on
            sof += on * off
            sff += off * off
            soy += on * y
            sfy += off * y
            yy += y * y
        det = soo * sff - sof * sof
        if det > 0:
            p_on = (soy * sff - sfy * sof) / det
            p_off = (sfy * soo - soy * sof) / det
            rss = yy - 2 * (p_on * soy + p_off * sfy) + p_on * p_on * soo \
                + 2 * p_on * p_off * sof + p_off * p_off * sff
            # The load is busy half of each period, so a lag half a period
            # out fits as well with the two powers swapped; the busy halves
            # are the ones drawing more power.
            if p_on > p_off and (best is None or rss < best[0]):
                best = (rss, lag, p_on, p_off)
        lag += LAG_STEP_S
    if best is None:
        return None
    return round(best[1], 3), round(best[2], 1), round(best[3], 1), len(steps)


def square(out, rows, period, poll_s=0.0):
    result = {}
    for g in sorted({r["gpu"] for r in rows}):
        intervals = square_intervals(out, g)
        if len(intervals) < 3:
            continue
        mine = [r for r in rows if r["gpu"] == g]
        t0 = max(intervals[0][0], mine[0]["t"]) + 0.5
        t1 = min(intervals[-1][1], mine[-1]["t"]) - 1.0
        if t1 - t0 < 3:
            continue
        steps = step_series(change_points(rows, g, "energy_mj"))
        step_ends = [b for _, b, _ in steps]

        def energy_power(t, steps=steps, ends=step_ends):
            i = bisect.bisect_left(ends, t)
            if i < len(steps) and steps[i][0] < t:
                return steps[i][2]
            return None

        instant = change_points(rows, g, "power_instant_mw")
        fit = counter_lag_fit(intervals, change_points(rows, g, "energy_mj"), t0, t1,
                              period, poll_s / 2)

        result[g] = {
            "busy_half_s": _spread([b - a for a, b in intervals], digits=3),
            # The fit is the estimate to use; the correlation is kept for
            # comparison with the first probe's report, but cannot resolve a
            # lag finer than about half a counter step.
            "energy_counter_lag_s": fit[0] if fit else None,
            "energy_counter_fit": ({"on_w": fit[1], "off_w": fit[2], "steps": fit[3],
                                    "step_shift_s": poll_s / 2} if fit else None),
            "energy_counter_lag_correlation_s": best_lag(intervals, energy_power, t0, t1, period),
            "power_instant_lag_s": (best_lag(intervals, held_series(instant), t0, t1, period)
                                    if instant else None),
        }
    return result


def held_series(points):
    """series_at(t) for values held from each (t, value) point to the next."""
    times = [t for t, _ in points]

    def series_at(t):
        i = bisect.bisect_right(times, t)
        return points[i - 1][1] if i else None
    return series_at


def run_lengths(values):
    """Lengths of the runs of identical consecutive values."""
    runs, n = [], 0
    for a, b in zip(values, values[1:]):
        n += 1
        if b != a:
            runs.append(n)
            n = 0
    if values:
        runs.append(n + 1)
    return runs


def edges(points, intervals, period, t0, t1):
    """How sharply and how late a power trace follows the square wave.

    The low and high levels are the trace's 10th and 90th percentiles. For
    each switch of the load, searching from 0.1 s before it to half a period
    after: the transition time is from the first sample 10% of the way to the
    new level to the first sample 90% of the way, and the delay is from the
    switch to the first sample half way."""
    values = sorted(v for _, v in points)
    if len(values) < 10:
        return None
    lo, hi = _pct(values, 0.1), _pct(values, 0.9)
    span = hi - lo
    if span <= 0:
        return None
    times = [t for t, _ in points]
    half = period / 2

    def first(after, until, test):
        for t, v in points[bisect.bisect_left(times, after):]:
            if t > until:
                return None
            if test(v):
                return t
        return None

    out = {"rise_ms": [], "fall_ms": [], "on_delay_ms": [], "off_delay_ms": []}
    for a, b in intervals:
        if a - 0.1 < t0 or b + half > t1:
            continue
        for edge, rising, width, delay in ((a, True, "rise_ms", "on_delay_ms"),
                                           (b, False, "fall_ms", "off_delay_ms")):
            lo_edge, hi_edge = edge - 0.1, edge + half
            if rising:
                t10 = first(lo_edge, hi_edge, lambda v: v >= lo + 0.1 * span)
                t50 = first(lo_edge, hi_edge, lambda v: v >= lo + 0.5 * span)
                t90 = first(lo_edge, hi_edge, lambda v: v >= lo + 0.9 * span)
            else:
                t10 = first(lo_edge, hi_edge, lambda v: v <= lo + 0.9 * span)
                t50 = first(lo_edge, hi_edge, lambda v: v <= lo + 0.5 * span)
                t90 = first(lo_edge, hi_edge, lambda v: v <= lo + 0.1 * span)
            if t10 is not None and t90 is not None:
                out[width].append(t90 - t10)
            if t50 is not None:
                out[delay].append(t50 - edge)
    result = {k: _spread(v, 1000) for k, v in out.items()}
    result["levels_w"] = [round(lo / 1000.0, 1), round(hi / 1000.0, 1)]
    return result


def samples_trace(out, label, probe, period=None):
    """A drained nvmlDeviceGetSamples trace: coverage, spacing, whether the
    values are distinct samples or a slower value repeated, mean power
    against the energy counter and, under the square wave, lag and edges."""
    path = out / f"{label}.jsonl"
    window = ((probe or {}).get("samples_windows") or {}).get(label)
    if not path.exists() or not window:
        return None
    fetches = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    t0, t1 = window["start"], window["end"]
    result = {"window_s": round(t1 - t0, 2), "errors": window.get("errors") or None, "gpus": {}}
    for g in sorted({f["gpu"] for f in fetches}):
        entry = {}
        for kind in sorted({f["kind"] for f in fetches if f["gpu"] == g}):
            mine = [f for f in fetches if f["gpu"] == g and f["kind"] == kind]
            seen = {}
            for f in mine:
                for ts, v in f["samples"]:
                    seen[ts] = v
            points = sorted((ts / 1e6, v) for ts, v in seen.items())
            inside = [(t, v) for t, v in points if t0 <= t <= t1]
            e = {"fetch_call_ms": _spread([f["call_s"] for f in mine], 1000),
                 "count": len(inside)}
            if len(inside) > 1:
                e["spacing_ms"] = _spread([b[0] - a[0] for a, b in zip(inside, inside[1:])], 1000)
                e["run_length_samples"] = _spread(run_lengths([v for _, v in inside]))
                changes = [t for (t, v), (_, pv) in zip(inside[1:], inside) if v != pv]
                e["value_change_interval_ms"] = _spread([b - a for a, b in zip(changes, changes[1:])], 1000)
            if kind == "total_power" and inside:
                e["mean_w"] = round(statistics.mean(v for _, v in inside) / 1000.0, 2)
                en = (window.get("energy") or {}).get(str(g)) or (window.get("energy") or {}).get(g)
                if en and en["t1"] > en["t0"]:
                    e["energy_mean_w"] = round((en["e1_mj"] - en["e0_mj"]) / (en["t1"] - en["t0"]) / 1000.0, 2)
                if period:
                    intervals = square_intervals(out, g)
                    if len(intervals) >= 3:
                        lag_t0 = max(intervals[0][0], t0) + 0.5
                        lag_t1 = min(intervals[-1][1], t1) - 1.0
                        if lag_t1 - lag_t0 >= 3:
                            e["lag_s"] = best_lag(intervals, held_series(inside), lag_t0, lag_t1, period)
                        e["edges"] = edges(inside, intervals, period, t0, t1)
            entry[kind] = e
        result["gpus"][g] = entry
    return result


def parallel_energy(out):
    """Energy reads alone, from threads, from processes and in a sweep, with
    the speed-up of each parallel mode over the sweep."""
    path = out / "parallel_energy.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    sweep = (data.get("sequential_sweep") or {}).get("median_us")
    for mode in ("threads", "processes"):
        per = data.get(mode)
        if not isinstance(per, dict) or "error" in per:
            continue
        slowest = [v["wall"]["median_us"] for v in per.values()
                   if isinstance(v, dict) and (v.get("wall") or {}).get("n")]
        if sweep and slowest and len(slowest) == len(per):
            data[f"{mode}_speedup_over_sweep"] = round(sweep / max(slowest), 2)
    return data


def interference(out, probe):
    """Workload throughput in each window, relative to the mean of the two
    windows with no sampler, plus what each window's sampler achieved."""
    runs = (probe or {}).get("interference") or {}
    devices = [d["index"] for d in (probe or {}).get("devices", [])]
    result = {}
    for kind, windows in runs.items():
        result[kind] = {"gpus": {}, "samplers": {},
                        "cpu_throttle": {w["name"]: w.get("cpu_throttle") for w in windows}}
        for w in windows:
            meta_path = out / f"interference_{kind}_{w['name']}.meta.json"
            if meta_path.exists():
                stats = json.loads(meta_path.read_text()).get("stats") or {}
                result[kind]["samplers"][w["name"]] = {
                    k: stats.get(k) for k in ("ticks", "missed_ticks", "rows", "tick_s_mean", "tick_s_max")}
        for g in devices:
            path = out / f"interference_{kind}_gpu{g}.jsonl"
            if not path.exists():
                continue
            reports = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            times = [r["t"] for r in reports]
            per = {}
            for w in windows:
                i0 = bisect.bisect_right(times, w["start"])
                i1 = bisect.bisect_right(times, w["end"])
                if i1 - i0 < 2:
                    continue
                inside = reports[i0:i1]
                begin = reports[i0 - 1]["t"] if i0 > 0 else w["start"]
                per[w["name"]] = {
                    "rate_per_s": round(sum(r["iters"] for r in inside) / (inside[-1]["t"] - begin), 2),
                    "p50_ms": round(statistics.median(r["p50_ms"] for r in inside), 4),
                    "p99_ms": round(statistics.median(r["p99_ms"] for r in inside), 4),
                    "max_ms": round(max(r["max_ms"] for r in inside), 3),
                }
            base = [per[n]["rate_per_s"] for n in ("baseline", "baseline_end") if n in per]
            if base:
                b = statistics.mean(base)
                for v in per.values():
                    v["relative"] = round(v["rate_per_s"] / b, 4)
            result[kind]["gpus"][g] = per
    return result


def analyse(out):
    out = Path(out)
    meta_path = out / "probe_meta.json"
    report = {"probe": json.loads(meta_path.read_text()) if meta_path.exists() else None}
    for label in ("idle", "load"):
        p = out / f"call_cost_{label}.json"
        report[f"call_cost_{label}"] = json.loads(p.read_text()) if p.exists() else None
    square_rows = None
    for name in SAMPLER_PHASES:
        got = sampler_phase(out, name)
        report[name] = got[0] if got else None
        if name == "square_fast" and got:
            square_rows = got[1]
    fast, slow = report.get("load_fast"), report.get("load_slow")
    if fast and slow:
        report["fast_vs_slow_polling"] = {
            g: {"fast_w": fast["gpus"][g].get("energy_mean_power_w"),
                "slow_w": slow["gpus"].get(g, {}).get("energy_mean_power_w")}
            for g in fast["gpus"]}
    report["fields_load"] = fields(out)
    report["get_samples_load"] = get_samples(out)
    period = ((report["probe"] or {}).get("settings") or {}).get("square_period_s", 1.0)
    square_stats = (report.get("square_fast") or {}).get("stats") or {}
    square_poll = max(0.001, square_stats.get("tick_s_mean") or 0.0)
    report["square"] = square(out, square_rows, period, square_poll) if square_rows else None
    report["samples_load"] = samples_trace(out, "samples_load", report["probe"])
    report["square_samples"] = samples_trace(out, "square_samples", report["probe"], period)
    report["parallel_energy"] = parallel_energy(out)
    report["interference"] = interference(out, report["probe"])
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    text = render(report)
    (out / "report.txt").write_text(text + "\n")
    return report


def throttle_text(t):
    if not t:
        return "unknown"
    return (f"{t['throttled_usec'] / 1000:.1f} ms throttled in "
            f"{t['nr_throttled']} of {t['nr_periods']} periods")


def render(report):
    lines = ["==== NVML probe report ===="]
    probe = report.get("probe") or {}
    lines.append(f"host: {probe.get('host')}  backend: {probe.get('backend', 'nvml')} "
                 f"{probe.get('backend_info')}")
    for d in probe.get("devices", []):
        lines.append(f"  gpu{d['index']}: {d.get('name')} {d.get('uuid')} "
                     f"limit={d.get('power_limit_mw')} mW")
    if probe.get("errors"):
        lines.append(f"PHASE ERRORS: {sorted(probe['errors'])} (see probe_meta.json)")
    if probe.get("skipped"):
        lines.append("Skipped: " + "; ".join(f"{n} ({why})" for n, why in probe["skipped"].items()))
    settings = probe.get("settings") or {}
    if "cpu_limit_cores" in settings:
        limit = settings["cpu_limit_cores"]
        lines.append(f"CPU limit: {f'{limit:g} cores' if limit else 'none, or not readable'} "
                     f"({settings.get('cpu_count')} CPUs visible)")
    throttled = {name: ph["cpu_throttle"] for name, ph in (probe.get("phases") or {}).items()
                 if ph.get("cpu_throttle")}
    if throttled:
        hit = {n: t for n, t in throttled.items() if t["nr_throttled"] > 0}
        if hit:
            lines.append("CPU THROTTLING during: " + ", ".join(
                f"{n} ({throttle_text(t)})" for n, t in hit.items()))
        else:
            lines.append("No CPU throttling recorded in any phase.")
    elif probe.get("phases"):
        lines.append("CPU throttling counters were not readable; throttling is unknown.")

    def med(spread, unit=""):
        return "n/a" if not spread else f"{spread['median']}{unit} (p10 {spread['p10']}, p90 {spread['p90']}, n={spread['n']})"

    for name in SAMPLER_PHASES:
        phase = report.get(name)
        if not phase:
            continue
        stats = phase.get("stats") or {}
        lines.append(f"\n-- {name}: ticks={stats.get('ticks')} missed={stats.get('missed_ticks')} "
                     f"tick_mean={stats.get('tick_s_mean')} s")
        for g, e in phase["gpus"].items():
            lines.append(f"  gpu{g} energy update interval: {med(e.get('energy_mj_update_interval_ms'), ' ms')}")
            lines.append(f"  gpu{g} power_instant update interval: {med(e.get('power_instant_mw_update_interval_ms'), ' ms')}")
            lines.append(f"  gpu{g} mean power from energy {e.get('energy_mean_power_w')} W, "
                         f"instant {e.get('power_instant_mw_mean_w')} W, "
                         f"1s-avg {e.get('power_mw_mean_w')} W; energy step {med(e.get('energy_step_j'), ' J')}")
    if report.get("fast_vs_slow_polling"):
        lines.append("\n-- under-count check (same load, energy counter polled every 1 ms vs every 1 s):")
        for g, v in report["fast_vs_slow_polling"].items():
            lines.append(f"  gpu{g}: fast {v['fast_w']} W, slow {v['slow_w']} W")
    for label in ("idle", "load"):
        cost = report.get(f"call_cost_{label}")
        if cost:
            lines.append(f"\n-- call cost ({label}), median/p90 us on gpu0:")
            for key, text in (("energy_read", "energy read via the backend"),
                              ("energy_read_cpu", "energy read via the backend, CPU time"),
                              ("bare_energy_call", "bare energy call")):
                c = cost.get(key)
                if c and c.get("n"):
                    lines.append(f"  {text}: {c['median_us']:.1f} / {c['p90_us']:.1f}")
            for key in ("bare_energy_call_cpu", "field_energy", "field_power_instant",
                        "field_energy_and_power_instant", "get_samples_total_power",
                        "get_samples_gpu_utilization"):
                c = cost.get(key)
                if c is None:
                    continue
                label_ = "bare energy call, CPU time" if key == "bare_energy_call_cpu" else key.replace("_", " ")
                lines.append(f"  {label_}: " + (c["error"] if "error" in c else
                                                f"{c['median_us']:.1f} / {c['p90_us']:.1f}"))
            for name, s in cost["per_metric_device0"].items():
                lines.append(f"  {name}: {s['median_us']:.1f} / {s['p90_us']:.1f}")
            lines.append(f"  every metric, every GPU: {cost['all_metrics_all_devices']['median_us']:.1f}")
    if report.get("fields_load"):
        lines.append("\n-- field value timestamps (under load):")
        for g, kinds in report["fields_load"].items():
            for key, f in kinds.items():
                lines.append(f"  gpu{g} {key}: changes ts+value {f['changes_ts_and_value']}, "
                             f"ts only {f['changes_ts_only']}, value only {f['changes_value_only']}; "
                             f"ts step {med(f['ts_step_ms'], ' ms')}; query-ts {med(f['query_minus_ts_ms'], ' ms')}")
    if report.get("get_samples_load"):
        lines.append("\n-- nvmlDeviceGetSamples (under load):")
        for g, kinds in report["get_samples_load"].items():
            for name, s in kinds.items():
                if "error" in s:
                    lines.append(f"  gpu{g} {name}: {s['error']}")
                else:
                    lines.append(f"  gpu{g} {name}: {s['count']} samples over {s['span_s']} s, "
                                 f"spacing {med(s['spacing_ms'], ' ms')}, newest {s['newest_age_ms']} ms old")
    if report.get("square"):
        lines.append(f"\n-- lag behind a square-wave load (period {probe.get('settings', {}).get('square_period_s')} s; "
                     f"identifiable only modulo the period):")
        for g, s in report["square"].items():
            fit = s.get("energy_counter_fit") or {}
            lines.append(f"  gpu{g}: energy counter {s['energy_counter_lag_s']} s by fit "
                         f"(on {fit.get('on_w')} W, off "
                         f"{fit.get('off_w')} W, {fit.get('steps')} steps)")
            if "energy_counter_lag_correlation_s" in s:
                lines.append(f"        by correlation {s['energy_counter_lag_correlation_s']} s "
                             "(coarse: cannot resolve less than about half a counter step)")
            lines.append(f"        instant power {s['power_instant_lag_s']} s")
    for label in ("samples_load", "square_samples"):
        trace = report.get(label)
        if not trace:
            continue
        lines.append(f"\n-- {label}: nvmlDeviceGetSamples drained over {trace['window_s']} s"
                     + (f"; ERRORS {trace['errors']}" if trace.get("errors") else ""))
        for g, kinds in trace["gpus"].items():
            for kind, e in kinds.items():
                lines.append(f"  gpu{g} {kind}: {e['count']} samples, spacing {med(e.get('spacing_ms'), ' ms')}; "
                             f"fetch {med(e.get('fetch_call_ms'), ' ms')}")
                lines.append(f"    identical-value runs {med(e.get('run_length_samples'), ' samples')}; "
                             f"value changes every {med(e.get('value_change_interval_ms'), ' ms')}")
                if "mean_w" in e:
                    lines.append(f"    mean power: samples {e['mean_w']} W, energy counter {e.get('energy_mean_w')} W")
                if "lag_s" in e or e.get("edges"):
                    ed = e.get("edges") or {}
                    lines.append(f"    lag {e.get('lag_s')} s; levels {ed.get('levels_w')} W")
                    lines.append(f"    rise {med(ed.get('rise_ms'), ' ms')}; fall {med(ed.get('fall_ms'), ' ms')}")
                    lines.append(f"    half-way after on {med(ed.get('on_delay_ms'), ' ms')}; "
                                 f"after off {med(ed.get('off_delay_ms'), ' ms')}")
    pe = report.get("parallel_energy")
    if pe:
        lines.append(f"\n-- parallel energy reads ({pe.get('seconds')} s each; "
                     "wall median/p90 us, CPU median us, calls/s):")

        def one(v):
            if not isinstance(v, dict) or "error" in v or not (v.get("wall") or {}).get("n"):
                return str(v.get("error") if isinstance(v, dict) else v)
            return (f"{v['wall']['median_us']:.0f} / {v['wall']['p90_us']:.0f}, "
                    f"CPU {v['cpu']['median_us']:.0f}, {v['calls_per_s']}/s")
        for mode in ("solo", "threads", "processes"):
            per = pe.get(mode)
            if isinstance(per, dict) and "error" not in per:
                for g, v in per.items():
                    lines.append(f"  {mode} gpu{g}: {one(v)}")
            elif per is not None:
                lines.append(f"  {mode}: {per.get('error') if isinstance(per, dict) else per}")
        sw = pe.get("sequential_sweep") or {}
        if sw.get("n"):
            lines.append(f"  sequential sweep of every GPU: {sw['median_us']:.0f} / {sw['p90_us']:.0f} us")
        lines.append(f"  speed-up over the sweep: threads {pe.get('threads_speedup_over_sweep')}, "
                     f"processes {pe.get('processes_speedup_over_sweep')}")
    if report.get("interference"):
        lines.append("\n-- interference: load throughput with a sampler alongside, relative to no sampler:")
        for kind, r in report["interference"].items():
            for name, st in r["samplers"].items():
                lines.append(f"  {kind} sampler {name}: ticks {st.get('ticks')} (missed {st.get('missed_ticks')}), "
                             f"tick mean {st.get('tick_s_mean')} s, max {st.get('tick_s_max')} s")
            for name, t in (r.get("cpu_throttle") or {}).items():
                lines.append(f"  {kind} {name}: CPU throttling {throttle_text(t)}")
            for g, per in r["gpus"].items():
                for name, v in per.items():
                    lines.append(f"  {kind} gpu{g} {name}: {v.get('relative')} x, {v['rate_per_s']}/s; "
                                 f"unit p50 {v['p50_ms']} ms, p99 {v['p99_ms']} ms, max {v['max_ms']} ms")
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(analyse(sys.argv[1])))
