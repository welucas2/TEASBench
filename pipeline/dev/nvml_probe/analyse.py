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


def square(out, rows, period):
    result = {}
    for g in sorted({r["gpu"] for r in rows}):
        path = out / f"square_gpu{g}.jsonl"
        if not path.exists():
            continue
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        intervals, on_at = [], None
        for e in events:
            if e["state"] == "on":
                on_at = e["t"]
            elif on_at is not None:
                intervals.append((on_at, e["t"]))
                on_at = None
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
        instant_times = [ti for ti, _ in instant]

        def instant_power(t, instant=instant, times=instant_times):
            i = bisect.bisect_right(times, t)
            return instant[i - 1][1] if i else None

        result[g] = {
            "busy_half_s": _spread([b - a for a, b in intervals], digits=3),
            "energy_counter_lag_s": best_lag(intervals, energy_power, t0, t1, period),
            "power_instant_lag_s": (best_lag(intervals, instant_power, t0, t1, period)
                                    if instant else None),
        }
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
    report["square"] = square(out, square_rows, period) if square_rows else None
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    text = render(report)
    (out / "report.txt").write_text(text + "\n")
    return report


def render(report):
    lines = ["==== NVML probe report ===="]
    probe = report.get("probe") or {}
    lines.append(f"host: {probe.get('host')}  backend: {probe.get('backend_info')}")
    for d in probe.get("devices", []):
        lines.append(f"  gpu{d['index']}: {d.get('name')} {d.get('uuid')} "
                     f"limit={d.get('power_limit_mw')} mW")
    if probe.get("errors"):
        lines.append(f"PHASE ERRORS: {sorted(probe['errors'])} (see probe_meta.json)")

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
            lines.append(f"\n-- NVML call cost ({label}), median/p90 us on gpu0:")
            lines.append(f"  bare energy call: {cost['bare_energy_call']['median_us']:.1f} / "
                         f"{cost['bare_energy_call']['p90_us']:.1f}")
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
            lines.append(f"  gpu{g}: energy counter {s['energy_counter_lag_s']} s, "
                         f"instant power {s['power_instant_lag_s']} s")
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(analyse(sys.argv[1])))
