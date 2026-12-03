#!/usr/bin/env python3
"""Check a smoke-test run's GPU metrics, and say what worked and what did not.

    python3 check.py RUN_DIR            # a run directory copied off the PVC
    python3 check.py gpu_summary.json   # or just the summary from the results repo
    python3 check.py RUN_DIR --gpu-backend mock   # a dry run with the mock backend

Standard library only. Each line is PASS, WARN (worked, but worth a look) or
FAIL (did not work), followed by the numbers worth looking at. The exit status
is 1 if anything failed.
"""

import json
import sys
from pathlib import Path

STAGES = ["setup", "idle", "load", "benchmark", "shutdown"]
# Runs from before the ready stage was added do not have it.
OPTIONAL_STAGES = ["ready"]
results = []


def report(status, what, detail=""):
    results.append(status)
    print(f"{status:4}  {what}" + (f": {detail}" if detail else ""))


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def check_sampler(run, name, expect_backend):
    meta = load_json(run / f"{name}.meta.json")
    if meta is None:
        report("FAIL", f"{name} sampler", "no metadata: it never started")
        return None
    status, backend = meta.get("status"), meta.get("backend")
    stats = meta.get("stats") or {}
    if status != "stopped":
        attempts = "; ".join(f"{a.get('backend')}: {a.get('error')}"
                             for a in meta.get("backend_attempts") or [])
        level = "FAIL" if expect_backend == GPU_BACKEND else "WARN"
        report(level, f"{name} sampler", f"status {status!r}: {meta.get('error') or attempts}")
        return meta
    ticks, missed = stats.get("ticks") or 0, stats.get("missed_ticks") or 0
    read = {d: round(1000 * (s.get("mean") or 0), 2) for d, s in (stats.get("read_s") or {}).items()}
    detail = (f"backend {backend}, {ticks} ticks, {missed} missed, {stats.get('gap_count', 0)} gaps, "
              f"mean read ms per device {read}")
    if backend != expect_backend:
        report("FAIL", f"{name} sampler", f"expected backend {expect_backend}; {detail}")
    elif missed > 0.05 * max(ticks, 1) or stats.get("gap_count"):
        report("WARN", f"{name} sampler", detail)
    else:
        report("PASS", f"{name} sampler", detail)
    if meta.get("error"):
        report("WARN", f"{name} sampler error", meta["error"])
    if meta.get("unsupported"):
        # The host backend's device 0 never has energy (RAPL zones do), so
        # that is not worth listing.
        names = sorted({n for d, errs in meta["unsupported"].items() for n in errs
                        if not (expect_backend == "host" and d == "0" and n == "energy_mj")})
        if names:
            report("PASS", f"{name}: unsupported metrics recorded", ", ".join(names))
    info = meta.get("backend_info") or {}
    if expect_backend == "nvml":
        report("PASS" if info.get("driver_version") else "WARN", "NVML versions", f"driver {info.get('driver_version')}, "
               f"nvidia-ml-py {info.get('nvidia_ml_py_version')}")
    return meta


GPU_BACKEND = "nvml"


def main(target):
    target = Path(target)
    run = target if target.is_dir() else target.parent
    summary = load_json(target if target.is_file() else run / "gpu_summary.json")
    gpu_meta = None
    print(f"Checking {target}\n")

    if target.is_dir():
        log = run / "gpu_metrics.log"
        if log.exists():
            bad = [l for l in log.read_text().splitlines()
                   if "could not" in l or "Traceback" in l or "failed" in l.lower()]
            report("WARN" if bad else "PASS", "gpu_metrics.log", "; ".join(bad[:5]) or "no errors")
        else:
            report("FAIL", "gpu_metrics.log", "missing: the setup step did not run")
        gpu_meta = check_sampler(run, "gpu_metrics", GPU_BACKEND)
        host = check_sampler(run, "host_metrics", "host")
        if host is not None and host.get("status") == "stopped":
            rapl = [d for d in host.get("supported", {}).items() if "energy_mj" in d[1]]
            info = host.get("backend_info") or {}
            zones, powercap = info.get("rapl_zones"), info.get("powercap")
            if rapl:
                report("PASS", "host RAPL energy", f"{len(rapl)} zone(s) readable")
            elif zones:
                report("WARN", "host RAPL energy",
                       f"{zones} zone(s) present but unreadable as uid {info.get('uid')} "
                       "(energy_uj is usually root-only)")
            elif zones == 0:
                report("WARN", "host RAPL energy",
                       "no RAPL zones in /sys/class/powercap"
                       + (f" ({powercap})" if powercap is not None else "")
                       + ": hidden from unprivileged containers, or no RAPL on this host")
            else:
                report("WARN", "host RAPL energy", "none readable (no diagnostics in this run)")

    if summary is None:
        report("FAIL", "gpu_summary.json", "missing or unreadable: no summary was written")
        return
    report("PASS", "gpu_summary.json", f"schema {summary.get('schema')}")

    stages = {s["name"]: s for s in summary.get("stages", [])}
    missing = [s for s in STAGES if s not in stages]
    order = [s["name"] for s in summary.get("stages", []) if s["name"] in STAGES + OPTIONAL_STAGES]
    report("FAIL" if missing else "PASS", "stages",
           f"missing {missing}" if missing else
           ", ".join(f"{n} {stages[n]['duration_s']:.0f} s" for n in order))
    if "ready" not in stages:
        report("WARN", "ready stage", "none, so no held and active energy (a run from before "
               "it was added, ready_seconds 0, or the server never came up)")

    gpus = sorted(k for k, d in summary.get("devices", {}).items() if d.get("backend") == GPU_BACKEND)
    if not gpus:
        report("FAIL", "GPU devices", "none in the summary")
    for name in order:
        s = stages.get(name)
        tot = (s.get("totals") or {}).get(GPU_BACKEND)
        low_cov = {k: round(d["coverage"], 2) for k, d in s["devices"].items() if d.get("coverage", 1) < 0.95}
        if tot is None:
            report("FAIL", f"{name}: GPU energy", "none")
            continue
        lo, hi = tot["energy_j_bounds"]
        width = (hi - lo) / tot["energy_j"] if tot["energy_j"] else float("inf")
        detail = (f"{tot['energy_j']:.0f} J, {tot['power_w']:.0f} W, bounds +-{100 * width / 2:.1f}%"
                  + (f", dynamic {tot['dynamic_energy_j']:.0f} J" if "dynamic_energy_j" in tot else "")
                  + (f", low coverage {low_cov}" if low_cov else ""))
        # Over 20 s or more the counter's ~100 ms steps should bound energy tightly.
        loose = s["duration_s"] >= 20 and width / 2 > 0.05
        report("WARN" if low_cov or loose else "PASS", f"{name}: GPU energy", detail)
        if name == "benchmark" and "active_energy_j" in tot:
            # Held: keeping the model loaded. Active: the work. A negative
            # active energy means the loaded baseline was above the benchmark.
            report("PASS" if tot["active_energy_j"] > 0 else "WARN", "benchmark: GPU energy split",
                   f"static {tot['static_energy_j']:.0f} J + held {tot['held_energy_j']:.0f} J "
                   f"+ active {tot['active_energy_j']:.0f} J")

    idle, bench = stages.get("idle"), stages.get("benchmark")
    for g in gpus:
        desc = summary["devices"][g].get("description", {})
        name = f"{g} ({desc.get('name')})"
        ip = (idle or {}).get("devices", {}).get(g, {}).get("power_w")
        bp = (bench or {}).get("devices", {}).get(g, {}).get("power_w")
        if ip is not None:
            report("PASS" if 20 <= ip <= 250 else "WARN", f"{name}: idle power", f"{ip:.0f} W")
        if ip is not None and bp is not None:
            report("PASS" if bp > ip * 1.2 else "WARN", f"{name}: benchmark above idle",
                   f"{bp:.0f} W against {ip:.0f} W")
        metrics = (bench or {}).get("devices", {}).get(g, {}).get("metrics", {})
        if desc.get("gpm_supported"):
            sm = metrics.get("sm_active_pct", {})
            idle_sm = (idle or {}).get("devices", {}).get(g, {}).get("metrics", {}).get("sm_active_pct", {})
            ok = "mean" in sm and sm["mean"] > idle_sm.get("mean", 0)
            # Why there were none, from the sampler's first read, if we have it.
            why = ((gpu_meta or {}).get("unsupported") or {}).get(g[len(GPU_BACKEND):], {})
            why = why.get("sm_active_pct")
            report("PASS" if ok else "FAIL", f"{name}: GPM activity",
                   ", ".join(f"{k} {metrics[k]['mean']:.1f}%" for k in
                             ("sm_active_pct", "sm_occupancy_pct", "tensor_active_pct", "dram_bw_pct")
                             if "mean" in metrics.get(k, {}))
                   or "no GPM readings" + (f" (sampler: {why})" if why else ""))
            rates = {k: metrics[k]["mean"] for k in
                     ("pcie_tx_mib_s", "pcie_rx_mib_s", "nvlink_tx_mib_s", "nvlink_rx_mib_s")
                     if "mean" in metrics.get(k, {})}
            if rates:
                report("PASS", f"{name}: GPM PCIe and NVLink in the benchmark",
                       ", ".join(f"{k} {v:.1f}" for k, v in rates.items()))
        else:
            report("PASS", f"{name}: GPM", "not supported on this GPU, as expected before Hopper"
                   if "A100" in str(desc.get("name")) else "reported unsupported")
        reasons = metrics.get("clocks_event_reasons", {}).get("share_of_time_set")
        if reasons is not None:
            report("PASS", f"{name}: clock limits in the benchmark",
                   ", ".join(f"{k} {100 * v:.0f}%" for k, v in reasons.items()) or "none")
        for key in ("clock_sm_mhz", "temp_gpu_c", "mem_used_bytes"):
            if "mean" in metrics.get(key, {}):
                m = metrics[key]
                report("PASS", f"{name}: {key} in the benchmark",
                       f"mean {m['mean']:.0f}, min {m['min']:.0f}, max {m['max']:.0f}")
        procs = summary["devices"][g].get("processes", {})
        if "error" in procs:
            report("WARN", f"{name}: processes", procs["error"])
        else:
            seen = list((procs.get("seen") or {}).values())
            report("WARN" if procs.get("at_start") else "PASS", f"{name}: processes",
                   f"{len(procs.get('at_start') or [])} at start, {len(seen)} seen: "
                   + ", ".join(f"{p.get('pid')} {p.get('name')}" for p in seen[:4]))
        health = summary["devices"][g].get("health", {})
        report("WARN" if health.get("changes") else "PASS", f"{name}: health counters",
               f"changed: {health['changes']}" if health.get("changes") else
               f"unchanged {health.get('start')}")

    host_tot = ((bench or {}).get("totals") or {}).get("host")
    if host_tot:
        report("PASS", "benchmark: host CPU energy", f"{host_tot['energy_j']:.0f} J, {host_tot['power_w']:.0f} W")

    timings = load_json(run / "timings.json") if target.is_dir() else None
    if bench and timings is None and target.is_dir():
        # timings.json is several JSON objects one after another
        try:
            text = (run / "timings.json").read_text()
            timings = {}
            for part in text.replace("}\n{", "}\x00{").split("\x00"):
                timings.update(json.loads(part))
        except (OSError, ValueError):
            timings = None
    if bench and timings and timings.get("client"):
        diff = bench["duration_s"] - float(timings["client"])
        report("PASS" if abs(diff) <= 3 else "WARN", "benchmark stage against timings.json client",
               f"{bench['duration_s']:.0f} s against {timings['client']} s")

    for w in summary.get("warnings", []):
        report("WARN", "summary warning", w)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--gpu-backend" in args:
        i = args.index("--gpu-backend")
        GPU_BACKEND = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1:
        sys.exit(__doc__)
    main(args[0])
    print(f"\n{results.count('PASS')} pass, {results.count('WARN')} warn, {results.count('FAIL')} fail")
    sys.exit(1 if "FAIL" in results else 0)
