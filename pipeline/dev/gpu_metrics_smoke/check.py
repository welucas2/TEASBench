#!/usr/bin/env python3
"""Check a smoke-test run's GPU metrics, and say what worked and what did not.

    python3 check.py RUN_DIR            # a run directory copied off the PVC
    python3 check.py hardware_metrics_detailed.json   # or just the detailed summary
    python3 check.py RUN_DIR --gpu-backend mock   # a dry run with the mock backend

Standard library only. Each line is PASS, WARN (worked, but worth a look) or
FAIL (did not work), followed by the numbers worth looking at. The exit status
is 1 if anything failed.
"""

import csv
import json
import sys
from pathlib import Path

STAGES = ["environment_setup", "idle_baseline", "model_loading", "benchmark", "server_shutdown"]
# Runs from before the ready stage was added do not have it.
OPTIONAL_STAGES = ["loaded_baseline_before", "loaded_baseline_after"]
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
        names = sorted({n for d, errs in meta["unsupported"].items() for n in errs})
        if names:
            report("PASS", f"{name}: unsupported metrics recorded", ", ".join(names))
    info = meta.get("backend_info") or {}
    if expect_backend == "nvml":
        report("PASS" if info.get("driver_version") else "WARN", "NVML versions", f"driver {info.get('driver_version')}, "
               f"nvidia-ml-py {info.get('nvidia_ml_py_version')}")
    return meta


GPU_BACKEND = "nvml"


def check_hardware_metrics(run, job):
    """hardware_metrics.json is there with schema v2, its benchmark's energy
    breakdown adds up, its peak power is at least its mean, it has GPU
    activity (any kernel running above zero) and energy per token."""
    em = load_json(run / "hardware_metrics.json")
    if em is None:
        report("FAIL", "hardware_metrics.json", "missing or unreadable")
        return
    bench = (em.get("stages") or {}).get("benchmark") or {}
    problems = []
    if em.get("schema") != "teasbench.hardware_metrics.v2":
        problems.append(f"schema {em.get('schema')}, not teasbench.hardware_metrics.v2")
    parts = bench.get("energy_breakdown_j")
    if not parts:
        problems.append("no energy breakdown")
    elif sum(parts.values()) != bench.get("energy_j"):
        problems.append(f"breakdown {sum(parts.values())} J is not the benchmark's {bench.get('energy_j')} J")
    peak, mean = bench.get("peak_power_w"), bench.get("mean_power_w")
    if peak is None or mean is None or peak < mean:
        problems.append(f"peak power {peak} W is not at least the mean {mean} W")
    activity = bench.get("gpu_activity") or {}
    kernel = activity.get("any_kernel_running_pct")
    if not kernel:
        problems.append(f"any_kernel_running_pct is {kernel}: no GPU activity in the benchmark")
    if not bench.get("clocks_held_down"):
        problems.append("no clocks_held_down")
    if bench.get("active_energy_per_token_j") is None:
        problems.append("no energy per token")
    if job:
        job_energy = (em.get("whole_job") or {}).get("energy_j")
        if job_energy is None:
            problems.append("no whole-job energy: a stage has none")
        elif job_energy != round(job["energy_j"]):
            problems.append("whole-job energy differs from the summary's")
    detail = (f"active {bench.get('active_energy_per_token_j')} J/token, "
              f"{bench.get('active_energy_per_output_token_j')} J/output token, "
              f"peak {peak} W, any kernel running {kernel}%, "
              f"compute units busy {activity.get('compute_units_busy_pct')}%")
    report("WARN" if problems else "PASS", "hardware_metrics.json",
           "; ".join(problems) + f" ({detail})" if problems else detail)


def check_timeline(run, summary, job):
    """gpu_power_timeline.csv is there, has rows, and its intervals add up to the
    job's GPU energy."""
    info = summary.get("timeline")
    if not info:
        report("FAIL", "gpu_power_timeline.csv", "the summary records no timeline")
        return
    path = run / info["file"]
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError as e:
        report("FAIL", "gpu_power_timeline.csv", f"unreadable: {e}")
        return
    energies = [float(r["gpu_energy_j"]) for r in rows if r.get("gpu_energy_j")]
    detail = (f"{len(rows)} intervals of about {info['step_s']:g} s, "
              f"{path.stat().st_size / 1024:.0f} KB")
    if not rows or len(energies) < len(rows):
        report("WARN", "gpu_power_timeline.csv", detail + f"; {len(rows) - len(energies)} without energy")
    elif job and abs(sum(energies) - job["energy_j"]) > 0.001 * job["energy_j"]:
        report("FAIL", "gpu_power_timeline.csv", detail + f"; adds up to {sum(energies):.0f} J, "
               f"not the job's {job['energy_j']:.0f} J")
    else:
        report("PASS", "gpu_power_timeline.csv", detail + ", adding up to the job's energy")


def main(target):
    target = Path(target)
    run = target if target.is_dir() else target.parent
    summary = load_json(target if target.is_file() else run / "hardware_metrics_detailed.json")
    gpu_meta = None
    print(f"Checking {target}\n")

    if target.is_dir():
        log = run / "hardware_monitoring.log"
        if log.exists():
            bad = [l for l in log.read_text().splitlines()
                   if "could not" in l or "Traceback" in l or "failed" in l.lower()]
            report("WARN" if bad else "PASS", "hardware_monitoring.log", "; ".join(bad[:5]) or "no errors")
        else:
            report("FAIL", "hardware_monitoring.log", "missing: the setup step did not run")
        gpu_meta = check_sampler(run, "gpu_samples", GPU_BACKEND)
        check_sampler(run, "host_samples", "host")

    if summary is None:
        report("FAIL", "hardware_metrics_detailed.json", "missing or unreadable: no summary was written")
        return
    if summary.get("schema") != "teasbench.hardware_metrics_detailed.v2":
        report("FAIL", "hardware_metrics_detailed.json", f"schema {summary.get('schema')}: re-run "
               "python3 -m gpu_metrics.summary on the run directory with this code")
        return
    source = summary.get("source") or {}
    report("PASS" if source.get("commit") else "WARN", "hardware_metrics_detailed.json",
           f"schema v2, node {summary.get('node')}, gpu_metrics from "
           f"{source.get('repo')} at {str(source.get('commit'))[:12]}" if source.get("commit")
           else "schema v2, but no source commit recorded")
    job = (summary.get("totals") or {}).get("gpu")
    if job:
        report("PASS", "whole job: GPU energy", f"{job['energy_j'] / 1000:.1f} kJ over "
               f"{job['duration_s']:.0f} s, {job['power_w']:.0f} W")
    check_timeline(run, summary, job)
    if target.is_dir():
        check_hardware_metrics(run, job)

    stages = {s["name"]: s for s in summary.get("stages", [])}
    missing = [s for s in STAGES if s not in stages]
    order = [s["name"] for s in summary.get("stages", []) if s["name"] in STAGES + OPTIONAL_STAGES]
    report("FAIL" if missing else "PASS", "stages",
           f"missing {missing}" if missing else
           ", ".join(f"{n} {stages[n]['duration_s']:.0f} s" for n in order))
    before, after = stages.get("loaded_baseline_before"), stages.get("loaded_baseline_after")
    if before and after:
        # The settled powers the breakdown used (the first seconds of each left out).
        bp = summary.get("baseline_power_w") or {}
        pb = (bp.get("loaded_baseline_before") or {}).get("gpu")
        pa = (bp.get("loaded_baseline_after") or {}).get("gpu")
        if pb and pa:
            change = (pa - pb) / pb
            # For information: the summary splits against the before pause only.
            report("PASS" if abs(change) <= 0.05 else "WARN", "loaded power after the benchmark",
                   f"{pb:.1f} W before, {pa:.1f} W after ({100 * change:+.1f}%)")
    if not (before or after):
        report("WARN", "loaded baseline stages", "none, so no loaded and active energy (loaded_baseline_seconds 0, "
               "or the server never came up)")

    gpus = sorted(k for k, d in summary.get("devices", {}).items() if d.get("backend") == GPU_BACKEND)
    if not gpus:
        report("FAIL", "GPU devices", "none in the summary")
    for name in order:
        s = stages.get(name)
        tot = (s.get("totals") or {}).get("gpu")
        low_cov = {k: round(d["coverage"], 2) for k, d in s["devices"].items() if d.get("coverage", 1) < 0.95}
        if tot is None:
            report("FAIL", f"{name}: GPU energy", "none")
            continue
        lo, hi = tot["energy_j_bounds"]
        width = (hi - lo) / tot["energy_j"] if tot["energy_j"] else float("inf")
        detail = (f"{tot['energy_j']:.0f} J, {tot['power_w']:.0f} W, bounds +-{100 * width / 2:.1f}%"
                  + (f", above idle {tot['energy_j'] - tot['idle_energy_j']:.0f} J"
                     if "idle_energy_j" in tot else "")
                  + (f", low coverage {low_cov}" if low_cov else ""))
        # Over 20 s or more the counter's ~100 ms steps should bound energy tightly.
        loose = s["duration_s"] >= 20 and width / 2 > 0.05
        report("WARN" if low_cov or loose else "PASS", f"{name}: GPU energy", detail)
        if name == "benchmark" and "active_energy_j" in tot:
            # Resident: keeping the model loaded. Active: the work. A negative
            # active energy means the ready stage drew more than the benchmark.
            report("PASS" if tot["active_energy_j"] > 0 else "WARN", "benchmark: GPU energy split",
                   f"idle {tot['idle_energy_j']:.0f} J + loaded {tot['loaded_energy_j']:.0f} J "
                   f"+ active {tot['active_energy_j']:.0f} J")

    idle, bench = stages.get("idle_baseline"), stages.get("benchmark")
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
            why = ((gpu_meta or {}).get("unsupported") or {}).get(g[len("gpu"):], {})
            why = why.get("sm_active_pct")
            report("PASS" if ok else "FAIL", f"{name}: GPM activity",
                   ", ".join(f"{k} {metrics[k]['mean']:.1f}%" for k in
                             ("sm_active_pct", "sm_occupancy_pct", "tensor_active_pct", "dram_bw_pct")
                             if "mean" in metrics.get(k, {}))
                   or "no GPM readings" + (f" (sampler: {why})" if why else ""))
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

    host = ((bench or {}).get("devices") or {}).get("host", {}).get("metrics", {})
    if "mean" in host.get("cpu_util_pct", {}):
        report("PASS", "benchmark: host CPU load and memory (whole node)",
               f"CPU {host['cpu_util_pct']['mean']:.0f}%, memory "
               f"{host.get('host_mem_used_bytes', {}).get('mean', 0) / 1e9:.0f} GB")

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
    elif bench and target.is_dir():
        # The job writes timings.json with jq, installed by apt at run time.
        report("WARN", "benchmark stage against timings.json client",
               "timings.json is missing, empty or has no client time, so the benchmark "
               "stage could not be checked against it (did jq fail to install?)")

    for w in summary.get("warnings", []):
        report("WARN", f"summary warning ({w.get('code')})", w.get("text"))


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
