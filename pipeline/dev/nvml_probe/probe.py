#!/usr/bin/env python3
"""Measure how this node's GPUs report energy and power through NVML.

The questions it answers decide the GPU metrics design (see README.md).
The first set ("v1" phases):

  - how often the energy counter (and instant power) actually updates,
    idle and under load;
  - what each NVML query costs;
  - whether polling the counter fast makes it under-count, compared with
    polling it slowly under the same load;
  - what nvmlFieldValue_t.timestamp means: the driver's update time, or the
    time of the query;
  - what nvmlDeviceGetSamples has buffered (power and utilisation samples
    with timestamps), and at what spacing;
  - how far the readings lag a known change in load (square-wave load).

The second set ("v2" phases), prompted by the first run's results:

  - whether nvmlDeviceGetSamples' 20 ms power samples are distinct
    measurements or a slower value repeated, whether they agree with the
    energy counter, and how sharply and how late they follow a square-wave
    load;
  - whether energy reads (about 4 ms each on H200) on different GPUs can run
    in parallel, from threads or from separate processes, and how much CPU
    time each read uses;
  - whether polling NVML slows the workload: throughput of compute-bound,
    launch-bound and CUDA-graph loads with and without a sampler running.

The core checks (energy update interval, read cost, under-count, lag,
parallel reads, interference) go through the gpu_metrics Backend interface, so
the same procedure characterises any backend: run it with --backend amdsmi
once that backend exists. Phases that use NVML-only calls (field value
timestamps, nvmlDeviceGetSamples) are skipped, and recorded as skipped, on any
other backend.

Run on a GPU node, with nothing else using the GPUs:

    python3 probe.py --out DIR [--backend nvml] [--phases all|v1|v2|NAME,...]

Writes raw data and report.json / report.txt to DIR, and prints the report.
Each phase is independent: one that fails is recorded and the rest still run.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
# gpu_metrics sits beside this script in the job bundle, or at pipeline/ in a
# checkout.
for root in (HERE, HERE.parents[1]):
    if (root / "gpu_metrics").is_dir():
        PACKAGE_ROOT = root
        sys.path.insert(0, str(root))
        break
else:
    sys.exit("cannot find the gpu_metrics package")

from gpu_metrics.backends import open_backend  # noqa: E402
from gpu_metrics.backends.nvml import VALUE_MEMBERS  # noqa: E402

import analyse  # noqa: E402

FIELD_ENERGY = 191         # NVML_FI_DEV_ENERGY
FIELD_POWER_INSTANT = 186  # NVML_FI_DEV_POWER_INSTANT
SAMPLE_TYPES = {"total_power": 0, "gpu_utilization": 1}  # NVML_*_SAMPLES
NVML_ERROR_NOT_FOUND = 6
FAST_METRICS = "energy_mj,power_instant_mw,power_mw"

LOAD_KINDS = ("big", "small", "graph")
# (window name, sampler metrics or None for every metric, sampler interval);
# a window with no interval runs no sampler.
INTERFERENCE_WINDOWS = (
    ("baseline", None, None),
    ("energy_fast", "energy_mj", 0.001),
    ("energy_20ms", "energy_mj", 0.02),
    ("all_1s", None, 1.0),
    ("all_fast", None, 0.001),
    ("baseline_end", None, None),
)
SAMPLER_SETTLE_S = 2.0  # time for a sampler to start before its window opens

V1_PHASES = ("call_cost_idle", "idle_fast", "load_fast", "load_slow", "call_cost_load",
             "fields_load", "get_samples_load", "square_fast")
V2_PHASES = ("samples_load", "parallel_energy", "square_samples",
             *(f"interference_{k}" for k in LOAD_KINDS))
PHASES = V1_PHASES + V2_PHASES
PHASE_GROUPS = {"all": PHASES, "v1": V1_PHASES, "v2": V2_PHASES}
# Phases that call NVML directly; skipped on any other backend.
NVML_ONLY_PHASES = ("fields_load", "get_samples_load", "samples_load", "square_samples")
LOAD_PHASES = ("load_fast", "load_slow", "call_cost_load", "fields_load",
               "get_samples_load", "samples_load", "parallel_energy")
SQUARE_PHASES = ("square_fast", "square_samples")


def log(message):
    print(f"[nvml_probe {time.strftime('%H:%M:%S')}] {message}", flush=True)


def summarise_us(seconds):
    us = sorted(s * 1e6 for s in seconds)
    if not us:
        return {"n": 0}
    return {"n": len(us), "median_us": statistics.median(us),
            "p90_us": us[int(0.9 * (len(us) - 1))], "max_us": us[-1]}


def parse_phases(text):
    wanted = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        names = PHASE_GROUPS.get(item, (item,))
        for name in names:
            if name not in PHASES:
                raise ValueError(f"unknown phase {name!r}; phases are {', '.join(PHASES)} "
                                 f"or the groups {', '.join(PHASE_GROUPS)}")
            if name not in wanted:
                wanted.append(name)
    return wanted


CGROUP = Path("/sys/fs/cgroup")
THROTTLE_KEYS = ("nr_periods", "nr_throttled", "throttled_usec")


def cpu_limit(root=CGROUP):
    """This container's CPU limit in cores, or None if unlimited or unknown."""
    try:  # cgroup v2: "<quota> <period>", or "max <period>"
        quota, period = (root / "cpu.max").read_text().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    except (OSError, ValueError):
        pass
    for d in ("cpu", "cpu,cpuacct"):  # cgroup v1
        try:
            quota = int((root / d / "cpu.cfs_quota_us").read_text())
            period = int((root / d / "cpu.cfs_period_us").read_text())
            return None if quota < 0 else quota / period
        except (OSError, ValueError):
            continue
    return None


def cpu_stat(root=CGROUP):
    """This container's CPU throttling counters: scheduler periods, periods
    in which it was throttled, and microseconds spent throttled. None if the
    cgroup files cannot be read."""
    for path, time_key, to_usec in ((root / "cpu.stat", "throttled_usec", 1.0),
                                    (root / "cpu" / "cpu.stat", "throttled_time", 1e-3),
                                    (root / "cpu,cpuacct" / "cpu.stat", "throttled_time", 1e-3)):
        try:
            fields = dict(line.split()[:2] for line in path.read_text().splitlines() if line.strip())
            return {"nr_periods": int(fields.get("nr_periods", 0)),
                    "nr_throttled": int(fields.get("nr_throttled", 0)),
                    "throttled_usec": int(fields[time_key]) * to_usec}
        except (OSError, ValueError, KeyError):
            continue
    return None


def throttle_delta(before, after):
    """Throttling between two cpu_stat() readings, or None if either is missing."""
    if not before or not after:
        return None
    return {k: after[k] - before[k] for k in THROTTLE_KEYS}


def nvml_error_code(exc):
    return getattr(exc, "value", None)


def read_energy(backend, device):
    """One energy read through the backend; raises if it gives no value."""
    values, errors = backend.read(device, ["energy_mj"])
    if "energy_mj" not in values:
        raise RuntimeError(f"energy_mj unreadable on device {device}: {errors.get('energy_mj')}")
    return values["energy_mj"]


def time_energy_calls(backend, device, end):
    """Read energy on one device back to back until `end`; per-call wall and
    thread CPU times."""
    wall, cpu = [], []
    while time.time() < end:
        t0, c0 = time.perf_counter(), time.thread_time()
        read_energy(backend, device)
        cpu.append(time.thread_time() - c0)
        wall.append(time.perf_counter() - t0)
    return wall, cpu


def energy_summary(wall, cpu, seconds):
    return {"wall": summarise_us(wall), "cpu": summarise_us(cpu),
            "calls_per_s": round(len(wall) / seconds, 1)}


def energy_worker(backend_name, gpu, seconds, start_at, out):
    """--energy-worker: read energy on one GPU from its own process."""
    backend, _ = open_backend(backend_name)
    try:
        time.sleep(max(0.0, start_at - time.time()))
        wall, cpu = time_energy_calls(backend, gpu, start_at + seconds)
    finally:
        backend.close()
    result = {"gpu": gpu, **energy_summary(wall, cpu, seconds)}
    Path(out).write_text(json.dumps(result))
    return 0


class Probe:
    def __init__(self, out, phase_s, square_period, warmup_s, phases,
                 parallel_s=5.0, interference_s=10.0, backend="nvml"):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.phase_s = phase_s
        self.square_period = square_period
        self.warmup_s = warmup_s
        self.wanted = list(phases)
        self.parallel_s = parallel_s
        self.interference_s = interference_s
        self.backend, attempts = open_backend(backend)
        # NVML-only phases use the library and device handles directly.
        self.nvml = getattr(self.backend, "_nvml", None) if self.backend.name == "nvml" else None
        self.handles = getattr(self.backend, "_handles", []) if self.nvml else []
        self.devices = self.backend.devices()
        self.n = len(self.devices)
        self.meta = {
            "host": os.environ.get("k8s_node_name") or os.uname().nodename,
            "backend": self.backend.name,
            "backend_attempts": attempts,
            "backend_info": self.backend.info(),
            "metric_sources": self.backend.metric_sources(),
            "devices": self.devices,
            "settings": {"phase_s": phase_s, "square_period_s": square_period,
                         "warmup_s": warmup_s, "parallel_s": parallel_s,
                         "interference_s": interference_s, "phases": self.wanted,
                         "cpu_limit_cores": cpu_limit(), "cpu_count": os.cpu_count()},
            "phases": {},
            "skipped": {},
            "errors": {},
            "samples_windows": {},
            "interference": {},
        }
        self._save_meta()

    def _save_meta(self):
        (self.out / "probe_meta.json").write_text(json.dumps(self.meta, indent=1))

    def want(self, *names):
        return any(n in self.wanted for n in names)

    def phase(self, name, fn, *args):
        if name not in self.wanted:
            return
        if name in NVML_ONLY_PHASES and self.nvml is None:
            self.meta["skipped"][name] = f"uses NVML-only calls; backend is {self.backend.name}"
            log(f"phase {name} skipped: NVML only")
            self._save_meta()
            return
        log(f"phase {name}")
        started = time.time()
        stat = cpu_stat()
        try:
            fn(*args)
        except Exception:
            self.meta["errors"][name] = traceback.format_exc()
            log(f"phase {name} FAILED:\n{self.meta['errors'][name]}")
        self.meta["phases"][name] = {"start": started, "end": time.time(),
                                     "cpu_throttle": throttle_delta(stat, cpu_stat())}
        self._save_meta()

    # -- phases ---------------------------------------------------------------

    def _time(self, fn, reps):
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return summarise_us(times)

    def call_cost(self, label, reps=200):
        """Time each metric's query on device 0, a whole read of every
        metric on every device, and an energy read with its CPU time; on
        NVML also the bare energy, field value and GetSamples calls."""
        names = [m.name for m in self.backend.metrics()]
        result = {"per_metric_device0": {}}
        for name in names:
            result["per_metric_device0"][name] = self._time(lambda: self.backend.read(0, [name]), reps)

        def read_all():
            for d in range(self.n):
                self.backend.read(d, names)
        result["all_metrics_all_devices"] = self._time(read_all, max(10, reps // 10))
        wall, cpu = [], []
        for _ in range(reps):
            t0, c0 = time.perf_counter(), time.thread_time()
            read_energy(self.backend, 0)
            cpu.append(time.thread_time() - c0)
            wall.append(time.perf_counter() - t0)
        result["energy_read"] = summarise_us(wall)
        result["energy_read_cpu"] = summarise_us(cpu)
        if self.nvml is None:
            (self.out / f"call_cost_{label}.json").write_text(json.dumps(result, indent=1))
            return
        n, h0 = self.nvml, self.handles[0]
        result["bare_energy_call"] = self._time(
            lambda: n.nvmlDeviceGetTotalEnergyConsumption(h0), reps)
        for key, ids in (("field_energy", [FIELD_ENERGY]),
                         ("field_power_instant", [FIELD_POWER_INSTANT]),
                         ("field_energy_and_power_instant", [FIELD_ENERGY, FIELD_POWER_INSTANT])):
            try:
                result[key] = self._time(lambda ids=ids: n.nvmlDeviceGetFieldValues(h0, ids), reps)
            except Exception as e:
                result[key] = {"error": str(e)}
        for kind, code in SAMPLE_TYPES.items():
            try:
                result[f"get_samples_{kind}"] = self._time(
                    lambda code=code: n.nvmlDeviceGetSamples(h0, code, 0), max(10, reps // 10))
            except Exception as e:
                result[f"get_samples_{kind}"] = {"error": str(e)}
        (self.out / f"call_cost_{label}.json").write_text(json.dumps(result, indent=1))

    def _sampler_cmd(self, out_name, metrics, interval, duration, every_tick=False):
        cmd = [sys.executable, "-m", "gpu_metrics", "--backend", self.backend.name,
               "--out", str(self.out / out_name), "--interval", str(interval),
               "--duration", str(duration)]
        if metrics:
            cmd += ["--metrics", metrics]
        if every_tick:
            cmd.append("--every-tick")
        return cmd

    def sampler(self, name, metrics, interval, every_tick=False):
        """Run the real gpu_metrics sampler for one phase."""
        cmd = self._sampler_cmd(f"{name}.csv", metrics, interval, self.phase_s, every_tick)
        subprocess.run(cmd, check=True, env=self._env(), timeout=self.phase_s * 3 + 60)

    def fields(self, seconds=3.0, interval=0.001):
        """Poll the energy and instant-power field values fast, keeping every
        query at which a value or its timestamp changed."""
        n_queries = 0
        last = {}
        with open(self.out / "fields.jsonl", "w") as f:
            end = time.time() + seconds
            while time.time() < end:
                for d, h in enumerate(self.handles):
                    t_query = time.time()
                    results = self.nvml.nvmlDeviceGetFieldValues(h, [FIELD_ENERGY, FIELD_POWER_INSTANT])
                    t_after = time.time()
                    n_queries += 1
                    row = {"gpu": d, "t_query": t_query, "t_after": t_after}
                    for key, r in zip(("energy", "power_instant"), results):
                        value = (getattr(r.value, VALUE_MEMBERS[r.valueType])
                                 if r.nvmlReturn == 0 and r.valueType in VALUE_MEMBERS else None)
                        row[key] = {"ret": r.nvmlReturn, "ts_us": r.timestamp,
                                    "latency_us": r.latencyUsec, "value": value}
                    state = tuple((row[k]["ts_us"], row[k]["value"]) for k in ("energy", "power_instant"))
                    if state != last.get(d):
                        f.write(json.dumps(row) + "\n")
                        last[d] = state
                time.sleep(interval)
        self.meta["fields_queries"] = n_queries

    def get_samples(self):
        """Fetch everything nvmlDeviceGetSamples has buffered."""
        out = {}
        for d, h in enumerate(self.handles):
            out[d] = {}
            for name, code in SAMPLE_TYPES.items():
                try:
                    value_type, samples = self.nvml.nvmlDeviceGetSamples(h, code, 0)
                    member = VALUE_MEMBERS.get(value_type, "uiVal")
                    out[d][name] = {
                        "fetched_at": time.time(),
                        "samples": [[s.timeStamp, getattr(s.sampleValue, member)] for s in samples],
                    }
                except Exception as e:
                    out[d][name] = {"error": str(e)}
        (self.out / "get_samples.json").write_text(json.dumps(out))

    def _energy_now(self):
        """{gpu: (time, mJ)} read once per GPU; the time is the call's midpoint."""
        result = {}
        for d in range(self.n):
            t0 = time.time()
            e = read_energy(self.backend, d)
            result[d] = ((t0 + time.time()) / 2, e)
        return result

    def drain_samples(self, label, seconds=None, every=0.5):
        """Fetch nvmlDeviceGetSamples every `every` seconds, asking each time
        only for samples newer than the last one seen, so the driver's buffer
        (about 2.4 s of power samples on H200) is collected without gaps.
        Reads the energy counter at both ends of the window, to compare with
        the samples' mean power."""
        seconds = seconds or self.phase_s
        since = {(d, k): 0 for d in range(len(self.handles)) for k in SAMPLE_TYPES}
        errors = {}
        start_energy = self._energy_now()
        start = time.time()
        end = start + seconds
        with open(self.out / f"{label}.jsonl", "w") as f:
            while True:
                for d, h in enumerate(self.handles):
                    for kind, code in SAMPLE_TYPES.items():
                        t0 = time.time()
                        try:
                            value_type, samples = self.nvml.nvmlDeviceGetSamples(h, code, since[d, kind])
                        except Exception as e:
                            if nvml_error_code(e) == NVML_ERROR_NOT_FOUND:
                                value_type, samples = None, []
                            else:
                                errors.setdefault(f"gpu{d} {kind}", str(e))
                                continue
                        call_s = time.time() - t0
                        member = VALUE_MEMBERS.get(value_type, "uiVal")
                        new = [[s.timeStamp, getattr(s.sampleValue, member)]
                               for s in samples if s.timeStamp > since[d, kind]]
                        if new:
                            since[d, kind] = max(ts for ts, _ in new)
                        f.write(json.dumps({"gpu": d, "kind": kind, "fetched_at": t0,
                                            "call_s": call_s, "samples": new}) + "\n")
                if time.time() >= end:
                    break
                time.sleep(every)
        stop = time.time()
        end_energy = self._energy_now()
        self.meta["samples_windows"][label] = {
            "start": start, "end": stop, "errors": errors,
            "energy": {d: {"t0": start_energy[d][0], "e0_mj": start_energy[d][1],
                           "t1": end_energy[d][0], "e1_mj": end_energy[d][1]}
                       for d in start_energy},
        }

    def _energy_threads(self, devices, seconds):
        """Read energy back to back on each of `devices`, one thread each, all
        starting together."""
        start_at = time.time() + 0.2
        end = start_at + seconds
        results = {}

        def work(d):
            time.sleep(max(0.0, start_at - time.time()))
            results[d] = time_energy_calls(self.backend, d, end)

        threads = [threading.Thread(target=work, args=(d,)) for d in devices]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return {d: energy_summary(*results[d], seconds) for d in devices}

    def _energy_processes(self, seconds):
        """The same, from one process per GPU."""
        start_at = time.time() + 5.0  # leaves time for Python and nvmlInit
        procs, paths = [], []
        for d in range(self.n):
            path = self.out / f"parallel_energy_worker{d}.json"
            paths.append(path)
            procs.append(subprocess.Popen(
                [sys.executable, str(HERE / "probe.py"), "--backend", self.backend.name,
                 "--energy-worker", str(d),
                 "--seconds", str(seconds), "--start-at", str(start_at), "--out", str(path)],
                env=self._env()))
        result = {}
        for d, (p, path) in enumerate(zip(procs, paths)):
            p.wait(timeout=seconds + 120)
            result[d] = json.loads(path.read_text()) if path.exists() else {"error": f"exit {p.returncode}"}
        return result

    def parallel_energy(self):
        """Energy-read cost on each GPU alone, then on every GPU at once from
        threads and from processes, then a sequential sweep of every GPU."""
        s = self.parallel_s
        n = self.n
        result = {"seconds": s, "solo": {}, "threads": None, "processes": None}
        for d in range(n):
            result["solo"][d] = self._energy_threads([d], s)[d]
        result["threads"] = self._energy_threads(list(range(n)), s)
        try:
            result["processes"] = self._energy_processes(s)
        except Exception as e:
            result["processes"] = {"error": str(e)}
        sweeps = []
        end = time.time() + s
        while time.time() < end:
            t0 = time.perf_counter()
            for d in range(n):
                read_energy(self.backend, d)
            sweeps.append(time.perf_counter() - t0)
        result["sequential_sweep"] = summarise_us(sweeps)
        (self.out / "parallel_energy.json").write_text(json.dumps(result, indent=1))

    def interference(self, kind):
        """Run a constant load of one kind, logging its throughput, through a
        series of windows: none, then each with a different sampler running
        alongside, then none again."""
        procs = self.start_load(duration=3600, kind=kind, report=f"interference_{kind}")
        windows = []
        self.meta["interference"][kind] = windows
        try:
            log(f"warming up the {kind} load for {self.warmup_s}s")
            time.sleep(self.warmup_s)
            for name, metrics, interval in INTERFERENCE_WINDOWS:
                sampler = None
                if interval is not None:
                    cmd = self._sampler_cmd(f"interference_{kind}_{name}.csv", metrics, interval,
                                            self.interference_s + SAMPLER_SETTLE_S + 30)
                    sampler = subprocess.Popen(cmd, env=self._env())
                    time.sleep(SAMPLER_SETTLE_S)
                stat = cpu_stat()
                start = time.time()
                time.sleep(self.interference_s)
                end = time.time()
                window = {"name": name, "metrics": metrics or "all", "interval": interval,
                          "start": start, "end": end,
                          "cpu_throttle": throttle_delta(stat, cpu_stat())}
                if sampler is not None:
                    sampler.terminate()
                    try:
                        window["sampler_exit"] = sampler.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        sampler.kill()
                        window["sampler_exit"] = "killed"
                windows.append(window)
                self._save_meta()
        finally:
            self.stop_load(procs)

    # -- load -----------------------------------------------------------------

    def _env(self, **extra):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(PACKAGE_ROOT), env.get("PYTHONPATH")) if p)
        env.update(extra)
        return env

    def start_load(self, duration, period=None, tag="load", kind="big", report=None):
        procs = []
        for d in self.devices:
            cmd = [sys.executable, str(HERE / "load.py"), "--duration", str(duration),
                   "--kind", kind]
            if period is not None:
                cmd += ["--period", str(period), "--log", str(self.out / f"{tag}_gpu{d['index']}.jsonl")]
            if report is not None:
                cmd += ["--report", str(self.out / f"{report}_gpu{d['index']}.jsonl")]
            # Select the GPU by UUID where known: CUDA's own index order need
            # not match the monitoring library's.
            procs.append(subprocess.Popen(
                cmd, env=self._env(CUDA_VISIBLE_DEVICES=str(d.get("uuid") or d["index"]))))
        return procs

    @staticmethod
    def stop_load(procs):
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()

    # -- the run --------------------------------------------------------------

    def run(self):
        self.phase("call_cost_idle", self.call_cost, "idle")
        self.phase("idle_fast", self.sampler, "idle_fast", FAST_METRICS, 0.001)

        if self.want(*LOAD_PHASES):
            load = self.start_load(duration=3600)
            try:
                log(f"warming up under load for {self.warmup_s}s")
                time.sleep(self.warmup_s)
                self.phase("load_fast", self.sampler, "load_fast", FAST_METRICS, 0.001)
                self.phase("load_slow", self.sampler, "load_slow", FAST_METRICS, 1.0, True)
                self.phase("call_cost_load", self.call_cost, "load")
                self.phase("fields_load", self.fields)
                self.phase("get_samples_load", self.get_samples)
                self.phase("samples_load", self.drain_samples, "samples_load")
                self.phase("parallel_energy", self.parallel_energy)
            finally:
                self.stop_load(load)

        if self.want(*SQUARE_PHASES):
            log(f"cooling down for {self.warmup_s}s")
            time.sleep(self.warmup_s)
            # The square wave starts on the next whole period, so give it
            # time to align before the first window opens, and run it past
            # the last.
            n = sum(self.want(p) for p in SQUARE_PHASES)
            square = self.start_load(duration=n * (self.phase_s + 10) + 4 * self.square_period + 10,
                                     period=self.square_period, tag="square")
            try:
                time.sleep(2 * self.square_period)
                self.phase("square_fast", self.sampler, "square_fast", FAST_METRICS, 0.001)
                self.phase("square_samples", self.drain_samples, "square_samples")
            finally:
                self.stop_load(square)

        for kind in LOAD_KINDS:
            if self.want(f"interference_{kind}"):
                log(f"cooling down for {self.warmup_s}s")
                time.sleep(self.warmup_s)
                self.phase(f"interference_{kind}", self.interference, kind)
        self.backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", default="nvml",
                        help="gpu_metrics backend to characterise (default: nvml)")
    parser.add_argument("--phases", default="all",
                        help=f"comma-separated phase names, or the groups {', '.join(PHASE_GROUPS)} "
                             "(default: all)")
    parser.add_argument("--phase-seconds", type=float, default=30.0)
    parser.add_argument("--square-period", type=float, default=1.0)
    parser.add_argument("--warmup-seconds", type=float, default=10.0)
    parser.add_argument("--parallel-seconds", type=float, default=5.0)
    parser.add_argument("--interference-seconds", type=float, default=10.0)
    # Internal: one process of the parallel_energy phase.
    parser.add_argument("--energy-worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--seconds", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--start-at", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.energy_worker is not None:
        return energy_worker(args.backend, args.energy_worker, args.seconds, args.start_at, args.out)
    try:
        phases = parse_phases(args.phases)
    except ValueError as e:
        parser.error(str(e))
    probe = Probe(args.out, args.phase_seconds, args.square_period, args.warmup_seconds,
                  phases, args.parallel_seconds, args.interference_seconds, args.backend)
    probe.run()
    report = analyse.analyse(args.out)
    print(analyse.render(report), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
