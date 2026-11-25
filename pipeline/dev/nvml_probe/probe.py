#!/usr/bin/env python3
"""Measure how this node's GPUs report energy and power through NVML.

The questions it answers decide the GPU metrics design (see README.md):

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

Run on a GPU node, with nothing else using the GPUs:

    python3 probe.py --out DIR [--phase-seconds 30] [--square-period 1.0]

Writes raw data and report.json / report.txt to DIR, and prints the report.
Each phase is independent: one that fails is recorded and the rest still run.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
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

from gpu_metrics.backends.nvml import VALUE_MEMBERS, NvmlBackend  # noqa: E402

import analyse  # noqa: E402

FIELD_ENERGY = 191         # NVML_FI_DEV_ENERGY
FIELD_POWER_INSTANT = 186  # NVML_FI_DEV_POWER_INSTANT
SAMPLE_TYPES = {"total_power": 0, "gpu_utilization": 1}  # NVML_*_SAMPLES
FAST_METRICS = "energy_mj,power_instant_mw,power_mw"


def log(message):
    print(f"[nvml_probe {time.strftime('%H:%M:%S')}] {message}", flush=True)


def summarise_us(seconds):
    us = sorted(s * 1e6 for s in seconds)
    return {"n": len(us), "median_us": statistics.median(us),
            "p90_us": us[int(0.9 * (len(us) - 1))], "max_us": us[-1]}


class Probe:
    def __init__(self, out, phase_s, square_period, warmup_s):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.phase_s = phase_s
        self.square_period = square_period
        self.warmup_s = warmup_s
        self.backend = NvmlBackend()
        self.backend.open()
        self.nvml = self.backend._nvml
        self.handles = self.backend._handles
        self.devices = self.backend.devices()
        self.meta = {
            "host": os.environ.get("k8s_node_name") or os.uname().nodename,
            "backend_info": self.backend.info(),
            "devices": self.devices,
            "settings": {"phase_s": phase_s, "square_period_s": square_period,
                         "warmup_s": warmup_s},
            "phases": {},
            "errors": {},
        }
        self._save_meta()

    def _save_meta(self):
        (self.out / "probe_meta.json").write_text(json.dumps(self.meta, indent=1))

    def phase(self, name, fn, *args):
        log(f"phase {name}")
        started = time.time()
        try:
            fn(*args)
        except Exception:
            self.meta["errors"][name] = traceback.format_exc()
            log(f"phase {name} FAILED:\n{self.meta['errors'][name]}")
        self.meta["phases"][name] = {"start": started, "end": time.time()}
        self._save_meta()

    # -- phases ---------------------------------------------------------------

    def call_cost(self, label, reps=200):
        """Time each metric's query on device 0, a whole read of every
        metric on every device, and the bare energy call."""
        names = [m.name for m in self.backend.metrics()]
        result = {"per_metric_device0": {}, "all_metrics_all_devices": None,
                  "bare_energy_call": None}
        for name in names:
            times = []
            for _ in range(reps):
                t0 = time.perf_counter()
                self.backend.read(0, [name])
                times.append(time.perf_counter() - t0)
            result["per_metric_device0"][name] = summarise_us(times)
        times = []
        for _ in range(max(10, reps // 10)):
            t0 = time.perf_counter()
            for d in range(len(self.handles)):
                self.backend.read(d, names)
            times.append(time.perf_counter() - t0)
        result["all_metrics_all_devices"] = summarise_us(times)
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handles[0])
            times.append(time.perf_counter() - t0)
        result["bare_energy_call"] = summarise_us(times)
        (self.out / f"call_cost_{label}.json").write_text(json.dumps(result, indent=1))

    def sampler(self, name, metrics, interval, every_tick=False):
        """Run the real gpu_metrics sampler for one phase."""
        cmd = [sys.executable, "-m", "gpu_metrics", "--backend", "nvml",
               "--out", str(self.out / f"{name}.csv"), "--metrics", metrics,
               "--interval", str(interval), "--duration", str(self.phase_s)]
        if every_tick:
            cmd.append("--every-tick")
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

    # -- load -----------------------------------------------------------------

    def _env(self, **extra):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(PACKAGE_ROOT), env.get("PYTHONPATH")) if p)
        env.update(extra)
        return env

    def start_load(self, duration, period=None, tag="load"):
        procs = []
        for d in self.devices:
            cmd = [sys.executable, str(HERE / "load.py"), "--duration", str(duration)]
            if period is not None:
                cmd += ["--period", str(period), "--log", str(self.out / f"{tag}_gpu{d['index']}.jsonl")]
            procs.append(subprocess.Popen(cmd, env=self._env(CUDA_VISIBLE_DEVICES=d["uuid"])))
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

        load = self.start_load(duration=3600)
        try:
            log(f"warming up under load for {self.warmup_s}s")
            time.sleep(self.warmup_s)
            self.phase("load_fast", self.sampler, "load_fast", FAST_METRICS, 0.001)
            self.phase("load_slow", self.sampler, "load_slow", FAST_METRICS, 1.0, True)
            self.phase("call_cost_load", self.call_cost, "load")
            self.phase("fields_load", self.fields)
            self.phase("get_samples_load", self.get_samples)
        finally:
            self.stop_load(load)

        log(f"cooling down for {self.warmup_s}s")
        time.sleep(self.warmup_s)
        # The square wave starts on the next whole period, so give it time to
        # align before the sampler window opens, and run it past the window.
        square = self.start_load(duration=self.phase_s + 4 * self.square_period + 10,
                                 period=self.square_period, tag="square")
        try:
            self.phase("square_fast", self.sampler, "square_fast", FAST_METRICS, 0.001)
        finally:
            self.stop_load(square)
        self.backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--phase-seconds", type=float, default=30.0)
    parser.add_argument("--square-period", type=float, default=1.0)
    parser.add_argument("--warmup-seconds", type=float, default=10.0)
    args = parser.parse_args()

    probe = Probe(args.out, args.phase_seconds, args.square_period, args.warmup_seconds)
    probe.run()
    report = analyse.analyse(args.out)
    print(analyse.render(report), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
