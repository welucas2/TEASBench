"""Tests for run-level GPU metrics: stage marks (gpu_metrics.stages), the
per-stage summary (gpu_metrics.summary) and the host backend.

No GPU needed: samples files are written directly in the sampler's format,
and the host backend reads a fake /proc and /sys tree.
"""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parents[1] / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

from gpu_metrics import stages, summary  # noqa: E402
from gpu_metrics.backends.base import BackendUnavailable  # noqa: E402
from gpu_metrics.backends.host import HostBackend  # noqa: E402
from gpu_metrics.metrics import CATALOGUE  # noqa: E402
from gpu_metrics.samples import SamplesWriter, meta_path_for, write_meta  # noqa: E402

T0 = 1_764_000_000.0


def write_samples(path, rows, columns, backend="nvml", interval=0.1, devices=None,
                  gaps=(), extra_meta=None):
    """A samples file and its metadata, as the sampler would write them."""
    writer = SamplesWriter(path, columns)
    for t, gpu, values in rows:
        writer.write(t, gpu, values)
    writer.close()
    gpus = sorted({g for _, g, _ in rows})
    write_meta(meta_path_for(path), {
        "schema": "teasbench.hardware_samples.v2", "status": "stopped", "backend": backend,
        "samples_file": Path(path).name,
        "devices": devices or [{"index": g} for g in gpus],
        "metrics": [CATALOGUE[c].as_dict() for c in columns],
        "settings": {"interval_s": interval, "heartbeat_s": 1.0},
        "stats": {"tick_s_mean": 0.004, "gaps": [list(g) for g in gaps]},
        **(extra_meta or {})})
    return path


def energy_rows(watts, start, end, gpu=0, poll=0.1, step=0.1, offset=0.03):
    """Rows of a counter that steps every `step` s, polled every `poll` s, for a
    GPU drawing watts(t) watts. Returns rows and the exact energy function (J)."""
    def energy(t):  # midpoint integration, fine enough for tests
        n = max(1, int((t - (start - 1)) / 0.001))
        dt = (t - (start - 1)) / n
        return sum(watts(start - 1 + (i + 0.5) * dt) for i in range(n)) * dt

    rows, last, t = [], None, start
    while t <= end + 1e-9:
        update = start - 1 + offset + step * int((t - (start - 1) - offset) / step)
        value = int(energy(update) * 1000)
        if value != last:
            rows.append((t, gpu, {"energy_mj": value}))
            last = value
        t += poll
    return rows, energy


class StagesTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "stages.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_marks_make_contiguous_stages_and_spans_stand_alone(self):
        """Expected: each mark starts a stage that runs to the next mark; an end
        mark closes the last; explicit spans are kept as given; a last stage
        with no end is left open.

        Check: marks a, b, end, a span, then mark c."""
        stages.mark(self.path, "a", 10.0)
        stages.mark(self.path, "b", 12.0)
        stages.mark(self.path, None, 15.0)
        with open(self.path, "a") as f:
            f.write(json.dumps({"name": "tool", "start": 11.0, "end": 11.5}) + "\n")
        stages.mark(self.path, "c", 20.0)
        self.assertEqual(stages.load(self.path),
                         [("a", 10.0, 12.0), ("b", 12.0, 15.0), ("tool", 11.0, 11.5),
                          ("c", 20.0, None)])

    def test_marking_never_fails_the_run(self):
        """Expected: the command line exits 0 even when it cannot mark, so a job
        script is never stopped by it.

        Check: mark into a missing directory."""
        result = subprocess.run(
            [sys.executable, "-m", "gpu_metrics.stages", "--file",
             str(Path(self.tmp.name) / "missing" / "s.jsonl"), "benchmark"],
            env={"PYTHONPATH": str(PIPELINE_DIR)}, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0)
        self.assertIn("could not mark", result.stderr)


class SummaryTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.stages = self.dir / "stages.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def mark(self, *marks):
        for name, t in marks:
            stages.mark(self.stages, name, t)

    def test_stage_energy_with_bounds_and_baseline(self):
        """Expected: each stage's energy is the counter's change across it,
        interpolated at each end, with bounds from the readings either side
        that contain the true energy; with an idle stage, every stage gets its
        idle energy (the idle stage's power x duration).

        Check: a GPU at 100 W for 2 s, then 400 W for 3 s; counter steps
        every 100 ms."""
        def watts(t):
            return 100.0 if t < T0 + 2 else 400.0
        rows, energy = energy_rows(watts, T0, T0 + 6)
        samples = write_samples(self.dir / "g.csv", rows, ["energy_mj"])
        self.mark(("idle", T0 + 0.5), ("benchmark", T0 + 2.0), (None, T0 + 5.0))
        r = summary.summarise([samples], self.stages, idle_baseline_stage="idle")
        idle, bench = r["stages"]
        truth = energy(T0 + 5.0) - energy(T0 + 2.0)
        d = bench["devices"]["gpu0"]
        lo, hi = d["energy_j_bounds"]
        self.assertLessEqual(lo, truth)
        self.assertGreaterEqual(hi, truth)
        self.assertAlmostEqual(d["energy_j"], truth, delta=0.02 * truth)
        self.assertAlmostEqual(d["power_w"], 400.0, delta=8.0)
        self.assertAlmostEqual(idle["devices"]["gpu0"]["power_w"], 100.0, delta=8.0)
        self.assertNotIn("dynamic_energy_j", d)
        self.assertAlmostEqual(d["idle_energy_j"] / 3.0, idle["devices"]["gpu0"]["power_w"])
        self.assertAlmostEqual(bench["totals"]["gpu"]["energy_j"], d["energy_j"])
        self.assertEqual(bench["totals"]["gpu"]["backend"], "nvml")

    def test_loaded_baseline_splits_energy_into_idle_loaded_and_active(self):
        """Expected: with a loaded baseline stage too, every stage from it
        onward splits its energy into idle (the idle baseline's power), loaded
        (the loaded baseline's power above idle) and active (the rest), which
        add up to its energy; earlier stages are not split; a missing loaded
        baseline stage is a warning, not an error, and one without an idle
        baseline stage is an error.

        Check: a GPU at 80 W idle, 130 W loaded and waiting, then 300 W
        working, with counter steps every 100 ms."""
        def watts(t):
            return 80.0 if t < T0 + 2 else 130.0 if t < T0 + 4 else 300.0
        rows, energy = energy_rows(watts, T0, T0 + 7)
        samples = write_samples(self.dir / "g.csv", rows, ["energy_mj"])
        self.mark(("idle", T0 + 0.5), ("ready", T0 + 2.0), ("benchmark", T0 + 4.0),
                  (None, T0 + 6.0))
        r = summary.summarise([samples], self.stages, idle_baseline_stage="idle", loaded_baseline_stage="ready")
        self.assertEqual((r["idle_baseline_stage"], r["loaded_baseline_stage"]), ("idle", "ready"))
        idle, ready, bench = r["stages"]
        self.assertNotIn("loaded_energy_j", idle["devices"]["gpu0"])
        for part in (bench["devices"]["gpu0"], bench["totals"]["gpu"]):
            self.assertAlmostEqual(part["idle_energy_j"] + part["loaded_energy_j"]
                                   + part["active_energy_j"], part["energy_j"], places=6)
            # Power steps right at the stage marks, and the counter steps every
            # 100 ms, so each end of a stage is off by up to a step's worth.
            self.assertAlmostEqual(part["loaded_energy_j"], 50.0 * 2, delta=12.0)
            self.assertAlmostEqual(part["active_energy_j"], 170.0 * 2, delta=12.0)
        self.assertAlmostEqual(ready["totals"]["gpu"]["active_energy_j"], 0.0, places=6)
        r = summary.summarise([samples], self.stages, idle_baseline_stage="idle", loaded_baseline_stage="warm")
        self.assertTrue(any(w["code"] == "no_loaded_baseline_stage" and "'warm'" in w["text"]
                            for w in r["warnings"]))
        self.assertIsNone(r["loaded_baseline_stage"])
        self.assertNotIn("loaded_energy_j", r["stages"][2]["totals"]["gpu"])
        with self.assertRaisesRegex(ValueError, "needs an idle baseline stage"):
            summary.summarise([samples], self.stages, loaded_baseline_stage="ready")

    def test_loaded_baseline_before_splits_and_the_one_after_is_only_reported(self):
        """Expected: the loaded baseline before the benchmark sets loaded power,
        applied from it on, so its own active energy is zero; another baseline
        (the loaded pause after the benchmark) is measured and reported in
        baseline_power_w but not used, with no warning however far apart the
        two are; each baseline's power leaves out its first settling seconds,
        so the stage before it (smeared across the boundary) does not leak
        in; a missing other baseline is a warning.

        Check: idle at 80 W, loaded 120 W before and 130 W after a 300 W
        benchmark, with a 0.5 s settling time in 2 s stages; then naming an
        other baseline that was never marked."""
        def watts(t):
            return (80.0 if t < T0 + 2 else 120.0 if t < T0 + 4
                    else 300.0 if t < T0 + 6 else 130.0)
        rows, _ = energy_rows(watts, T0, T0 + 9)
        samples = write_samples(self.dir / "g.csv", rows, ["energy_mj"])
        self.mark(("idle", T0 + 0.5), ("before", T0 + 2.0), ("benchmark", T0 + 4.0),
                  ("after", T0 + 6.0), (None, T0 + 8.0))
        r = summary.summarise([samples], self.stages, idle_baseline_stage="idle",
                              loaded_baseline_stage="before", other_baseline_stages=["after"],
                              baseline_settle_s=0.5)
        self.assertEqual((r["loaded_baseline_stage"], r["other_baseline_stages"]), ("before", ["after"]))
        bp = r["baseline_power_w"]
        self.assertEqual(r["baseline_settle_s"], 0.5)
        self.assertEqual(list(bp), ["idle", "before", "after"])
        self.assertAlmostEqual(bp["idle"]["gpu"], 80.0, delta=0.1)
        self.assertAlmostEqual(bp["before"]["gpu"], 120.0, delta=0.1)
        self.assertAlmostEqual(bp["after"]["gpu"], 130.0, delta=0.1)
        bench = r["stages"][2]["totals"]["gpu"]
        self.assertAlmostEqual(bench["loaded_energy_j"], (120.0 - 80.0) * 2.0, delta=0.5)
        self.assertAlmostEqual(bench["active_energy_j"], bench["energy_j"] - 120.0 * 2.0, delta=0.5)
        self.assertNotIn("loaded_energy_j", r["stages"][0]["totals"]["gpu"])
        self.assertAlmostEqual(r["stages"][1]["totals"]["gpu"]["active_energy_j"],
                               r["stages"][1]["totals"]["gpu"]["energy_j"] - 120.0 * 2.0, delta=0.5)
        self.assertEqual(r["warnings"], [])
        r = summary.summarise([samples], self.stages, idle_baseline_stage="idle",
                              loaded_baseline_stage="before", other_baseline_stages=["later"])
        self.assertEqual(r["other_baseline_stages"], [])
        self.assertTrue(any(w["code"] == "no_other_baseline_stage" for w in r["warnings"]))

    def test_provenance_paths_sources_and_whole_job_totals(self):
        """Expected: the summary records where its code came from (repository
        and commit parsed from a GitHub archive URL) and the node; with a run
        directory given, file paths are relative to it; each device lists the
        file each metric came from and the backend call behind it; the
        whole-job totals add up the stages, with loaded and active energy
        from the loaded baseline on.

        Check: a run directory with a sampler's metadata naming its calls,
        and idle baseline, loaded baseline and benchmark stages."""
        def watts(t):
            return 80.0 if t < T0 + 2 else 130.0 if t < T0 + 4 else 300.0
        rows, _ = energy_rows(watts, T0, T0 + 7)
        samples = write_samples(self.dir / "g.csv", rows, ["energy_mj"],
                                extra_meta={"metric_sources": {"energy_mj": "nvmlDeviceGetTotalEnergyConsumption"}})
        self.mark(("idle", T0 + 0.5), ("ready", T0 + 2.0), ("benchmark", T0 + 4.0), (None, T0 + 6.0))
        url = "https://github.com/someone/TEASBench/archive/" + "a" * 40 + ".tar.gz"
        r = summary.summarise([samples], self.stages, idle_baseline_stage="idle", loaded_baseline_stage="ready",
                              source=url, node="gpu8-vm01", base_dir=self.dir)
        self.assertEqual(r["source"], {"url": url, "repo": "https://github.com/someone/TEASBench",
                                       "commit": "a" * 40})
        self.assertEqual(r["node"], "gpu8-vm01")
        self.assertEqual(r["inputs"]["stages"], "stages.jsonl")
        self.assertEqual([f["path"] for f in r["inputs"]["samples"]], ["g.csv"])
        dev = r["devices"]["gpu0"]
        self.assertEqual(dev["metric_files"], {"energy_mj": "g.csv"})
        self.assertEqual(dev["metric_sources"], {"energy_mj": "nvmlDeviceGetTotalEnergyConsumption"})
        job, stages_ = r["totals"]["gpu"], r["stages"]
        self.assertAlmostEqual(job["energy_j"], sum(s["totals"]["gpu"]["energy_j"] for s in stages_))
        self.assertAlmostEqual(job["duration_s"], 5.5)
        self.assertAlmostEqual(job["active_energy_j"],
                               sum(s["totals"]["gpu"]["active_energy_j"] for s in stages_[1:]))
        self.assertAlmostEqual(job["power_w"], job["energy_j"] / 5.5)
        self.assertEqual(summary.parse_source("file:///x.tar.gz"), {"url": "file:///x.tar.gz"})

    def busy_run(self):
        """Readings each second for 20 s: 80 W idle until 2 s, 130 W loaded
        and waiting until 10 s, then busy at 300 W (utilisation 80%, SM
        active 40%) from 13 s to 17 s, idle again at 130 W; stages idle
        (0-2 s), ready (2-10 s), benchmark (10-19 s)."""
        rows, e = [], 0.0
        for i in range(21):
            t = T0 + i
            busy = 13 < i <= 17      # a reading covers the second before it
            w = 80.0 if i <= 2 else 300.0 if busy else 130.0
            if i:
                e += w * 1000.0      # mJ over the second before this reading
            rows.append((t, 0, {"energy_mj": round(e), "util_gpu_pct": 80.0 if busy else 0.0,
                                "sm_active_pct": 40.0 if busy else 0.0,
                                "violation_power_ns": 0}))
        write_samples(self.dir / "g.csv", rows, ["energy_mj", "util_gpu_pct", "sm_active_pct",
                                                  "violation_power_ns"], interval=1.0)
        self.mark(("idle", T0), ("ready", T0 + 2), ("benchmark", T0 + 10), (None, T0 + 19))
        return self.dir / "g.csv"

    def test_stage_figures_are_averages_over_the_whole_stage(self):
        """Expected: each stage's GPU totals give its peak power over any one
        second and, over the whole stage (no search for when the GPU was
        busy), each activity reading's time-weighted mean and the share of
        the stage the clocks were held down; readings no GPU reports are
        null. With two GPUs, peak power adds them and the percentages average
        them.

        Check: a GPU busy at 300 W (utilisation 80%, SM active 40%) for 4 s of
        a 9 s benchmark; then a second GPU beside it, busy at 100 W with
        utilisation 40% over the same 4 s."""
        samples = self.busy_run()
        r = summary.summarise([samples], self.stages, idle_baseline_stage="idle",
                              loaded_baseline_stage="ready")
        idle, _, bench = (s["totals"]["gpu"] for s in r["stages"])
        self.assertAlmostEqual(bench["peak_power_w"], 300.0, delta=0.5)
        a = bench["gpu_activity"]
        self.assertAlmostEqual(a["any_kernel_running_pct"], 80.0 * 4 / 9, places=6)
        self.assertAlmostEqual(a["compute_units_busy_pct"], 40.0 * 4 / 9, places=6)
        self.assertIsNone(a["tensor_cores_busy_pct"])
        self.assertIsNone(a["memory_bandwidth_used_pct"])
        self.assertEqual(bench["clocks_held_down"], {"by_power_limit_pct": 0.0,
                                                     "by_thermal_limit_pct": None})
        self.assertEqual(idle["gpu_activity"]["any_kernel_running_pct"], 0.0)
        self.assertAlmostEqual(idle["peak_power_w"], 80.0, delta=0.5)
        self.assertNotIn("active_period", r["stages"][2])

        rows = []
        for i in range(21):
            busy = 13 < i <= 17
            for gpu, w, util in ((0, 300.0, 80.0), (1, 100.0, 40.0)):
                energy = sum((w if 13 < j <= 17 else 50.0) for j in range(1, i + 1)) * 1000.0
                rows.append((T0 + i, gpu, {"energy_mj": round(energy),
                                           "util_gpu_pct": util if busy else 0.0}))
        two = write_samples(self.dir / "two.csv", rows, ["energy_mj", "util_gpu_pct"], interval=1.0)
        bench = summary.summarise([two], self.stages)["stages"][2]["totals"]["gpu"]
        self.assertAlmostEqual(bench["peak_power_w"], 400.0, delta=0.5)
        self.assertAlmostEqual(bench["gpu_activity"]["any_kernel_running_pct"], 60.0 * 4 / 9,
                               places=6)

    def test_hardware_metrics_selects_rounds_and_adds_up(self):
        """Expected: hardware_metrics.json takes each stage's duration, energy,
        mean power and peak memory from the summary; the benchmark also gets
        its peak power, GPU activity and clocks held down, rounded, and no
        active period; its energy breakdown adds up exactly to its energy
        after rounding; energy per token, output token and request come from
        the active energy and MoE-CAP's counts; without counts they are null,
        with a warning.

        Check: the busy run with 1000 input and 500 output tokens over 10
        requests, then with no metrics.json."""
        from gpu_metrics import hardware_metrics
        samples = self.busy_run()
        r = summary.summarise([samples], self.stages, idle_baseline_stage="idle",
                              loaded_baseline_stage="ready")
        moe_cap = {"batch_token_profile": {"prefill_tokens": 1000, "decode_generated_tokens": 500},
                   "quality": {"completed": 10}}
        em = hardware_metrics.build(r, moe_cap)
        self.assertEqual(em["schema"], "teasbench.hardware_metrics.v2")
        self.assertEqual(list(em["baseline_power_w"]), ["idle", "ready"])
        self.assertEqual(list(em["stages"]), ["idle", "ready", "benchmark"])
        b = em["stages"]["benchmark"]
        self.assertEqual(sum(b["energy_breakdown_j"].values()), b["energy_j"])
        self.assertEqual(list(b)[:6], ["duration_s", "energy_j", "mean_power_w", "peak_power_w",
                                       "peak_memory_per_gpu_gb", "peak_memory_all_gpus_gb"])
        self.assertEqual(b["peak_power_w"], 300.0)
        self.assertEqual(b["gpu_activity"], {"any_kernel_running_pct": 35.6,
                                             "compute_units_busy_pct": 17.8,
                                             "tensor_cores_busy_pct": None,
                                             "memory_bandwidth_used_pct": None})
        self.assertEqual(b["clocks_held_down"], {"by_power_limit_pct": 0.0,
                                                 "by_thermal_limit_pct": None})
        self.assertNotIn("time_s", b)
        self.assertNotIn("active_period", b)
        self.assertNotIn("peak_power_w", em["stages"]["ready"])
        self.assertEqual((b["input_tokens"], b["output_tokens"], b["total_tokens"],
                          b["requests_completed"]), (1000, 500, 1500, 10))
        active = b["energy_breakdown_j"]["active"]
        self.assertAlmostEqual(b["active_energy_per_token_j"], active / 1500, places=3)
        self.assertAlmostEqual(b["active_energy_per_output_token_j"], active / 500, places=2)
        self.assertAlmostEqual(b["active_energy_per_request_j"], active / 10, delta=0.5)
        self.assertEqual(em["whole_job"]["energy_j"], round(r["totals"]["gpu"]["energy_j"]))
        self.assertEqual(em["warnings"], [])
        em = hardware_metrics.build(r, None)
        self.assertIsNone(em["stages"]["benchmark"]["active_energy_per_token_j"])
        self.assertEqual(em["warnings"], ["no_token_counts"])

    def test_hardware_metrics_gives_no_job_energy_when_a_stage_has_none(self):
        """Expected: if any stage has no energy (the sampler died), the whole
        job's energy, kWh and benchmark share are null, not the sum of the
        stages that have some; its duration and GPU hours still cover every
        stage; the stages before the sampler died keep their energy.

        Check: readings at 300 W that stop 1 s into a 4 s benchmark, followed
        by a 2 s shutdown, after a 2 s idle stage; then the same stages with
        readings to the end."""
        from gpu_metrics import hardware_metrics
        self.mark(("idle", T0 + 1), ("benchmark", T0 + 3), ("shutdown", T0 + 7), (None, T0 + 9))
        for last, whole in ((T0 + 4, False), (T0 + 10, True)):
            rows, _ = energy_rows(lambda t: 300.0, T0, last)
            samples = write_samples(self.dir / "g.csv", rows, ["energy_mj"])
            em = hardware_metrics.build(summary.summarise([samples], self.stages))
            job = em["whole_job"]
            self.assertEqual(job["duration_s"], 8.0)
            self.assertAlmostEqual(job["gpu_hours"], 8.0 / 3600, places=5)
            self.assertAlmostEqual(em["stages"]["idle"]["energy_j"], 600, delta=6)
            if whole:
                self.assertAlmostEqual(job["energy_j"], 2400, delta=6)
                self.assertAlmostEqual(job["benchmark_energy_share"], 0.5, places=2)
            else:
                self.assertIsNone(em["stages"]["benchmark"]["energy_j"])
                self.assertEqual((job["energy_j"], job["energy_kwh"], job["benchmark_energy_share"]),
                                 (None, None, None))

    def test_hardware_metrics_memory_per_gpu_and_for_all_gpus(self):
        """Expected: each stage gives the highest memory any one GPU had
        allocated, and the GPUs' peaks added up; the GPU count and per-GPU
        memory come from the devices' descriptions.

        Check: two GPUs holding 40 and 30 GB in the stage, with 80 GB each."""
        from gpu_metrics import hardware_metrics
        rows = []
        for i in range(5):
            for gpu, gb in ((0, 40), (1, 30)):
                rows.append((T0 + i, gpu, {"energy_mj": 100_000 * i, "mem_used_bytes": gb * 10**9}))
        write_samples(self.dir / "g.csv", rows, ["energy_mj", "mem_used_bytes"], interval=1.0,
                      devices=[{"index": g, "name": "GPU", "memory_total_bytes": 80 * 10**9}
                               for g in (0, 1)])
        self.mark(("benchmark", T0 + 1), (None, T0 + 3))
        em = hardware_metrics.build(summary.summarise([self.dir / "g.csv"], self.stages))
        self.assertEqual((em["gpus"]["count"], em["gpus"]["memory_per_gpu_gb"]), (2, 80.0))
        self.assertIn("power_limit_per_gpu_w", em["gpus"])
        stage = em["stages"]["benchmark"]
        self.assertEqual((stage["peak_memory_per_gpu_gb"], stage["peak_memory_all_gpus_gb"]),
                         (40.0, 70.0))

    def test_energy_timeline_adds_up_and_keeps_to_stages(self):
        """Expected: the timeline cuts each stage into equal intervals of about
        the step, none spanning two stages; each interval's energy comes from
        the energy counter, its power is that energy over its length, and the
        intervals add up to each stage's energy and the job's; a GPU left out
        of the totals has its own columns but is not in the total; the
        summary records the file, relative to the run directory.

        Check: GPUs at 100 W then 400 W, and a third at 50 W not in_total;
        stages of 7 s and 3 s with a 2 s step; the CSV read back."""
        def watts(t):
            return 100.0 if t < T0 + 7 else 400.0
        rows, _ = energy_rows(watts, T0, T0 + 11)
        other, _ = energy_rows(lambda t: 50.0, T0, T0 + 11, gpu=1)
        write_samples(self.dir / "g.csv", rows + other, ["energy_mj"],
                      devices=[{"index": 0}, {"index": 1, "in_total": False}])
        self.mark(("idle", T0), ("benchmark", T0 + 7), (None, T0 + 10))
        out = self.dir / "gpu_power_timeline.csv"
        r = summary.summarise([self.dir / "g.csv"], self.stages, base_dir=self.dir,
                              timeline_path=out, timeline_step_s=2.0)
        self.assertEqual(r["timeline"]["file"], "gpu_power_timeline.csv")
        self.assertEqual(r["timeline"]["columns"], [
            "t_start", "t_end", "elapsed_s", "stage", "gpu_energy_j", "gpu_power_w",
            "gpu0_energy_j", "gpu0_power_w", "gpu1_energy_j", "gpu1_power_w"])
        with open(out, newline="") as f:
            got = list(csv.DictReader(f))
        self.assertEqual([g["stage"] for g in got], ["idle"] * 4 + ["benchmark"] * 2)
        self.assertEqual(r["timeline"]["rows"], 6)
        for g in got:
            length = float(g["t_end"]) - float(g["t_start"])
            self.assertAlmostEqual(length, 1.75 if g["stage"] == "idle" else 1.5, places=3)
            expected = 100.0 if g["stage"] == "idle" else 400.0
            self.assertAlmostEqual(float(g["gpu_power_w"]), expected, delta=0.08 * expected)
            self.assertEqual(g["gpu_energy_j"], g["gpu0_energy_j"])
            self.assertAlmostEqual(float(g["gpu1_power_w"]), 50.0, delta=4.0)
        for stage in r["stages"]:
            self.assertAlmostEqual(sum(float(g["gpu_energy_j"]) for g in got if g["stage"] == stage["name"]),
                                   stage["totals"]["gpu"]["energy_j"], delta=0.01)
        self.assertAlmostEqual(sum(float(g["gpu_energy_j"]) for g in got),
                               r["totals"]["gpu"]["energy_j"], delta=0.01)
        self.assertEqual(float(got[0]["elapsed_s"]), 0.0)
        self.assertIsNone(summary.summarise([self.dir / "g.csv"], self.stages)["timeline"])

    def test_gauges_flags_and_time_counters(self):
        """Expected: gauges give time-weighted mean, min and max, with averaged
        readings (here GPM activity) taken to describe the poll interval
        before them; flags give the share of time each bit was set; a counter
        of nanoseconds gives the share of time it covers.

        Check: 1 s polls where activity and clock both read 10 x the second,
        clocks are power-capped for the second half of the stage, and the
        power-violation counter grows 0.25 s per second; stage [2 s, 6 s]."""
        rows = []
        for i in range(1, 11):
            rows.append((T0 + i, 0, {"sm_active_pct": 10.0 * i, "clock_sm_mhz": 10 * i,
                                     "clocks_event_reasons": 0x4 if i >= 4 else 0,
                                     "violation_power_ns": int(0.25e9 * i)}))
        samples = write_samples(self.dir / "g.csv", rows,
                                ["sm_active_pct", "clock_sm_mhz", "clocks_event_reasons",
                                 "violation_power_ns"], interval=1.0)
        self.mark(("stage", T0 + 2), (None, T0 + 6))
        m = summary.summarise([samples], self.stages)["stages"][0]["devices"]["gpu0"]["metrics"]
        self.assertAlmostEqual(m["sm_active_pct"]["mean"], 45.0)  # readings at 3..6 s
        self.assertAlmostEqual(m["clock_sm_mhz"]["mean"], 35.0)   # readings at 2..5 s
        self.assertEqual(m["clocks_event_reasons"]["share_of_time_set"], {"sw_power_cap": 0.5})
        self.assertAlmostEqual(m["violation_power_ns"]["share_of_time"], 0.25)

    def test_merges_samplers_and_totals_only_what_counts(self):
        """Expected: a device in two samples files takes each metric from the
        file that polled it most often; a device whose description says it is
        not in_total is summarised but left out of the GPUs' total; samples
        from a second GPU backend in the same summary are refused.

        Check: gpu0's energy in a 0.1 s and a 1 s file; a third file with
        gpu1 counted and gpu2 marked not in_total; then a mock backend's file
        added."""
        fast, _ = energy_rows(lambda t: 300.0, T0, T0 + 4)
        slow = [r for r in fast if abs(((r[0] - T0) + 1e-9) % 1.0) < 1e-6]
        write_samples(self.dir / "fast.csv", fast, ["energy_mj"], interval=0.1)
        write_samples(self.dir / "slow.csv", slow, ["energy_mj"], interval=1.0)
        counted, _ = energy_rows(lambda t: 120.0, T0, T0 + 4, gpu=1)
        inside, _ = energy_rows(lambda t: 80.0, T0, T0 + 4, gpu=2)
        write_samples(self.dir / "other.csv", counted + inside, ["energy_mj"],
                      devices=[{"index": 1, "in_total": True},
                               {"index": 2, "in_total": False}])
        self.mark(("run", T0 + 1), (None, T0 + 3))
        r = summary.summarise([self.dir / "slow.csv", self.dir / "fast.csv",
                               self.dir / "other.csv"], self.stages)
        self.assertTrue(r["devices"]["gpu0"]["metric_files"]["energy_mj"].endswith("fast.csv"))
        totals = r["stages"][0]["totals"]
        self.assertEqual(totals["gpu"]["devices"], ["gpu0", "gpu1"])
        self.assertAlmostEqual(totals["gpu"]["power_w"], 420.0, delta=10.0)
        self.assertIn("gpu2", r["stages"][0]["devices"])
        mock, _ = energy_rows(lambda t: 1.0, T0, T0 + 4, gpu=5)
        write_samples(self.dir / "mock.csv", mock, ["energy_mj"], backend="mock")
        with self.assertRaisesRegex(ValueError, "one GPU backend"):
            summary.summarise([self.dir / "fast.csv", self.dir / "mock.csv"], self.stages)

    def test_warnings_for_gaps_health_and_stray_processes(self):
        """Expected: a stage the samples cover poorly, health counters that
        changed, and processes already on a GPU when sampling began are all
        warned about.

        Check: a 2 s recorded gap in a 4 s stage, an ECC change and a process
        present at the start."""
        rows, _ = energy_rows(lambda t: 300.0, T0, T0 + 6)
        samples = write_samples(
            self.dir / "g.csv", rows, ["energy_mj"], gaps=[(T0 + 2, T0 + 4)],
            extra_meta={"health": {"0": {"changes": {"ecc_corrected_volatile": [0, 2]}}},
                        "processes": {"0": {"at_start": [{"pid": 9}], "seen": {}}}})
        self.mark(("run", T0 + 1), (None, T0 + 5))
        warnings = summary.summarise([samples], self.stages)["warnings"]
        self.assertEqual({w["code"] for w in warnings},
                         {"low_coverage", "health_changed", "processes_at_start"})
        self.assertEqual({w["device"] for w in warnings}, {"gpu0"})
        warnings = " | ".join(w["text"] for w in warnings)
        self.assertIn("cover only 50%", warnings)
        self.assertIn("health counters changed", warnings)
        self.assertIn("already using it when sampling began", warnings)

    def test_32_bit_counter_wraps_are_undone_and_resets_are_not(self):
        """Expected: a counter that drops from the top half of the 32-bit range
        back toward zero has wrapped (NVML's PCIe byte counters do, on A100),
        so the change over a stage carries on through it and the wraps are
        counted; a drop from lower down is a reset, and a stage spanning it
        gets no change. A reading that moved half the range or more may have
        hidden a wrap, and is warned about.

        Check: PCIe bytes rising 1 GiB a second through two wraps; then a
        counter dropping from 1000 to 10; then one jumping 3 GiB in a second."""
        gib = 2**30
        rows = [(T0 + i, 0, {"pcie_rx_bytes": (i * gib + 100) % 2**32}) for i in range(11)]
        samples = write_samples(self.dir / "g.csv", rows, ["pcie_rx_bytes"], interval=1.0)
        self.mark(("run", T0 + 1), (None, T0 + 9))
        m = summary.summarise([samples], self.stages)["stages"][0]["devices"]["gpu0"]["metrics"]
        self.assertEqual(m["pcie_rx_bytes"]["delta"], 8 * gib)
        self.assertEqual(m["pcie_rx_bytes"]["wraps"], 2)

        rows = [(T0 + i, 0, {"pcie_rx_bytes": v}) for i, v in enumerate((0, 500, 1000, 10, 20))]
        write_samples(self.dir / "r.csv", rows, ["pcie_rx_bytes"], interval=1.0)
        self.stages.unlink()
        self.mark(("run", T0 + 1), (None, T0 + 4))
        m = summary.summarise([self.dir / "r.csv"], self.stages)["stages"][0]["devices"]["gpu0"]["metrics"]
        self.assertIn("went backwards", m["pcie_rx_bytes"]["unavailable"])

        rows = [(T0 + i, 0, {"pcie_rx_bytes": v}) for i, v in enumerate((0, gib, 4 * gib - 1, 4 * gib - 1))]
        write_samples(self.dir / "f.csv", rows, ["pcie_rx_bytes"], interval=1.0)
        self.stages.unlink()
        self.mark(("run", T0), (None, T0 + 3))
        r = summary.summarise([self.dir / "f.csv"], self.stages)
        self.assertTrue(r["stages"][0]["devices"]["gpu0"]["metrics"]["pcie_rx_bytes"]["may_have_missed_wraps"])
        self.assertTrue(any(w["code"] == "may_have_missed_wraps" and "wraps may have been missed"
                            in w["text"] for w in r["warnings"]))

    def test_a_sampler_that_could_not_run_is_reported_not_fatal(self):
        """Expected: a samples file that was never written, because its sampler
        found nothing to sample (the host backend without /proc, say), is
        skipped with a warning giving the sampler's reason.

        Check: a GPU samples file beside an unavailable host sampler's
        metadata."""
        rows, _ = energy_rows(lambda t: 300.0, T0, T0 + 4)
        gpu = write_samples(self.dir / "g.csv", rows, ["energy_mj"])
        write_meta(self.dir / "host.meta.json", {
            "status": "unavailable", "backend": None,
            "backend_attempts": [{"backend": "host", "error": "no /proc/stat"}]})
        self.mark(("run", T0 + 1), (None, T0 + 3))
        r = summary.summarise([gpu, self.dir / "host.csv.gz"], self.stages)
        self.assertIn("gpu0", r["stages"][0]["devices"])
        self.assertTrue(any(w["code"] == "sampler_no_samples" and "no /proc/stat" in w["text"]
                            for w in r["warnings"]))

    def test_a_killed_sampler_is_read_from_its_plain_file(self):
        """Expected: a sampler killed without warning (SIGKILL) never compresses
        its samples or records its end, so the .csv.gz the job asks for does
        not exist; the summary reads the plain file its metadata names, skips
        the cut-off last line, uses the readings up to the kill, and warns
        that the sampler never finished.

        Check: 300 W readings for 4 s in g.csv (no g.csv.gz), a half-written
        last line, status still 'running', summarised as g.csv.gz."""
        rows, _ = energy_rows(lambda t: 300.0, T0, T0 + 4)
        plain = write_samples(self.dir / "g.csv", rows, ["energy_mj"],
                              extra_meta={"status": "running"})
        with open(plain, "a", encoding="utf-8") as f:
            f.write(f"{T0 + 4.05:.3f},0")  # the kill came mid-line, before the energy
        self.mark(("run", T0 + 1), (None, T0 + 3))
        r = summary.summarise([self.dir / "g.csv.gz"], self.stages)
        self.assertEqual(r["inputs"]["samples"][0]["path"], str(plain))
        self.assertAlmostEqual(r["stages"][0]["totals"]["gpu"]["energy_j"], 600.0, delta=6.0)
        codes = [w["code"] for w in r["warnings"]]
        self.assertIn("sampler_unfinished", codes)
        self.assertIn("samples_truncated", codes)
        self.assertNotIn("sampler_no_samples", codes)

    def test_command_line_writes_a_summary_or_says_why_not(self):
        """Expected: the command line writes summary.json and exits 0; a missing
        idle stage is a one-line error with exit 1.

        Check: run it, then ask for an idle stage that does not exist."""
        rows, _ = energy_rows(lambda t: 300.0, T0, T0 + 4)
        samples = write_samples(self.dir / "g.csv", rows, ["energy_mj"])
        self.mark(("run", T0 + 1), (None, T0 + 3))
        cmd = [sys.executable, "-m", "gpu_metrics.summary", "--samples", str(samples),
               "--stages", str(self.stages), "--out", str(self.dir / "summary.json")]
        env = {"PYTHONPATH": str(PIPELINE_DIR)}
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.dir / "summary.json").read_text())["schema"], summary.SCHEMA)
        result = subprocess.run(cmd + ["--idle-baseline-stage", "idle"], env=env, capture_output=True,
                                text=True, timeout=60)
        self.assertEqual(result.returncode, 1)
        self.assertIn("no stage named 'idle'", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


class HostBackendTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "proc").mkdir()
        self.set_cpu(busy=1000, idle=9000)
        (self.root / "proc" / "meminfo").write_text(
            "MemTotal:       1000000 kB\nMemFree:  100000 kB\nMemAvailable:   600000 kB\n")

    def tearDown(self):
        self.tmp.cleanup()

    def set_cpu(self, busy, idle):
        # user nice system idle iowait irq softirq steal guest guest_nice
        (self.root / "proc" / "stat").write_text(
            f"cpu  {busy} 0 0 {idle} 0 0 0 0 0 0\ncpu0 1 0 0 1 0 0 0 0 0 0\n")

    def test_one_device_with_load_and_memory_and_no_energy(self):
        """Expected: the host is one device, not counted in any energy total,
        reporting CPU load since the previous read and memory in use; it
        offers no energy, and asking for it is an error, not a value.

        Check: a fake /proc; load 30% between two reads."""
        b = HostBackend(root=str(self.root))
        b.open()
        self.assertEqual([(d["name"], d["in_total"]) for d in b.devices()], [("host", False)])
        self.assertEqual([m.name for m in b.metrics()], ["cpu_util_pct", "host_mem_used_bytes"])
        self.set_cpu(busy=1000 + 300, idle=9000 + 700)
        values, errors = b.read(0, ["cpu_util_pct", "host_mem_used_bytes", "energy_mj"])
        self.assertAlmostEqual(values["cpu_util_pct"], 30.0)
        self.assertEqual(values["host_mem_used_bytes"], 400000 * 1024)
        self.assertIn("energy_mj", errors)

    def test_without_proc_it_is_unavailable(self):
        """Expected: on a system without /proc/stat (not Linux), opening the
        host backend says it is unavailable.

        Check: an empty root."""
        (self.root / "proc" / "stat").unlink()
        with self.assertRaisesRegex(BackendUnavailable, "needs Linux"):
            HostBackend(root=str(self.root)).open()


if __name__ == "__main__":
    unittest.main()
