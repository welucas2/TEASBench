"""Tests for run-level GPU metrics: stage marks (gpu_metrics.stages), the
per-stage summary (gpu_metrics.summary) and the host backend.

No GPU needed: samples files are written directly in the sampler's format,
and the host backend reads a fake /proc and /sys tree.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parents[1] / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

from gpu_metrics import stages, summary  # noqa: E402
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
        "schema": "teasbench.gpu_metrics.v2", "status": "stopped", "backend": backend,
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
        that contain the true energy; with a baseline stage, energy splits
        into static (baseline power x duration) and dynamic.

        Check: a GPU at 100 W for 2 s, then 400 W for 3 s; counter steps
        every 100 ms."""
        def watts(t):
            return 100.0 if t < T0 + 2 else 400.0
        rows, energy = energy_rows(watts, T0, T0 + 6)
        samples = write_samples(self.dir / "g.csv", rows, ["energy_mj"])
        self.mark(("idle", T0 + 0.5), ("benchmark", T0 + 2.0), (None, T0 + 5.0))
        r = summary.summarise([samples], self.stages, baseline="idle")
        idle, bench = r["stages"]
        truth = energy(T0 + 5.0) - energy(T0 + 2.0)
        d = bench["devices"]["nvml0"]
        lo, hi = d["energy_j_bounds"]
        self.assertLessEqual(lo, truth)
        self.assertGreaterEqual(hi, truth)
        self.assertAlmostEqual(d["energy_j"], truth, delta=0.02 * truth)
        self.assertAlmostEqual(d["power_w"], 400.0, delta=8.0)
        self.assertAlmostEqual(idle["devices"]["nvml0"]["power_w"], 100.0, delta=8.0)
        self.assertAlmostEqual(d["dynamic_energy_j"], d["energy_j"] - d["static_energy_j"])
        self.assertAlmostEqual(d["static_energy_j"] / 3.0, idle["devices"]["nvml0"]["power_w"])
        self.assertAlmostEqual(bench["totals"]["nvml"]["energy_j"], d["energy_j"])

    def test_loaded_baseline_splits_dynamic_into_held_and_active(self):
        """Expected: with a loaded baseline too, every stage from it onward
        splits its energy into static (baseline power), held (loaded power
        above the baseline) and active (the rest), which add up to its
        energy; earlier stages are not split; a missing loaded-baseline stage
        is a warning, not an error, and without a baseline it is an error.

        Check: a GPU at 80 W idle, 130 W loaded and waiting, then 300 W
        working, with counter steps every 100 ms."""
        def watts(t):
            return 80.0 if t < T0 + 2 else 130.0 if t < T0 + 4 else 300.0
        rows, energy = energy_rows(watts, T0, T0 + 7)
        samples = write_samples(self.dir / "g.csv", rows, ["energy_mj"])
        self.mark(("idle", T0 + 0.5), ("ready", T0 + 2.0), ("benchmark", T0 + 4.0),
                  (None, T0 + 6.0))
        r = summary.summarise([samples], self.stages, baseline="idle", loaded_baseline="ready")
        self.assertEqual(r["loaded_baseline"], "ready")
        idle, ready, bench = r["stages"]
        self.assertNotIn("held_energy_j", idle["devices"]["nvml0"])
        for part in (bench["devices"]["nvml0"], bench["totals"]["nvml"]):
            self.assertAlmostEqual(part["static_energy_j"] + part["held_energy_j"]
                                   + part["active_energy_j"], part["energy_j"], places=6)
            # Power steps right at the stage marks, and the counter steps every
            # 100 ms, so each end of a stage is off by up to a step's worth.
            self.assertAlmostEqual(part["held_energy_j"], 50.0 * 2, delta=12.0)
            self.assertAlmostEqual(part["active_energy_j"], 170.0 * 2, delta=12.0)
        self.assertAlmostEqual(ready["totals"]["nvml"]["active_energy_j"], 0.0, places=6)
        r = summary.summarise([samples], self.stages, baseline="idle", loaded_baseline="warm")
        self.assertTrue(any("'warm'" in w for w in r["warnings"]))
        self.assertNotIn("held_energy_j", r["stages"][2]["totals"]["nvml"])
        with self.assertRaisesRegex(ValueError, "needs a baseline"):
            summary.summarise([samples], self.stages, loaded_baseline="ready")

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
        m = summary.summarise([samples], self.stages)["stages"][0]["devices"]["nvml0"]["metrics"]
        self.assertAlmostEqual(m["sm_active_pct"]["mean"], 45.0)  # readings at 3..6 s
        self.assertAlmostEqual(m["clock_sm_mhz"]["mean"], 35.0)   # readings at 2..5 s
        self.assertEqual(m["clocks_event_reasons"]["share_of_time_set"], {"sw_power_cap": 0.5})
        self.assertAlmostEqual(m["violation_power_ns"]["share_of_time"], 0.25)

    def test_merges_samplers_and_totals_only_what_counts(self):
        """Expected: a device in two samples files takes each metric from the
        file that polled it most often; host RAPL zones marked not in_total
        are summarised but left out of the host's total.

        Check: GPU energy in a 0.1 s and a 1 s file; host zones package
        (counted), core (nested, not counted)."""
        fast, _ = energy_rows(lambda t: 300.0, T0, T0 + 4)
        slow = [r for r in fast if abs(((r[0] - T0) + 1e-9) % 1.0) < 1e-6]
        write_samples(self.dir / "fast.csv", fast, ["energy_mj"], interval=0.1)
        write_samples(self.dir / "slow.csv", slow, ["energy_mj"], interval=1.0)
        package, _ = energy_rows(lambda t: 120.0, T0, T0 + 4, gpu=1)
        core, _ = energy_rows(lambda t: 80.0, T0, T0 + 4, gpu=2)
        write_samples(self.dir / "host.csv", package + core, ["energy_mj"], backend="host",
                      devices=[{"index": 0, "in_total": False},
                               {"index": 1, "role": "package", "in_total": True},
                               {"index": 2, "role": "subzone", "in_total": False}])
        self.mark(("run", T0 + 1), (None, T0 + 3))
        r = summary.summarise([self.dir / "slow.csv", self.dir / "fast.csv",
                               self.dir / "host.csv"], self.stages)
        self.assertTrue(r["devices"]["nvml0"]["metric_sources"]["energy_mj"].endswith("fast.csv"))
        totals = r["stages"][0]["totals"]
        self.assertEqual(totals["host"]["devices"], ["host1"])
        self.assertAlmostEqual(totals["host"]["power_w"], 120.0, delta=5.0)
        self.assertIn("host2", r["stages"][0]["devices"])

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
        warnings = " | ".join(summary.summarise([samples], self.stages)["warnings"])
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
        m = summary.summarise([samples], self.stages)["stages"][0]["devices"]["nvml0"]["metrics"]
        self.assertEqual(m["pcie_rx_bytes"]["delta"], 8 * gib)
        self.assertEqual(m["pcie_rx_bytes"]["wraps"], 2)

        rows = [(T0 + i, 0, {"pcie_rx_bytes": v}) for i, v in enumerate((0, 500, 1000, 10, 20))]
        write_samples(self.dir / "r.csv", rows, ["pcie_rx_bytes"], interval=1.0)
        self.stages.unlink()
        self.mark(("run", T0 + 1), (None, T0 + 4))
        m = summary.summarise([self.dir / "r.csv"], self.stages)["stages"][0]["devices"]["nvml0"]["metrics"]
        self.assertIn("went backwards", m["pcie_rx_bytes"]["unavailable"])

        rows = [(T0 + i, 0, {"pcie_rx_bytes": v}) for i, v in enumerate((0, gib, 4 * gib - 1, 4 * gib - 1))]
        write_samples(self.dir / "f.csv", rows, ["pcie_rx_bytes"], interval=1.0)
        self.stages.unlink()
        self.mark(("run", T0), (None, T0 + 3))
        r = summary.summarise([self.dir / "f.csv"], self.stages)
        self.assertTrue(r["stages"][0]["devices"]["nvml0"]["metrics"]["pcie_rx_bytes"]["may_have_missed_wraps"])
        self.assertTrue(any("wraps may have been missed" in w for w in r["warnings"]))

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
        self.assertIn("nvml0", r["stages"][0]["devices"])
        self.assertTrue(any("wrote no samples" in w and "no /proc/stat" in w for w in r["warnings"]))

    def test_command_line_writes_a_summary_or_says_why_not(self):
        """Expected: the command line writes summary.json and exits 0; a missing
        baseline stage is a one-line error with exit 1.

        Check: run it, then ask for a baseline that does not exist."""
        rows, _ = energy_rows(lambda t: 300.0, T0, T0 + 4)
        samples = write_samples(self.dir / "g.csv", rows, ["energy_mj"])
        self.mark(("run", T0 + 1), (None, T0 + 3))
        cmd = [sys.executable, "-m", "gpu_metrics.summary", "--samples", str(samples),
               "--stages", str(self.stages), "--out", str(self.dir / "summary.json")]
        env = {"PYTHONPATH": str(PIPELINE_DIR)}
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.dir / "summary.json").read_text())["schema"], summary.SCHEMA)
        result = subprocess.run(cmd + ["--baseline", "idle"], env=env, capture_output=True,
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
        pc = self.root / "sys" / "class" / "powercap"
        for zone, name, energy in (("intel-rapl:0", "package-0", 5_000_000),
                                   ("intel-rapl:0:0", "core", 1_000_000),
                                   ("intel-rapl:0:1", "dram", 2_000_000),
                                   ("intel-rapl:1", "psys", 9_000_000)):
            (pc / zone).mkdir(parents=True)
            (pc / zone / "name").write_text(name + "\n")
            (pc / zone / "energy_uj").write_text(f"{energy}\n")
            (pc / zone / "max_energy_range_uj").write_text("10000000\n")
        self.pc = pc

    def tearDown(self):
        self.tmp.cleanup()

    def set_cpu(self, busy, idle):
        # user nice system idle iowait irq softirq steal guest guest_nice
        (self.root / "proc" / "stat").write_text(
            f"cpu  {busy} 0 0 {idle} 0 0 0 0 0 0\ncpu0 1 0 0 1 0 0 0 0 0 0\n")

    def test_devices_load_memory_and_zone_roles(self):
        """Expected: device 0 is the host, with CPU load since the previous read
        and memory in use; each RAPL zone is a device, and only packages and
        DRAM count toward the host total.

        Check: a fake /proc and powercap tree; load 30% between two reads."""
        b = HostBackend(root=str(self.root))
        b.open()
        self.assertEqual([(d["name"], d["in_total"]) for d in b.devices()],
                         [("host", False), ("RAPL package-0", True), ("RAPL core", False),
                          ("RAPL dram", True), ("RAPL psys", False)])
        self.set_cpu(busy=1000 + 300, idle=9000 + 700)
        values, errors = b.read(0, ["cpu_util_pct", "host_mem_used_bytes", "energy_mj"])
        self.assertAlmostEqual(values["cpu_util_pct"], 30.0)
        self.assertEqual(values["host_mem_used_bytes"], 400000 * 1024)
        self.assertIn("energy_mj", errors)
        self.assertEqual(b.read(1, ["energy_mj"])[0], {"energy_mj": 5000})

    def test_info_says_why_there_is_no_rapl(self):
        """Expected: the backend's info records what /sys/class/powercap holds,
        and how many zones are present and readable, so a run without RAPL
        energy says why.

        Check: the fake tree (four zones, readable), then one without
        powercap at all."""
        b = HostBackend(root=str(self.root))
        b.open()
        info = b.info()
        self.assertEqual((info["rapl_zones"], info["rapl_zones_readable"]), (4, 4))
        self.assertIn("intel-rapl:0", info["powercap"])
        import shutil
        shutil.rmtree(self.root / "sys")
        b = HostBackend(root=str(self.root))
        b.open()
        self.assertEqual((b.info()["rapl_zones"], b.info()["powercap"]), (0, "absent"))

    def test_energy_survives_a_wrap_and_an_unreadable_zone_is_unsupported(self):
        """Expected: when a zone's counter wraps, energy keeps increasing; a
        zone that cannot be read (often root-only) is an error, not a value.

        Check: the package counter goes 5 J -> 9 J -> 1 J with a 10 J range;
        the dram zone's file cannot be read."""
        b = HostBackend(root=str(self.root))
        b.open()
        self.assertEqual(b.read(1, ["energy_mj"])[0]["energy_mj"], 5000)
        (self.pc / "intel-rapl:0" / "energy_uj").write_text("9000000\n")
        self.assertEqual(b.read(1, ["energy_mj"])[0]["energy_mj"], 9000)
        (self.pc / "intel-rapl:0" / "energy_uj").write_text("1000000\n")
        self.assertEqual(b.read(1, ["energy_mj"])[0]["energy_mj"], 11000)
        dram = self.pc / "intel-rapl:0:1" / "energy_uj"
        dram.unlink()
        dram.mkdir()  # reading a directory fails like a permission error
        values, errors = b.read(3, ["energy_mj"])
        self.assertEqual(values, {})
        self.assertIn("energy_mj", errors)


if __name__ == "__main__":
    unittest.main()
