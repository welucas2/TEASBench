"""Tests for the GPU metrics sampler (pipeline/gpu_metrics).

No GPU needed: the NVML backend runs against a stand-in for the pynvml module,
the sampler against a scripted backend with fake clocks, and the command line
against the mock backend.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

PIPELINE_DIR = Path(__file__).resolve().parents[1] / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

from gpu_metrics.backends import BackendUnavailable, open_backend  # noqa: E402
from gpu_metrics.backends.amdsmi import AmdSmiBackend  # noqa: E402
from gpu_metrics.backends.base import Backend  # noqa: E402
from gpu_metrics.backends.nvml import GPM_MIN_INTERVAL_S, UINT_MAX, NvmlBackend  # noqa: E402
from gpu_metrics.metrics import CATALOGUE, GAUGE, Metric, invalid_reason  # noqa: E402
from gpu_metrics.sampler import NoUsableMetrics, Sampler  # noqa: E402
from gpu_metrics.samples import load_samples  # noqa: E402


# -- a stand-in for pynvml ------------------------------------------------------

class FakeNVMLError(Exception):
    pass


class FakeFunctionNotFound(FakeNVMLError):
    pass


def _field(value_type, member, value, ret=0):
    return SimpleNamespace(nvmlReturn=ret, valueType=value_type,
                           value=SimpleNamespace(**{member: value}))


class FakeNvml:
    """Two GPUs whose every reading is a distinct, recognisable number."""

    NVMLError_FunctionNotFound = FakeFunctionNotFound

    def __init__(self, count=2, fail=(), field_errors=None, init_error=None,
                 old_driver=False, gpm_devices=None):
        self.count = count
        self.gpm_devices = set(range(count)) if gpm_devices is None else set(gpm_devices)
        self.gpm_reads = []  # (device, previous sample id, new sample id) per GPM read
        self.gpm_nan = False  # GPM metrics come back NaN, as on an H100 for close samples
        self._samples = 0
        self.ecc_corrected = 0
        self.processes = {0: [SimpleNamespace(pid=4242, usedGpuMemory=70 * 2**30)], 1: []}
        self.fail = set(fail)  # names of functions that raise "Not Supported"
        self.field_errors = field_errors or {}  # field id -> nvmlReturn
        self.init_error = init_error
        self.old_driver = old_driver
        self.calls = []
        self.shut_down = False

    def _call(self, name):
        self.calls.append(name)
        if name in self.fail:
            raise FakeNVMLError("Not Supported")

    def nvmlInit(self):
        if self.init_error:
            raise FakeNVMLError(self.init_error)

    def nvmlShutdown(self):
        self.shut_down = True

    def nvmlErrorString(self, code):
        return {3: b"Not Supported"}.get(code, b"Unknown Error")

    def nvmlDeviceGetCount(self):
        return self.count

    def nvmlDeviceGetHandleByIndex(self, i):
        return i

    def nvmlSystemGetDriverVersion(self):
        return b"580.65.06"

    def nvmlDeviceGetName(self, h):
        self._call("nvmlDeviceGetName")
        return b"NVIDIA H100 80GB HBM3"

    def nvmlDeviceGetUUID(self, h):
        return f"GPU-{h}"

    def nvmlDeviceGetTotalEnergyConsumption(self, h):
        self._call("nvmlDeviceGetTotalEnergyConsumption")
        return 1_000_000 + h

    def nvmlDeviceGetPowerUsage(self, h):
        self._call("nvmlDeviceGetPowerUsage")
        return 350_000 + h

    def nvmlDeviceGetUtilizationRates(self, h):
        self._call("nvmlDeviceGetUtilizationRates")
        return SimpleNamespace(gpu=97, memory=41)

    def nvmlDeviceGetMemoryInfo(self, h):
        self._call("nvmlDeviceGetMemoryInfo")
        return SimpleNamespace(used=60 * 2**30, total=80 * 2**30)

    def nvmlDeviceGetClockInfo(self, h, clock):
        self._call("nvmlDeviceGetClockInfo")
        return {1: 1980, 2: 2619}[clock]

    def nvmlDeviceGetTemperature(self, h, sensor):
        self._call("nvmlDeviceGetTemperature")
        return 61

    def nvmlDeviceGetPerformanceState(self, h):
        self._call("nvmlDeviceGetPerformanceState")
        return 0

    def nvmlDeviceGetCurrentClocksEventReasons(self, h):
        self._call("nvmlDeviceGetCurrentClocksEventReasons")
        if self.old_driver:
            raise FakeFunctionNotFound("Function Not Found")
        return 0x4

    def nvmlDeviceGetCurrentClocksThrottleReasons(self, h):
        self._call("nvmlDeviceGetCurrentClocksThrottleReasons")
        return 0x20

    def nvmlDeviceGetViolationStatus(self, h, policy):
        self._call("nvmlDeviceGetViolationStatus")
        return SimpleNamespace(violationTime={0: 5_000, 1: 7_000}[policy])

    # GPM: a sample records which read it was; metrics report fixed values.
    class c_nvmlGpmMetricsGet_t:
        def __init__(self):
            self.version = self.numMetrics = 0
            self.sample1 = self.sample2 = None
            self.metrics = [SimpleNamespace(metricId=0, nvmlReturn=0, value=0.0)
                            for _ in range(477)]

    def nvmlGpmQueryDeviceSupport(self, h):
        return SimpleNamespace(isSupportedDevice=int(h in self.gpm_devices))

    def nvmlGpmSampleAlloc(self):
        return SimpleNamespace(id=None, device=None)

    def nvmlGpmSampleGet(self, h, sample):
        self._samples += 1
        sample.id, sample.device = self._samples, h
        return sample

    def nvmlGpmSampleFree(self, sample):
        pass

    def nvmlGpmMetricsGet(self, request):
        self._call("nvmlGpmMetricsGet")
        self.gpm_reads.append((request.sample2.device, request.sample1.id, request.sample2.id))
        canned = {2: 55.5, 3: 33.0, 5: 44.25, 10: 66.0, 20: 120.0, 21: 950.5, 60: 0.0, 61: 0.0}
        for k in range(request.numMetrics):
            m = request.metrics[k]
            m.value = float("nan") if self.gpm_nan else canned[m.metricId]
        return request

    # Health, processes and configuration.
    def nvmlDeviceGetTotalEccErrors(self, h, error_type, counter_type):
        return self.ecc_corrected if error_type == 0 else 0

    def nvmlDeviceGetPcieReplayCounter(self, h):
        return 3

    def nvmlDeviceGetRemappedRows(self, h):
        return (1, 0, 0, 0)

    def nvmlDeviceGetComputeRunningProcesses(self, h):
        return list(self.processes.get(h, []))

    def nvmlSystemGetProcessName(self, pid):
        return b"python3"

    def nvmlDeviceGetPersistenceMode(self, h):
        return 1

    def nvmlDeviceGetMigMode(self, h):
        return [0, 0]

    def nvmlDeviceGetFieldValues(self, h, field_ids):
        self._call("nvmlDeviceGetFieldValues")
        self.last_field_ids = list(field_ids)
        canned = {
            186: _field(1, "uiVal", 412_000),   # power instant, unsigned int
            82: _field(1, "uiVal", 70),         # memory temperature
            197: _field(3, "ullVal", 123_456_789_012),
            198: _field(3, "ullVal", 98_765_432_109),
            138: _field(3, "ullVal", 555),
            139: _field(0, "dVal", 666.5),      # a double, to check decoding
        }
        out = []
        for fid, scope in field_ids:
            if fid in self.field_errors:
                out.append(_field(1, "uiVal", 0, ret=self.field_errors[fid]))
            else:
                out.append(canned[fid])
        return out


class SteppingClock:
    """A monotonic clock that moves on by `step` seconds each time it is read,
    and by the time asked when slept on, so reads look a poll apart and
    nothing really sleeps."""

    def __init__(self, step=1.0):
        self.now, self.step, self.slept = 0.0, step, []

    def __call__(self):
        self.now += self.step
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def open_nvml(clock=None, **kwargs):
    fake = FakeNvml(**kwargs)
    clock = clock or SteppingClock()
    backend = NvmlBackend(nvml=fake, monotonic=clock, sleep=clock.sleep)
    backend.open()
    return backend, fake


class NvmlBackendTest(unittest.TestCase):

    def test_reads_every_metric_from_its_nvml_query(self):
        """Expected: every metric the NVML backend offers is read from its NVML
        query and reported in the catalogue's unit, with field values decoded
        by their value type, and NVLink totals requested over all links.

        Check: read all metrics from device 1 of a fake pynvml whose readings
        are distinct numbers; compare each value, and the field IDs and scopes
        passed to nvmlDeviceGetFieldValues."""
        backend, fake = open_nvml()
        names = [m.name for m in backend.metrics()]
        host_only = {"cpu_util_pct", "host_mem_used_bytes"}
        self.assertEqual(names, [n for n in CATALOGUE if n not in host_only])
        values, errors = backend.read(1, names)
        self.assertEqual(errors, {})
        self.assertEqual(values, {
            "energy_mj": 1_000_001,
            "power_mw": 350_001,
            "power_instant_mw": 412_000,
            "util_gpu_pct": 97,
            "util_mem_pct": 41,
            "mem_used_bytes": 60 * 2**30,
            "clock_sm_mhz": 1980,
            "clock_mem_mhz": 2619,
            "temp_gpu_c": 61,
            "temp_mem_c": 70,
            "pstate": 0,
            "clocks_event_reasons": 0x4,
            "violation_power_ns": 5_000,
            "violation_thermal_ns": 7_000,
            "pcie_tx_bytes": 123_456_789_012,
            "pcie_rx_bytes": 98_765_432_109,
            "nvlink_tx_kib": 555,
            "nvlink_rx_kib": 666.5,
            "sm_active_pct": 55.5,
            "sm_occupancy_pct": 33.0,
            "tensor_active_pct": 44.25,
            "dram_bw_pct": 66.0,
        })
        self.assertEqual(dict(fake.last_field_ids), {
            186: 0, 82: 0, 197: 0, 198: 0, 138: UINT_MAX, 139: UINT_MAX})

    def test_energy_is_read_first(self):
        """Expected: energy is the first NVML query of a read, so it is the
        value taken closest to the row's timestamp.

        Check: the first call the fake records during a full read."""
        backend, fake = open_nvml()
        fake.calls.clear()
        backend.read(0, [m.name for m in backend.metrics()])
        self.assertEqual(fake.calls[0], "nvmlDeviceGetTotalEnergyConsumption")

    def test_reads_only_what_is_asked(self):
        """Expected: a read makes only the queries the asked-for metrics need.

        Check: reading energy alone makes exactly one NVML call."""
        backend, fake = open_nvml()
        fake.calls.clear()
        values, errors = backend.read(0, ["energy_mj"])
        self.assertEqual(values, {"energy_mj": 1_000_000})
        self.assertEqual(fake.calls, ["nvmlDeviceGetTotalEnergyConsumption"])

    def test_field_value_errors_are_per_field(self):
        """Expected: a field the device does not support is reported as an
        error with NVML's reason, while the other fields from the same query
        are still read.

        Check: the fake returns NVML_ERROR_NOT_SUPPORTED for the PCIe TX
        counter only."""
        backend, _ = open_nvml(field_errors={197: 3})
        values, errors = backend.read(0, ["pcie_tx_bytes", "pcie_rx_bytes", "temp_mem_c"])
        self.assertEqual(errors, {"pcie_tx_bytes": "Not Supported"})
        self.assertEqual(values, {"pcie_rx_bytes": 98_765_432_109, "temp_mem_c": 70})

    def test_failed_query_fails_only_its_own_metrics(self):
        """Expected: an NVML query that raises fails every metric it
        provides, and no others, and the error is reported, never a zero.

        Check: make utilisation raise; both utilisation metrics are errors and
        energy is still read."""
        backend, _ = open_nvml(fail={"nvmlDeviceGetUtilizationRates"})
        values, errors = backend.read(0, ["energy_mj", "util_gpu_pct", "util_mem_pct"])
        self.assertEqual(values, {"energy_mj": 1_000_000})
        self.assertEqual(errors, {"util_gpu_pct": "Not Supported",
                                  "util_mem_pct": "Not Supported"})

    def test_clocks_event_reasons_falls_back_on_an_old_driver(self):
        """Expected: on a driver without nvmlDeviceGetCurrentClocksEventReasons
        the bitmask comes from the older ...ThrottleReasons, and the newer name
        is not tried again.

        Check: the fake raises FunctionNotFound for the newer name; read
        twice, and count the calls to each."""
        backend, fake = open_nvml(old_driver=True)
        for _ in range(2):
            values, errors = backend.read(0, ["clocks_event_reasons"])
            self.assertEqual(values, {"clocks_event_reasons": 0x20})
        self.assertEqual(fake.calls.count("nvmlDeviceGetCurrentClocksEventReasons"), 1)
        self.assertEqual(fake.calls.count("nvmlDeviceGetCurrentClocksThrottleReasons"), 2)

    def test_unavailable_when_nvml_cannot_start_or_sees_no_gpus(self):
        """Expected: open() raises BackendUnavailable, with the reason, when
        nvmlInit fails or there are no GPUs, shutting NVML down in the latter.

        Check: both cases against the fake."""
        with self.assertRaisesRegex(BackendUnavailable, "Driver Not Loaded"):
            NvmlBackend(nvml=FakeNvml(init_error="Driver Not Loaded")).open()
        fake = FakeNvml(count=0)
        with self.assertRaisesRegex(BackendUnavailable, "no GPUs"):
            NvmlBackend(nvml=fake).open()
        self.assertTrue(fake.shut_down)

    def test_device_description_is_best_effort(self):
        """Expected: each device's static description decodes NVML's byte
        strings, and anything NVML cannot report is None, not an error.

        Check: the fake lacks the PCI, compute capability and limit queries
        entirely."""
        backend, _ = open_nvml()
        d = backend.devices()[1]
        self.assertEqual(d["index"], 1)
        self.assertEqual(d["name"], "NVIDIA H100 80GB HBM3")
        self.assertEqual(d["uuid"], "GPU-1")
        self.assertEqual(d["memory_total_bytes"], 80 * 2**30)
        self.assertIsNone(d["pci_bus_id"])
        self.assertIsNone(d["power_limit_mw"])
        self.assertEqual(backend.info()["driver_version"], "580.65.06")


class BackendChoiceTest(unittest.TestCase):

    def test_auto_tries_nvml_then_amdsmi_and_never_mock(self):
        """Expected: "auto" opens the first of nvml, amdsmi that works, never
        the mock backend, and records why each one before it failed; if none
        works it raises with every reason.

        Check: with NVML failing, auto picks a working amdsmi stand-in; with
        both failing, the exception carries both reasons."""
        class Failing(Backend):
            name = "nvml"

            def open(self):
                raise BackendUnavailable("no driver")

        class Working(Backend):
            name = "amdsmi"

            def open(self):
                pass

        class Mock(Working):
            name = "mock"

        backend, attempts = open_backend(
            "auto", {"nvml": Failing, "amdsmi": Working, "mock": Mock})
        self.assertIsInstance(backend, Working)
        self.assertEqual(attempts, [{"backend": "nvml", "error": "no driver"}])

        with self.assertRaises(BackendUnavailable) as caught:
            open_backend("auto", {"nvml": Failing, "amdsmi": AmdSmiBackend, "mock": Mock})
        self.assertEqual([a["backend"] for a in caught.exception.args[1]], ["nvml", "amdsmi"])
        self.assertIn("stub", caught.exception.args[1][1]["error"])


# -- the sampler, against a scripted backend -------------------------------------

class FakeTime:
    def __init__(self, start=1_764_000_000.0):
        self.now = start

    def __call__(self):
        return self.now


class ScriptedBackend(Backend):
    """Two devices. Device 1 has no power reading, and no device has a memory
    temperature. Energy and power come from self.energy and self.power, so a
    test can change them between ticks; self.broken makes energy fail."""

    name = "scripted"

    def __init__(self, clock=None, read_delay=0.0):
        self.energy = {0: 1000, 1: 2000}
        self.power = {0: 300_000}
        self.broken = False
        self.asked = []
        self.clock = clock
        self.read_delay = read_delay

    def open(self):
        pass

    def devices(self):
        return [{"index": 0, "name": "A"}, {"index": 1, "name": "B"}]

    def metrics(self):
        return [CATALOGUE[n] for n in ("energy_mj", "power_mw", "temp_mem_c")]

    def read(self, device, names):
        self.asked.append((device, list(names)))
        if self.clock is not None:
            self.clock.now += self.read_delay
        values, errors = {}, {}
        for name in names:
            if name == "energy_mj" and not self.broken:
                values[name] = self.energy[device]
            elif name == "power_mw" and device in self.power:
                values[name] = self.power[device]
            else:
                errors[name] = "Not Supported"
        return values, errors


class SamplerTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "gpu_metrics.csv"
        self.clock = FakeTime()
        self.mono = FakeTime(start=100.0)

    def tearDown(self):
        if self.s is not None and self.s.writer is not None:
            self.s.writer.close()
        self.tmp.cleanup()

    s = None

    def sampler(self, backend=None, **kwargs):
        self.backend = backend or ScriptedBackend()
        kwargs.setdefault("heartbeat", 1.0)
        self.s = Sampler(self.backend, self.out, clock=self.clock,
                         monotonic=self.mono, **kwargs)
        return self.s

    def rows(self):
        return load_samples(self.out)[1]

    def test_probe_drops_what_a_device_cannot_report(self):
        """Expected: the first tick finds what each device supports. A metric
        no device supports gets no column; one only some devices support gets
        a column, empty for the others, and those are not asked for it again.
        The reasons are recorded in the metadata.

        Check: device 1 has no power and no device has a memory temperature;
        start, tick once, and look at the columns, rows, metadata and what
        the backend was asked on the later tick."""
        s = self.sampler()
        s.start()
        self.backend.asked.clear()
        self.clock.now += 5
        s.tick()
        s.finish()

        meta, rows = load_samples(self.out)
        self.assertEqual(s.columns, ["energy_mj", "power_mw"])
        self.assertEqual([m["name"] for m in meta["metrics"]], ["energy_mj", "power_mw"])
        self.assertEqual(meta["unsupported"], {
            "0": {"temp_mem_c": "Not Supported"},
            "1": {"power_mw": "Not Supported", "temp_mem_c": "Not Supported"}})
        self.assertEqual(self.backend.asked, [(0, ["energy_mj", "power_mw"]),
                                              (1, ["energy_mj"])])
        self.assertEqual(rows[1], {"t": self.clock.now - 5, "gpu": 1,
                                   "energy_mj": 2000, "power_mw": None})
        self.assertEqual(meta["stats"]["read_errors"], {})

    def test_writes_a_row_on_change_or_heartbeat(self):
        """Expected: after the first rows, a device's row is written only when
        one of its values has changed or the heartbeat has passed since its
        last row.

        Check: tick with nothing changed (no rows), change device 0's energy
        (a row for device 0 only), then let the heartbeat pass (rows for
        both)."""
        s = self.sampler()
        s.start()
        self.assertEqual(len(self.rows()), 2)

        self.clock.now += 0.1
        s.tick()
        self.assertEqual(len(self.rows()), 2)

        self.clock.now += 0.1
        self.backend.energy[0] += 7
        s.tick()
        rows = self.rows()
        self.assertEqual(len(rows), 3)
        self.assertEqual((rows[-1]["gpu"], rows[-1]["energy_mj"]), (0, 1007))

        self.clock.now += 0.85  # 1.05 s since device 1's last row, 0.85 s for device 0
        s.tick()
        self.assertEqual([r["gpu"] for r in self.rows()[3:]], [1])

    def test_every_tick_writes_every_row(self):
        """Expected: with every_tick, every device gets a row on every tick.

        Check: three unchanged ticks after the probe give 2 + 3 x 2 rows."""
        s = self.sampler(every_tick=True)
        s.start()
        for _ in range(3):
            self.clock.now += 0.02
            s.tick()
        self.assertEqual(len(self.rows()), 8)

    def test_read_error_mid_run_is_an_empty_cell_and_counted(self):
        """Expected: a metric that fails after the probe is written as an
        empty cell (never zero or a stale value), counted in the statistics,
        and still read on later ticks.

        Check: break energy for one tick, then mend it."""
        s = self.sampler()
        s.start()
        self.backend.broken = True
        self.clock.now += 0.1
        s.tick()
        self.backend.broken = False
        self.clock.now += 0.1
        s.tick()
        s.finish()

        meta, rows = load_samples(self.out)
        energy0 = [r["energy_mj"] for r in rows if r["gpu"] == 0]
        self.assertEqual(energy0, [1000, None, 1000])  # probe, broken, mended
        self.assertEqual(meta["stats"]["read_errors"], {"energy_mj": 2})

    def test_run_stops_with_a_final_row_for_every_device(self):
        """Expected: when stopped, the sampler takes one last sample and writes
        it for every device even if nothing changed, so the series covers the
        whole run.

        Check: run with stop already set; the last two rows are new rows for
        devices 0 and 1."""
        import threading
        s = self.sampler()
        s.start()
        stop = threading.Event()
        stop.set()
        self.clock.now += 0.5
        s.run(stop)
        rows = self.rows()
        self.assertEqual(len(rows), 4)
        self.assertEqual([(r["gpu"], r["t"]) for r in rows[2:]],
                         [(0, self.clock.now), (1, self.clock.now)])

    def test_run_skips_ticks_it_has_fallen_behind_on(self):
        """Expected: ticks are due at fixed intervals from the start; when the
        sampler falls behind it skips the ticks already missed, rather than
        running them back to back, and counts them.

        Check: with a 1 s interval, make one tick's reads take 4.5 s of the
        fake monotonic clock and run for 10 s; count ticks and missed ticks."""
        backend = ScriptedBackend(clock=self.mono)
        s = self.sampler(backend=backend, interval=1.0)
        s.start()

        class FakeStop:
            def __init__(stop_self):
                stop_self.waits = 0

            def is_set(stop_self):
                return False

            def wait(stop_self, timeout):
                self.mono.now += timeout
                return False

        original_tick = s.tick

        def tick(force=False):
            if s._ticks == 1:  # the second tick of run() is slow
                backend.read_delay = 2.25  # two devices: 4.5 s in all
            original_tick(force)
            backend.read_delay = 0.0

        s.tick = tick
        s.run(FakeStop(), duration=10.0)
        # Ticks due at 1..10 s; the tick at 2 s ends at 6.5 s, so 3, 4 and 5 are
        # skipped and it resumes at 6 s; plus the final tick.
        self.assertEqual(s._missed_ticks, 3)
        self.assertEqual(s._ticks, 10 - 3 + 1)

    def test_rows_are_on_disk_before_the_sampler_stops(self):
        """Expected: rows are flushed as they are written, so a sampler killed
        without warning still leaves a usable file.

        Check: read the file after start() and a tick, without finish()."""
        s = self.sampler(every_tick=True)
        s.start()
        s.tick()
        self.assertEqual(len(self.rows()), 4)

    def test_gzip_output_round_trips(self):
        """Expected: with gzip_output the samples file is compressed when the
        sampler finishes, the metadata names the compressed file, and reading
        it back (by either file) gives the same rows as were written, ints
        as ints and empty cells as None.

        Check: finish with gzip_output, then load via the .csv.gz and via the
        .meta.json."""
        s = self.sampler(gzip_output=True)
        s.start()
        s.finish()
        gz = self.out.with_name("gpu_metrics.csv.gz")
        self.assertFalse(self.out.exists())
        meta_by_csv, rows_by_csv = load_samples(gz)
        meta_by_meta, rows_by_meta = load_samples(self.out.with_name("gpu_metrics.meta.json"))
        self.assertEqual(meta_by_csv["samples_file"], "gpu_metrics.csv.gz")
        self.assertEqual(meta_by_csv["status"], "stopped")
        self.assertEqual(rows_by_csv, rows_by_meta)
        self.assertEqual([(r["gpu"], r["energy_mj"], r["power_mw"]) for r in rows_by_csv],
                         [(0, 1000, 300_000), (1, 2000, None)])


# -- hardware that reports little, or reports it oddly ---------------------------

class OddBackend(Backend):
    """A backend for unusual hardware. readings[device] maps metric names to
    whatever the library returned (names left out are silently not
    answered), or is an exception, which read() raises."""

    name = "odd"

    def __init__(self, metrics, readings, info_error=None):
        self._metrics = metrics
        self.readings = readings
        self.info_error = info_error
        self.asked = []

    def open(self):
        pass

    def info(self):
        if self.info_error:
            raise self.info_error
        return {}

    def devices(self):
        return [{"index": d} for d in sorted(self.readings)]

    def metrics(self):
        return self._metrics

    def read(self, device, names):
        self.asked.append((device, list(names)))
        reading = self.readings[device]
        if isinstance(reading, Exception):
            raise reading
        return {n: reading[n] for n in names if n in reading}, {}


class LimitedHardwareTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "gpu_metrics.csv"
        self.clock = FakeTime()
        self.s = None

    def tearDown(self):
        if self.s is not None and self.s.writer is not None:
            self.s.writer.close()
        self.tmp.cleanup()

    def sampler(self, backend):
        self.backend = backend
        self.s = Sampler(backend, self.out, clock=self.clock, heartbeat=1.0)
        return self.s

    def test_invalid_reason_accepts_only_non_negative_numbers(self):
        """Expected: a reading is valid only if it is a finite, non-negative
        int or float and not an all-ones "not available" value.

        Check: valid and invalid examples, including the sentinels as ints and
        as a float."""
        for ok in (0, 7, 1.5, 2**32 - 2, 2**40):
            self.assertIsNone(invalid_reason(ok), ok)
        for bad in (None, "N/A", b"1", True, float("nan"), float("inf"), -1, -0.5,
                    2**32 - 1, 2**64 - 1, float(2**32 - 1), [1]):
            self.assertIsNotNone(invalid_reason(bad), bad)

    def test_values_that_are_not_readings_count_as_unsupported(self):
        """Expected: at the probe, a metric whose value is not a valid reading
        (None, text, NaN, negative, a "not available" sentinel, a bool), or
        which the backend silently does not answer, is unsupported on that
        device, with the reason recorded; its column exists only if another
        device reports it, and is empty for this one.

        Check: device 0 returns every kind of bad value and omits one metric;
        device 1 has a valid power reading."""
        names = ["energy_mj", "power_mw", "util_gpu_pct", "util_mem_pct",
                 "temp_gpu_c", "mem_used_bytes", "clock_sm_mhz", "pstate",
                 "clock_mem_mhz"]
        bad = {"power_mw": None, "util_gpu_pct": "N/A", "util_mem_pct": float("nan"),
               "temp_gpu_c": -1, "mem_used_bytes": 2**64 - 1,
               "clock_sm_mhz": 2**32 - 1, "pstate": True}
        backend = OddBackend([CATALOGUE[n] for n in names], {
            0: {"energy_mj": 5, **bad},
            1: {"energy_mj": 6, **bad, "power_mw": 250_000},
        })
        s = self.sampler(backend)
        s.start()
        s.finish()

        meta, rows = load_samples(self.out)
        self.assertEqual(s.columns, ["energy_mj", "power_mw"])
        self.assertEqual(meta["supported"], {"0": ["energy_mj"], "1": ["energy_mj", "power_mw"]})
        reasons = meta["unsupported"]["0"]
        self.assertEqual(set(reasons), set(bad) | {"clock_mem_mhz"})
        self.assertEqual(reasons["clock_mem_mhz"], "no value returned")
        for name in bad:
            self.assertTrue(reasons[name].startswith("invalid value ("), reasons[name])
        self.assertEqual([(r["gpu"], r["energy_mj"], r["power_mw"]) for r in rows],
                         [(0, 5, None), (1, 6, 250_000)])

    def test_a_device_whose_read_raises_is_left_out(self):
        """Expected: a read that raises at the probe fails every metric of that
        device only; the device is recorded as supporting nothing, gets no
        rows, and is not read again, while the other device is sampled.

        Check: device 1 raises; probe, tick, and look at the metadata, rows
        and what the backend was asked afterwards."""
        backend = OddBackend([CATALOGUE["energy_mj"]], {
            0: {"energy_mj": 5}, 1: RuntimeError("device lost")})
        s = self.sampler(backend)
        s.start()
        backend.asked.clear()
        self.clock.now += 2
        s.tick()
        s.finish()

        meta, rows = load_samples(self.out)
        self.assertEqual(meta["supported"], {"0": ["energy_mj"], "1": []})
        self.assertEqual(meta["unsupported"]["1"],
                         {"energy_mj": "read failed: RuntimeError: device lost"})
        self.assertEqual({r["gpu"] for r in rows}, {0})
        self.assertEqual(backend.asked, [(0, ["energy_mj"])])

    def test_bad_or_failed_readings_mid_run_are_empty_cells(self):
        """Expected: after the probe, an invalid value or a read that raises is
        written as an empty cell (never zero, never the last good value), is
        counted per metric, and does not stop sampling: good readings come
        back on later ticks.

        Check: device 0 returns NaN energy and device 1 raises for one tick,
        then both recover."""
        backend = OddBackend([CATALOGUE["energy_mj"], CATALOGUE["power_mw"]], {
            0: {"energy_mj": 5, "power_mw": 100}, 1: {"energy_mj": 6, "power_mw": 200}})
        s = self.sampler(backend)
        s.start()
        good = dict(backend.readings)
        backend.readings = {0: {"energy_mj": float("nan"), "power_mw": 100},
                            1: OSError("busy")}
        self.clock.now += 0.1
        s.tick()
        backend.readings = good
        self.clock.now += 0.1
        s.tick()
        s.finish()

        meta, rows = load_samples(self.out)
        self.assertEqual([(r["gpu"], r["energy_mj"], r["power_mw"]) for r in rows], [
            (0, 5, 100), (1, 6, 200),        # probe
            (0, None, 100), (1, None, None),  # bad tick
            (0, 5, 100), (1, 6, 200),        # recovered
        ])
        self.assertEqual(meta["stats"]["read_errors"], {"energy_mj": 2, "power_mw": 1})

    def test_no_reportable_metric_writes_no_samples(self):
        """Expected: if no device reports any valid metric, the sampler writes
        no samples file, and its metadata is marked unavailable with every
        reason, so a pipeline can tell this run from one with data.

        Check: start() raises NoUsableMetrics; finish as main() does, then look
        at the files."""
        backend = OddBackend([CATALOGUE["energy_mj"]], {0: {"energy_mj": None}})
        s = self.sampler(backend)
        with self.assertRaises(NoUsableMetrics):
            s.start()
        s.finish("unavailable", error="no metrics")

        self.assertFalse(self.out.exists())
        meta = json.loads(self.out.with_name("gpu_metrics.meta.json").read_text())
        self.assertEqual(meta["status"], "unavailable")
        self.assertNotIn("samples_file", meta)
        self.assertEqual(meta["unsupported"],
                         {"0": {"energy_mj": "invalid value (not a number: None)"}})

    def test_backend_specific_metrics_and_a_failing_info_are_fine(self):
        """Expected: a backend can offer metrics outside the shared catalogue
        (sampled and described like any other), and an info() that raises is
        recorded rather than stopping the run.

        Check: an accelerator-specific utilisation metric and a raising
        info()."""
        cube = Metric("cube_util_pct", "%", GAUGE, "Matrix-unit busy time.")
        backend = OddBackend([CATALOGUE["power_mw"], cube],
                             {0: {"power_mw": 90_000, "cube_util_pct": 55}},
                             info_error=RuntimeError("no version API"))
        s = self.sampler(backend)
        s.start()
        s.finish()

        meta, rows = load_samples(self.out)
        self.assertEqual(meta["backend_info"], {"error": "RuntimeError: no version API"})
        self.assertEqual([m["name"] for m in meta["metrics"]], ["power_mw", "cube_util_pct"])
        self.assertEqual(rows[0]["cube_util_pct"], 55)


# -- the command line ------------------------------------------------------------

class CliCase(unittest.TestCase):
    """Runs python3 -m gpu_metrics in a temporary directory."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "gpu_metrics.csv"
        self.meta = Path(self.tmp.name) / "gpu_metrics.meta.json"
        self.env = {**os.environ, "PYTHONPATH": str(PIPELINE_DIR)}

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "gpu_metrics", *args],
                              env=self.env, capture_output=True, text=True, timeout=30)


class CommandLineTest(CliCase):

    def test_sigkill_leaves_samples_the_summary_still_reads(self):
        """Expected: a sampler killed with SIGKILL, as asked for .csv.gz like
        the job does, leaves plain CSV and metadata still 'running'; the
        summary, given the .csv.gz path as gm_finish gives it, reads the plain
        file and warns that the sampler never finished. A stage that ended
        before the kill has its energy; the stage the kill fell in has
        readings for only part of it, so no energy, with a coverage warning.

        Check: the mock backend at 0.01 s; stage 'before' from once it is
        running, stage 'during' 0.3 s later, SIGKILL 0.3 s after that, the
        stages ended, then summarise."""
        from gpu_metrics import stages, summary
        gz = self.out.with_name(self.out.name + ".gz")
        marks = self.out.with_name("job_stages.jsonl")
        proc = subprocess.Popen(
            [sys.executable, "-m", "gpu_metrics", "--backend", "mock",
             "--out", str(gz), "--interval", "0.01"],
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.time() + 10
            while time.time() < deadline:
                if self.meta.exists() and json.loads(self.meta.read_text())["status"] == "running":
                    break
                time.sleep(0.02)
            stages.mark(marks, "before")
            time.sleep(0.3)
            stages.mark(marks, "during")
            time.sleep(0.3)
            proc.kill()
            proc.communicate(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        stages.mark(marks, None)
        self.assertFalse(gz.exists())
        self.assertTrue(self.out.exists())
        self.assertEqual(json.loads(self.meta.read_text())["status"], "running")

        r = summary.summarise([gz], marks)
        self.assertEqual(Path(r["inputs"]["samples"][0]["path"]).name, self.out.name)
        before, during = r["stages"]
        self.assertGreater(before["totals"]["gpu"]["energy_j"], 0)
        self.assertNotIn("energy_j", during["totals"].get("gpu", {}))
        codes = [(w["code"], w["stage"]) for w in r["warnings"]]
        self.assertIn(("sampler_unfinished", None), codes)
        self.assertIn(("low_coverage", "during"), codes)
        self.assertNotIn("sampler_no_samples", [c for c, _ in codes])

    def test_sigterm_takes_a_last_sample_and_records_the_run(self):
        """Expected: SIGTERM, which is how the pipeline will stop the sampler,
        ends it cleanly: exit 0, a last row per device taken after the signal,
        and metadata marked stopped with the run's statistics.

        Check: run against the mock backend, wait for it to start, send
        SIGTERM, then read the files back."""
        proc = subprocess.Popen(
            [sys.executable, "-m", "gpu_metrics", "--backend", "mock",
             "--out", str(self.out), "--interval", "0.01"],
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.time() + 10
            while time.time() < deadline:
                if self.meta.exists() and json.loads(self.meta.read_text())["status"] == "running":
                    break
                time.sleep(0.02)
            time.sleep(0.3)
            signalled_at = time.time()
            proc.send_signal(signal.SIGTERM)
            _, stderr = proc.communicate(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        self.assertEqual(proc.returncode, 0, stderr)
        self.assertIn("Stopped after", stderr)

        meta, rows = load_samples(self.out)
        self.assertEqual(meta["status"], "stopped")
        self.assertGreater(meta["stats"]["ticks"], 5)
        self.assertEqual(meta["stats"]["rows"], len(rows))
        self.assertEqual({r["gpu"] for r in rows[-2:]}, {0, 1})
        self.assertTrue(all(r["t"] >= signalled_at for r in rows[-2:]))
        energy0 = [r["energy_mj"] for r in rows if r["gpu"] == 0]
        self.assertEqual(energy0, sorted(energy0))
        self.assertGreater(energy0[-1], energy0[0])

    def test_no_backend_is_not_an_error(self):
        """Expected: with no usable backend the sampler writes no samples,
        records why in the metadata, and exits 0 so the run it was meant to
        measure carries on.

        Check: ask for the amdsmi stub."""
        result = self.run_cli("--backend", "amdsmi", "--out", str(self.out))
        self.assertEqual(result.returncode, 0)
        self.assertIn("stub", result.stderr)
        self.assertFalse(self.out.exists())
        meta = json.loads(self.meta.read_text())
        self.assertEqual(meta["status"], "unavailable")
        self.assertEqual(meta["backend_attempts"][0]["backend"], "amdsmi")

    def test_nothing_to_sample_is_not_an_error(self):
        """Expected: when the backend opens but none of the asked-for metrics
        is reportable, the sampler exits 0 without a samples file, with the
        metadata marked unavailable.

        Check: ask the mock backend (energy, power, utilisation, memory only)
        for a temperature."""
        result = self.run_cli("--backend", "mock", "--out", str(self.out),
                              "--metrics", "temp_gpu_c", "--duration", "0.05")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("no device reports any requested metric", result.stderr)
        self.assertFalse(self.out.exists())
        self.assertEqual(json.loads(self.meta.read_text())["status"], "unavailable")

    def test_metrics_option_selects_columns_and_rejects_unknown_names(self):
        """Expected: --metrics limits the columns to those named; an unknown
        name is a usage error.

        Check: sample energy only for a moment; then pass a misspelt name."""
        result = self.run_cli("--backend", "mock", "--out", str(self.out),
                              "--metrics", "energy_mj", "--duration", "0.05")
        self.assertEqual(result.returncode, 0, result.stderr)
        _, rows = load_samples(self.out)
        self.assertEqual(set(rows[0]), {"t", "gpu", "energy_mj"})

        result = self.run_cli("--backend", "mock", "--out", str(self.out),
                              "--metrics", "energy_mj,power_w")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown metrics in --metrics: power_w", result.stderr)


# -- timestamps, device and metric selection, run statistics ----------------------

class SamplerOptionsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "gpu_metrics.csv"
        self.clock = FakeTime()
        self.s = None

    def tearDown(self):
        if self.s is not None and self.s.writer is not None:
            self.s.writer.close()
        self.tmp.cleanup()

    def sampler(self, backend, **kwargs):
        # One fake clock for wall and monotonic time, so a slow read shows in both.
        self.s = Sampler(backend, self.out, clock=self.clock, monotonic=self.clock,
                         heartbeat=1.0, **kwargs)
        return self.s

    def test_rows_are_stamped_at_the_middle_of_the_read(self):
        """Expected: a row's time is the midpoint of its device's read, so a
        slow read is not stamped early, and the metadata says so.

        Check: each read takes 4 ms of fake time; the probe's first row is
        stamped 2 ms after the read began."""
        backend = ScriptedBackend(clock=self.clock, read_delay=0.004)
        s = self.sampler(backend)
        began = self.clock.now
        s.start()
        rows = load_samples(self.out)[1]
        self.assertAlmostEqual(rows[0]["t"], began + 0.002, places=6)
        self.assertAlmostEqual(rows[1]["t"], began + 0.006, places=6)
        self.assertIn("midpoint", json.loads(s.meta_path.read_text())["clock"])

    def test_devices_limits_which_gpus_are_read(self):
        """Expected: with devices given, only those GPUs are probed, read and
        written, so each GPU can have its own sampler process; an index the
        backend does not have is an error at start.

        Check: sample device 1 only, tick, and look at what was asked for and
        written; then ask for device 5."""
        backend = ScriptedBackend()
        s = self.sampler(backend, devices=[1])
        s.start()
        self.clock.now += 0.1
        backend.energy[1] += 5
        s.tick()
        self.assertEqual({d for d, _ in backend.asked}, {1})
        self.assertEqual({r["gpu"] for r in load_samples(self.out)[1]}, {1})
        self.assertEqual(s.meta["settings"]["devices"], [1])
        s.writer.close()

        with self.assertRaisesRegex(ValueError, "no such device"):
            Sampler(ScriptedBackend(), Path(self.tmp.name) / "x.csv", devices=[5]).start()

    def test_exclude_drops_metrics(self):
        """Expected: excluded metrics get no column and are never read, so a
        slow sampler can take everything but energy beside a fast energy-only
        one.

        Check: exclude energy_mj; the only column is power_mw."""
        backend = ScriptedBackend()
        s = self.sampler(backend, exclude=["energy_mj"])
        s.start()
        self.assertEqual(s.columns, ["power_mw"])
        self.assertTrue(all("energy_mj" not in names for _, names in backend.asked))
        self.assertEqual(s.meta["settings"]["exclude"], ["energy_mj"])

    def test_statistics_record_read_time_and_counter_update_interval(self):
        """Expected: the run statistics give each device's read time, and how
        often each counter was seen to change, so every run records the
        resolution it achieved on its hardware.

        Check: reads take 3 ms; tick every 20 ms for 2 s while device 0's
        energy steps every 100 ms. The median interval between changes is
        100 ms and the mean read time 3 ms."""
        backend = ScriptedBackend(clock=self.clock, read_delay=0.003)
        s = self.sampler(backend)
        s.start()
        for k in range(1, 101):
            self.clock.now += 0.02 - 2 * 0.003  # 20 ms per tick, reads included
            if k % 5 == 0:
                backend.energy[0] += 1000
            s.tick()
        s.finish()
        stats = json.loads(s.meta_path.read_text())["stats"]
        self.assertAlmostEqual(stats["read_s"]["0"]["mean"], 0.003, places=6)
        energy = stats["counter_update_interval"]["0"]["energy_mj"]
        self.assertEqual(energy["changes"], 20)
        self.assertAlmostEqual(energy["median_s"], 0.1, places=6)
        self.assertNotIn("1", stats["counter_update_interval"])  # device 1 never changed

    def test_metric_sources_are_recorded_for_the_sampled_metrics(self):
        """Expected: the metadata records where the backend gets each sampled
        metric, so results from different hardware can be compared knowing
        what each number means; a backend that fails to say is recorded, not
        fatal.

        Check: a backend describing energy and power, sampling energy only;
        then a backend whose metric_sources() raises."""
        class Described(ScriptedBackend):
            def metric_sources(self):
                return {"energy_mj": "board counter", "power_mw": "1 s average"}

        s = self.sampler(Described(), metrics=["energy_mj"])
        s.start()
        self.assertEqual(s.meta["metric_sources"], {"energy_mj": "board counter"})
        s.writer.close()

        class Broken(ScriptedBackend):
            def metric_sources(self):
                raise RuntimeError("no docs")

        s = self.sampler(Broken())
        s.start()
        self.assertEqual(s.meta["metric_sources"], {"error": "RuntimeError: no docs"})

    def test_only_energy_is_marked_comparable_across_vendors(self):
        """Expected: the catalogue marks only energy_mj as meaning the same on
        every backend, and the NVML backend says where it gets every metric it
        provides.

        Check: the cross_vendor flags, and NvmlBackend.metric_sources()
        against its metrics()."""
        self.assertEqual([n for n, m in CATALOGUE.items() if m.cross_vendor], ["energy_mj"])
        backend, _ = open_nvml()
        self.assertEqual(set(backend.metric_sources()), {m.name for m in backend.metrics()})


class CommandLineOptionsTest(CliCase):
    """--devices and --exclude, through the command line."""

    def test_devices_and_exclude(self):
        """Expected: --devices and --exclude select GPUs and drop metrics;
        malformed values are usage errors.

        Check: sample mock device 1 without power for a moment; then pass a
        non-numeric device and an unknown metric to exclude."""
        result = self.run_cli("--backend", "mock", "--out", str(self.out), "--devices", "1",
                              "--exclude", "power_mw", "--duration", "0.05")
        self.assertEqual(result.returncode, 0, result.stderr)
        _, rows = load_samples(self.out)
        self.assertEqual({r["gpu"] for r in rows}, {1})
        self.assertNotIn("power_mw", rows[0])

        result = self.run_cli("--backend", "mock", "--out", str(self.out), "--devices", "one")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--devices takes comma-separated integers", result.stderr)
        result = self.run_cli("--backend", "mock", "--out", str(self.out), "--exclude", "watts")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown metrics in --exclude: watts", result.stderr)

    def test_a_missing_device_fails_the_sampler_not_the_run(self):
        """Expected: asking for a device the backend does not have stops the
        sampler, with the reason in its metadata, but still exits 0.

        Check: ask the two-GPU mock backend for device 3."""
        result = self.run_cli("--backend", "mock", "--out", str(self.out), "--devices", "3",
                              "--duration", "0.05")
        self.assertEqual(result.returncode, 0, result.stderr)
        meta = json.loads(self.meta.read_text())
        self.assertEqual(meta["status"], "failed")
        self.assertIn("no such device", meta["error"])


# -- fixes from the QA review ---------------------------------------------------

HANGING_BACKEND = """
import sys, time
import gpu_metrics.backends as backends
from gpu_metrics.backends.mock import MockBackend
class Hanging(MockBackend):
    reads = 0
    def read(self, device, names):
        Hanging.reads += 1
        if Hanging.reads > 20:
            time.sleep(60)  # a GPU library call that never returns
        return super().read(device, names)
backends.BACKENDS["hanging"] = Hanging
from gpu_metrics.sampler import main
sys.exit(main(sys.argv[1:]))
"""

SLOW_OPEN_BACKEND = """
import sys, time
import gpu_metrics.backends as backends
from gpu_metrics.backends.mock import MockBackend
class SlowOpen(MockBackend):
    def open(self):
        time.sleep(3)  # like nvmlInit on a large node without persistence mode
        super().open()
backends.BACKENDS["slow"] = SlowOpen
from gpu_metrics.sampler import main
sys.exit(main(sys.argv[1:]))
"""


class SamplerRobustnessTest(CliCase):

    def test_stop_signal_while_the_backend_opens_exits_cleanly(self):
        """Expected: a stop signal while the backend is still opening (nvmlInit
        can take seconds on a large node) ends the sampler promptly with exit
        0 and metadata saying it stopped.

        Check: a backend whose open() takes 3 s; SIGTERM after 0.5 s, with a
        1 s stop timeout."""
        proc = subprocess.Popen(
            [sys.executable, "-c", SLOW_OPEN_BACKEND, "--backend", "slow", "--out", str(self.out),
             "--stop-timeout", "1"],
            env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.5)
        began = time.time()
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=20), 0)
        self.assertLess(time.time() - began, 2.5)
        meta = json.loads(self.meta.read_text())
        self.assertEqual(meta["status"], "stopped")

    def test_a_hung_read_does_not_hold_up_the_run(self):
        """Expected: if a GPU library call never returns, a stop signal still
        ends the sampler within --stop-timeout, with exit 0 and metadata that
        says what happened; rows already taken stay on disk.

        Check: a backend whose 21st read sleeps for a minute; SIGTERM once it
        hangs, with a 1 s stop timeout."""
        proc = subprocess.Popen(
            [sys.executable, "-c", HANGING_BACKEND, "--backend", "hanging", "--out", str(self.out),
             "--interval", "0.01", "--stop-timeout", "1"],
            env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            time.sleep(1.0)
            began = time.time()
            proc.send_signal(signal.SIGTERM)
            self.assertEqual(proc.wait(timeout=20), 0)
            self.assertLess(time.time() - began, 5)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stderr.close()
        meta = json.loads(self.meta.read_text())
        self.assertEqual(meta["status"], "stopped")
        self.assertIn("still running", meta["error"])
        self.assertGreater(len(load_samples(self.out)[1]), 0)

    def test_unavailable_backend_with_an_unwritable_out_still_exits_0(self):
        """Expected: with no backend, failing to write the metadata is logged,
        not raised.

        Check: --backend amdsmi (a stub) with --out in a missing directory."""
        result = self.run_cli("--backend", "amdsmi", "--out", str(Path(self.tmp.name) / "no" / "x.csv"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_out_ending_gz_writes_a_real_gzip_file(self):
        """Expected: --out x.csv.gz means compress the samples into x.csv.gz.

        Check: sample briefly to a .csv.gz name and read it back."""
        out = Path(self.tmp.name) / "s.csv.gz"
        result = self.run_cli("--backend", "mock", "--out", str(out), "--duration", "0.05")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(out.exists())
        self.assertGreater(len(load_samples(out)[1]), 0)

    def test_non_finite_timings_are_usage_errors(self):
        """Expected: --interval, --heartbeat or --duration of nan or inf is a
        usage error, not a busy loop.

        Check: each in turn."""
        for option, value in (("--interval", "nan"), ("--interval", "inf"),
                              ("--heartbeat", "nan"), ("--duration", "nan")):
            result = self.run_cli("--backend", "mock", "--out", str(self.out), option, value)
            self.assertEqual(result.returncode, 2, (option, value))


class RobustnessUnitTest(unittest.TestCase):

    def test_a_backend_that_fails_oddly_is_just_unavailable(self):
        """Expected: a backend whose constructor or open() raises anything,
        not only BackendUnavailable, is skipped as unavailable.

        Check: open_backend with a backend that raises AttributeError."""
        class Odd(Backend):
            name = "odd"

            def open(self):
                raise AttributeError("module 'pynvml' has no attribute 'nvmlDeviceGetX'")

        with self.assertRaises(BackendUnavailable) as caught:
            open_backend("odd", factories={"odd": Odd})
        self.assertIn("AttributeError", caught.exception.args[1][0]["error"])

    def test_counters_may_pass_the_32_bit_all_ones_value(self):
        """Expected: a 64-bit counter crossing 2**32 - 1 is a reading; for a
        gauge that value means "not available"; 2**64 - 1 is never a reading.

        Check: invalid_reason with each kind."""
        self.assertIsNone(invalid_reason(2**32 - 1, "counter"))
        self.assertIsNotNone(invalid_reason(2**32 - 1, "gauge"))
        self.assertIsNotNone(invalid_reason(2**64 - 1, "counter"))

    def test_gaps_in_polling_are_recorded(self):
        """Expected: when the sampler falls behind by at least five intervals
        (and 50 ms), the stretch without polling is recorded in the run
        statistics, so anything computed from the samples knows they are
        missing there.

        Check: a 0.1 s interval where one tick's reads take 1 s."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        clock = FakeTime()
        backend = ScriptedBackend(clock=clock)
        s = Sampler(backend, Path(tmp.name) / "g.csv", interval=0.1, clock=clock, monotonic=clock)
        s.start()

        class FakeStop:
            def is_set(self):
                return False

            def wait(self, timeout):
                clock.now += timeout
                return False

        original_tick = s.tick

        def tick(force=False):
            if s._ticks == 3:
                backend.read_delay = 0.5  # two devices: 1 s
            original_tick(force)
            backend.read_delay = 0.0

        s.tick = tick
        s.run(FakeStop(), duration=2.0)
        s.finish()
        stats = json.loads(s.meta_path.read_text())["stats"]
        self.assertEqual(stats["gap_count"], 1)
        (a, b), = stats["gaps"]
        self.assertAlmostEqual(b - a, 1.0, places=6)


# -- run-level additions: GPM, health, processes ----------------------------------

class NvmlRunLevelTest(unittest.TestCase):

    def test_gpm_reads_measure_from_the_previous_read(self):
        """Expected: GPM activity is measured between consecutive reads of a
        device: the first read from a sample taken when the backend opened,
        each later one from the read before.

        Check: read the GPM metrics of device 0 twice and look at which
        samples each GPM query compared."""
        backend, fake = open_nvml()
        names = ["sm_active_pct", "tensor_active_pct"]
        backend.read(0, names)
        backend.read(0, names)
        (d1, prev1, new1), (d2, prev2, new2) = fake.gpm_reads
        self.assertEqual((d1, d2), (0, 0))
        self.assertLess(prev1, new1)
        self.assertEqual(prev2, new1)  # the second read starts where the first ended
        self.assertGreater(new2, new1)

    def test_gpu_without_gpm_reports_it_unsupported(self):
        """Expected: on a GPU without GPM, the GPM metrics are errors for that
        GPU only, and its description says GPM is unsupported.

        Check: a fake where only device 1 supports GPM."""
        backend, _ = open_nvml(gpm_devices={1})
        values, errors = backend.read(0, ["sm_active_pct", "energy_mj"])
        self.assertIn("energy_mj", values)
        self.assertIn("GPM not supported", errors["sm_active_pct"])
        self.assertEqual(backend.read(1, ["sm_active_pct"])[0], {"sm_active_pct": 55.5})
        self.assertEqual([d["gpm_supported"] for d in backend.devices()], [False, True])

    def test_gpm_first_read_comes_long_enough_after_open(self):
        """Expected: opening waits GPM_MIN_INTERVAL_S after the first GPM
        sample, so a read straight after opening still measures over that long
        and gets values (two samples milliseconds apart gave NaN on an H100,
        and the sampler's first read decides what is supported). No wait
        when no GPU has GPM.

        Check: a clock that stands still except when slept on; the first read
        after opening gets GPM values; a fake without GPM sleeps not at all."""
        clock = SteppingClock(step=0.0)
        backend, _ = open_nvml(clock=clock)
        self.assertEqual(clock.slept, [GPM_MIN_INTERVAL_S])
        values, errors = backend.read(0, ["sm_active_pct"])
        self.assertEqual((values, errors), ({"sm_active_pct": 55.5}, {}))
        clock = SteppingClock(step=0.0)
        open_nvml(clock=clock, gpm_devices=())
        self.assertEqual(clock.slept, [])

    def test_gpm_read_too_soon_keeps_the_older_sample(self):
        """Expected: a GPM read sooner than GPM_MIN_INTERVAL_S after the last
        reports the GPM metrics as errors saying so, takes no sample, and the
        next read measures from the older sample.

        Check: a clock that moves 50 ms per read; read twice (the second too
        soon), then wait and read again, and look at which samples were
        compared."""
        clock = SteppingClock(step=0.05)
        backend, fake = open_nvml(clock=clock)
        backend.read(0, ["sm_active_pct"])
        values, errors = backend.read(0, ["sm_active_pct", "energy_mj"])
        self.assertIn("energy_mj", values)
        self.assertIn("200 ms between them", errors["sm_active_pct"])
        clock.sleep(GPM_MIN_INTERVAL_S)
        self.assertIn("sm_active_pct", backend.read(0, ["sm_active_pct"])[0])
        (_, _, first), (_, prev, _) = fake.gpm_reads
        self.assertEqual(prev, first)  # the skipped read took no sample

    def test_gpm_nan_is_an_error_giving_the_gap(self):
        """Expected: a GPM metric that comes back NaN is an error that says
        how far apart the samples were, not a value.

        Check: a fake whose GPM metrics are NaN, read one second apart."""
        backend, fake = open_nvml()
        fake.gpm_nan = True
        values, errors = backend.read(0, ["sm_active_pct", "energy_mj"])
        self.assertNotIn("sm_active_pct", values)
        self.assertRegex(errors["sm_active_pct"], r"GPM gave nan over \d+ ms between samples")

    def test_health_processes_and_configuration(self):
        """Expected: the backend reports health counters, the processes using
        each GPU with their memory and name, and configuration in each
        device's description.

        Check: the fake's canned values."""
        backend, _ = open_nvml()
        self.assertEqual(backend.health(0), {
            "ecc_corrected_volatile": 0, "ecc_uncorrected_volatile": 0, "pcie_replays": 3,
            "remapped_rows_corrected": 1, "remapped_rows_uncorrected": 0,
            "remap_pending": 0, "remap_failure": 0})
        self.assertEqual(backend.processes(0), [
            {"pid": 4242, "used_memory_bytes": 70 * 2**30, "name": "python3"}])
        self.assertEqual(backend.processes(1), [])
        desc = backend.devices()[0]
        self.assertEqual((desc["persistence_mode"], desc["mig_mode"]), (1, 0))


class SamplerRunLevelTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = FakeTime()

    def tearDown(self):
        self.tmp.cleanup()

    def test_health_and_processes_are_recorded(self):
        """Expected: the metadata records each device's health counters at the
        start and end of sampling with any that changed, the processes using
        it when sampling began, and every process seen while sampling, with
        when.

        Check: a run during which a corrected ECC error appears and a second
        process starts on device 1."""
        backend, fake = open_nvml()
        s = Sampler(backend, Path(self.tmp.name) / "s.csv", clock=self.clock,
                    monotonic=self.clock, process_interval=5.0)
        s.start()
        fake.ecc_corrected = 2
        fake.processes[1] = [SimpleNamespace(pid=777, usedGpuMemory=2**30)]
        self.clock.now += 6
        s.tick()
        s.finish()
        meta = json.loads(s.meta_path.read_text())
        self.assertEqual(meta["health"]["0"]["changes"], {"ecc_corrected_volatile": [0, 2]})
        self.assertEqual([p["pid"] for p in meta["processes"]["0"]["at_start"]], [4242])
        self.assertEqual(meta["processes"]["1"]["at_start"], [])
        seen = meta["processes"]["1"]["seen"]["777"]
        self.assertEqual((seen["first_seen"], seen["max_used_memory_bytes"]),
                         (self.clock.now, 2**30))


if __name__ == "__main__":
    unittest.main()
