# GPU metrics sampler

Polls GPU metrics through a benchmark run and writes them with wall-time
timestamps (`time.time()`, the clock the benchmarks use), for measurements
over the run and its stages: energy used, and what the GPUs were doing and
limited by while they used it. EIDF MoE jobs run it on every benchmark (see
[In the EIDF MoE job](#in-the-eidf-moe-job)); agentic jobs and Vast.ai do not
yet.

The energy counter is exact over seconds and longer but only updates about
every 100 ms on H100/H200, and a read costs about 4 ms, so it is used here
for spans of seconds to hours, not for individual forward passes.

## One method on every backend

Results from different hardware must be comparable, so the method is the same
everywhere and anything that differs between platforms is measured and
recorded rather than adapted to:

- Energy comes from the energy counter, the one metric with the same meaning
  on every backend (`Metric.cross_vendor`). Other metrics are recorded under
  shared names and units, but vendors define them differently, so they
  describe a run rather than compare hardware.
- Every row is stamped with the host's `time.time()` at the midpoint of the
  read. Vendor timestamps are not used.
- Each backend says where it gets every metric and what its energy counter
  covers (`Backend.metric_sources()`, recorded as `meta.metric_sources`).
- Every run records the resolution it achieved: read time per device, missed
  ticks, and how often each counter changed (`meta.stats`).
- `pipeline/dev/nvml_probe` characterises a backend's counter (update
  interval, read cost, lag, overhead) through the same `Backend` interface,
  so the same checks run on any new hardware.

## Running it

From `pipeline/` (or with `pipeline/` on `PYTHONPATH`):

A run samples the GPUs, and the host if wanted, marks its stages, and
summarises afterwards:

```bash
M="python3 -m gpu_metrics"
$M --out "$RUN_DIR/gpu_metrics.csv.gz" & GPU_PID=$!
$M --backend host --out "$RUN_DIR/host_metrics.csv.gz" & HOST_PID=$!
$M.stages --file "$RUN_DIR/stages.jsonl" idle; sleep 30
$M.stages --file "$RUN_DIR/stages.jsonl" load
# ... start the server, wait until it is healthy ...
$M.stages --file "$RUN_DIR/stages.jsonl" ready; sleep 30
$M.stages --file "$RUN_DIR/stages.jsonl" benchmark
# ... run the benchmark ...
$M.stages --file "$RUN_DIR/stages.jsonl" --end
kill $GPU_PID $HOST_PID 2>/dev/null || true   # one may have exited already (nothing to sample)
wait $GPU_PID $HOST_PID                        # the samplers always exit 0
$M.summary --samples "$RUN_DIR/gpu_metrics.csv.gz" --samples "$RUN_DIR/host_metrics.csv.gz" \
    --stages "$RUN_DIR/stages.jsonl" --baseline idle --loaded-baseline ready \
    --out "$RUN_DIR/gpu_summary.json"
```

SIGTERM, SIGINT or SIGHUP stops the sampler. It then takes one last sample
and writes the run statistics. If there is no GPU backend, or anything else
goes wrong, the sampler logs to stderr, records the reason in the metadata
and exits 0. It never fails the run it is measuring. All GPU library calls
run in a worker thread, so a stop signal is answered even while the backend
is opening or a read has hung (NVML can hang after a GPU fault): after
`--stop-timeout` seconds (default 5) the sampler records what happened and
exits anyway.

```bash
python3 -m gpu_metrics --list    # each metric, and whether each GPU here supports it
```

One sampler reading every metric once a second (the default) is enough for
runs and stages of more than a few seconds: a full read costs about 9.5 ms per
H200, and the energy over a stage is known to within one interval at each
end. For shorter stages, a second sampler can read energy alone more often
(`--metrics energy_mj --interval 0.1` beside `--exclude energy_mj`), and
`--devices` gives each GPU its own process if reads on one GPU should not
wait for another.

Options:

- `--interval` sets the time between ticks (default 1 s).
- `--heartbeat` sets the longest gap between a device's rows (default 1 s).
- `--every-tick` writes a row for every device on every tick.
- `--metrics a,b` samples only the named metrics; `--exclude a,b` leaves
  them out.
- `--devices 0,1` samples only those device indices.
- `--gzip` compresses the samples file when sampling stops; an `--out` name
  ending in `.gz` implies it.
- `--stop-timeout` is how long to wait for a hung library call after a stop
  signal (default 5 s).
- `--duration` stops after that many seconds.
- `--backend auto|nvml|amdsmi|mock` picks the backend.

## Output

`gpu_metrics.csv`, one row per device per write:

```
t,gpu,energy_mj,power_mw,power_instant_mw,util_gpu_pct,util_mem_pct,...
1764000000.123456,0,52345678,301234,...
```

- `t` is `time.time()` at the midpoint of that device's read (schema v2;
  v1 took it just before the read). Energy is read first.
- `gpu` is the backend's device index. `meta.devices` gives each device's
  UUID and PCI bus ID. NVML numbers devices in PCI order, and CUDA may not.
- A row is written when any of the device's values changes, or when the
  heartbeat has passed. A value therefore holds until that device's next
  row.
- Every counter update is captured, to within one tick, as long as the tick
  is shorter than the counter's update interval.
- An empty cell means there is no valid reading. It is never written as
  zero or as the last good value.

## Hardware that reports less

Nothing is assumed about what an accelerator's monitoring library can report.
For every value from every backend:

- **Valid readings only.** A value counts as a reading only if it is a
  finite, non-negative number other than an all-ones 32- or 64-bit "not
  available" value (`metrics.invalid_reason`). Anything else is treated as
  missing: None, text such as `"N/A"`, NaN, negatives, bools.
- **First tick.** A metric that a device's backend says is unsupported,
  doesn't answer, or answers with no valid reading is dropped for that device
  for the whole run, with the reason recorded. A read that raises drops all
  of that device's metrics. A device that reports nothing is not read again.
- **Columns.** A column exists only if some device reports it. On the devices
  that don't, it is empty. `meta.supported` and `meta.unsupported` give the
  per-device detail.
- **Later ticks.** A failed or invalid reading is an empty cell, counted in
  `stats.read_errors`. The next tick tries again.
- **Nothing reportable.** If no device reports anything, no samples file is
  written, and the metadata is marked `unavailable` with every reason.
- **Vendor-specific metrics.** A backend may add metrics of its own beyond the
  shared catalogue. They are sampled and described like the others.

One limit: a metric whose first-tick read fails only momentarily stays off for
that device for the whole run.

`gpu_metrics.meta.json` holds:

- the schema and backend, with library and driver versions;
- each device's static description (name, UUID, memory, power limit and its
  default, maximum clocks, persistence, compute, ECC and MIG modes, whether
  GPM is supported);
- each column's unit, kind and meaning;
- per device, what it does not support and why;
- where the backend gets each sampled metric and what it covers
  (`metric_sources`);
- the settings, including `--metrics`, `--exclude` and `--devices`;
- per device, health counters at the start and end of sampling and which
  changed (`health`: ECC errors, remapped memory rows, PCIe replays), and the
  processes using it (`processes`: those already there when sampling began,
  and every one seen, checked every `--process-interval` seconds, default
  10);
- the run's statistics: ticks, ticks missed when reads ran slow, rows, tick
  time, read errors, read time per device (`read_s`), how often each
  counter changed (`counter_update_interval`; never finer than the tick), and
  stretches where the sampler fell behind and did not poll (`gaps`, with
  `gap_count`).

During a run its status is `running`. Afterwards it is `stopped`, `failed`
or `unavailable`.

`samples.load_samples(path)` reads both files back.

## Metrics

Each column has the same name and unit whichever backend fills it (see
`metrics.py`). The NVML backend reads these:

| column | kind | NVML source |
|---|---|---|
| `energy_mj` | counter | `nvmlDeviceGetTotalEnergyConsumption` |
| `power_mw` | gauge | `nvmlDeviceGetPowerUsage` (a 1 s average on Ampere+, except GA100) |
| `power_instant_mw` | gauge | field `NVML_FI_DEV_POWER_INSTANT` |
| `util_gpu_pct`, `util_mem_pct` | gauge | `nvmlDeviceGetUtilizationRates` |
| `mem_used_bytes` | gauge | `nvmlDeviceGetMemoryInfo` |
| `clock_sm_mhz`, `clock_mem_mhz` | gauge | `nvmlDeviceGetClockInfo` |
| `temp_gpu_c` | gauge | `nvmlDeviceGetTemperature` |
| `temp_mem_c` | gauge | field `NVML_FI_DEV_MEMORY_TEMP` |
| `pstate` | gauge | `nvmlDeviceGetPerformanceState` |
| `clocks_event_reasons` | flags | `nvmlDeviceGetCurrentClocksEventReasons` (`...ThrottleReasons` on old drivers) |
| `violation_power_ns`, `violation_thermal_ns` | counter | `nvmlDeviceGetViolationStatus` |
| `pcie_tx_bytes`, `pcie_rx_bytes` | counter | fields `NVML_FI_DEV_PCIE_COUNT_{TX,RX}_BYTES` |
| `nvlink_tx_kib`, `nvlink_rx_kib` | counter | fields `NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_{TX,RX}`, summed over links |
| `sm_active_pct`, `sm_occupancy_pct`, `tensor_active_pct`, `dram_bw_pct` | gauge | GPM (Hopper and newer) `SM_UTIL`, `SM_OCCUPANCY`, `ANY_TENSOR_UTIL`, `DRAM_BW_UTIL`, each averaged since the previous read |

**Utilisation is a duty cycle.** `util_gpu_pct` is the share of the driver's
sample window (1/6 s to 1 s) in which any kernel was running. One small kernel
on one SM counts as 100%. `util_mem_pct` likewise measures time, not
bandwidth.

For how much of the GPU was really in use, the GPM metrics are the ones to
read: the share of SMs busy, warp occupancy, tensor-core activity, and DRAM
bandwidth as a share of the maximum. Memory-bound decode and compute-bound
prefill look very different in them. Each reading covers the time since the
previous read of that device, so with one sampler they cover the whole run.
GPUs without GPM report them unsupported. Two GPM samples a few milliseconds
apart gave NaN for every metric on an H100, so the backend waits 200 ms
(`GPM_MIN_INTERVAL_S`) after its first sample when it opens, and a read that
comes sooner than that after the last one leaves the GPM cells empty. At
`--interval` below 0.2 s, some GPM cells will be empty.

## Backends

- `nvml` uses `pynvml` from the `nvidia-ml-py` package. The job images need
  that installed, which is part of the wiring step.
- `amdsmi` is a stub. `open()` reports it unavailable. The docstring maps
  amdsmi calls onto the shared metric names.
- `host` reads the host, not a GPU: its one device is the host's CPU load
  (`cpu_util_pct`) and memory in use (`host_mem_used_bytes`), from `/proc`,
  for the whole node. It reports no energy: CPU energy from RAPL is hidden
  from unprivileged pods, and was set aside. Run it as a separate sampler
  (`--backend host`).
- `mock` produces synthetic data for tests and wiring checks. It is only used
  when asked for by name.
- `auto` tries `nvml`, then `amdsmi`; it never picks `host` or `mock`.

To add a backend, subclass `backends.base.Backend`, report under the
`metrics.py` names and units, describe each metric in `metric_sources()`
(for `energy_mj`, the counter's scope: whole board or socket, with or without
memory), and register it in `backends/__init__.py`. Then run the probe with
`--backend <name>` on that hardware before comparing its results with others.

## Stages and the summary

`python3 -m gpu_metrics.stages --file stages.jsonl NAME` marks that stage
NAME begins now, ending the one before; `--end` ends the last. Marking never
fails the run. The marks file can also hold explicit spans,
`{"name": ..., "start": ..., "end": ...}`, which may overlap: an agent's tasks
or tool calls, for example.

`python3 -m gpu_metrics.summary` reads one or more samples files and the
marks, and writes, for every stage and device:

- **energy** (`energy_j`), from the counter's change across the stage, with
  bounds (`energy_j_bounds`) from the readings either side of each end, and
  mean power (`power_w`). Over a stage of minutes the bounds are a fraction
  of a percent; over a second they can be 10%.
- **counters**: change, rate, and for nanosecond counters (time held down by
  power or thermal limits) the share of the stage;
- **gauges**: time-weighted mean, minimum and maximum, with readings that are
  averages over the time before them (utilisation, GPM activity, CPU load,
  the 1 s power reading) placed over that time;
- **flags**: the share of the stage each bit was set (for NVIDIA, why clocks
  were held down: `sw_power_cap`, `hw_slowdown`, thermal...);
- **coverage**: the share of the stage the samples cover, less any recorded
  gaps.

Totals per backend add the energy of each device that counts toward it. With
`--baseline STAGE`, each device's mean power in that stage (idle before the
server starts, say) splits every stage's energy into static and dynamic.
With `--loaded-baseline STAGE` as well, each device's mean power in that stage
(the server loaded and waiting, say) splits the dynamic energy of that stage
and every later one into **held** (the loaded server's power above the
baseline, for the stage's duration) and **active** (the rest), so static +
held + active is the stage's energy. A loaded model costs power with no work
being done: on an H100 running SGLang, the GPU drew 77 W with nothing on it,
and about 130 W with the server loaded and waiting. Without the split, that
cost reads as the benchmark's dynamic energy. Active energy is the work itself,
and is also unaffected by time the GPU spends waiting within the benchmark
stage (the client starting up, say). A loaded-baseline stage that is missing
is a warning, since it is only marked once the server is up.
Each device's configuration, health counters and processes are copied over,
with warnings for changed health counters, processes already on a GPU when
sampling began, poor coverage, and samplers that failed.

A device sampled by two samplers (a fast energy-only one beside a slow one)
takes each metric from the one that polled it most often.

### The summary's format

`gpu_summary.json` has the schema `teasbench.gpu_metrics_summary.v1`, fixed
from the feature freeze (December 2026) so that summaries already in the
results repo stay comparable. Fields may be added under v1. Renaming or
removing a field, or changing what one means, needs v2.

```
schema, baseline, loaded_baseline, warnings[]
inputs: samples[] (path, backend, status, error, poll_s, truncated, stats), stages
stages[]: name, start, end, duration_s
  totals.<backend>: energy_j, energy_j_bounds, power_w, devices[],
                    static_energy_j, dynamic_energy_j,     (with --baseline)
                    held_energy_j, active_energy_j         (with --loaded-baseline, from it on)
  devices.<backend><index>: energy_j, energy_j_bounds, power_w, coverage,
                    the same four splits, and metrics.<name>:
                      gauges   mean, min, max
                      counters delta, delta_bounds, rate_per_s (+ share_of_time for ns,
                               wraps, may_have_missed_wraps when they apply)
                      flags    share_of_time_set.<bit name>
devices.<backend><index>: backend, description, in_total, metric_sources, health, processes
```

Units are in the names: joules, watts, seconds. Stage names in the EIDF
MoE job are `setup`, `idle`, `load`, `ready`, `benchmark` and `shutdown`.
Devices are keyed by backend and index (`nvml0`, `host0`), so a GPU's key
says nothing about which GPU it is: its UUID is in `devices.<key>.description`.

### Known limits

- Process names are empty inside a pod. NVML reports host PIDs, which do
  not exist in the pod's PID namespace; the PIDs and their GPU memory are
  still right.
- GPM's PCIe transmit rate reads 25 to 35% below the rate from NVML's PCIe
  byte counter, steadily, on H100; the receive rates agree to about 1%.
  The cause is not known. Use the byte counters for PCIe totals.
- The loaded baseline is not quite flat: on one H100 it stepped from 120 W to
  125 W partway through the ready stage, with no change in clocks,
  temperatures or traffic. A 30 s ready stage averages this, leaving about
  4% uncertainty in the active energy of a 20 s benchmark.
- Idle power differs between GPUs of the same model (71, 72 and 77 W on three
  H100s), so compare static energy between runs with care; active energy
  is the comparable figure.

## In the EIDF MoE job

`template.py` adds GPU metrics to every generated MoE job, configured by the
`gpu_metrics` section of the site profile (`configs/sites/eidf.yaml`: on or
off, sampling interval, idle and ready baseline lengths, whether to sample the
host, and optionally which repository to fetch from). The job script:

1. fetches this package from GitHub, as the archive of the commit the job was
   generated from (`GM_SOURCE` in the job), into `/dev/shm/gpu_metrics`, and
   installs `nvidia-ml-py` into a directory of its own if the image lacks
   `pynvml`, leaving the server's packages untouched;
2. starts the GPU sampler and, if configured, the host sampler, and waits for
   the first readings;
3. marks the stages: `setup` (environment, downloads), `idle` (a pause with
   the GPUs untouched, the baseline), `load` (the server starting), `ready` (a
   pause with the server up and waiting, the loaded baseline), `benchmark`
   (the client running), `shutdown`;
4. after the server stops, ends the last stage, stops the samplers and writes
   the summary.

The run directory, archived to the PVC as usual, then holds
`gpu_metrics.csv.gz` and `host_metrics.csv.gz` with their `.meta.json`,
`gpu_stages.jsonl`, `gpu_summary.json` and `gpu_metrics.log`.
`gpu_summary.json` is also published to the results repo. If anything in this
fails (the fetch, no GPU library, a sampler that cannot start),
it is logged in `gpu_metrics.log` and the benchmark carries on; if the fetch
fails, the job has no GPU metrics at all.

Fetching rather than embedding keeps the job YAML readable, and ties every run
to a commit anyone can look up. The price is that the commit must be pushed
before the job runs. `generate.py` warns when the commit is on no remote
branch it knows of, and when `pipeline/gpu_metrics` has uncommitted changes
(the job would run the committed code, not those). The repository is the
remote holding the commit, origin first, unless the site profile sets
`gpu_metrics.repo`.
