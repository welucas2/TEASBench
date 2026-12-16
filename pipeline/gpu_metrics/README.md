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
$M --out "$RUN_DIR/gpu_samples.csv.gz" & GPU_PID=$!
$M --backend host --out "$RUN_DIR/host_samples.csv.gz" & HOST_PID=$!
$M.stages --file "$RUN_DIR/job_stages.jsonl" idle_baseline; sleep 30
$M.stages --file "$RUN_DIR/job_stages.jsonl" model_loading
# ... start the server, wait until it is healthy ...
$M.stages --file "$RUN_DIR/job_stages.jsonl" loaded_baseline_before; sleep 30
$M.stages --file "$RUN_DIR/job_stages.jsonl" benchmark
# ... run the benchmark ...
$M.stages --file "$RUN_DIR/job_stages.jsonl" loaded_baseline_after; sleep 30
$M.stages --file "$RUN_DIR/job_stages.jsonl" server_shutdown
# ... stop the server ...
$M.stages --file "$RUN_DIR/job_stages.jsonl" --end
kill $GPU_PID $HOST_PID 2>/dev/null || true   # one may have exited already (nothing to sample)
wait $GPU_PID $HOST_PID                        # the samplers always exit 0
$M.summary --samples "$RUN_DIR/gpu_samples.csv.gz" --samples "$RUN_DIR/host_samples.csv.gz" \
    --stages "$RUN_DIR/job_stages.jsonl" --idle-baseline-stage idle_baseline \
    --loaded-baseline-stage loaded_baseline_before --other-baseline-stage loaded_baseline_after \
    --timeline "$RUN_DIR/gpu_power_timeline.csv" --out "$RUN_DIR/hardware_metrics_detailed.json"
$M.hardware_metrics --summary "$RUN_DIR/hardware_metrics_detailed.json" \
    --benchmark-metrics "$RUN_DIR/metrics.json" --out "$RUN_DIR/hardware_metrics.json"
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

`gpu_samples.csv`, one row per device per write:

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

`gpu_samples.meta.json` holds:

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
or `unavailable`. A sampler asked for `.csv.gz` writes plain CSV and
compresses it when it stops. One killed without warning (SIGKILL, or the pod
dying) therefore leaves the plain `.csv`, perhaps with a cut-off last line,
and metadata still saying `running`. The summary, given the `.csv.gz` path,
reads that plain file instead, skips the cut-off line and warns
(`sampler_unfinished`, `samples_truncated`). A stage that ran past the kill
has readings for only part of it, so no energy, and a `low_coverage` warning.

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

Devices are keyed by kind, not vendor library: GPUs are `gpu0`, `gpu1`, ...
whichever backend read them (each records its backend), and the host is
`host`, so summaries from different hardware read alike. One summary takes
one GPU backend. `totals.gpu` adds up the energy of each GPU that counts
toward it, per stage and, at the top level, for the whole job.

With `--idle-baseline-stage STAGE`, each device's power in that stage (a pause
before the server starts, with nothing on the GPU) gives every stage its
**idle** energy: that power for the stage's duration. With
`--loaded-baseline-stage STAGE` as well (a pause with the model loaded and the
server waiting, just before the benchmark), each device's power in that stage
is its **loaded power**. It splits the rest of the energy of that stage and
every later one into **loaded** (the loaded power above idle, for the stage's
duration: the cost of keeping the model loaded) and **active** (the rest:
serving requests), so idle + loaded + active is the stage's energy. A loaded
model costs power with no work being done: on one H100 running SGLang, the
GPU drew 71 W with nothing on it and 122 W with the model loaded and the
server waiting. Active energy is unaffected by time the GPU spends waiting
within the benchmark stage (the client starting up, say). A missing loaded
baseline stage is a warning, since it is only marked once the server is up.

The loaded pause before the benchmark is the one used: it is the state the
benchmark started from. Any power the GPU draws above it afterwards (it is
warmer after serving: on one H100, 127 W after against 122 W before) is a
consequence of the work, and counts as active. Each `--other-baseline-stage
STAGE`, such as the loaded pause after the benchmark, is measured the same way
and reported in `baseline_power_w`, but not used. Whether it matches the
loaded baseline, and what to do if it does not, is left to post-processing.
In the summary's per-stage breakdown, that pause's active energy is simply its
power above the loaded baseline, over its length.

A baseline stage's power is measured from the energy counter after its first
`--baseline-settle` seconds (5 by default), or over all of it if it is under
twice that. Readings come once a second, so the stage before smears up to a
second across the boundary: a second of benchmark power at the start of a
30 s pause would otherwise raise its mean by about 5%, and the GPU may still
be winding down. The powers used are recorded in `baseline_power_w`. They can
differ slightly from the baseline stages' own `power_w`, which covers the
whole stage.

Every stage's GPU totals also give three figures over the whole stage, for
all its GPUs together:

- `peak_power_w`: the highest power over any one second. The stage is cut
  into equal pieces of about a second, and each piece's power is the energy
  counters' change over it, added over the GPUs.
- `gpu_activity`: averages, each a percentage. Every activity reading is
  already an average over the second before it; these are those readings'
  time-weighted mean over the stage (each weighted by the time it covers,
  trimmed at the stage's ends), then averaged over the GPUs. Null where no
  GPU reports the reading (the last three need NVIDIA GPM: Hopper or newer).
  - `any_kernel_running_pct`: share of the time at least one kernel was
    running (NVML's "utilization"). Any kernel counts, however small, so it
    says whether the GPU was doing anything, not how much of it was in use.
  - `compute_units_busy_pct`: share of the compute units (SMs on NVIDIA)
    with work: how much of the GPU's compute was in use.
  - `tensor_cores_busy_pct`: share of the time the tensor cores were busy,
    averaged over the SMs.
  - `memory_bandwidth_used_pct`: device memory bandwidth used, as a share of
    the GPU's peak.
- `clocks_held_down`: `by_power_limit_pct` and `by_thermal_limit_pct`, the
  share of the stage the power or thermal policy held the clocks below their
  maximum (from NVML's running totals of that time, so exact, not sampled),
  averaged over the GPUs. Above zero, the results reflect the limit, not the
  model.

These are plain averages over the stage's bounds, which the job's stage marks
set. The summary does not look for when within a stage the GPUs were working:
a benchmark stage includes the client starting up, which costs time and
loaded power on every run. Anyone who wants the busy part alone can find it
in the raw samples (`util_gpu_pct` every second on every NVIDIA GPU, GPM on
Hopper and newer) with whatever rule suits their question.

Each device's configuration, health counters and processes are copied over,
with warnings for changed health counters, processes already on a GPU when
sampling began, poor coverage, and samplers that failed.

A device sampled by two samplers (a fast energy-only one beside a slow one)
takes each metric from the one that polled it most often.

### The summary's format

`hardware_metrics_detailed.json` is the full summary, kept on the PVC with the
raw samples (it is not published: `hardware_metrics.json` is). Its schema is
`teasbench.hardware_metrics_detailed.v2`. Fields may be added under v2.
Renaming or removing a field, or changing what one means, needs v3. v1, from
the feature freeze (December 2026) and in the first integration runs, also
gave the benchmark an active period (from the first to the last reading with
a kernel running) with averages over it; v2 drops it for the whole-stage
figures in every stage's GPU totals.
Before the files were renamed, smoke tests wrote it as `gpu_summary.json`,
schema `teasbench.gpu_metrics_summary`: v1 used backend-named keys and a
static/dynamic/held split; v2 (the 7 December smoke runs) split against the
average of the loaded pauses before and after the benchmark; v3 is this
format under its old name. Re-run the summary on such a run directory to get
the current one.

```
schema, source {url, repo, commit}, node, idle_baseline_stage, loaded_baseline_stage,
other_baseline_stages[], baseline_settle_s,
baseline_power_w {<baseline stage>: {gpu, gpu0, ..., settled_from_s}}
inputs:   samples[] (path, backend, status, error, poll_s, truncated, stats), stages
timeline:          file, step_s, rows, columns[]             (with --timeline)
totals.<kind>:     the whole job: duration_s, energy_j, energy_j_bounds, power_w, backend,
                   devices[], idle_energy_j, loaded_energy_j, active_energy_j
stages[]: name, start, end (Unix seconds), duration_s
  totals.<kind>:   energy_j, energy_j_bounds, power_w, backend, devices[],
                   idle_energy_j                    (with --idle-baseline-stage)
                   loaded_energy_j, active_energy_j (with --loaded-baseline-stage, from it on)
                   gpu only: peak_power_w,
                   gpu_activity {any_kernel_running_pct, compute_units_busy_pct,
                                 tensor_cores_busy_pct, memory_bandwidth_used_pct},
                   clocks_held_down {by_power_limit_pct, by_thermal_limit_pct}
  devices.<key>:   energy_j, energy_j_bounds, power_w, coverage, the same three splits,
                   and metrics.<name>:
                     gauges   mean, min, max
                     counters delta, delta_bounds, rate_per_s (+ share_of_time for ns,
                              wraps, may_have_missed_wraps when they apply)
                     flags    share_of_time_set.<bit name>
devices.<key>:     backend, description, in_total, metric_files, metric_sources, health, processes
warnings[]:        code, stage, device, text
```

- `<kind>` is `gpu` (or `host`, which has no energy and so no totals);
  `<key>` is `gpu0`, `gpu1`, ... or `host`. A GPU's key says nothing about
  which physical GPU it is: its UUID is in `devices.<key>.description`.
- Fields at the top of a stage, a total or a device are in joules, watts and
  seconds. `metrics.<name>` keeps the unit in its name (`energy_mj`,
  `power_mw`, `mem_used_bytes`, `nvlink_rx_kib`...), as in the samples file.
  `power_w` is energy over time, from the energy counter; `metrics.power_mw`
  is NVML's own power reading, and the two differ slightly.
- The whole-job totals add up the stages that have energy, and their
  `duration_s` is those stages' alone. After a sampler dies, that is less
  than the job (`hardware_metrics.json` gives null job energy then).
- In the whole-job totals, idle energy covers every stage, but loaded and
  active energy only the first loaded baseline and after; idle + loaded +
  active is therefore less than the job's energy by the energy above idle of
  the stages before it (mostly loading the model).
- `metric_files` gives the samples file each metric came from (relative to
  the run directory); `metric_sources` gives the backend call behind it, so a
  reader can tell what each number means on each vendor's hardware.
- Warning codes: `sampler_no_samples`, `samples_truncated`, `sampler_failed`,
  `sampler_unfinished`, `sampler_error`, `no_end_mark`, `empty_stage`, `may_have_missed_wraps`,
  `low_coverage`, `no_loaded_baseline_stage`, `no_other_baseline_stage`,
  `health_changed`,
  `processes_at_start`, `timeline_gaps`.
- Stage names in the EIDF MoE job are `environment_setup`, `idle_baseline`,
  `model_loading`, `loaded_baseline_before`, `benchmark`,
  `loaded_baseline_after` and `server_shutdown` ("Stages and their names"
  below). `source` is the GitHub archive the job
  fetched this package from, and `node` the Kubernetes node it ran on.

### hardware_metrics.json

Schema `teasbench.hardware_metrics.v2`. The short account of what the hardware did
in a run, about 2 KB, published to the results repo beside MoE-CAP's
`metrics.json` (which covers the model's performance and quality). v1, in the
first integration runs (T1 and T4, 10 December 2026), gave the benchmark
`time_s` and `active_period` (averages over the part with a kernel running)
in place of v2's `peak_power_w`, `gpu_activity` and `clocks_held_down` over
the whole stage. Before the files were renamed it was `energy_metrics.json`:
schema v1, in the 7 December smoke runs, used the average of the two loaded
pauses; v2 is the later v1 format under its old name. It is a selection from
`hardware_metrics_detailed.json`, rounded for reading, plus MoE-CAP's token counts for
energy per token: every figure in it can be traced to one in the summary.
Rounding never breaks a sum: the active part of the energy breakdown is the
rounded total less the other two parts.

**Stages and their names.** Every word means one thing: *idle* is the GPU
powered on with nothing loaded on it; *loaded* is the model loaded on the GPU
with the server up and no requests; *active* is serving requests; a
*baseline* is a deliberate 30 s pause to measure one of the first two.

| Stage | What happens |
|---|---|
| `environment_setup` | packages and downloads; the GPU is unused |
| `idle_baseline` | 30 s pause, nothing on the GPU: measures idle power |
| `model_loading` | the server starts and loads the model (weights, KV cache, CUDA graphs) |
| `loaded_baseline_before` | 30 s pause, model loaded, no requests: measures loaded power before the benchmark |
| `benchmark` | the client sends its requests |
| `loaded_baseline_after` | 30 s pause, model loaded, no requests: measures loaded power again, to see it recovered |
| `server_shutdown` | the server exits |

**Fields.** Energy is from NVML's energy counter, so it covers the GPU boards
only: not the CPU, host memory or cooling. One naming rule covers runs on
several GPUs: a field that is per GPU says `per_gpu` in its name; every other
figure is for all the GPUs together (energy, power and the per-token figures
added up; shares and activity averaged over the GPUs).

| Field | Meaning |
|---|---|
| `gpus.count`, `gpus.model` | how many GPUs, and which |
| `gpus.power_limit_per_gpu_w` | each GPU's power limit (stage and peak powers are for all GPUs together, so can exceed it) |
| `gpus.memory_per_gpu_gb` | each GPU's memory (GB, 10^9 bytes) |
| `gpus.measured_with` | the library read: `nvml` |
| `baseline_power_w.idle_baseline` | idle power: the idle_baseline stage after its first 5 s |
| `baseline_power_w.loaded_baseline_before` | loaded power: the loaded pause before the benchmark, likewise. The energy breakdown uses this |
| `baseline_power_w.loaded_baseline_after` | the loaded pause after the benchmark, likewise. Reported, not used: compare it with the one before in post-processing |
| `stages.<stage>.duration_s` | how long the stage lasted |
| `stages.<stage>.energy_j` | the GPUs' energy over the stage |
| `stages.<stage>.mean_power_w` | that energy over the stage's duration |
| `benchmark.peak_power_w` | the highest power over any one second of the benchmark, from the energy counter |
| `stages.<stage>.peak_memory_per_gpu_gb` | the most memory any one GPU had allocated in the stage: compare with `gpus.memory_per_gpu_gb`. Mostly the engine's reservation (weights and KV cache pool), not what the model needs |
| `stages.<stage>.peak_memory_all_gpus_gb` | each GPU's peak allocation in the stage, added up (the same as the above with one GPU) |
| `benchmark.energy_breakdown_j.idle` | `baseline_power_w.idle_baseline` over the benchmark's duration: what the GPUs draw with nothing on them |
| `benchmark.energy_breakdown_j.loaded` | `baseline_power_w.loaded_baseline_before` less idle power, over the benchmark's duration: the cost of keeping the model loaded |
| `benchmark.energy_breakdown_j.active` | the rest: the energy of serving the requests. The three add up to `benchmark.energy_j` |
| `benchmark.gpu_activity.any_kernel_running_pct` | share of the benchmark with at least one kernel running. Any kernel counts, so this says whether the GPU was doing anything, not how much of it |
| `benchmark.gpu_activity.compute_units_busy_pct` | share of the compute units (SMs) with work: how much of the GPU's compute was in use |
| `benchmark.gpu_activity.tensor_cores_busy_pct` | share of the time the tensor cores were busy |
| `benchmark.gpu_activity.memory_bandwidth_used_pct` | device memory bandwidth used, as a share of peak |
| `benchmark.clocks_held_down.by_power_limit_pct`, `by_thermal_limit_pct` | share of the benchmark with the clocks held down by the power or thermal limit; above zero, results reflect the limit, not the model |
| `benchmark.input_tokens`, `output_tokens`, `total_tokens`, `requests_completed` | from MoE-CAP's `metrics.json` (prefilled tokens, generated tokens, their sum, completed requests) |
| `benchmark.active_energy_per_token_j`, `_per_output_token_j`, `_per_request_j` | active energy divided by each. From active energy only, so they do not depend on how long the job waited; to cost a deployment, add the loaded power over the time it is up |
| `whole_job.duration_s`, `energy_j` | the whole job, every stage. If any stage has no energy (a sampler died, say), `energy_j`, `energy_kwh` and `benchmark_energy_share` are null, not a partial sum; the duration and GPU hours still cover every stage |
| `whole_job.energy_kwh` | the same energy in kWh |
| `whole_job.gpu_hours` | duration times GPU count |
| `whole_job.benchmark_energy_share` | the benchmark's share of the job's energy |
| `warnings` | the summary's warning codes (above), plus `no_token_counts` |

### The energy timeline

With `--timeline PATH`, the summary step also writes `gpu_power_timeline.csv`: the
GPUs' energy through the job, small enough to publish beside `hardware_metrics.json` (a few
KB for a typical job). Each stage is cut into equal intervals of about
`--timeline-step` seconds (5 by default), so no interval spans two stages.
Each interval's energy is the energy counter's change over it, interpolated
at each end exactly as for the stages, so a stage's intervals add up to its
energy in the summary, and all of them to the job's. Power is that energy over
the interval's length, not NVML's power reading.

```
t_start,t_end,elapsed_s,stage,gpu_energy_j,gpu_power_w,gpu0_energy_j,gpu0_power_w,...
```

`t_start` and `t_end` are Unix seconds; `elapsed_s` is the time since the
first stage began. `gpu_*` covers the GPUs counted in `totals.gpu`, and each
GPU also has its own pair of columns. An interval without a reading on each
side for a counted GPU has empty `gpu_*` cells (warning `timeline_gaps`). With
readings once a second, the ends of each interval are interpolated within a
second, so a single interval's power is good to a few percent, and the sums
are as good as the summary's.

### Known limits

- Process names are empty inside a pod. NVML reports host PIDs, which do
  not exist in the pod's PID namespace; the PIDs and their GPU memory are
  still right.
- GPM's own PCIe and NVLink rates are not sampled. On H100, GPM's PCIe
  transmit rate read 25 to 35% below NVML's PCIe byte counter, steadily,
  while the receive rates agreed to about 1%; the cause is not known. The
  byte counters (`pcie_*_bytes`) and NVLink counters (`nvlink_*_kib`) give
  the same transfers.
- Loaded power is not quite flat: on one H100 it stepped from 120 W to 125 W
  partway through a 30 s loaded pause, with no change in clocks, temperatures
  or traffic. Loaded energy is taken from the pause before the benchmark
  only; the pause after is reported in `baseline_power_w` so post-processing
  can compare the two. Such a step leaves about 4% uncertainty in the active
  energy of a 20 s benchmark.
- Idle power differs between GPUs of the same model (71, 72 and 77 W on three
  H100s), so compare idle energy between runs with care; active energy is
  the comparable figure.

## In the EIDF MoE job

`template.py` adds GPU metrics to every generated MoE job, configured by the
`gpu_metrics` section of the site profile (`configs/sites/eidf.yaml`: on or
off, sampling interval, idle and loaded baseline lengths, whether to sample the
host, and optionally which repository to fetch from). The job script:

1. fetches this package from GitHub, as the archive of the commit the job was
   generated from (`GM_SOURCE` in the job), into `/dev/shm/gpu_metrics`, and
   installs `nvidia-ml-py` into a directory of its own if the image lacks
   `pynvml`, leaving the server's packages untouched;
2. starts the GPU sampler and, if configured, the host sampler, and waits for
   the first readings;
3. marks the stages: `environment_setup`, `idle_baseline`, `model_loading`,
   `loaded_baseline_before`, `benchmark`, `loaded_baseline_after` (whether
   or not the client succeeded) and `server_shutdown`, sampling until the
   server has exited;
4. after the server stops, ends the last stage, stops the samplers and writes
   the summary and the timeline;
5. once MoE-CAP's `metrics.json` is in the run directory, writes
   `hardware_metrics.json`.

The run directory, archived to the PVC as usual, then holds
`gpu_samples.csv.gz` and `host_samples.csv.gz` with their `.meta.json`,
`job_stages.jsonl`, `hardware_metrics_detailed.json`, `gpu_power_timeline.csv`,
`hardware_metrics.json` and `hardware_monitoring.log`. `hardware_metrics.json` and
`gpu_power_timeline.csv` are also published to the results repo; the detailed
summary, the raw samples, the stage marks and the log stay on the PVC.

| File | Holds | Where |
|---|---|---|
| `hardware_metrics.json` | the headline: what the hardware did, per stage, and the benchmark's energy breakdown and energy per token | PVC and results repo |
| `gpu_power_timeline.csv` | GPU energy and power every ~5 s | PVC and results repo |
| `hardware_metrics_detailed.json` | the full summary: every metric, per stage and device, for diagnosis | PVC |
| `gpu_samples.csv.gz` + `.meta.json` | raw GPU readings, once a second, and the sampler's metadata | PVC |
| `host_samples.csv.gz` + `.meta.json` | raw host readings (CPU load, memory) | PVC |
| `job_stages.jsonl` | the stage marks | PVC |
| `hardware_monitoring.log` | the code fetch, the samplers and the summary step | PVC | If anything in this
fails (the fetch, no GPU library, a sampler that cannot start),
it is logged in `hardware_monitoring.log` and the benchmark carries on; if the fetch
fails, the job has no GPU metrics at all.

Fetching rather than embedding keeps the job YAML readable, and ties every run
to a commit anyone can look up. The price is that the commit must be pushed
before the job runs. `generate.py` warns when the commit is on no remote
branch it knows of, and when `pipeline/gpu_metrics` has uncommitted changes
(the job would run the committed code, not those). The repository is the
remote holding the commit, origin first, unless the site profile sets
`gpu_metrics.repo`.
