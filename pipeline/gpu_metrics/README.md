# GPU metrics sampler

Polls GPU metrics through a benchmark run and writes them with wall-time
timestamps. Afterwards, each forward pass can be matched to the samples in its
`t_start`/`t_end` bounds, which MoE-CAP records with the same clock
(`time.time()`).

This step only collects the data. It is not yet wired into the EIDF or Vast.ai
pipelines, and nothing reads the samples yet.

## Running it

From `pipeline/` (or with `pipeline/` on `PYTHONPATH`):

```bash
python3 -m gpu_metrics --out "$RUN_DIR/gpu_metrics.csv" &
SAMPLER_PID=$!
# ... start the server, run the benchmark ...
kill $SAMPLER_PID; wait $SAMPLER_PID
```

SIGTERM, SIGINT or SIGHUP stops the sampler. It then takes one last sample
and writes the run statistics. If there is no GPU backend, or anything else
goes wrong, the sampler logs to stderr, records the reason in the metadata
and exits 0. It never fails the run it is measuring.

```bash
python3 -m gpu_metrics --list    # each metric, and whether each GPU here supports it
```

Options:

- `--interval` sets the time between ticks (default 0.02 s).
- `--heartbeat` sets the longest gap between a device's rows (default 1 s).
- `--every-tick` writes a row for every device on every tick.
- `--metrics a,b` samples only the named metrics.
- `--gzip` compresses the samples file when sampling stops.
- `--duration` stops after that many seconds.
- `--backend auto|nvml|amdsmi|mock` picks the backend.

## Output

`gpu_metrics.csv`, one row per device per write:

```
t,gpu,energy_mj,power_mw,power_instant_mw,util_gpu_pct,util_mem_pct,...
1764000000.123456,0,52345678,301234,...
```

- `t` is `time.time()`, taken just before that device is read. Energy is
  read first, so it is the value closest to `t`.
- `gpu` is the backend's device index. `meta.devices` gives each device's
  UUID and PCI bus ID. NVML numbers devices in PCI order, and CUDA may not.
- A row is written when any of the device's values changes, or when the
  heartbeat has passed. A value therefore holds until that device's next
  row.
- Every counter update is captured, to within one tick.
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
- each device's static description (name, UUID, memory, power limit, maximum
  clocks);
- each column's unit, kind and meaning;
- per device, what it does not support and why;
- the settings;
- the run's statistics: ticks, ticks missed when reads ran slow, rows, tick
  time, and read errors.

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

**Utilisation is a duty cycle.** `util_gpu_pct` is the share of the driver's
sample window (1/6 s to 1 s) in which any kernel was running. One small kernel
on one SM counts as 100%. `util_mem_pct` likewise measures time, not
bandwidth.

For real SM and tensor-core activity, and DRAM bandwidth, the source would be
NVML's GPM metrics (Hopper and newer): `SM_UTIL`, `SM_OCCUPANCY`,
`ANY_TENSOR_UTIL`, `DRAM_BW_UTIL` and others. These are not sampled yet.

## Backends

- `nvml` uses `pynvml` from the `nvidia-ml-py` package. The job images need
  that installed, which is part of the wiring step.
- `amdsmi` is a stub. `open()` reports it unavailable. The docstring maps
  amdsmi calls onto the shared metric names.
- `mock` produces synthetic data for tests and wiring checks. It is only used
  when asked for by name.
- `auto` tries `nvml`, then `amdsmi`.

To add a backend, subclass `backends.base.Backend`, report under the
`metrics.py` names and units, and register it in `backends/__init__.py`.
