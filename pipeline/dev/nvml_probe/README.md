# NVML probe

A one-off measurement of how a node's GPUs report energy and power through
NVML (or another `gpu_metrics` backend). Its results decide how
`pipeline/gpu_metrics` should sample on that hardware: how fast to poll,
which readings to trust, what a read costs, and how precisely the energy over
a span of time can be known.

## What it measures

The probe runs for about 9 minutes with the default 30 s phases, and needs the
GPUs to itself. Its core checks read the GPUs through the `gpu_metrics`
`Backend` interface, so the same procedure characterises any backend:
`--backend amdsmi` once that backend exists. The phases that call NVML
directly (`fields_load`, `get_samples_load`, `samples_load`,
`square_samples`) are skipped, and listed as skipped, on other backends. `--phases` picks what runs: `all` (the default), `v1` (the
first run's phases, about 3 minutes), `v2` (the phases added after it, about 7
minutes), or a comma-separated list of names.

The `v1` phases:

| phase | load | what it shows |
|---|---|---|
| `call_cost_idle`, `call_cost_load` | none / constant | Time per NVML query, per metric, and for a full read of every GPU; also the bare energy call (with its CPU time), the energy and instant-power field values, and `nvmlDeviceGetSamples` |
| `idle_fast` | none | Update interval of the energy counter and of instant power, polled every 1 ms |
| `load_fast` | constant matmuls | The same intervals under load, plus the size of each counter step in joules |
| `load_slow` | the same load | Counter polled every 1 s. Comparing its mean power with `load_fast` tests whether fast polling under-counts |
| `fields_load` | constant | Whether `nvmlFieldValue_t.timestamp` is the driver's update time (it changes only with the value) or the query time |
| `get_samples_load` | constant | What `nvmlDeviceGetSamples` buffers: power and utilisation samples, their spacing and how far back they go |
| `square_fast` | 0.5 s on / 0.5 s off | How far the counter and instant power lag a known change in load (identifiable only modulo the 1 s period) |

The `v2` phases, prompted by the first run on H200 (100 ms energy steps,
about 4 ms per energy read, 20 ms power samples in `nvmlDeviceGetSamples`):

| phase | load | what it shows |
|---|---|---|
| `samples_load` | constant | `nvmlDeviceGetSamples` fetched every 0.5 s, asking only for samples newer than the last seen, so the ~2.4 s buffer is collected without gaps. Whether the 20 ms power samples are distinct measurements or a 100 ms value repeated, and whether their mean power matches the energy counter |
| `parallel_energy` | constant | Energy-read cost on each GPU alone, then on every GPU at once from one thread per GPU and from one process per GPU, against a sequential sweep. Shows whether reads on different GPUs overlap or queue behind each other, and how much of each read is CPU time |
| `square_samples` | 0.5 s on / 0.5 s off | The drained power samples against the square wave: their lag, how sharply they follow each switch, and how long after a switch they reach half way |
| `interference_big`, `interference_small`, `interference_graph` | constant, of three kinds | Load throughput and per-unit latency with no sampler, then with each of: energy polled back to back, energy every 20 ms, every metric every 1 s, every metric back to back, then no sampler again |

The sampler phases and interference windows use the real `gpu_metrics`
sampler. The load is `load.py`, one process per GPU, each GPU selected by
UUID. It repeats one unit of work:

- `big`: one 8192×8192 bf16 matmul and a synchronise. Compute-bound, like
  prefill. This is the load for every phase except the interference ones.
- `small`: 20 small kernels (256×256 matmuls and ReLUs) launched one by one,
  then a synchronise. Bound by launches and synchronisation, like eager-mode
  decode.
- `graph`: 100 of the same kernels replayed as a CUDA graph, then a
  synchronise. Like decode with CUDA graphs.

## Running it on EIDF

From `pipeline/dev/nvml_probe`:

```bash
python3 make_job.py --gpu H200 --num-gpu 2      # writes nvml-probe-h200x2.yaml
bash ../../submit_job.sh nvml-probe-h200x2.yaml
kubectl -n eidf230ns logs -f job/<job name>     # the report is printed at the end
```

- `make_job.py --phases v2` runs only the new phases; `--backend` picks the
  backend to characterise (default `nvml`).
- The job requests 2 CPUs plus 2 per GPU and 8 GiB plus 8 GiB per GPU (4 CPUs
  and 16 GiB for one GPU), with limits equal to requests. `--cpu` and
  `--memory` override them. Keep the request small: Kueue admits the job only
  when a single node has all of it free alongside the GPUs, and on EIDF's two
  H200 nodes the CPU and memory, not the GPUs, have been what was missing.
- One GPU is enough for everything except the cross-GPU half of
  `parallel_energy`.
- `make_job.py` needs PyYAML (`uv sync` provides it). It reads the queue, PVC
  and GPU node label from `configs/sites/eidf.yaml`.
- `gpu_metrics` and the three probe scripts travel inside the YAML as a
  base64 tarball, so no checkout or new image is needed.
- The default image is the MoE vLLM image, which has torch. `nvidia-ml-py` is
  installed at start if it is missing.
- Results, including the raw samples, `report.json` and `report.txt`, go to the
  develop PVC under `/mnt/develop/outputs/nvml_probe/<node>-<time>/`.
- The pod is kept for a day, so its log can be read after it finishes.

To re-analyse a results directory copied off the PVC:

```bash
python3 analyse.py DIR
```

## Reading the report

From the `v1` phases:

- **Energy update interval**, about 100 ms on H100 and H200: the finest time
  resolution any energy figure can have. Polling faster than this only pins
  down when each step happened.
- **Call cost**: what each read costs, and so how often polling is cheap.
- **Under-count check**: fast and slow polling should give the same mean
  power. If fast polling is clearly lower, fast polling is harmful on this
  hardware.
- **Field timestamps**: "ts only" changes near 0 for energy would mean the
  timestamp is the driver's update time. On H200 it is the query time.
- **GetSamples**: driver-buffered samples at a spacing finer than 100 ms
  might offer a better power trace without fast polling.
- **Lag**: how far the counter, or instant power, trails a change in load,
  which shifts energy toward the end of any span measured. The counter's lag
  "by fit" fits each counter step's energy to the square wave's busy and idle
  time for each candidate lag and keeps the best. The lag "by correlation"
  (the only one in the first run's report) cannot resolve less than about
  half a counter step. Re-run `python3 analyse.py DIR` on an old results
  directory to get the fitted value. Over spans of seconds or more, a lag
  under 100 ms barely matters.

From the `v2` phases:

- **Identical-value runs** in `samples_load` and `square_samples`: a median of
  1 sample, with values changing every ~20 ms, means the power samples are
  real 20 ms measurements. About 5 samples, with changes every ~100 ms, means
  they repeat the 100 ms reading and add no resolution.
- **Mean power, samples vs energy counter**: close agreement means the
  samples can stand in for the counter between its steps.
- **Rise, fall and half-way delays** under the square wave: how sharply and
  how late the power samples follow a switch. A rise or fall of 0 ms means the
  whole transition fell between two samples. Delays of tens of ms, with sharp
  edges, would make the samples the best source for placing energy in time.
- **Parallel energy reads**: a speed-up over the sweep close to the number of
  GPUs means reads on different GPUs overlap, so the fast loop should read
  each GPU from its own thread (or process, if only processes overlap). A
  speed-up near 1 means the driver serialises them, and the per-GPU cadence
  is about 4 ms times the number of GPUs whatever the sampler does. CPU time
  well below wall time means a read waits rather than spins.
- **Interference**: each window's throughput relative to the windows with no
  sampler (1.0 = no effect), with per-unit p50, p99 and max latency. Any
  slowdown, or a p99 or max that grows by about the cost of an energy read,
  in `small` or `graph` would mean NVML polling stalls kernel launches or
  synchronisation, and the sampler's cadence must be chosen with that cost in
  mind. The sampler lines show the cadence each window actually achieved.
- **CPU throttling**: the report gives the pod's CPU limit, and how long the
  container was throttled in each phase and each interference window, from
  its cgroup's `cpu.stat`. A window with throttling cannot separate an NVML
  stall from the pod running out of CPU; rerun it with a larger `--cpu`.
