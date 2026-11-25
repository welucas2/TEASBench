# NVML probe

A one-off measurement of how a node's GPUs report energy and power through
NVML. Its results decide how `pipeline/gpu_metrics` should sample: how fast to
poll, which readings to trust, and whether per-pass energy can be measured or
only estimated.

## What it measures

The probe runs for about 4 minutes with the default 30 s phases. It needs the
GPUs to itself. Each phase:

| phase | load | what it shows |
|---|---|---|
| `call_cost_idle`, `call_cost_load` | none / constant | Time per NVML query, per metric, and for a full read of every GPU |
| `idle_fast` | none | Update interval of the energy counter and of instant power, polled every 1 ms |
| `load_fast` | constant matmuls | The same intervals under load, plus the size of each counter step in joules |
| `load_slow` | the same load | Counter polled every 1 s. Comparing its mean power with `load_fast` tests whether fast polling under-counts |
| `fields_load` | constant | Whether `nvmlFieldValue_t.timestamp` is the driver's update time (it changes only with the value) or the query time |
| `get_samples_load` | constant | What `nvmlDeviceGetSamples` buffers: power and utilisation samples, their spacing and how far back they go |
| `square_fast` | 0.5 s on / 0.5 s off | How far the counter and instant power lag a known change in load (identifiable only modulo the 1 s period) |

The sampler phases use the real `gpu_metrics` sampler. The load is
`load.py`: bf16 matmuls on every GPU, each GPU selected by UUID.

## Running it on EIDF

From `pipeline/dev/nvml_probe`:

```bash
python3 make_job.py --gpu H200 --num-gpu 2      # writes nvml-probe-h200x2.yaml
bash ../../submit_job.sh nvml-probe-h200x2.yaml
kubectl -n eidf230ns logs -f job/<job name>     # the report is printed at the end
```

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

- **Energy update interval**, about 100 ms on H100 by published accounts: the
  finest time resolution any energy figure can have. Polling faster than this
  only pins down when each step happened.
- **Call cost**: what polling, or reading at every forward pass, would cost.
- **Under-count check**: fast and slow polling should give the same mean
  power. If fast polling is clearly lower, fast polling is harmful on this
  hardware.
- **Field timestamps**: "ts only" changes near 0 for energy mean the timestamp
  is the driver's update time. That would let the sampler record when each
  counter step really happened.
- **GetSamples**: driver-buffered samples at a spacing finer than 100 ms
  would offer a better power trace without fast polling.
- **Lag**: a lag in the counter, or in instant power, shifts energy toward
  later passes. Any attribution has to correct for it.
