# GPU metrics smoke test on EIDF

Two small MoE jobs that check the GPU metrics wiring on real hardware: that the
samplers start, every stage gets energy, the outputs are written and published,
and the benchmark is unaffected. Each takes roughly 10 to 15 minutes, most of
it environment setup and model loading.

| job | engine | GPU | what it adds |
|---|---|---|---|
| `vllm-gptoss20b-gsm8k-ns20-a100x1-bsd` | vLLM | 1x A100 | GPM unsupported (pre-Hopper): that path |
| `sglang-gptoss20b-gsm8k-ns20-h100x1-bsd` | SGLang | 1x H100 | GPM activity metrics; the SGLang image may need `nvidia-ml-py` installed |

Both run gpt-oss-20b on 20 GSM8K samples, so the benchmark stage lasts long
enough to measure. They come from `experiments/gpu-metrics-smoke-eidf.csv` and
publish to `TEAS_Development_Results_Private`, the development results repo.

## Running it

From `pipeline/` on the EIDF login node, with this branch pulled:

```bash
python3 generate.py --csv_file=../experiments/gpu-metrics-smoke-eidf.csv --target_dir=gpu_metrics_smoke
bash submit_job.sh gpu_metrics_smoke/vllm-gptoss20b-gsm8k-ns20-a100x1-bsd.yaml
bash submit_job.sh gpu_metrics_smoke/sglang-gptoss20b-gsm8k-ns20-h100x1-bsd.yaml
```

`generate.py` needs PyYAML. The YAML carries the sampler code from the checkout
that generated it, so generating on a laptop and copying the files to the login
node works too.

Each job asks Kueue for 10 CPUs and 100 GiB beside its GPU. If one waits a long
time, `kubectl -n eidf230ns describe workload <name>` says which resource is
short.

## Where the results are

- The headline and the power timeline, in the results repo:
  `moe/eidf/<engine>/gpt-oss-20b/gsm8k_20samples/<gpu>x1/batch-size-default/<timestamp>/hardware_metrics.json`
  and `gpu_power_timeline.csv` beside it
- The whole run directory, on the develop PVC:
  `/mnt/develop/outputs/TEAS_Development_Results_Private-archive-nogit/moe/eidf/<engine>/gpt-oss-20b/gsm8k_20samples/<gpu>x1/batch-size-default/<timestamp>/`,
  holding `gpu_samples.csv.gz` and `host_samples.csv.gz` with their
  `.meta.json`, `job_stages.jsonl`, `hardware_metrics_detailed.json`, `hardware_metrics.json`,
  `gpu_power_timeline.csv`, `hardware_monitoring.log`,
  `timings.json` and the benchmark's own files.

## Checking a run

```bash
python3 check.py RUN_DIR            # the run directory, copied off the PVC
python3 check.py hardware_metrics_detailed.json   # or only the detailed summary, from the PVC
```

Each line is PASS, WARN (worked, but worth a look) or FAIL (did not work). It
checks:

| check | success looks like |
|---|---|
| `hardware_monitoring.log` | no "could not", "failed" or tracebacks |
| GPU sampler | NVML, status stopped, few missed ticks, no gaps; driver and nvidia-ml-py versions listed |
| host sampler | stopped, with CPU load and memory for the whole node |
| stages | environment_setup, idle_baseline, model_loading, loaded_baseline_before, benchmark, loaded_baseline_after, server_shutdown, each with GPU energy and coverage of at least 95% (the loaded baselines are a warning if missing) |
| energy timeline | `gpu_power_timeline.csv` present, every interval with GPU energy, adding up to the job's energy |
| loaded power recovered | the loaded baselines' settled powers before and after the benchmark within 5% |
| energy split | the benchmark's GPU energy as idle + loaded + active, with active above zero |
| hardware_metrics.json | present; the benchmark's energy breakdown and time split add up; energy per token present |
| energy bounds | within a few percent for stages of 20 s or more |
| idle power | a plausible idle draw (roughly 50 to 100 W for an A100 or H100) |
| benchmark power | clearly above idle |
| GPM (H100) | `sm_active_pct`, `tensor_active_pct`, `dram_bw_pct` present, and higher in the benchmark than at idle |
| GPM (A100) | reported unsupported |
| clocks and throttling | the share of the benchmark each clock limit was active, SM clock, temperature, memory |
| processes | none at the start; the server seen during the run (whether names and PIDs are meaningful inside a pod is one of the things to find out) |
| health counters | unchanged |
| benchmark stage | within a few seconds of `timings.json`'s client time |

Also worth comparing by hand: the benchmark's own `metrics.json` against a
run of the same row from before this change, to see that sampling did not
slow it down.

## Host CPU energy

The smoke runs found no RAPL zones in their pods: container runtimes hide
`/sys/devices/virtual/powercap` from unprivileged containers, and only a
privileged pod could read it. RAPL was therefore taken out of the host
backend, which now samples CPU load and memory only. RAPL would also count
the CPU energy of every other job on a shared node.

