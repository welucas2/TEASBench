# GPU metrics: feature freeze and integration testing

This is the plan for taking GPU metrics (`pipeline/gpu_metrics/`) from smoke
tests to integration testing in the EIDF MoE pipeline. It says what is frozen
and what is in scope, records the decisions taken on the questions left open
by the smoke tests, and lists the integration tests with what each must show.

## Where things stand

The smoke tests are done. These runs passed every check apart from a warning
about RAPL CPU energy, since taken out:

- vLLM on an A100;
- SGLang on an H100, before and after the GPM fix;
- SGLang on an H100 with a loaded baseline before the benchmark (run `20261203-1618`).

Then vLLM on an A100 and SGLang on an H100 passed every check on the final
stage layout, with loaded pauses before and after the benchmark (runs
`20261207-1651`, commit `96458b8`).

On real hardware, every part now works:

- energy per stage, which agrees with NVML's own power readings to within
  0.5 W;
- GPM activity on Hopper;
- undoing the 32-bit PCIe counter wraps;
- the loaded baseline before the benchmark, with its split of energy into idle, loaded and active.

The active energy of the benchmark agreed within 3% across two different
H100s on two different nodes (1.27 kJ measured, 1.31 kJ estimated). Over the
whole benchmark stage, the same two runs differed by 10%.

## The freeze

From the freeze, changes to `pipeline/gpu_metrics/` and to the GPU metrics
parts of `template.py`, `templates/template.yaml` and `configs/sites/eidf.yaml`
are bug fixes only. A fix found during integration testing reruns the tests
it could affect.

Frozen with it:

- **The output formats.** `hardware_metrics.json` (schema
  `teasbench.hardware_metrics.v2`) and `hardware_metrics_detailed.json`
  (`teasbench.hardware_metrics_detailed.v2`), as written down in
  `pipeline/gpu_metrics/README.md`. Fields may be added; renaming or removing
  one, or changing what it means, needs a new version. The freeze began at
  v1; T1 and T4 led to v2, which drops the active period (see below).
- **The stages.** The EIDF MoE job marks `environment_setup`, `idle_baseline`,
  `model_loading`, `loaded_baseline_before`, `benchmark`,
  `loaded_baseline_after` and `server_shutdown`, with 30 s idle and loaded
  pauses; baseline powers leave out each pause's first 5 s. Loaded power is
  the pause before the benchmark; the one after is reported for comparison
  in post-processing, not used.
- **The published files.** `hardware_metrics.json` and
  `gpu_power_timeline.csv`. The detailed summary,
  `hardware_metrics_detailed.json`, stays on the PVC with the raw samples.
- **The way the job gets the code.** The job fetches `pipeline/gpu_metrics` from
  GitHub, as the archive of the commit it was generated from. That commit
  must be pushed before the job runs (see below).

### Fetching the package rather than embedding it

Until now the package travelled inside each job YAML as a base64 tarball. Jobs
now fetch it, and these are the options that were weighed:

| Option | Readable YAML | Needs | Ties the run to a commit | Notes |
|---|---|---|---|---|
| base64 tarball in the YAML (before) | no: one long encoded line | nothing at run time | only if the tree was clean | ran even uncommitted code |
| **fetch the commit's archive from GitHub (chosen)** | yes: one URL with the commit | the commit pushed; network from the pod | always | no git or token needed (both repositories are public) |
| `git clone` at the commit | yes | git in the image; the commit pushed | always | the SGLang image has no git until apt installs it, which comes later in setup |
| Kubernetes ConfigMap holding the files | yes, in a separate object | a ConfigMap per commit, created at submit and cleaned up later | if named by commit | another object to manage |
| copy on the PVC | yes | a copy kept up to date by hand | no | shared, so changeable under running jobs |
| baked into a custom image (as for Vast.ai) | yes | our own EIDF images for every engine version | through the image | too heavy for EIDF, which runs the upstream images |

The archive needs only `curl`, which the job already uses for its health
check. So the samplers still start before `apt-get`, and the setup stage's
energy is measured even when apt is slow (12 minutes in run `20261203-1618`).

The price is that the commit must be on GitHub before the job runs.
`generate.py` warns when HEAD is on no remote branch it knows of, and when
`pipeline/gpu_metrics` has uncommitted changes, since the job would then run
the committed code, not those. If the fetch fails, the log says so, the job
has no GPU metrics, and the benchmark runs as normal. The repository is the
remote that holds HEAD, origin first, unless `gpu_metrics.repo` in the site
profile names one. One thing to keep in mind: a run generated from a commit
on a fork records that fork's commit, which may not exist upstream after a
squash merge, although it stays on the fork.

## Scope

In scope:

- MoE benchmarks on EIDF: vLLM and SGLang, on A100, H100 and H200, with one
  or more GPUs;
- energy and context metrics per stage, from NVML, and host CPU load and
  memory (for the whole node);
- active energy per token, output token and request, which
  `hardware_metrics.json` works out after the run from the active energy and
  the token counts in MoE-CAP's `metrics.json`;
- the summary, its checks (`pipeline/dev/gpu_metrics_smoke/check.py`) and
  the job wiring.

Out of scope for this freeze, each to be picked up separately:

- **Agentic jobs.** The engine runs in its own container there, so the
  samplers need to run beside it. That's a wiring change, not a sampler
  change.
- **The Vast.ai pipeline.** The package can be baked into the images there,
  and the stages wired into `run_benchmarks.sh`.
- **CPU energy (RAPL).** Taken out of the host backend: RAPL is hidden from
  unprivileged pods, and on a shared node would also count other jobs. Coming
  back to it would need privileged pods and a way to separate this job's
  CPU energy from its neighbours'.
- **Feeding the measured energy into MoE-CAP's and AgentCAP's reports** in
  place of their TDP estimates.
- **AMD.** The `amdsmi` backend is a stub until there is AMD hardware to
  test on.

## Questions left open by the smoke tests, and what was decided

| Question | Decision |
|---|---|
| The output files and formats | Gone through point by point. Stages are named for what happens in them (`environment_setup`, `idle_baseline`, `model_loading`, `loaded_baseline_before`, `benchmark`, `loaded_baseline_after`, `server_shutdown`); the energy split is idle + loaded + active, against the loaded pause before the benchmark (the one after is reported, not used). Keys are vendor-neutral (`totals.gpu`, `gpu0`, `host`). Files are named for what they hold: `hardware_metrics.json` (the headline, published), `gpu_power_timeline.csv` (published), `hardware_metrics_detailed.json` (the full summary, PVC only), `gpu_samples`/`host_samples` (raw), `job_stages.jsonl`, `hardware_monitoring.log`. |
| Waiting inside the benchmark stage (about 8 s before the first busy reading) | No change to the stage. That time counts as idle and loaded energy, so active energy measures the work alone. Since v2, power and activity figures are averages over the whole benchmark stage, waiting included; finding the busy part is left to post-processing (see "After T1 and T4"). |
| Loaded-baseline drift (120 W, then 125 W, in one loaded baseline) | The loaded baseline stays at 30 s. The repeat test (T4) measures the drift, and the length is revisited then. Documented as a known limit (about 4% on active energy). |
| GPM PCIe transmit 25 to 35% below the byte counter | GPM's PCIe and NVLink rates are dropped from the sampler; the byte and NVLink counters give the same transfers. |
| Process names empty in the pod | Expected, since NVML reports host PIDs. Documented; PIDs and memory are right. |
| `timings.json` empty when apt cannot install `jq` | `check.py` now warns. This is a pipeline problem, not a metrics one, and is to be reported to whoever maintains the job template: `jq` installed by apt at run time is fragile. No change to the template here. |
| The 12-minute setup caused by an apt mirror timing out | Nothing to change in metrics, which measured it correctly (53 kJ at idle power). Worth raising with the same maintainers: a job holds its GPUs while it installs packages. |
| RAPL CPU energy | Taken out of the host backend, along with its checks and `rapl-check.yaml`, to come back to later if wanted (see scope). |
| The stale `pipeline/energy` line in CLAUDE.md | Replaced with a description of GPU metrics. |
| The timeline page (power, memory, activity and PCIe against the stages) | Left out of the repo: a one-off for discussion. |
| If a job cannot fetch the GPU metrics package | The job runs without metrics, and logs why; `check.py` then fails that run, so it is noticed. |
| Which repository jobs fetch from | The remote holding the commit, origin first, unless the site profile sets `gpu_metrics.repo`. |

## After T1 and T4: the active period dropped (v2)

T1 and T4 passed (10 December 2026; nine runs, every one passing
`check.py`). The four H100 repeats' active energy agreed within 2.5%. They
also showed that v1's active period, from the first to the last reading with
a kernel running, was not repeatable: in three of the four runs a lone
reading of 1 to 4% utilisation, about 5 s before the real work (a warm-up
request, most likely), started it early. Those runs gave an active period of
10 to 12 s against 6 s in the fourth, and averages over it differed by up to
a factor of two (SM activity 16 to 19% against 31%), with the same energy.

Deciding when within a stage the work lay is interpretation, better left to
post-processing, which has the raw samples. So v2 drops the active period
entirely and gives the benchmark (and, in the detailed summary, every stage)
`peak_power_w`, `gpu_activity` and `clocks_held_down` over the whole stage.
The energy breakdown and energy per token never depended on the active period
and are unchanged. The T1 and T4 summaries were rebuilt from their samples
with v2 to confirm it.

Two other findings, neither needing a change:

- **Loaded power steps up at the first request.** In every run, the loaded
  pause after the benchmark drew more than the one before: about 4 to 5 W on
  Hopper, 1 to 2 W on A100, flat within each pause. The step comes with the
  first work in the benchmark and stays. Measured against the pause before,
  it adds about 4% to the active energy of a 20-sample H100 run. Both pauses
  are published, so post-processing can allow for it.
- **One hot GPU.** The H100 on node gpu8-vm41 idled at 105 W and 55 °C, and
  drew 179 W loaded at 71 °C, against about 70 W and 27 to 32 °C on every
  other H100. Its active energy was in line with the others. Worth reporting
  to EIDF as a possible cooling problem.

## After T2: two GPUs

T2 passed (14 December 2026; both runs from commit `a4edfab`, schema v2,
38 of 38 `check.py` checks, no warnings, a clean log):

| Run | Node | Idle W | Loaded W | Benchmark | Peak W | Active J | J per token | Kernel running / SMs busy |
|---|---|---|---|---|---|---|---|---|
| SGLang `20261214-1751` | gpu8-vm07 | 147 | 243 | 27 s, 10.6 kJ | 916 | 3966 | 0.154 | 21.0% / 12.3% |
| vLLM `20261214-1753` | gpu8-vm39 | 199 | 296 | 25 s, 11.2 kJ | 980 | 3703 | 0.147 | 20.8% / 13.5% |

Powers and energies are for both GPUs together.

- **Totals are the sums of the GPUs.** In every stage of both runs,
  `totals.gpu` energy equals `gpu0` plus `gpu1` to within 0.001 J, and the
  timeline adds up to the job's energy.
- **The v2 figures combine the GPUs as intended.** `peak_power_w`,
  recomputed from the raw energy counters, gives the same 916.3 and 980.2 W:
  the highest one-second power of both GPUs together. That is below the sum of
  each GPU's highest instantaneous reading (953 and 1066 W), as a one-second
  average should be. Each `gpu_activity` figure is the mean of the two GPUs'
  (21.17% and 20.78% give 20.98%). Clocks were never held down.
- **NVLink carries the tensor-parallel traffic.** The counters are zero in
  every pause and read 5.0 and 7.2 GiB during loading, then 21.9 and 10.9 GiB
  during the benchmark, the same in and out on each GPU.
- **The GPUs share the work evenly.** The benchmark drew 190 and 198 W on the
  two GPUs for SGLang, 218 and 225 W for vLLM.
- **Sampling kept up.** No missed ticks and no gaps; coverage 100% in every
  stage (99.7% at the least, in `server_shutdown`); read times 7.5 to 9.4 ms
  per GPU.
- **Loaded power stepped up again**, by 1.5 and 1.6% between the pauses
  before and after the benchmark, as in T1.

One finding, needing no change: the H100s on gpu8-vm39 idled at about 100 W
each, against 72 to 74 W on gpu8-vm07 and about 70 W in T1, while cool (31 to
35 °C). So this is not the hot GPU of gpu8-vm41, but a node that idles higher.
The baselines absorb it: the two engines' active energies are within 7% of
each other, despite 52 W between their idle powers.

## After T5: the failure paths

T5 passed (14 and 15 December 2026, from commit `a4edfab`). Every job reached
its end and published.

| Case | Run | What happened |
|---|---|---|
| Server never starts | `20261214-1857` | Three stages only, both samplers stopped cleanly |
| Client fails | `20261214-1859` | Seven stages, a 0.04 s benchmark, no energy per token |
| A sampler is killed | `20261215-1706` | Last GPU reading 4.3 s into the benchmark; energy up to the stage before it, none after; host sampler unaffected |
| Fetch fails | `20261215-1712` | 404 logged, no other GPU metrics files, benchmark as normal |
| Metrics off | `20261214-1901` | No GPU metrics files, benchmark as normal |

The killed sampler showed one fault, now fixed: `whole_job` in
`hardware_metrics.json` added up only the stages with energy (222.6 s of a
388 s job) without saying so. Its energy, kWh and benchmark share are now null
if any stage has no energy, and its duration and GPU hours always cover every
stage. `hardware_metrics.json` was rebuilt from the saved detailed summaries
of the T1, T2, T4 and T5 runs: only the killed-sampler run changed, so none
needs rerunning.

## Before starting

1. Commit and push the freeze, then pull it on the EIDF login node.
2. Run `python3 -m unittest tests.test_gpu_metrics tests.test_gpu_metrics_runlevel`
   and, with the virtualenv on the path, `python3 -m unittest tests.test_gpu_metrics_job`.
3. Generate a job. `generate.py` must print no `WARNING (gpu_metrics)` line,
   and the YAML's `GM_SOURCE` must name the pushed commit.
4. Rerun the H100 smoke test (`experiments/gpu-metrics-smoke-eidf.csv`,
   second row) and check that `hardware_monitoring.log` shows the fetch and the
   samplers starting. This is the first run that fetches the package, not
   unpacks it.

## The tests

Run each job, then:

```bash
python3 pipeline/dev/gpu_metrics_smoke/check.py <run directory>
```

Every run must have no FAIL lines. The one warning to expect is about
`timings.json`, if apt failed to install `jq`. Each test below adds
what it must show.

### T1. Each engine on each GPU type

`experiments/gpu-metrics-int-coverage.csv`: vLLM and SGLang, gpt-oss-20b,
GSM8K with 20 samples, one GPU each on A100, H100 and H200.

- All six runs pass `check.py`.
- GPM is reported on H100 and H200, and is unsupported on A100.
- `nvidia-ml-py` is found in each image or installs (`hardware_monitoring.log`).
- Idle power is between 50 and 100 W, and loaded power is above it, the same
  within 5% before and after the benchmark.
- The benchmark's active energy is positive and below the benchmark stage's
  energy.

### T2. More than one GPU

`experiments/gpu-metrics-int-multigpu.csv`: gpt-oss-120b with tensor
parallelism over 2 H100s, GSM8K with 64 samples, on vLLM and SGLang.

- The summary has `gpu0` and `gpu1`, and `totals.gpu` lists both. Each total
  equals the sum of the two devices.
- The NVLink counters (`nvlink_*_kib`) are above zero in the benchmark, since
  tensor parallelism exchanges activations between the GPUs.
- Both GPUs show activity, and their active energies are of the same order.
- Coverage is at least 95% on both GPUs, and the read time per device is
  under 20 ms.

### T3. Long runs

`experiments/gpu-metrics-int-long.csv`: LongBench v1 with 256 samples on SGLang
on an H100, and Arena-Hard with 256 samples on vLLM on an A100. Arena-Hard
needs `OPENAI_API_KEY` for its judge (GPT-4.1), which the job takes from the
`elm-openai-key-ap` secret. The client calls the judge before it exits, so the
`benchmark` stage includes the judging, with the GPU loaded but idle: active
energy leaves that time out, but mean power and `gpu_activity` are diluted by it.

- No missed ticks and no gaps over the whole run.
- The PCIe counters' wraps are undone, with no `may_have_missed_wraps`.
- The size of `gpu_samples.csv.gz` is recorded. The smoke runs wrote 3 to 4 KB
  a minute for one GPU, mostly while idle; a busy GPU changes more values
  per row, so expect more.
- The benchmark's active energy is a far larger share of the stage than in
  the 20-sample runs.

### T4. Repeatability

`experiments/gpu-metrics-int-repeat.csv`: one SGLang, gpt-oss-20b row on an
H100. Submit the same YAML three times: `generateName` makes each submission
a new job, and different nodes are likely.

- The benchmark's active energy varies by at most 5% across the three runs.
- Record the idle and loaded baselines' power, and any step in power during
  each loaded pause, before and after the benchmark, to see how much they
  vary between GPUs and between runs.

### T5. Failure paths

Each of these is a generated job edited by hand, or an action taken while a
job runs. In every case the job must reach its end and publish its results
as usual.

| Case | How | Expected |
|---|---|---|
| Server never starts | Give the server command a model path that does not exist | The summary has `environment_setup`, `idle_baseline` and `model_loading` only. `check.py` fails on the missing stages, which is expected here. No sampler is still running at the end. |
| Client fails | Replace the client command with `false` | All seven stages are present, with a short benchmark stage. |
| A sampler is killed | Raise `--num-samples` to 200 for a wider window, and add a line that kills the GPU sampler 5 s into the benchmark (below) | Both logs say `[t5] killing the GPU sampler`. `gpu_samples.csv` is left uncompressed, with its metadata still `running`. The summary is still written, reads that file, and warns `sampler_unfinished` (perhaps `samples_truncated` too). Stages that ended before the kill have GPU energy; the benchmark and the stages after it have none, with `low_coverage`, and the timeline warns `timeline_gaps`. The host sampler stops as normal. |
| Fetch fails | Generate with `gpu_metrics.repo` set to a repository that does not exist | `generate.py` succeeds. The log says the fetch failed. There are no GPU metrics files, and the benchmark runs as normal. |
| Metrics off | Generate with `gpu_metrics.enabled: false` | No GPU metrics files, and the job behaves as before GPU metrics existed. |

The job kills its own GPU sampler, so nobody has to time the kill by hand.
Right after `gm_mark benchmark`, a line in the background waits 5 s and sends
SIGKILL to the first PID in `GM_PIDS`. The job starts the GPU sampler
directly, not through a wrapper, so that PID is the sampler itself. SIGKILL
is the same whoever sends it, and `gm_finish`'s own kill and wait then find
the process already gone, which is harmless. 5 s is well inside the
benchmark, which lasted 21 to 23 s with 20 samples in T4. To make the job
from the generated one (`$B`), run this in its directory:

```bash
sed -e 's|--num-samples 20 |--num-samples 200 |' -e 's|PUBLISH_SUBDIR="moe/eidf/[^$]*|PUBLISH_SUBDIR="dev/gpu-metrics-t5/c-killed/|' $B | awk '{print} /^ *gm_mark benchmark$/ {match($0, /^ */); print substr($0, 1, RLENGTH) "( sleep 5; p=${GM_PIDS%% *}; echo \"[t5] killing the GPU sampler, PID $p\" | tee -a $GM_LOG; kill -9 $p ) &"}' > t5-c-killed.yaml
```

`diff $B t5-c-killed.yaml` should show three changes: the added line, the
number of samples and `PUBLISH_SUBDIR`. Before running it on EIDF, this was
tried with the job's own `gm_*` functions against the mock backend: the job
reached its end, no sampler was left running, and the summary came out as
expected above.

To kill the sampler by hand instead, match command lines that start with it.
A pattern such as `pkill -f "gpu_metrics --out"` would also match the job's
own shell, whose command line is the whole script (`/bin/bash -c ...`). This
needs no `pkill` in the image, and prints what it kills, which should be one
line:

```bash
kubectl exec <pod> -- sh -c 'for p in /proc/[0-9]*; do c=$(tr "\0" " " < $p/cmdline 2>/dev/null); case "$c" in "python3 -m gpu_metrics --out "*) echo "killing ${p#/proc/}: $c"; kill -9 ${p#/proc/};; esac; done'
```

So that failed runs do not land beside real ones in the results repository,
change `PUBLISH_SUBDIR` in each T5 job to, say,
`dev/gpu-metrics-t5/<case>/$timestamp`; the sparse checkout and `git add`
follow it.

## Recording results

Record one row per run:

| Test | Run directory | GPU, node | check.py result | Idle W | Loaded W | Benchmark kJ | Active kJ | Notes |
|---|---|---|---|---|---|---|---|---|

## Exit criteria

- T1 to T4 pass, as above.
- Every case in T5 behaves as expected.
- No change to `pipeline/gpu_metrics/` is still waiting for its tests to be
  rerun.

GPU metrics can then be used for MoE experiments on EIDF.
