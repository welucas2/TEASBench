"""The short, published account of what the hardware did in a run:
hardware_metrics.json, beside MoE-CAP's metrics.json.

    python3 -m gpu_metrics.hardware_metrics --summary hardware_metrics_detailed.json \\
        [--benchmark-metrics metrics.json] --out hardware_metrics.json

A selection from hardware_metrics_detailed.json (which holds everything, for diagnosis),
rounded for reading, with the benchmark's token counts from MoE-CAP's
metrics.json for energy per token. It computes nothing the summary has not:
every figure here can be traced to one there. The fields are described in
pipeline/gpu_metrics/README.md ("hardware_metrics.json").

Rounding never breaks a sum: in the benchmark's energy breakdown the active
part is the rounded total less the other rounded parts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

SCHEMA = "teasbench.hardware_metrics.v2"  # v2: active period dropped
DETAILED_SCHEMA = "teasbench.hardware_metrics_detailed.v2"
BENCHMARK_STAGE = "benchmark"


def _round(v, places=1):
    return None if v is None else round(v, places)


def _sig(v, figures=3):
    """v to a number of significant figures (per-token energies can be small)."""
    if v is None or v == 0:
        return v
    return round(v, figures - 1 - int(math.floor(math.log10(abs(v)))))


def _tokens(metrics: Optional[dict]) -> Optional[dict]:
    """Input, output and total tokens and completed requests from MoE-CAP's
    metrics.json, or None if it has none of them."""
    if not metrics:
        return None
    profile = metrics.get("batch_token_profile") or {}
    quality = metrics.get("quality") or {}
    inp = profile.get("prefill_tokens_completed", profile.get("prefill_tokens"))
    out = profile.get("decode_generated_tokens")
    requests = quality.get("completed", quality.get("total"))
    if inp is None and out is None:
        return None
    return {"input_tokens": inp, "output_tokens": out,
            "total_tokens": (inp or 0) + (out or 0), "requests_completed": requests}


def build(summary: dict, benchmark_metrics: Optional[dict] = None,
          benchmark_stage: str = BENCHMARK_STAGE) -> dict:
    gpu_keys = sorted(k for k in summary.get("devices", {}) if k.startswith("gpu"))
    descs = [summary["devices"][k].get("description") or {} for k in gpu_keys]
    backend = summary["devices"][gpu_keys[0]]["backend"] if gpu_keys else None
    limit = descs[0].get("power_limit_mw") if descs else None
    memory = descs[0].get("memory_total_bytes") if descs else None
    out = {
        "schema": SCHEMA,
        "gpus": {"count": len(gpu_keys), "model": descs[0].get("name") if descs else None,
                 "power_limit_per_gpu_w": round(limit / 1000) if limit else None,
                 "memory_per_gpu_gb": _round(memory / 1e9 if memory else None),
                 "measured_with": backend},
        # Each baseline stage's power after its settling time, all GPUs
        # together: the idle and loaded baselines the energy breakdown used,
        # and any other (the loaded pause after the benchmark), reported only.
        "baseline_power_w": {name: _round(p.get("gpu"))
                             for name, p in (summary.get("baseline_power_w") or {}).items()},
        "stages": {},
    }
    warnings = sorted({w["code"] for w in summary.get("warnings", [])})

    for s in summary.get("stages", []):
        tot = (s.get("totals") or {}).get("gpu") or {}
        mem = [(s["devices"].get(k, {}).get("metrics", {}).get("mem_used_bytes") or {}).get("max")
               for k in gpu_keys]
        mem = [m for m in mem if m is not None]
        energy = round(tot["energy_j"]) if "energy_j" in tot else None
        # Each GPU's highest allocation in the stage: the highest of them, and
        # their sum (which may slightly overstate the combined peak if the GPUs
        # peaked at different moments; memory moves in steps, so rarely).
        bench = s["name"] == benchmark_stage
        entry = {"duration_s": _round(s["duration_s"]), "energy_j": energy,
                 "mean_power_w": _round(tot.get("power_w"))}
        if bench:
            entry["peak_power_w"] = _round(tot.get("peak_power_w"))
        entry["peak_memory_per_gpu_gb"] = _round(max(mem) / 1e9) if mem else None
        entry["peak_memory_all_gpus_gb"] = _round(sum(mem) / 1e9) if mem else None
        if bench:
            entry.update(_benchmark(tot, energy, benchmark_metrics, warnings))
        out["stages"][s["name"]] = entry

    job = ((summary.get("totals") or {}).get("gpu")) or {}
    bench = out["stages"].get(benchmark_stage) or {}
    if job:
        # The summary's job totals add up the stages that have energy. If one
        # has none (a sampler died, say), that is not the whole job's energy.
        duration = sum(s["duration_s"] for s in summary["stages"])
        whole = all(e["energy_j"] is not None for e in out["stages"].values())
        energy = job["energy_j"] if whole else None
        out["whole_job"] = {
            "duration_s": _round(duration),
            "energy_j": round(energy) if whole else None,
            "energy_kwh": _sig(energy / 3.6e6, 4) if whole else None,
            "gpu_hours": _sig(duration * len(gpu_keys) / 3600, 3),
            "benchmark_energy_share": (_round(bench["energy_j"] / energy, 3)
                                       if bench.get("energy_j") is not None and energy
                                       else None)}
    else:
        out["whole_job"] = None
    out["warnings"] = sorted(set(warnings))
    return out


def _benchmark(tot, energy, benchmark_metrics, warnings) -> dict:
    # Averages over the whole stage, all GPUs together (the summary's
    # stage_gpu_figures); null where no GPU reports the reading.
    entry = {"gpu_activity": {k: _round(v) for k, v in (tot.get("gpu_activity") or {}).items()}
             or None,
             "clocks_held_down": {k: _round(v) for k, v in
                                  (tot.get("clocks_held_down") or {}).items()} or None}
    if all(k in tot for k in ("idle_energy_j", "loaded_energy_j", "active_energy_j")):
        idle, loaded = round(tot["idle_energy_j"]), round(tot["loaded_energy_j"])
        entry["energy_breakdown_j"] = {"idle": idle, "loaded": loaded,
                                       "active": energy - idle - loaded}
        active = entry["energy_breakdown_j"]["active"]
    else:
        entry["energy_breakdown_j"] = None
        active = None

    tokens = _tokens(benchmark_metrics)
    if tokens is None:
        warnings.append("no_token_counts")
        tokens = {"input_tokens": None, "output_tokens": None, "total_tokens": None,
                  "requests_completed": None}
    entry.update(tokens)

    def per(n):
        return _sig(active / n) if active is not None and n else None
    entry["active_energy_per_token_j"] = per(tokens["total_tokens"])
    entry["active_energy_per_output_token_j"] = per(tokens["output_tokens"])
    entry["active_energy_per_request_j"] = per(tokens["requests_completed"])
    return entry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m gpu_metrics.hardware_metrics",
                                     description="Write hardware_metrics.json from "
                                                 "hardware_metrics_detailed.json.")
    parser.add_argument("--summary", required=True, help="hardware_metrics_detailed.json")
    parser.add_argument("--benchmark-metrics", help="MoE-CAP's metrics.json, for token counts")
    parser.add_argument("--benchmark-stage", default=BENCHMARK_STAGE,
                        help=f"the stage the client ran in (default {BENCHMARK_STAGE})")
    parser.add_argument("--out", required=True, help="hardware_metrics.json to write")
    args = parser.parse_args(argv)
    try:
        summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
        if summary.get("schema") != DETAILED_SCHEMA:
            raise ValueError(f"{args.summary}: schema {summary.get('schema')!r}, not "
                             f"{DETAILED_SCHEMA}")
        metrics = None
        if args.benchmark_metrics and Path(args.benchmark_metrics).exists():
            metrics = json.loads(Path(args.benchmark_metrics).read_text(encoding="utf-8"))
        result = build(summary, metrics, args.benchmark_stage)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except Exception as e:
        print(f"[gpu_metrics.hardware_metrics] {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
