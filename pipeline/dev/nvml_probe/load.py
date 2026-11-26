#!/usr/bin/env python3
"""Put a known load on one GPU, constantly or as a square wave (busy for half
of each period, idle for the other half).

The load repeats one unit of work, chosen with --kind:

  big    one 8192x8192 bf16 matmul, then a synchronise: compute-bound, like
         prefill;
  small  20 small kernels (256x256 matmuls and ReLUs) launched one by one,
         then a synchronise: bound by kernel launches and synchronisation,
         like eager-mode decode;
  graph  the same small kernels, 100 of them, replayed as a CUDA graph, then
         a synchronise: like decode with CUDA graphs.

Square-wave switches are logged as JSON lines, {"t": time.time(), "state":
"on"|"off"}, so the probe can see how far behind them the GPU's power and
energy readings move. An "on" time is taken just before the first unit of a
busy half; an "off" time just after the last one finishes.

With --report, a constant load also logs, every --report-interval seconds,
how many units finished and how long they took: {"t", "iters", "p50_ms",
"p99_ms", "max_ms"}. The probe compares these with and without NVML polling
running alongside.

Select the GPU with CUDA_VISIBLE_DEVICES (the probe passes its UUID).
"""

import argparse
import json
import time

import torch

KINDS = ("big", "small", "graph")


def make_unit(kind, size=None):
    """A function doing one unit of work of the given kind, synchronised."""
    if kind == "big":
        n = size or 8192
        a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)

        def unit():
            a @ b
            torch.cuda.synchronize()
        return unit

    n = size or 256
    x = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, n, device="cuda", dtype=torch.bfloat16) / n ** 0.5

    def body(layers):
        y = x
        for _ in range(layers):
            y = torch.relu(y @ w)
        return y

    if kind == "small":
        def unit():
            body(10)
            torch.cuda.synchronize()
        return unit

    if kind == "graph":
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                body(50)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body(50)

        def unit():
            graph.replay()
            torch.cuda.synchronize()
        return unit

    raise ValueError(f"unknown kind {kind!r}")


def percentile(sorted_values, q):
    return sorted_values[int(q * (len(sorted_values) - 1))]


def constant(unit, end, report_path=None, report_interval=0.25):
    if report_path is None:
        while time.time() < end:
            unit()
        return
    with open(report_path, "w", buffering=1) as report:
        durations = []
        next_report = time.time() + report_interval
        while True:
            t0 = time.perf_counter()
            unit()
            durations.append(time.perf_counter() - t0)
            now = time.time()
            if now >= next_report or now >= end:
                d = sorted(durations)
                report.write(json.dumps({
                    "t": now, "iters": len(d),
                    "p50_ms": percentile(d, 0.5) * 1e3,
                    "p99_ms": percentile(d, 0.99) * 1e3,
                    "max_ms": d[-1] * 1e3}) + "\n")
                durations = []
                next_report = now + report_interval
            if now >= end:
                return


def square(unit, end, period, log_path):
    half = period / 2
    with open(log_path, "w", buffering=1) as log:
        # Align switches to whole periods of wall time, so every GPU's load
        # switches together.
        start = (int(time.time() / period) + 1) * period
        time.sleep(max(0.0, start - time.time()))
        k = 0
        while True:
            on_at = start + k * period
            if on_at >= end:
                break
            time.sleep(max(0.0, on_at - time.time()))
            log.write(json.dumps({"t": time.time(), "state": "on"}) + "\n")
            while time.time() < on_at + half:
                unit()
            log.write(json.dumps({"t": time.time(), "state": "off"}) + "\n")
            k += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--kind", choices=KINDS, default="big")
    parser.add_argument("--size", type=int, help="matrix size (default 8192 for big, 256 otherwise)")
    parser.add_argument("--period", type=float,
                        help="square-wave period in seconds (default: constant load)")
    parser.add_argument("--log", help="JSON-lines file for square-wave switch times")
    parser.add_argument("--report", help="JSON-lines file for throughput reports (constant load)")
    parser.add_argument("--report-interval", type=float, default=0.25)
    args = parser.parse_args()

    unit = make_unit(args.kind, args.size)
    for _ in range(3):
        unit()
    end = time.time() + args.duration
    if args.period is None:
        constant(unit, end, args.report, args.report_interval)
    else:
        square(unit, end, args.period, args.log)


if __name__ == "__main__":
    main()
