#!/usr/bin/env python3
"""Put a known load on one GPU: back-to-back bf16 matmuls, either constantly
or as a square wave (busy for half of each period, idle for the other half).

Square-wave switches are logged as JSON lines, {"t": time.time(), "state":
"on"|"off"}, so the probe can see how far behind them the GPU's power and
energy readings move. An "on" time is taken just before the first matmul of a
busy half; an "off" time just after synchronising on the last one.

Select the GPU with CUDA_VISIBLE_DEVICES (the probe passes its UUID).
"""

import argparse
import json
import time

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--period", type=float,
                        help="square-wave period in seconds (default: constant load)")
    parser.add_argument("--log", help="JSON-lines file for square-wave switch times")
    parser.add_argument("--size", type=int, default=8192)
    args = parser.parse_args()

    a = torch.randn(args.size, args.size, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(args.size, args.size, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    end = time.time() + args.duration

    if args.period is None:
        while time.time() < end:
            for _ in range(20):
                a @ b
            torch.cuda.synchronize()
        return

    half = args.period / 2
    with open(args.log, "w", buffering=1) as log:
        # Align switches to whole periods of wall time, so every GPU's load
        # switches together.
        start = (int(time.time() / args.period) + 1) * args.period
        time.sleep(max(0.0, start - time.time()))
        k = 0
        while True:
            on_at = start + k * args.period
            if on_at >= end:
                break
            time.sleep(max(0.0, on_at - time.time()))
            log.write(json.dumps({"t": time.time(), "state": "on"}) + "\n")
            while time.time() < on_at + half:
                a @ b
                torch.cuda.synchronize()
            log.write(json.dumps({"t": time.time(), "state": "off"}) + "\n")
            k += 1


if __name__ == "__main__":
    main()
