"""Mark the stages of a run, for gpu_metrics.summary.

    python3 -m gpu_metrics.stages --file stages.jsonl NAME    # stage NAME begins now
    python3 -m gpu_metrics.stages --file stages.jsonl --end   # the current stage ends now

Each mark starts a named stage and ends the one before, so a job script marks
each boundary once: for example idle, load, warmup, benchmark, then --end.
Marks are time.time(), the samples' clock, appended as JSON lines:

    {"t": 1764000000.123456, "stage": "benchmark"}
    {"t": 1764000300.654321, "stage": null}            (--end)

The summary also accepts explicit spans, one per line, which may overlap and
need not be contiguous (an agent's tasks or tool calls, say):

    {"name": "task-17/tool", "start": 1764000012.5, "end": 1764000019.25}

Marking never fails the run: any error is printed and the exit status is 0.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

Span = Tuple[str, float, Optional[float]]  # name, start, end (None: until the samples end)


def mark(path, name: Optional[str], t: Optional[float] = None) -> None:
    """Append a mark: stage `name` begins at t (now by default); None ends
    the current stage."""
    if name is not None and (not name.strip() or "\n" in name):
        raise ValueError(f"bad stage name {name!r}")
    line = json.dumps({"t": time.time() if t is None else t, "stage": name})
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load(path) -> List[Span]:
    """Stages and spans from a marks file, in file order.

    Consecutive marks give stages: each runs until the next mark, and the
    last until the samples end if there is no end mark. Explicit spans are
    taken as they are."""
    spans: List[Span] = []
    open_stage: Optional[Tuple[str, float]] = None
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}: line {lineno}: {e}")
            if "stage" in r:
                t = r.get("t")
                if not isinstance(t, (int, float)) or not math.isfinite(t):
                    raise ValueError(f"{path}: line {lineno}: mark without a finite time")
                if open_stage is not None:
                    spans.append((open_stage[0], open_stage[1], float(t)))
                open_stage = (r["stage"], float(t)) if r["stage"] is not None else None
            elif {"name", "start", "end"} <= set(r):
                a, b = r["start"], r["end"]
                if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b)) or b < a:
                    raise ValueError(f"{path}: line {lineno}: span needs finite start <= end")
                spans.append((str(r["name"]), float(a), float(b)))
            else:
                raise ValueError(f"{path}: line {lineno}: neither a mark nor a span")
    if open_stage is not None:
        spans.append((open_stage[0], open_stage[1], None))
    return spans


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m gpu_metrics.stages",
                                     description="Mark where a stage of the run begins.")
    parser.add_argument("--file", required=True, help="marks file (JSON lines), appended to")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("name", nargs="?", help="the stage that begins now")
    group.add_argument("--end", action="store_true", help="end the current stage now")
    args = parser.parse_args(argv)
    try:
        mark(args.file, None if args.end else args.name)
    except Exception as e:  # never fail the run being measured
        print(f"[gpu_metrics.stages] could not mark: {type(e).__name__}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
