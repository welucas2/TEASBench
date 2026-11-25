"""Poll GPU metrics for the lifetime of a benchmark run.

Usage (from pipeline/, or with pipeline/ on PYTHONPATH):

    python3 -m gpu_metrics --out RUN_DIR/gpu_metrics.csv &
    ... start the server, run the benchmark ...
    kill $!     # SIGTERM: takes a last sample, writes the run statistics

    python3 -m gpu_metrics --list     # what this machine's GPUs support

On every tick, for each device in turn, it takes time.time() and reads every
metric the device supports. A row is written when any of the device's values
has changed since its last row, or --heartbeat seconds have passed, so slowly
changing metrics do not fill the file with repeats. Each value therefore holds
until that device's next row. Counters, whose updates by the driver are what
energy attribution needs, keep every update point. --every-tick writes every
tick instead.

Nothing is assumed about what the hardware can report. Support is probed on
the first tick: a metric a device cannot report (the backend says so, its read
raises, or it gives back no valid number: None, text, NaN, a negative or an
all-ones "not available" value) is left out for that device for the rest of
the run, as an empty cell, with the reason in the metadata. A column appears
only if some device supports it, and a device that supports nothing is not
read again. The same checks apply on every later tick: a reading that fails
is an empty cell, counted in the statistics, never a zero or a stale value.
If no device reports anything, no samples file is written and the metadata
says why.

It never fails the run it is measuring: if no backend is available, or
anything goes wrong, it says so on stderr and in the metadata, and exits 0.
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .backends import BACKENDS, Backend, BackendUnavailable, open_backend
from .metrics import CATALOGUE, invalid_reason
from .samples import SCHEMA, SamplesWriter, gzip_in_place, meta_path_for, write_meta

LOG_PREFIX = "[gpu_metrics]"


def log(message: str) -> None:
    print(f"{LOG_PREFIX} {message}", file=sys.stderr, flush=True)


class NoUsableMetrics(BackendUnavailable):
    """The backend opened, but no device could report any metric."""


def checked_read(backend: Backend, device: int, names: Sequence[str]):
    """backend.read(), made safe whatever the backend does.

    Returns (values, errors) covering exactly the names asked for: each one is
    either a valid reading or an error saying why there is none. A read that
    raises, or returns something malformed, fails every name; a value that
    is not a valid reading (see metrics.invalid_reason) is an error, not a
    value; a name the backend neither answered nor explained is an error.
    """
    if not names:
        return {}, {}
    try:
        values, errors = backend.read(device, names)
        if not isinstance(values, dict):
            raise TypeError(f"read() returned {type(values).__name__} values, not a dict")
    except Exception as e:
        reason = f"read failed: {type(e).__name__}: {e}"
        return {}, {name: reason for name in names}
    if not isinstance(errors, dict):
        errors = {}
    good, bad = {}, {}
    for name in names:
        if name in values:
            reason = invalid_reason(values[name])
            if reason is None:
                good[name] = values[name]
            else:
                bad[name] = f"invalid value ({reason})"
        else:
            bad[name] = str(errors.get(name, "no value returned"))
    return good, bad


class Sampler:
    def __init__(self, backend: Backend, out_path, *, interval: float = 0.02,
                 heartbeat: float = 1.0, every_tick: bool = False,
                 metrics: Optional[Sequence[str]] = None, gzip_output: bool = False,
                 backend_attempts: Sequence[dict] = (),
                 clock=time.time, monotonic=time.monotonic):
        self.backend = backend
        self.out_path = Path(out_path)
        self.meta_path = meta_path_for(out_path)
        self.interval = interval
        self.heartbeat = heartbeat
        self.every_tick = every_tick
        self.requested = metrics
        self.gzip_output = gzip_output
        self.clock = clock
        self.monotonic = monotonic

        self.meta: dict = {
            "schema": SCHEMA,
            "status": "starting",
            "clock": "time.time(): Unix wall time in seconds, taken just before "
                     "each device's metrics are read",
            "backend": backend.name,
            "backend_info": {},
            "backend_attempts": list(backend_attempts),
            "settings": {"interval_s": interval, "heartbeat_s": heartbeat,
                         "every_tick": every_tick},
        }
        self.supported: List[List[str]] = []
        self.columns: List[str] = []
        self.writer: Optional[SamplesWriter] = None
        self._last: Dict[int, tuple] = {}
        self._last_t: Dict[int, float] = {}
        self._read_errors: Counter = Counter()
        self._ticks = 0
        self._missed_ticks = 0
        self._rows = 0
        self._tick_s_total = 0.0
        self._tick_s_max = 0.0

    # -- setup --------------------------------------------------------------

    def start(self) -> None:
        """Describe the run, probe what each device supports, and write the
        first rows from that probe."""
        backend = self.backend
        try:
            self.meta["backend_info"] = backend.info()
        except Exception as e:
            self.meta["backend_info"] = {"error": f"{type(e).__name__}: {e}"}
        devices = backend.devices()
        self.meta["devices"] = devices
        known = backend.metrics()
        if self.requested is not None:
            known = [m for m in known if m.name in self.requested]
        names = [m.name for m in known]

        first = []
        unsupported = {}
        for d in range(len(devices)):
            t = self.clock()
            values, errors = checked_read(backend, d, names)
            self.supported.append([n for n in names if n in values])
            if errors:
                unsupported[str(d)] = errors
            first.append((t, d, values))

        self.columns = [n for n in names if any(n in s for s in self.supported)]
        self.meta["metrics"] = [m.as_dict() for m in known if m.name in self.columns]
        self.meta["supported"] = {str(d): s for d, s in enumerate(self.supported)}
        self.meta["unsupported"] = unsupported
        self.meta["started_at"] = first[0][0] if first else self.clock()
        if not self.columns:
            raise NoUsableMetrics(
                f"{backend.name} opened, but no device reports any "
                f"{'requested ' if self.requested is not None else ''}metric")

        self.meta["samples_file"] = self.out_path.name
        self.writer = SamplesWriter(self.out_path, self.columns)
        for t, d, values in first:
            if self.supported[d]:
                self._write(t, d, values)
        self.meta["status"] = "running"
        write_meta(self.meta_path, self.meta)

    # -- sampling -----------------------------------------------------------

    def tick(self, force: bool = False) -> None:
        """Read every device once; write the rows that are due."""
        started = self.monotonic()
        for d, names in enumerate(self.supported):
            if not names:  # nothing this device can report
                continue
            t = self.clock()
            values, errors = checked_read(self.backend, d, names)
            self._read_errors.update(errors.keys())
            key = tuple(values.get(c) for c in self.columns)
            due = (force or self.every_tick or key != self._last.get(d)
                   or t - self._last_t.get(d, float("-inf")) >= self.heartbeat)
            if due:
                self._write(t, d, values)
        elapsed = self.monotonic() - started
        self._ticks += 1
        self._tick_s_total += elapsed
        self._tick_s_max = max(self._tick_s_max, elapsed)

    def _write(self, t: float, device: int, values: Dict[str, object]) -> None:
        self.writer.write(t, device, values)
        self._last[device] = tuple(values.get(c) for c in self.columns)
        self._last_t[device] = t
        self._rows += 1

    def run(self, stop: threading.Event, duration: Optional[float] = None) -> None:
        """Tick every interval until stop is set (or duration has passed),
        then take a final sample of every device."""
        start = self.monotonic()
        k = 1  # the probe in start() was tick 0
        while not stop.is_set():
            now = self.monotonic()
            behind = now - (start + k * self.interval)
            if behind >= self.interval:
                # Fell behind (slow reads, or the process was descheduled):
                # skip the ticks already missed rather than bursting through them.
                skipped = int(behind // self.interval)
                self._missed_ticks += skipped
                k += skipped
            if duration is not None and k * self.interval > duration + 1e-9:
                break
            deadline = start + k * self.interval
            if now < deadline and stop.wait(deadline - now):
                break
            self.tick()
            k += 1
        self.tick(force=True)

    def finish(self, status: str = "stopped", error: Optional[str] = None) -> None:
        if self.writer is not None:
            self.writer.close()
            if self.gzip_output:
                self.meta["samples_file"] = gzip_in_place(self.writer.path).name
        self.meta["status"] = status
        if error:
            self.meta["error"] = error
        self.meta["stopped_at"] = self.clock()
        self.meta["stats"] = {
            "ticks": self._ticks,
            "missed_ticks": self._missed_ticks,
            "rows": self._rows,
            "tick_s_mean": self._tick_s_total / self._ticks if self._ticks else None,
            "tick_s_max": self._tick_s_max,
            "read_errors": dict(self._read_errors),
        }
        write_meta(self.meta_path, self.meta)


# -- command line -------------------------------------------------------------

def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python3 -m gpu_metrics",
        description="Poll GPU metrics into a timestamped CSV until stopped.")
    parser.add_argument("--out", help="samples CSV to write (metadata goes beside it, "
                                      "as <stem>.meta.json)")
    parser.add_argument("--backend", default="auto", choices=["auto", *BACKENDS],
                        help="GPU library to use (default: auto, the first that works "
                             "of nvml, amdsmi)")
    parser.add_argument("--interval", type=float, default=0.02,
                        help="seconds between ticks (default: 0.02)")
    parser.add_argument("--heartbeat", type=float, default=1.0,
                        help="write a device's row at least this often, even if "
                             "unchanged (default: 1.0 s)")
    parser.add_argument("--every-tick", action="store_true",
                        help="write every device's row on every tick")
    parser.add_argument("--metrics",
                        help="comma-separated metrics to sample (default: all "
                             f"supported). Known: {', '.join(CATALOGUE)}")
    parser.add_argument("--duration", type=float,
                        help="stop after this many seconds (default: run until signalled)")
    parser.add_argument("--gzip", action="store_true",
                        help="compress the samples file when sampling stops")
    parser.add_argument("--list", action="store_true",
                        help="print the metrics each device supports, then exit")
    args = parser.parse_args(argv)
    if not args.list and not args.out:
        parser.error("--out is required unless --list is given")
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.metrics is not None:
        args.metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
        unknown = sorted(set(args.metrics) - set(CATALOGUE))
        if unknown:
            parser.error(f"unknown metrics: {', '.join(unknown)}")
    return args


def _list(backend: Backend) -> None:
    devices = backend.devices()
    metrics = backend.metrics()
    results = [checked_read(backend, d, [m.name for m in metrics]) for d in range(len(devices))]
    print(f"backend: {backend.name} {backend.info()}")
    for d in devices:
        print(f"gpu{d['index']}: {d.get('name')} {d.get('uuid')}")
    if not metrics:
        print("  (the backend offers no metrics)")
        return
    width = max(len(m.name) for m in metrics)
    for m in metrics:
        cells = []
        for values, errors in results:
            cells.append(str(values[m.name]) if m.name in values else f"-- ({errors.get(m.name)})")
        print(f"  {m.name:<{width}}  {m.kind:<7}  {m.unit:<4}  " + " | ".join(cells))


def main(argv=None) -> int:
    args = _parse_args(argv)

    try:
        backend, attempts = open_backend(args.backend)
    except BackendUnavailable as e:
        attempts = e.args[1] if len(e.args) > 1 else [{"backend": args.backend, "error": str(e)}]
        reasons = "; ".join(f"{a['backend']}: {a['error']}" for a in attempts)
        log(f"Not sampling GPU metrics: {reasons}")
        if args.list:
            return 1
        write_meta(meta_path_for(args.out), {
            "schema": SCHEMA, "status": "unavailable", "backend": None,
            "backend_attempts": attempts})
        return 0

    if args.list:
        try:
            _list(backend)
        finally:
            backend.close()
        return 0

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, lambda *_: stop.set())
        except (ValueError, OSError):
            pass

    sampler = Sampler(backend, args.out, interval=args.interval,
                      heartbeat=args.heartbeat, every_tick=args.every_tick,
                      metrics=args.metrics, gzip_output=args.gzip,
                      backend_attempts=attempts)
    try:
        sampler.start()
        log(f"Sampling {len(sampler.supported)} GPU(s) via {backend.name} every "
            f"{args.interval}s: {', '.join(sampler.columns)} -> {args.out}")
        sampler.run(stop, duration=args.duration)
        sampler.finish("stopped")
        log(f"Stopped after {sampler._ticks} ticks, {sampler._rows} rows "
            f"({sampler._missed_ticks} ticks missed)")
    except NoUsableMetrics as e:
        log(f"Not sampling GPU metrics: {e}")
        sampler.finish("unavailable", error=str(e))
    except Exception as e:  # never fail the run being measured
        log(f"Sampling failed: {type(e).__name__}: {e}")
        try:
            sampler.finish("failed", error=f"{type(e).__name__}: {e}")
        except Exception:
            pass
    finally:
        backend.close()
    return 0
