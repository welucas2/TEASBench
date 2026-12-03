"""Poll GPU metrics for the lifetime of a benchmark run.

Usage (from pipeline/, or with pipeline/ on PYTHONPATH):

    python3 -m gpu_metrics --out RUN_DIR/gpu_metrics.csv &
    ... start the server, run the benchmark ...
    kill $!     # SIGTERM: takes a last sample, writes the run statistics

    python3 -m gpu_metrics --list     # what this machine's GPUs support

On every tick, for each device in turn, it reads every metric the device
supports and stamps the row with time.time() at the midpoint of that read, so a
slow read (an NVML energy read takes about 4 ms on H200) is not stamped early. A
row is written when any of the device's values has changed since its last row,
or --heartbeat seconds have passed, so slowly changing metrics do not fill the
file with repeats. Each value therefore holds until that device's next row.
Counters keep every update point the sampler sees. --every-tick writes every tick instead.

Two samplers can run side by side with different metrics and intervals, for
example energy alone every 100 ms and --exclude energy_mj every second, and
--devices limits a sampler to some GPUs, so each GPU can have its own process.
Whatever the arrangement, the run's statistics record what the sampler
achieved: ticks, missed ticks, read time per device, and how often each
counter was seen to change.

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
import math
import os
import random
import signal
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .backends import BACKENDS, Backend, BackendUnavailable, open_backend
from .metrics import CATALOGUE, COUNTER, invalid_reason
from .samples import SCHEMA, SamplesWriter, gzip_in_place, meta_path_for, write_meta

LOG_PREFIX = "[gpu_metrics]"
# Counter update intervals kept per device and metric for the run statistics:
# a uniform random sample of this many, so memory stays bounded on long runs.
INTERVAL_SAMPLE_SIZE = 10_000
MAX_GAPS_RECORDED = 1000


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
            metric = CATALOGUE.get(name)
            reason = invalid_reason(values[name], metric.kind if metric else None)
            if reason is None:
                good[name] = values[name]
            else:
                bad[name] = f"invalid value ({reason})"
        else:
            bad[name] = str(errors.get(name, "no value returned"))
    return good, bad


class Sampler:
    def __init__(self, backend: Backend, out_path, *, interval: float = 1.0,
                 heartbeat: float = 1.0, every_tick: bool = False,
                 metrics: Optional[Sequence[str]] = None,
                 exclude: Sequence[str] = (), devices: Optional[Sequence[int]] = None,
                 gzip_output: bool = False, backend_attempts: Sequence[dict] = (),
                 process_interval: float = 10.0,
                 clock=time.time, monotonic=time.monotonic):
        self.backend = backend
        self.out_path = Path(out_path)
        self.meta_path = meta_path_for(out_path)
        self.interval = interval
        self.heartbeat = heartbeat
        self.every_tick = every_tick
        self.requested = metrics
        self.exclude = set(exclude)
        self.device_filter = None if devices is None else sorted(set(devices))
        self.gzip_output = gzip_output
        self.process_interval = process_interval
        self._next_process_check: Optional[float] = None
        self.clock = clock
        self.monotonic = monotonic

        self.meta: dict = {
            "schema": SCHEMA,
            "status": "starting",
            "clock": "time.time(): Unix wall time in seconds, at the midpoint of "
                     "the read of each device's metrics",
            "backend": backend.name,
            "backend_info": {},
            "backend_attempts": list(backend_attempts),
            "settings": {"interval_s": interval, "heartbeat_s": heartbeat,
                         "every_tick": every_tick,
                         "metrics": list(metrics) if metrics is not None else None,
                         "exclude": sorted(self.exclude),
                         "devices": self.device_filter,
                         "process_interval_s": process_interval},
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
        # Per device: [reads, total seconds, max seconds].
        self._read_s: Dict[int, List[float]] = {}
        # Per (device, counter): last value, time it was first seen, how many
        # changes, and a uniform sample of the intervals between changes.
        self._counter_last: Dict[tuple, tuple] = {}
        self._counter_changes: Counter = Counter()
        self._counter_intervals: Dict[tuple, List[float]] = {}
        self._rng = random.Random(0)
        self._counters: set = set()
        # Stretches of wall time in which the sampler did not poll as asked
        # (slow or hung reads, the process descheduled), so anything computed
        # from the samples knows where they are missing.
        self._gaps: List[List[float]] = []
        self._gap_count = 0
        self._last_tick_wall: Optional[float] = None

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
        if self.device_filter is not None:
            missing = [d for d in self.device_filter if not 0 <= d < len(devices)]
            if missing:
                raise ValueError(f"no such device(s): {missing}; the backend "
                                 f"sees {len(devices)}")
        known = backend.metrics()
        if self.requested is not None:
            known = [m for m in known if m.name in self.requested]
        known = [m for m in known if m.name not in self.exclude]
        names = [m.name for m in known]
        self._counters = {m.name for m in known if m.kind == COUNTER}
        try:
            sources = backend.metric_sources()
            self.meta["metric_sources"] = {n: sources[n] for n in names if n in sources}
        except Exception as e:
            self.meta["metric_sources"] = {"error": f"{type(e).__name__}: {e}"}

        first = []
        unsupported = {}
        self._last_tick_wall = self.clock()
        for d in range(len(devices)):
            if self.device_filter is not None and d not in self.device_filter:
                self.supported.append([])
                continue
            t, values, errors = self._read(d, names)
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

        self._read_health("start")
        self.meta["processes"] = {}
        self._check_processes(at_start=True)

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
        # A gap is measured from the start of the last tick, so a tick that
        # hangs in a read counts as part of the gap it causes.
        self._last_tick_wall = self.clock()
        for d, names in enumerate(self.supported):
            if not names:  # nothing this device can report
                continue
            t, values, errors = self._read(d, names)
            self._read_errors.update(errors.keys())
            key = tuple(values.get(c) for c in self.columns)
            due = (force or self.every_tick or key != self._last.get(d)
                   or t - self._last_t.get(d, float("-inf")) >= self.heartbeat)
            if due:
                self._write(t, d, values)
        if (self.process_interval and self._next_process_check is not None
                and self.clock() >= self._next_process_check):
            self._check_processes()
        elapsed = self.monotonic() - started
        self._ticks += 1
        self._tick_s_total += elapsed
        self._tick_s_max = max(self._tick_s_max, elapsed)

    def _read(self, device: int, names: Sequence[str]):
        """checked_read(), stamped at the read's midpoint, with its duration
        and any counter changes recorded for the run statistics."""
        t0, m0 = self.clock(), self.monotonic()
        values, errors = checked_read(self.backend, device, names)
        t1, m1 = self.clock(), self.monotonic()
        t = (t0 + t1) / 2
        stats = self._read_s.setdefault(device, [0, 0.0, 0.0])
        stats[0] += 1
        stats[1] += m1 - m0
        stats[2] = max(stats[2], m1 - m0)
        for name in self._counters:
            if name in values:
                self._note_counter(device, name, values[name], t)
        return t, values, errors

    def _note_counter(self, device: int, name: str, value, t: float) -> None:
        key = (device, name)
        last = self._counter_last.get(key)
        if last is not None and value == last[0]:
            return
        if last is not None:
            self._counter_changes[key] += 1
        # An interval runs from one change to the next; the first reading is
        # not a change, so the time from it to the first change is not one.
        if last is not None and last[2]:
            sample = self._counter_intervals.setdefault(key, [])
            n = self._counter_changes[key]
            if len(sample) < INTERVAL_SAMPLE_SIZE:
                sample.append(t - last[1])
            else:  # reservoir sampling: every interval equally likely to be kept
                j = self._rng.randrange(n)
                if j < INTERVAL_SAMPLE_SIZE:
                    sample[j] = t - last[1]
        self._counter_last[key] = (value, t, last is not None)

    def _counter_stats(self) -> dict:
        out: Dict[str, dict] = {}
        for (device, name), sample in sorted(self._counter_intervals.items()):
            ordered = sorted(sample)
            out.setdefault(str(device), {})[name] = {
                "changes": self._counter_changes[(device, name)],
                "median_s": statistics.median(ordered),
                "p10_s": ordered[round(0.1 * (len(ordered) - 1))],
                "p90_s": ordered[round(0.9 * (len(ordered) - 1))],
            }
        return out

    def _note_gap(self, behind: float) -> None:
        """Record a stretch without polling, if long enough to matter: five
        intervals and at least 50 ms."""
        if self._last_tick_wall is None or behind < max(5 * self.interval, 0.05):
            return
        self._gap_count += 1
        if len(self._gaps) < MAX_GAPS_RECORDED:
            self._gaps.append([self._last_tick_wall, self.clock()])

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
                self._note_gap(behind)
            if duration is not None and k * self.interval > duration + 1e-9:
                break
            deadline = start + k * self.interval
            if now < deadline and stop.wait(deadline - now):
                break
            self.tick()
            k += 1
        self.tick(force=True)

    def _sampled_devices(self) -> List[int]:
        return [d for d, names in enumerate(self.supported) if names]

    def _read_health(self, when: str) -> None:
        """Health counters of each sampled device, at the start or end; at the
        end, also which of them changed."""
        health = self.meta.setdefault("health", {})
        for d in self._sampled_devices():
            entry = health.setdefault(str(d), {})
            try:
                entry[when] = dict(self.backend.health(d))
            except Exception as e:
                entry[when] = {"error": f"{type(e).__name__}: {e}"}
            if when == "end" and "start" in entry:
                before, after = entry["start"], entry["end"]
                entry["changes"] = {k: [before.get(k), v] for k, v in after.items()
                                    if k != "error" and before.get(k) != v}

    def _check_processes(self, at_start: bool = False) -> None:
        """Record the processes using each sampled device: those already there
        when sampling began, and every process seen, with when."""
        now = self.clock()
        if self.process_interval:
            self._next_process_check = now + self.process_interval
        for d in self._sampled_devices():
            entry = self.meta["processes"].setdefault(str(d), {"seen": {}})
            try:
                procs = self.backend.processes(d)
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {e}"
                continue
            if procs is None:
                entry["error"] = "the backend cannot list processes"
                continue
            if at_start:
                entry["at_start"] = procs
            for p in procs:
                seen = entry["seen"].setdefault(str(p.get("pid")), {
                    "pid": p.get("pid"), "name": p.get("name"), "first_seen": now,
                    "max_used_memory_bytes": None})
                seen["last_seen"] = now
                used = p.get("used_memory_bytes")
                if used is not None:
                    seen["max_used_memory_bytes"] = max(seen["max_used_memory_bytes"] or 0, used)

    def finish(self, status: str = "stopped", error: Optional[str] = None) -> None:
        if self.supported and "processes" in self.meta:
            self._check_processes()
            self._read_health("end")
        if self.writer is not None:
            self.writer.close()
            if self.gzip_output:
                self.meta["samples_file"] = gzip_in_place(self.writer.path).name
        self._record_end(status, error)

    def abandon(self, reason: str) -> None:
        """Record the end of a run whose sampling thread is stuck in a library
        call. Rows already written are on disk (the file is line-buffered);
        the file is left uncompressed."""
        self._record_end("stopped", reason)

    def _record_end(self, status: str, error: Optional[str]) -> None:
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
            "read_s": {str(d): {"reads": n, "mean": total / n if n else None, "max": mx}
                       for d, (n, total, mx) in sorted(self._read_s.items())},
            # How often each counter was seen to change. The intervals are
            # between the polls that first saw each change, so they cannot be
            # finer than the tick.
            "counter_update_interval": self._counter_stats(),
            # [from, to] wall times with no polling, when the sampler fell
            # behind by at least five intervals and 50 ms (first 1000 kept).
            "gaps": self._gaps,
            "gap_count": self._gap_count,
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
    parser.add_argument("--interval", type=float, default=1.0,
                        help="seconds between ticks (default: 1)")
    parser.add_argument("--heartbeat", type=float, default=1.0,
                        help="write a device's row at least this often, even if "
                             "unchanged (default: 1.0 s)")
    parser.add_argument("--every-tick", action="store_true",
                        help="write every device's row on every tick")
    parser.add_argument("--metrics",
                        help="comma-separated metrics to sample (default: all "
                             f"supported). Known: {', '.join(CATALOGUE)}")
    parser.add_argument("--exclude",
                        help="comma-separated metrics not to sample, e.g. energy_mj for "
                             "a slow loop beside a fast energy-only sampler")
    parser.add_argument("--devices",
                        help="comma-separated device indices to sample (default: all), "
                             "e.g. one sampler process per GPU")
    parser.add_argument("--duration", type=float,
                        help="stop after this many seconds (default: run until signalled)")
    parser.add_argument("--gzip", action="store_true",
                        help="compress the samples file when sampling stops")
    parser.add_argument("--process-interval", type=float, default=10.0,
                        help="seconds between checks of which processes use each GPU "
                             "(default 10; 0 turns the checks off)")
    parser.add_argument("--stop-timeout", type=float, default=5.0,
                        help="seconds to wait, after a stop signal, for a GPU library call "
                             "that has not returned before exiting anyway (default 5)")
    parser.add_argument("--list", action="store_true",
                        help="print the metrics each device supports, then exit")
    args = parser.parse_args(argv)
    if not args.list and not args.out:
        parser.error("--out is required unless --list is given")
    for option in ("interval", "heartbeat", "stop_timeout"):
        value = getattr(args, option)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{option.replace('_', '-')} must be a positive number")
    if not (math.isfinite(args.process_interval) and args.process_interval >= 0):
        parser.error("--process-interval must be a non-negative number")
    if args.duration is not None and not (math.isfinite(args.duration) and args.duration >= 0):
        parser.error("--duration must be a non-negative number")
    if args.out and args.out.endswith(".gz"):
        # The sampler writes plain CSV and compresses it when it stops.
        args.out = args.out[:-3]
        args.gzip = True
    for option in ("metrics", "exclude"):
        value = getattr(args, option)
        if value is not None:
            names = [m.strip() for m in value.split(",") if m.strip()]
            unknown = sorted(set(names) - set(CATALOGUE))
            if unknown:
                parser.error(f"unknown metrics in --{option}: {', '.join(unknown)}")
            setattr(args, option, names)
    args.exclude = args.exclude or []
    if args.devices is not None:
        try:
            args.devices = [int(d) for d in args.devices.split(",") if d.strip()]
        except ValueError:
            parser.error("--devices takes comma-separated integers, e.g. 0,1")
        if not args.devices or min(args.devices) < 0:
            parser.error("--devices needs at least one non-negative index")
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


def _write_meta_safely(path, meta: dict) -> None:
    try:
        write_meta(path, meta)
    except Exception as e:
        log(f"Could not write {path}: {type(e).__name__}: {e}")


def _sample(args, stop: threading.Event, state: dict) -> None:
    """Everything that talks to the GPU library, run in a worker thread so the
    main thread can always answer a stop signal, even if a read hangs."""
    try:
        backend, attempts = open_backend(args.backend)
    except BackendUnavailable as e:
        attempts = e.args[1] if len(e.args) > 1 else [{"backend": args.backend, "error": str(e)}]
        reasons = "; ".join(f"{a['backend']}: {a['error']}" for a in attempts)
        log(f"Not sampling GPU metrics: {reasons}")
        _write_meta_safely(meta_path_for(args.out), {
            "schema": SCHEMA, "status": "unavailable", "backend": None,
            "backend_attempts": attempts})
        return
    state["backend"] = backend
    sampler = None
    try:
        sampler = Sampler(backend, args.out, interval=args.interval,
                          heartbeat=args.heartbeat, every_tick=args.every_tick,
                          metrics=args.metrics, exclude=args.exclude,
                          devices=args.devices, gzip_output=args.gzip,
                          backend_attempts=attempts, process_interval=args.process_interval)
        state["sampler"] = sampler
        sampler.start()
        log(f"Sampling {sum(1 for s in sampler.supported if s)} device(s) via {backend.name} every "
            f"{args.interval}s: {', '.join(sampler.columns)} -> {args.out}")
        sampler.run(stop, duration=args.duration)
        sampler.finish("stopped")
        log(f"Stopped after {sampler._ticks} ticks, {sampler._rows} rows "
            f"({sampler._missed_ticks} ticks missed)")
    except NoUsableMetrics as e:
        log(f"Not sampling GPU metrics: {e}")
        sampler.finish("unavailable", error=str(e))
    except BaseException as e:  # never fail the run being measured
        log(f"Sampling failed: {type(e).__name__}: {e}")
        try:
            if sampler is not None:
                sampler.finish("failed", error=f"{type(e).__name__}: {e}")
            else:
                _write_meta_safely(meta_path_for(args.out), {
                    "schema": SCHEMA, "status": "failed", "backend": backend.name,
                    "error": f"{type(e).__name__}: {e}"})
        except Exception:
            pass
    finally:
        try:
            backend.close()
        except Exception as e:
            log(f"Closing the backend failed: {type(e).__name__}: {e}")


def main(argv=None) -> int:
    args = _parse_args(argv)

    if args.list:
        try:
            backend, _ = open_backend(args.backend)
        except BackendUnavailable as e:
            attempts = e.args[1] if len(e.args) > 1 else [{"backend": args.backend, "error": str(e)}]
            log("No GPU backend: " + "; ".join(f"{a['backend']}: {a['error']}" for a in attempts))
            return 1
        try:
            _list(backend)
        finally:
            backend.close()
        return 0

    # Installed before anything slow (opening NVML can take seconds), so a stop
    # signal at any point ends the sampler cleanly.
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, lambda *_: stop.set())
        except (ValueError, OSError):
            pass

    state: dict = {}
    worker = threading.Thread(target=_sample, args=(args, stop, state),
                              name="gpu_metrics", daemon=True)
    worker.start()
    while worker.is_alive() and not stop.is_set():
        worker.join(0.2)
    worker.join(args.stop_timeout)
    if worker.is_alive():
        # A library call has not returned (NVML can hang after a GPU fault).
        # Record what happened and leave without waiting for it: the run being
        # measured must not wait on the sampler.
        reason = (f"a GPU library call was still running {args.stop_timeout} s after the "
                  "stop signal; sampling ended there")
        log(reason)
        sampler = state.get("sampler")
        try:
            if sampler is not None:
                sampler.abandon(reason)
            else:
                _write_meta_safely(meta_path_for(args.out), {
                    "schema": SCHEMA, "status": "stopped", "error": reason,
                    "backend": getattr(state.get("backend"), "name", None)})
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
    return 0
