"""The samples file and its metadata: writing them and reading them back.

A run writes two files side by side:

  <stem>.csv (or <stem>.csv.gz)
      t,gpu,<metric>,<metric>,...
      1764000000.123456,0,52345678,301234,...

      t is time.time() at the midpoint of the read of that device's metrics:
      Unix wall time in seconds, the clock the benchmarks use for their own
      timings. gpu is the backend's device index. An empty cell
      means the value could not be read, never zero.

  <stem>.meta.json
      the schema version, the backend and its versions, each device's static
      description, each column's unit, kind and meaning, where the backend
      gets each metric and what it covers (metric_sources), what each device
      did not support and why, the sampling settings, and the run's
      statistics, including read times and how often each counter changed.

Schema v2 (this version) stamps rows at the read's midpoint; v1 stamped them
just before the read.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA = "teasbench.hardware_samples.v2"  # was teasbench.gpu_metrics.v2: the same format


def meta_path_for(samples_path) -> Path:
    p = Path(samples_path)
    name = p.name
    for suffix in (".csv.gz", ".csv"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return p.with_name(name + ".meta.json")


def write_meta(path, meta: dict) -> None:
    """Replace the metadata file atomically, so a reader never sees half of it."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _format(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


class SamplesWriter:
    """Appends rows to the samples CSV, one line per write, flushed as written
    so the file is usable even if the sampler is killed without warning."""

    def __init__(self, path, columns: Sequence[str]):
        self.path = Path(path)
        self.columns = list(columns)
        self._file = open(self.path, "w", newline="", buffering=1, encoding="utf-8")
        self._csv = csv.writer(self._file, lineterminator="\n")
        self._csv.writerow(["t", "gpu", *self.columns])

    def write(self, t: float, device: int, values: Dict[str, object]) -> None:
        self._csv.writerow([f"{t:.6f}", device, *(_format(values.get(c)) for c in self.columns)])

    def close(self) -> None:
        self._file.close()


def gzip_in_place(path) -> Path:
    path = Path(path)
    out = path.with_name(path.name + ".gz")
    with open(path, "rb") as src, gzip.open(out, "wb", compresslevel=6) as dst:
        while True:
            chunk = src.read(1 << 20)
            if not chunk:
                break
            dst.write(chunk)
    path.unlink()
    return out


def _number(text: str):
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        return float(text)


def load_samples(path, columns: Optional[Sequence[str]] = None,
                 report: Optional[dict] = None) -> Tuple[Optional[dict], List[dict]]:
    """Read a samples file (.csv or .csv.gz), or the .meta.json beside one.

    Returns (meta, rows): meta is None if there is no metadata file; each row
    is a dict with t (float), gpu (int) and every metric column (int, float,
    or None where the cell was empty), or only the named columns if columns
    is given (much less memory for a long run).

    A sampler killed without warning can leave its last line cut short, or a
    compressed file unfinished. Such a final line is skipped, and report (if
    given) gets "truncated": True. A malformed line anywhere else, or a file
    with no header, is a ValueError.
    """
    path = Path(path)
    meta = None
    if path.name.endswith(".meta.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        path = path.with_name(meta["samples_file"])
    else:
        meta_path = meta_path_for(path)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
    opener = gzip.open if path.name.endswith(".gz") else open
    rows: List[dict] = []
    bad_line = None
    truncated = False
    try:
        with opener(path, "rt", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header or header[:2] != ["t", "gpu"]:
                raise ValueError(f"{path}: not a samples file (no t,gpu header)")
            wanted = [(i, name) for i, name in enumerate(header) if i >= 2
                      and (columns is None or name in columns)]
            for lineno, fields in enumerate(reader, start=2):
                if bad_line is not None:
                    raise ValueError(bad_line)
                try:
                    if len(fields) != len(header):
                        raise ValueError(f"{len(fields)} fields, expected {len(header)}")
                    row = {"t": float(fields[0]), "gpu": int(fields[1])}
                    for i, name in wanted:
                        row[name] = _number(fields[i])
                except ValueError as e:
                    bad_line = f"{path}: line {lineno}: {e}"
                    continue
                rows.append(row)
    except EOFError:  # a compressed file cut short
        truncated = True
    if bad_line is not None:  # only the last line was bad: cut short
        truncated = True
    if report is not None:
        report["truncated"] = truncated
    return meta, rows
