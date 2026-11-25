"""The samples file and its metadata: writing them and reading them back.

A run writes two files side by side:

  <stem>.csv (or <stem>.csv.gz)
      t,gpu,<metric>,<metric>,...
      1764000000.123456,0,52345678,301234,...

      t is time.time() taken just before that device's metrics were read:
      Unix wall time in seconds, the clock MoE-CAP stamps its forward passes
      with (t_start/t_end). gpu is the backend's device index. An empty cell
      means the value could not be read, never zero.

  <stem>.meta.json
      the schema version, the backend and its versions, each device's static
      description, each column's unit, kind and meaning, what each device did
      not support and why, the sampling settings, and the run's statistics.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA = "teasbench.gpu_metrics.v1"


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


def load_samples(path) -> Tuple[Optional[dict], List[dict]]:
    """Read a samples file (.csv or .csv.gz), or the .meta.json beside one.

    Returns (meta, rows): meta is None if there is no metadata file; each row
    is a dict with t (float), gpu (int) and every metric column (int, float,
    or None where the cell was empty).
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
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for fields in reader:
            row = {"t": float(fields[0]), "gpu": int(fields[1])}
            for name, text in zip(header[2:], fields[2:]):
                row[name] = _number(text)
            rows.append(row)
    return meta, rows
