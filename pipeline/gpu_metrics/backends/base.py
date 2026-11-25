"""What the sampler needs from a GPU vendor backend."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from ..metrics import Metric

# A read gives the values it got and, for each metric it could not get, why.
ReadResult = Tuple[Dict[str, object], Dict[str, str]]


class BackendUnavailable(Exception):
    """The backend cannot run here: no library, no driver or no devices."""


class Backend:
    """One vendor's monitoring library.

    The sampler calls open() once, then devices(), metrics() and info() to
    describe the run, then read() for each device on every tick, and close()
    at the end. A backend never reports a value it does not have: a metric it
    cannot read goes into the errors half of the ReadResult, never as zero.
    """

    name = "base"

    def open(self) -> None:
        """Initialise the library. Raise BackendUnavailable if it cannot."""
        raise NotImplementedError

    def info(self) -> dict:
        """Library and driver versions, for the run's metadata."""
        return {}

    def devices(self) -> List[dict]:
        """Static description of each device, in read() index order.

        Each entry has at least "index"; "name" and "uuid" where known, plus
        anything else fixed for the run (memory size, power limit...).
        """
        raise NotImplementedError

    def metrics(self) -> List[Metric]:
        """Every metric this backend knows how to read, whether or not a
        particular device supports it (the sampler probes that)."""
        raise NotImplementedError

    def read(self, device: int, names: Sequence[str]) -> ReadResult:
        """Read the named metrics from one device, as close together in time
        as the library allows."""
        raise NotImplementedError

    def close(self) -> None:
        pass
