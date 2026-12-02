"""GPU vendor backends, and choosing one."""

from __future__ import annotations

from typing import List, Tuple

from .amdsmi import AmdSmiBackend
from .base import Backend, BackendUnavailable
from .host import HostBackend
from .mock import MockBackend
from .nvml import NvmlBackend

BACKENDS = {
    "nvml": NvmlBackend,
    "amdsmi": AmdSmiBackend,
    "host": HostBackend,
    "mock": MockBackend,
}

# Tried in this order by "auto": GPU backends only. The host backend (CPU
# energy and load) runs as a separate sampler, and the mock backend is for
# tests; both are used only when named.
AUTO_ORDER = ("nvml", "amdsmi")


def open_backend(choice: str = "auto", factories=None) -> Tuple[Backend, List[dict]]:
    """Open the chosen backend, or the first of AUTO_ORDER that opens.

    Returns the open backend and one {"backend", "error"} entry for each one
    tried that failed. If none opens, raises BackendUnavailable carrying that
    list as its second argument.
    """
    factories = factories or BACKENDS
    names = AUTO_ORDER if choice == "auto" else (choice,)
    attempts = []
    for name in names:
        try:
            backend = factories[name]()
            backend.open()
        except BackendUnavailable as e:
            attempts.append({"backend": name, "error": str(e)})
            continue
        except Exception as e:  # a library that misbehaves is just unavailable
            attempts.append({"backend": name, "error": f"{type(e).__name__}: {e}"})
            continue
        return backend, attempts
    raise BackendUnavailable("no GPU backend available", attempts)


__all__ = ["AUTO_ORDER", "BACKENDS", "Backend", "BackendUnavailable", "open_backend"]
