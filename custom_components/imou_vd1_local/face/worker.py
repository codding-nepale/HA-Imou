"""The face engine's own process, confined before numpy arrives.

OpenBLAS takes every core it finds, and it reads how many it may have when
numpy is imported, never again. So this module imports nothing but the
standard library at its top, and ``main`` confines the process before it
imports anything else. An import added above that call would undo all of it
without any behaviour saying so.

It is run as a script, not through the integration's package, which would
load Home Assistant into this process.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[1]

THREAD_CAPS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")


def confine() -> dict[str, str]:
    """Holds this process to one BLAS thread and one core.

    Returns what was set. Where the pin could not be made, ``affinity`` says
    why instead: the thread caps still stand, and the worker can still run.
    """
    done = {}
    for name in THREAD_CAPS:
        os.environ[name] = done[name] = "1"
    try:
        # One of the cores this process is allowed: a container's set need
        # not include core 0.
        core = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {core})
    except (AttributeError, OSError) as error:
        done["affinity"] = f"not pinned: {error}"
    else:
        done["affinity"] = str(core)
    return done


def main(argv: list[str]) -> int:
    """Confines the process, then brings in the engine."""
    confine()

    # Appended, never put in front: the component's select.py is Home
    # Assistant's select platform, and in front it would be what asyncio gets
    # for the standard library's select.
    sys.path.append(str(COMPONENT))
    import vision

    if not Path(vision.__file__ or "/").resolve().is_relative_to(COMPONENT):
        raise ImportError(
            f"vision was imported from {vision.__file__}, not from {COMPONENT}"
        )
    from vision.engine import Engine  # noqa: F401

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
