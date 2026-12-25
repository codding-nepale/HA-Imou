"""The face engine's own process, confined before numpy arrives.

OpenBLAS takes every core it finds, and it reads how many it may have when
numpy is imported, never again. So this module imports nothing but the
standard library at its top, and ``main`` confines the process before it
imports anything else. An import added above that call would undo all of it
without any behaviour saying so.

It is run as a script, not through the integration's package, which would
load Home Assistant into this process. ``client.py`` starts it with the path
of a socket to connect to and the directory the models are in. It says what
confinement it got, then answers one request at a time until the other side
hangs up.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[1]

THREAD_CAPS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")

DETECTOR = "yunet"
LIVENESS = ("liveness_v2", "liveness_v1se")
# Frames the single-frame model is asked about, spread over the run. The
# median of them is what is weighed: one odd frame neither vetoes a visitor
# nor vouches for a picture.
SINGLE_FRAMES = 5
# The longest the kernel is asked to leave one request running.
LONGEST_BUDGET = 3600


def confine() -> dict[str, str]:
    """Holds this process to one BLAS thread, one core and no core dump.

    Returns what was set. Where the pin or the limit could not be made,
    ``affinity`` or ``core_dumps`` says why instead: the thread caps still
    stand, and the worker can still run.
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
    try:
        import resource

        # A dump of this process would put the doorstep's frames on disk.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, OSError, ValueError) as error:
        done["core_dumps"] = f"not forbidden: {error}"
    else:
        done["core_dumps"] = "off"
    return done


def main(argv: list[str]) -> int:
    """Confines the process, brings in the engine, and serves if asked to."""
    confinement = confine()

    import asyncio
    import importlib.util
    from types import SimpleNamespace

    # Appended, never put in front: the component's select.py is Home
    # Assistant's select platform, and in front it would be what asyncio gets
    # for the standard library's select.
    sys.path.append(str(COMPONENT))
    import vision

    if not Path(vision.__file__ or "/").resolve().is_relative_to(COMPONENT):
        raise ImportError(
            f"vision was imported from {vision.__file__}, not from {COMPONENT}"
        )
    from vision.engine import Engine

    if not argv:
        return 0
    socket_path, models = argv

    # By its path: the package it sits in belongs to Home Assistant's side.
    spec = importlib.util.spec_from_file_location(
        "face_protocol", Path(__file__).with_name("protocol.py")
    )
    protocol = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = protocol
    spec.loader.exec_module(protocol)

    from vision.alive import Liveness
    from vision.detect import Detector
    from vision.take import Take
    from vision.verdict import Thresholds, judge
    from vision.wrapper import size

    def open_models():
        found = Engine.open(Path(models) / DETECTOR)
        return Detector(found, size(found)), Liveness(
            {name: Engine.open(Path(models) / name) for name in LIVENESS}
        )

    _give_way()
    # After giving way: a process that is not dumpable no longer owns its own
    # /proc files, and could not raise its oom score.
    confinement["dumpable"] = _forbid_dumping()
    engine = SimpleNamespace(Take=Take, Thresholds=Thresholds, judge=judge)
    return asyncio.run(
        _serve(protocol, socket_path, confinement, engine, open_models)
    )


def _give_way() -> None:
    """Puts Home Assistant ahead of this process, for the core and for memory."""
    try:
        os.nice(10)
        # First to go when memory runs out, so that Home Assistant is not.
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError as error:
        print(f"face worker: could not give way: {error}", file=sys.stderr)


def _forbid_dumping() -> str:
    """Closes what the core limit leaves open: a core piped to a handler.

    The kernel does not apply that limit to one, and hosts commonly pipe
    theirs. A process that is not dumpable is dumped nowhere at all.
    """
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        # PR_SET_DUMPABLE, to nought.
        if libc.prctl(4, 0, 0, 0, 0) != 0:
            return f"not forbidden: {os.strerror(ctypes.get_errno())}"
    except (ImportError, OSError, AttributeError) as error:
        return f"not forbidden: {error}"
    return "off"


async def _serve(protocol, path, confinement, engine, open_models) -> int:
    """Answers until the other side hangs up: 0 then, 1 for a broken stream."""
    import asyncio
    import signal

    reader, writer = await asyncio.open_unix_connection(path, limit=1 << 20)

    async def send(header: dict) -> None:
        writer.write(protocol.pack(header, []))
        await writer.drain()

    models = None
    try:
        await send({"hello": confinement})
        while True:
            try:
                header, frames = await protocol.unpack(reader)
            except protocol.Closed:
                return 0
            budget = header.get("budget")
            if type(budget) is int:
                # SIGALRM, left alone, kills even inside numpy: the one limit
                # that holds when whoever asked is no longer there to kill.
                signal.alarm(max(1, min(budget, LONGEST_BUDGET)))
            number = header.get("id")
            try:
                if models is None:
                    models = open_models()
                verdict = answer(engine, models, header, frames)
                await send(
                    {"id": number, "verdict": protocol.verdict_to_header(verdict)}
                )
            except MemoryError:
                raise
            # Whatever else went wrong, it is said rather than died of.
            except Exception as error:
                why = f"{type(error).__name__}: {error}"
                await send({"id": number, "refused": why[:500]})
            # Or an idle worker would hold them until the next request.
            del frames
            signal.alarm(0)
    except (protocol.ProtocolError, OSError) as error:
        print(f"face worker: {error}", file=sys.stderr)
        return 1
    finally:
        writer.close()


def answer(engine, models, header: dict, frames: list):
    """The verdict on one request's frames, at the bars it was sent with."""
    detector, liveness = models
    bars = engine.Thresholds(**header["bars"])
    take = engine.Take.of(frames, header["times"], detector)
    # The model is asked about the stretch that will be judged.
    stretch = take.settled_part
    count = len(stretch.frames)
    picked = sorted(
        {at * count // SINGLE_FRAMES for at in range(SINGLE_FRAMES)}
        if count > SINGLE_FRAMES
        else range(count)
    )
    scores = sorted(
        liveness.score(stretch.frames[at], stretch.faces[at]) for at in picked
    )
    # With no face at all the run is refused as thin, whatever this says.
    single = scores[len(scores) // 2] if scores else 0.0
    return engine.judge(take, single, header["light"], bars)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
