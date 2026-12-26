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
# The one that says who. Opened on demand: see `open_namer`.
NAMER = "sface"
LIVENESS = ("liveness_v2", "liveness_v1se")
# Frames the single-frame model is asked about, spread over the run. The
# median of them is what is weighed: one odd frame neither vetoes a visitor
# nor vouches for a picture.
SINGLE_FRAMES = 5
# The longest the kernel is asked to leave one request running.
LONGEST_BUDGET = 3600

# The input sizes this worker will score a calibration at. **An allowlist,
# and the only thing that decides an input shape.** The asking side may name
# a subset of these and nothing else: a size is a number that reaches a
# model's input, and one off the wire is not passed on trust.
SCORE_SIZES = (320, 640)
# Low enough that the sweep afterwards sees everything worth sweeping. The
# calibration's whole point is to find where the bar belongs, so the worker
# must not hold an opinion about it first.
SCORE_FLOOR = 0.05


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
    from vision.embed import Embedder, similarity
    from vision.take import Take
    from vision.verdict import Thresholds, judge
    from vision.wrapper import size

    def open_models():
        found = Engine.open(Path(models) / DETECTOR)
        # The detector's own engine travels with it: a calibration builds
        # another detector over the same bundle, at another input size.
        return (
            Detector(found, size(found)),
            Liveness({name: Engine.open(Path(models) / name) for name in LIVENESS}),
            found,
        )

    def open_namer():
        """SFace, opened the first time somebody asks who, and not before.

        It is the largest of the four -- tens of megabytes of weights --
        and a worker that only ever scored a calibration has no use for
        it. Memory on the machine this runs on is the scarce thing.
        """
        return Embedder(Engine.open(Path(models) / NAMER))

    _give_way()
    # After giving way: a process that is not dumpable no longer owns its own
    # /proc files, and could not raise its oom score.
    confinement["dumpable"] = _forbid_dumping()
    engine = SimpleNamespace(
        Take=Take,
        Thresholds=Thresholds,
        judge=judge,
        Detector=Detector,
        open_namer=open_namer,
        similarity=similarity,
    )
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
                # First, and before any model is opened or any frame is
                # looked at: a request nobody wrote must not fall through
                # to the one that judges.
                # No default: a header with no kind at all is as much a
                # request nobody wrote as one naming a kind that does not
                # exist. Both ends of this socket ship together, so there
                # is no older asker to be kind to.
                kind = header.get("kind")
                if kind not in (protocol.VERDICT, protocol.SCORES):
                    raise ValueError(f"no such request as {kind!r:.40}")
                if models is None:
                    models = open_models()
                if kind == protocol.SCORES:
                    await send(
                        {"id": number, "scores": score(engine, models, header, frames)}
                    )
                else:
                    verdict, seen = answer(engine, models, header, frames)
                    await send(
                        {
                            "id": number,
                            "verdict": protocol.verdict_to_header(verdict),
                            "seen": seen,
                        }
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


def _apart(landmarks) -> float:
    """How far apart the two eyes are, in the pixels of the frame.

    Free: the detector returns five landmarks with every face it finds, so
    this is a subtraction over numbers that already exist. Zero when the
    landmarks are not the five expected -- a figure derived from a shape
    nobody checked is worse than none.
    """
    try:
        (right_x, right_y), (left_x, left_y) = landmarks[0], landmarks[1]
    except (TypeError, IndexError, ValueError):
        return 0.0
    return float(
        ((float(left_x) - float(right_x)) ** 2
         + (float(left_y) - float(right_y)) ** 2) ** 0.5
    )


def score(engine, models, header: dict, frames: list) -> dict:
    """The best detection in each frame, at each input size asked for.

    Detection only: no liveness, no verdict, no identity. What comes back
    is a score and the face's larger side **in the source frame** -- the
    size the recogniser would be handed, not the size the detector saw.

    The sizes are checked against this worker's own list rather than
    believed. A size is a number that reaches a model's input shape, and
    nothing off the wire reaches one here.
    """
    _detector, _liveness, found = models
    asked = header.get("sizes")
    if asked is None:
        asked = list(SCORE_SIZES)
    if (
        not isinstance(asked, list)
        or not asked
        or any(type(one) is not int or one not in SCORE_SIZES for one in asked)
    ):
        raise ValueError(f"not sizes this worker scores: {asked!r:.80}")
    readings = {}
    for side in sorted(set(asked)):
        # Built per request rather than kept: the priors are an arange over
        # a few thousand cells, which is nothing beside a frame of
        # inference, and a worker that outlives a calibration should not go
        # on holding what only the calibration needed.
        detector = engine.Detector(found, (side, side))
        rows = []
        for frame in frames:
            seen = detector.faces(frame, threshold=SCORE_FLOOR)
            if not seen:
                rows.append([0.0, 0.0, 0.0])
                continue
            best = max(seen, key=lambda one: one.score)
            rows.append(
                [
                    round(float(best.score), 4),
                    round(float(max(best.box[2], best.box[3])), 1),
                    # The two eyes, which the detector returned anyway.
                    # Rows 0 and 1 of the landmarks are the right eye and
                    # the left -- the person's own right and left.
                    round(_apart(best.landmarks), 1),
                ]
            )
        readings[str(side)] = rows
    return readings


class _At:
    """A detector held to the threshold a door was measured to need.

    ``Take`` asks ``faces(frame)`` and nothing more -- deliberately, so
    that nothing describing a run has to hold a model. The bar belongs to
    the door rather than to the run, so it is bound here instead of being
    threaded through everything in between.
    """

    def __init__(self, detector, threshold: float) -> None:
        self._detector = detector
        self._threshold = threshold

    def faces(self, frame):
        return self._detector.faces(frame, threshold=self._threshold)


def _measured(engine, models, header: dict):
    """The detector this door was measured to need, or the one it came with.

    A door nobody calibrated sends nothing and gets exactly what it got
    before any of this existed. The measurement is an override, never a
    requirement.

    The size is checked against **the same allowlist the scoring request
    uses**: a size is a number that reaches a model's input shape, and
    which question carried it changes nothing about that.
    """
    detector, _liveness, found = models
    asked = header.get("detect") or {}
    size, threshold = asked.get("size"), asked.get("threshold")
    if size is not None:
        if type(size) is not int or size not in SCORE_SIZES:
            raise ValueError(f"not a size this worker detects at: {size!r:.40}")
        detector = engine.Detector(found, (size, size))
    if threshold is not None:
        if (
            type(threshold) not in (int, float)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError(f"not a threshold: {threshold!r:.40}")
        detector = _At(detector, float(threshold))
    return detector


#: How many faces of one frame are described back. A doorstep holds one
#: or two people; a number here stops a crowd, or a detector having a bad
#: afternoon, from filling a reply header.
MOST_FACES = 6

#: How alike two vectors of one face, taken seconds apart in one run, have
#: to be before they are called one person. Two pictures of the same
#: face a second apart are far closer than two of different people, so
#: this is set where a swap cannot pass rather than where a turn of the
#: head fails.
SAME_FACE = 0.80


def _seen(engine, models, take, judged) -> dict:
    """What the engine saw, for the debug camera to draw and for naming.

    The **last** kept frame, because that is the one closest to now, and
    a box drawn over an older frame would be a box in the wrong place.

    The vector is only computed when exactly one face was there to judge:
    with two, there is no *one* face this run was about, and a name put
    to the wrong one of two is worse than no name.
    """
    stretch = take.settled_part
    if not stretch.frames:
        return {"boxes": [], "landmarks": [], "vector": None}
    face = stretch.faces[-1]
    boxes = [[float(one) for one in face.box]]
    marks = [[[float(x), float(y)] for x, y in face.landmarks]]
    vector = None
    if judged:
        try:
            vector = _one_identity(engine, stretch)
        except Exception as error:  # noqa: BLE001
            # Not having a name is an answer; refusing the whole run over
            # it would throw away the liveness nobody else can give.
            print(f"face worker: no vector: {error}", file=sys.stderr)
    return {
        "boxes": boxes[:MOST_FACES],
        "landmarks": marks[:MOST_FACES],
        "vector": vector,
    }


def _one_identity(engine, stretch):
    """One identity for the whole run, or none at all.

    **Identity has to be measured over the same frames liveness was.**
    Taking the vector off the last frame alone opened a door this layer
    exists to close: be a living person for the run, hold a photograph of
    whoever lives here up for the final frame, and the answer comes back
    "it is them, and they were really there". The two halves of that
    sentence would have been about two different faces.

    So three frames across the settled stretch -- its first, its middle
    and its last -- and they must agree with each other. If they do not,
    the face changed during the run, and the honest answer about who it
    was is none.

    Nothing is said either when any frame of the stretch held more than
    one face. "Whose pulse" is the question the run already refuses on;
    "whose name" is the same question, and a second person in shot is
    exactly how one face is made to answer for another.
    """
    if stretch.crowded:
        return None
    count = len(stretch.frames)
    # The frames liveness was scored on, and both ends of the run besides.
    # Identity has to be checked on the very frames the other half of the
    # sentence was measured over -- a sample that misses them leaves a gap
    # between "they were alive" and "it was them" for a face to be swapped
    # into.
    picked = sorted(
        {0, count - 1}
        | {at * count // SINGLE_FRAMES for at in range(SINGLE_FRAMES)}
    )
    namer = engine.open_namer()
    vectors = [namer.vector(stretch.frames[at], stretch.faces[at]) for at in picked]
    for at in range(1, len(vectors)):
        if engine.similarity(vectors[0], vectors[at]) < SAME_FACE:
            return None
    # The last of them: the one closest to now, among three that agree.
    return [float(one) for one in vectors[-1]]


def answer(engine, models, header: dict, frames: list):
    """The verdict on one request's frames, at the bars it was sent with."""
    detector, liveness, *_ = models
    if len(models) > 2:
        detector = _measured(engine, models, header)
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
    verdict = engine.judge(take, single, header["light"], bars)
    return verdict, _seen(engine, models, take, judged=bool(count))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
