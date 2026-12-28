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

import math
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
    from vision.engine import ONNX_FILE, Engine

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

    import numpy as np

    from vision.alive import Liveness
    from vision.motion import WIDEST_STEP, turn_of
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

    def same_picture(one, other) -> bool:
        """Whether two frames are the very same picture, pixel for pixel."""
        return bool(np.array_equal(one, other))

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
    # Said in the greeting, before a single model is opened, because the
    # other side has to know what it has attached itself to before any
    # visitor has been judged -- the whole point of the add-on being that
    # this word is "onnxruntime" inside it and cannot be outside it.
    confinement["engine"] = _expects(Path(models) / DETECTOR / ONNX_FILE)
    engine = SimpleNamespace(
        Take=Take,
        Thresholds=Thresholds,
        judge=judge,
        Detector=Detector,
        open_namer=open_namer,
        similarity=similarity,
        same_picture=same_picture,
        turn_of=turn_of,
        landmark_step=WIDEST_STEP,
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
                if kind not in (protocol.VERDICT, protocol.SCORES,
                                protocol.BOXES):
                    raise ValueError(f"no such request as {kind!r:.40}")
                if models is None:
                    models = open_models()
                if kind == protocol.BOXES:
                    boxes, vectors = watch(engine, models, header, frames)
                    await send(
                        {"id": number, "boxes": boxes, "vectors": vectors}
                    )
                elif kind == protocol.SCORES:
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
                            # Which of the two engines really ran the
                            # models. This worker is the same file under
                            # Home Assistant and inside the add-on, and
                            # the only difference between the two is
                            # whether onnxruntime could be imported --
                            # which is 19.9x on the detector and so is
                            # not a detail of how the answer was reached
                            # but part of what the answer is worth.
                            "engine": _engine_of(models),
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


def _expects(onnx: Path) -> str:
    """Which engine this worker expects to judge with, nothing yet opened.

    **Both of the things ``Engine.open`` consults, and neither of them
    loaded**: whether onnxruntime can be imported in this process at all,
    and whether the detector's bundle still has its original
    ``model.onnx`` beside it. A spec lookup and a stat, so it costs
    nothing to say in a greeting sent before the first request.

    It is an expectation and says so. A session can still fail to build
    from a model that is there -- a native library that will not load, a
    file half downloaded -- and ``Engine.backend`` is the only thing that
    knows. **What actually ran rides on every verdict**; this is what the
    worker set out to run.
    """
    import importlib.util

    try:
        if importlib.util.find_spec("onnxruntime") is None:
            return "numpy"
    # A spec lookup reads the filesystem and runs other people's import
    # hooks: whatever it raises, numpy is the answer and the worker lives.
    except Exception:  # noqa: BLE001
        return "numpy"
    return "onnxruntime" if onnx.is_file() else "numpy"


def _most_vectors(models) -> int:
    """How many frames a name may be read off, which is a question of cost.

    SFace is **427 ms a face** on one core under numpy and about a
    fifteenth of that under the add-on. Five reads are a tenth of a
    second there and two seconds here, on a run already at 1.2 times real
    time -- so the fast engine pays for the handful, and the slow one
    pays for the pair ``_one_identity`` was going to compute anyway.

    An engine nobody could name is the slow one: guessing the other way
    would make a doorbell two seconds later on exactly the machines that
    can least afford it.
    """
    return MOST_VECTORS if _engine_of(models) == "onnxruntime" else 2


def _engine_of(models) -> str | None:
    """Which engine the models were opened on, in its own word for it.

    Taken from the detector's bundle rather than written down here: it is
    ``Engine.open`` that decides, by whether onnxruntime imported and a
    ``model.onnx`` sat beside the bundle, and a second opinion about that
    would be a guess. ``None`` where there is nothing to ask -- a worker
    handed models by something other than ``open_models`` -- because a
    name nobody checked is worse evidence than no name.
    """
    found = models[2] if len(models) > 2 else None
    backend = getattr(found, "backend", None)
    return backend if isinstance(backend, str) else None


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


#: How many full-height columns the frame is looked at in, besides the
#: whole of it, and how much of a column the next one repeats.
#:
#: **Columns, not squares.** The detector letterboxes a 16:9 frame into a
#: square input by its *width*, so how much a tile enlarges a face is set
#: by the tile's width alone: two full-height columns give 1.8x for two
#: looks, where a 2x2 grid gives 1.80x for four. Measured on the owner's
#: own approach, at this door's threshold: the whole frame alone finds a
#: face in 22 frames of 92, with two columns **38**, with a 2x2 grid 33,
#: with 3x2 38 and with 3x3 36. It is flat past two columns.
#:
#: What this buys is **distance**: the face is first found 4.4 s into the
#: walk instead of 8.8, at 9 px across instead of 27 -- somebody about
#: three times further down the corridor. A third of the frames gained
#: are a face turned rather than a face far, the nose up to 2.35 eye
#: widths off centre.
#:
#: What it costs is three detections a frame instead of one: 0.78 s
#: against 0.26 on the numpy Home Assistant runs. **That is why it lives
#: here and not in the verdict**, which is already at 1.2 times real
#: time and would go to 3.6.
#:
#: And it does nothing at an input of 320: tiled or not, the far face is
#: not found before 8.8 s. A door set to 320 should be set to 640 first.
LOOK_IN = 2
REPEATED = 0.2


def _columns(frame, wide: int):
    """The whole frame, then each column of it, with its left edge.

    The whole frame first, because every sighting it has survives in
    every arrangement and a tile has never found something it missed
    without the whole also being asked.
    """
    yield frame, 0
    if wide < 2 * MOST_FACES or LOOK_IN < 2:
        return
    across = int(round(wide / (LOOK_IN - REPEATED)))
    if across >= wide:
        return
    for at in range(LOOK_IN):
        left = int(round(at * (wide - across) / (LOOK_IN - 1)))
        yield frame[:, left : left + across], left


def _merged(found: list, keep: int) -> list:
    """One box a face, the surest kept, in the order they were found.

    Two columns that overlap see the same face twice, and the whole
    frame sees it a third time. Overlap enough and they are the same
    sighting: the better score stands and the rest are dropped.
    """
    kept: list = []
    for box in sorted(found, key=lambda one: -one[4]):
        if any(_over(box, one) > 0.4 for one in kept):
            continue
        kept.append(box)
        if len(kept) >= keep:
            break
    return kept


def _over(one, other) -> float:
    """How much two boxes share, over what they cover together."""
    left = max(one[0], other[0])
    top = max(one[1], other[1])
    right = min(one[0] + one[2], other[0] + other[2])
    bottom = min(one[1] + one[3], other[1] + other[3])
    if right <= left or bottom <= top:
        return 0.0
    both = (right - left) * (bottom - top)
    whole = one[2] * one[3] + other[2] * other[3] - both
    return both / whole if whole > 0 else 0.0


def watch(engine, models, header: dict, frames: list) -> tuple[list, list]:
    """Every face of every frame: boxed, weighed for life, and vectored.

    **The one-face rule does not apply here and must not.** A verdict is
    about one face: whose pulse, whose stirring, whose name? A *drawing*
    is about what the detector saw, and at this door what it usually sees
    is two or three people on a landing. Refusing to describe them was
    how a page meant to show the engine's work came to show nothing at
    all.

    At the door's own threshold and size, because a drawing made with
    other bars than the door uses is a picture of a different machine.

    **What each face costs, and why it is paid now.** A box alone is the
    detector. A name needs SFace and a "fake" needs the spoof model, and
    on numpy those are 89 ms and 31 ms a face -- which is why this used to
    send boxes and nothing else, and the drawing wrote the detector's own
    confidence beside each. Under the add-on they are about 4 ms and 2 ms,
    so at two faces a look goes from 40 ms to 60 ms and the page can say
    who somebody is instead of how sure the detector was. A door without
    the add-on pays the old price and refreshes its boxes about half as
    often; it still draws every face, and the loop already rests as long
    as its last look took.

    **Nobody is named here.** The vector comes back and the integration
    compares it, because who lives in this house is not the worker's
    business and the worker has never been told. A face whose vector or
    whose liveness could not be had comes back with ``-1`` for life and
    no vector at all: *unknown* is an answer, and it is not the same
    answer as *fake*.
    """
    detector = _measured(engine, models, header)
    _detector, liveness, _found = models
    # Opened the first time there is a face to name, and not before: a
    # live view on an empty doorstep must not be what loads SFace.
    namer = None
    out, vectors = [], []
    for frame in frames:
        wide = frame.shape[1]
        found = []
        for part, left in _columns(frame, wide):
            for one in detector.faces(part):
                found.append([
                    float(one.box[0]) + left, float(one.box[1]),
                    float(one.box[2]), float(one.box[3]),
                    float(min(max(one.score, 0.0), 1.0)),
                    part,
                    one,
                ])
        boxes, mine = [], []
        kept = _merged(found, MOST_FACES)
        if kept and namer is None:
            namer = engine.open_namer()
        for row in kept:
            part, face = row[5], row[6]
            boxes.append([
                *row[:5],
                _alive(liveness, part, face),
                # Free: the five points are already in hand, and three
                # subtractions is nothing beside the models above.
                round(engine.turn_of(face.landmarks), 1),
            ])
            mine.append(_vector_of(namer, part, face))
        out.append(boxes)
        vectors.append(mine)
    return out, vectors


def _alive(liveness, part, face) -> float:
    """How live one face looks by itself, or ``-1`` if it could not be said.

    The single-frame model only: the temporal layer needs a run of frames
    of one person, and this is a drawing over whatever is on screen now.
    So this is the weaker of the two judgements this engine makes, and the
    page has to say so rather than let somebody read a live-looking box as
    a verdict.
    """
    try:
        return float(min(max(liveness.score(part, face), 0.0), 1.0))
    except Exception as error:  # noqa: BLE001
        print(f"face worker: a face was not weighed: {error}", file=sys.stderr)
        return -1.0


def _vector_of(namer, part, face) -> list:
    """One face as a vector, or an empty list if it could not be had."""
    try:
        return [float(one) for one in namer.vector(part, face)]
    except Exception as error:  # noqa: BLE001
        print(f"face worker: a face gave no vector: {error}", file=sys.stderr)
        return []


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

#: How far a face may jump between two consecutive frames -- across, or
#: in size -- as a share of its own size, before the run is called two
#: faces rather than one.
#:
#: Measured, not chosen: over a real arrival at a real door the centre
#: moved a median of 0.035 and at worst 0.31, and the size changed a
#: median of 0.022 and at worst 0.29. This is 0.5, which that arrival
#: never approaches, and which a face put in another's place would have
#: to be remarkably well aimed to stay under.
FURTHEST_JUMP = 0.5

#: How live the one frame a name is read from has to look on its own.
#: The single-frame model's own bar, from the provisional set, and it
#: costs 30 ms where another vector costs 427 -- which is why this check
#: is here and a check on every frame is not.
LIVE_ENOUGH = 0.70

#: How much the frame a name is taken from must resemble the one beside
#: it. Measured over a real arrival, neighbouring frames agree to a
#: median of 0.851 and at worst 0.266; a different person's face scores
#: near nothing. Only the neighbour is checked, and only one, because
#: this model costs 427 ms a face on one core -- four times the detector
#: -- so a run of forty would cost nine seconds a doorbell.
BESIDE_ITSELF = 0.15

#: How many frames' worth of silence is still one face. A detector
#: blinking once on a hard frame is ordinary; a hole long enough to
#: exchange a face in is not, and a hole is somewhere a face can be
#: swapped without ever appearing to move.
HOLE_FRAMES = 3

#: How many frames a name may be read off and averaged into one, where
#: the engine is fast enough to pay for them.
#:
#: **Why more than one at all.** Measured at a real door on 28 December
#: 2026: somebody enrolled from a sharp 1037 px photograph scored
#: **0.4116** off the single frame that showed the face largest --
#: between a doubt of 0.36 and a certainty of 0.51, so the answer was
#: nobody. That same door's calibration had measured the same person at
#: 0.432 to 0.718 over seventy comparisons. One frame is not a bad
#: measurement; it is one sample of a quantity that moves, and it lands
#: in the band of doubt about as often as it lands above it.
MOST_VECTORS = 5

#: How many frames may be *considered* for each read that may be paid
#: for. Considering one costs a spoof score -- 30 ms on one core against
#: the 427 a recognition costs, a fifteenth -- so this is the cheap
#: budget beside the dear one, and it is what stops a run where
#: everything is refused from walking its whole stretch. At five reads
#: that is ten frames looked at, a third of a second on numpy and twenty
#: milliseconds under the add-on.
LOOKED_AT = 2

#: How well a read must agree with the one the box describes to be
#: scored at all. **Not** the bar that decides two frames hold the same
#: person -- that is ``BESIDE_ITSELF``, measured at 0.15, and it stays
#: where it is.
#:
#: This is the published same-person cosine for this very model, 0.363,
#: the figure the naming calibration is anchored on. A read below it is
#: not a refusal of the run: it is a frame that is not plainly the face
#: in the box, and a name must not be arrived at from one of those.
SAME_READ = 0.363

#: **The reads are sent, not fused.** The door's two naming bars were
#: measured frame by frame -- one read of a face against one enrolled
#: photograph -- so a verdict that compared something else against them
#: would be reading a measurement on a scale it was never taken on.
#: Several reads travel, Home Assistant scores each the way it always
#: has, and takes the middle answer. The median of several draws from
#: the measured distribution sits where that distribution sits, with
#: less scatter: it cannot climb above what a single read could reach,
#: which is what keeps a stranger out.


def _worth_reading(engine, face) -> float:
    """How good a look at a face one frame is: how wide, and how square.

    **Not how wide alone, which is what this used to be.** The frame
    showing the face largest at a door is the moment somebody is already
    turning to the lock, and a gallery photograph is square to the
    camera -- so the biggest face was often the worst one to put a name
    to. The owner saw it himself: *"ma photo de référence est prise de
    face et dans le clip, le visage retenu, c'est un moment où elle est
    de profil"*.

    The two are weighed by what a turn does to a face: it narrows by the
    cosine of the angle, so a face of a hundred pixels turned thirty
    degrees shows as much of itself as one of eighty-seven held square.
    That is the one rule here, and nothing in it was chosen -- it is the
    same foreshortening ``_facing`` reads a turn from.

    The enrolment gate measures the same thing and refuses past about
    twenty degrees, which is what a gallery holds; this is the door's
    side of that same preference.
    """
    wide = float(max(face.box[2], face.box[3]))
    return wide * math.cos(math.radians(engine.turn_of(face.landmarks)))


def _spread(engine, stretch, most, best) -> list[int]:
    """Which frames to read next, best look of each part of the run first.

    **Not simply the best looks.** Ordered by how good a look each frame
    is, the first handful are consecutive -- they are one moment of the
    run, seen five times. A median over five views of one instant
    measures the detector's noise; a median over five moments of a walk
    up a corridor measures the person. Which is what the bars were
    measured on: this door's own calibration read the same visitor
    between 0.432 and 0.718 across whole clips, and a run judged from
    one instant at the end of the approach gave 0.422.

    So the run is cut into as many parts as there are reads to pay for,
    and each offers its own best look. Then, after them, the rest of the
    run by how good a look it is -- because a part whose best frame the
    spoof model will not vouch for should cost that part and not the
    whole budget.

    The anchor is left out of both: it is already the first read.
    """
    count = len(stretch.faces)
    worth = {at: _worth_reading(engine, stretch.faces[at]) for at in range(count)}
    out: list[int] = []
    for part in range(max(1, most)):
        start = part * count // max(1, most)
        end = max(start + 1, (part + 1) * count // max(1, most))
        if start >= count:
            break
        pick = max(range(start, min(end, count)), key=lambda at: worth[at])
        if pick != best and pick not in out:
            out.append(pick)
    chosen = set(out) | {best}
    return out + [
        at
        for at in sorted(range(count), key=lambda one: -worth[one])
        if at not in chosen
    ]


def _widest_track(engine, whole, settled):
    """The longest run of frames one name may be read across.

    **Liveness and identity do not want the same frames.** The settling
    gate is the pulse's: an exposure still moving fabricates the very
    colour a pulse is read from, and `take` is emphatic that no
    correction may run in front of that layer. SFace reads shape, not
    colour, and the gate costs it dearly.

    Measured at one real door on 28 December 2026: a window of 84
    frames, **31** left after the gate -- and those 31 are the last two
    seconds of an approach, which is the moment somebody is already
    turning to the lock. The widest sample this door ever took of that
    same person ran 0.432 to 0.718; the two-second one gave 0.422,
    under a certainty of 0.51. The frames that would have carried her
    were in the window all along and nothing was allowed to look at
    them.

    **The wider stretch is taken only while it is still one face.** The
    bindings that make a name mean anything -- nobody crowding it, the
    track unbroken in space and unbroken in time -- are the same ones,
    asked of more frames rather than fewer. Where the longer run breaks,
    the settled part stands, which is exactly what this did before.
    """
    if whole is settled or len(whole.faces) <= len(settled.faces):
        return settled
    # **Both clocks, or neither.** A step is missing when the frames
    # repeat or go backwards, and reading the longer run on the shorter
    # run's step would have been trusting a clock that had already said
    # it could not be trusted. Closed rather than open, the same way
    # `_unbroken` is.
    if not whole.step or not settled.step:
        return settled
    # **At the stricter step.** A hole is allowed in frames, not in
    # seconds, so a longer run whose frames are further apart would
    # quietly allow a longer hole -- the very gap a face can be
    # exchanged in.
    step = min(whole.step, settled.step)
    if whole.crowded or not _unbroken(whole.faces, whole.times, step):
        return settled
    return whole


def _seen(engine, models, take, judged, liveness) -> dict:
    """What the engine saw, for the debug camera to draw and for naming.

    **The frame showing the face largest**, which is the one a name has
    the best chance of being read off, and the one the box and the
    landmarks are then taken from as well -- a box describing one frame
    while the name came off another is two answers about two pictures.
    ``at`` says which moment that was, so that whoever draws it can say
    how old it is rather than imply it is now.

    The vector is only computed when exactly one face was there to judge:
    with two, there is no *one* face this run was about, and a name put
    to the wrong one of two is worse than no name.
    """
    # **Only the frames the detector really read.** A carried box was
    # never shown to it, so a second face appearing in one is not counted
    # as a crowd, its five landmarks are the anchor's moved along rather
    # than a measurement, and a name read off it would be a name read off
    # a picture nothing ever looked at. The boxes, the landmarks, the eye
    # spacings and the vector all come from here, and at every frame --
    # which is what this does unless the clock is quick enough to spare
    # it -- this is the whole stretch.
    settled = take.settled_part.detected
    if not settled.frames:
        return {
            "boxes": [], "landmarks": [], "vector": None, "vectors": [],
            "at": None, "spacings": [], "vouched": False,
        }
    # **The name is decided in the judged frames, and only confirmed
    # outside them.** See `_widest_track`. The eye spacings stay where
    # they were: they are the run's own, and a distance measured over
    # another set of frames is another measurement from the one this
    # door was calibrated on.
    stretch = settled
    wider = _widest_track(engine, take.detected, settled)
    # The frame showing the face largest, and **the same one** the vector
    # is taken from: a box drawn over one frame while the name came off
    # another is two answers about two pictures, and whoever looks at it
    # is entitled to assume they belong together.
    at = max(
        range(len(stretch.faces)),
        key=lambda one: _worth_reading(engine, stretch.faces[one]),
    )
    face = stretch.faces[at]
    boxes = [[float(one) for one in face.box]]
    marks = [[[float(x), float(y)] for x, y in face.landmarks]]
    reads, vouched, judged_reads = [], False, 0
    if judged:
        try:
            named = _one_identity(
                engine, stretch, liveness, _most_vectors(models), wider
            )
            if named is not None:
                reads, vouched, judged_reads = named
        except Exception as error:  # noqa: BLE001
            # Not having a name is an answer; refusing the whole run over
            # it would throw away the liveness nobody else can give.
            print(f"face worker: no vector: {error}", file=sys.stderr)
    return {
        "boxes": boxes[:MOST_FACES],
        "landmarks": marks[:MOST_FACES],
        # **The first read, alone, is what a face is kept as.** Offering
        # somebody to be enrolled from this run enrols them from one
        # frame, the way a photograph does, and the gallery is measured
        # frame by frame. The rest of the reads are for scoring.
        "vector": reads[0] if reads else None,
        # Every read of the one face this run was about, the frame that
        # showed it largest first. They are scored one by one against the
        # people enrolled here and the middle answer is taken: the bars
        # were measured frame by frame, so this is the only shape that
        # may be put to them.
        "vectors": reads,
        # How many of those reads the liveness layer judged. They come
        # first; the rest were read outside the judged frames and may
        # lower a score or agree with it, never carry it to certainty.
        "judged": judged_reads,
        # Whether the single frame that vector was read off passed the
        # spoof model on its own account. Sent rather than acted on here:
        # a name nothing vouches for is still the warning that a
        # photograph of somebody who lives here is at the door, and
        # throwing it away left that attack looking like a stranger.
        "vouched": bool(vouched),
        # When, on the run's own clock. It is what lets a clip be read
        # again at its full size for the one frame that matters, instead
        # of enrolling somebody from the narrow copy the engine saw.
        "at": float(stretch.times[at]),
        # How far apart the eyes were in every kept frame. Free -- the
        # landmarks are already computed -- and the whole run is sent
        # because the one number a distance is worth reading from is a
        # median over several.
        "spacings": [round(_apart(one.landmarks), 1) for one in settled.faces],
    }


def _one_identity(engine, stretch, liveness, most: int = 2, wider=None):
    """One identity for the whole run, or none at all.

    **Identity has to be bound to the frames liveness was measured over.**
    Be a living person for the run, hold a photograph of whoever lives
    here up for part of it, and without a binding the two halves of "it
    is them, and they were really there" are about two faces.

    **Bound three ways, and each bar is measured rather than chosen.**

    *The track is unbroken in space.* Over a real arrival, between
    consecutive kept frames the face's centre moved a median of 0.035 of
    its own size and at worst 0.313, and its size changed 0.022 and at
    worst 0.292. The bar is 0.5, which that arrival never approaches.

    *The track is unbroken in time.* A hole between two kept frames is
    somewhere a face can be exchanged without ever moving: holes are
    refused rather than stepped over.

    *And the frame the name is taken from agrees with its neighbour.*
    Only its neighbour, because this model costs **427 ms a face** on one
    core -- four times the detector -- so checking a run of forty frames
    would cost nine seconds a doorbell. Over that same arrival,
    neighbouring frames agree to a median of 0.851 and at worst 0.266, so
    the bar is 0.15: low enough never to turn away somebody blinking or
    turning, and far above the nothing a different person's face scores.

    **What was tried first and does not work:** requiring vectors from
    the start, the middle and the end of a run to agree. Over a real
    arrival they agreed to 0.267 against a bar of 0.80 -- a person walking
    up is far and blurry at one end and turned to the lock at the other,
    and no bar on resemblance across a whole run both admits her and
    excludes a swap.
    """
    if stretch.crowded:
        return None
    faces, times = stretch.faces, stretch.times
    if not _unbroken(faces, times, stretch.step):
        return None
    best = max(range(len(faces)), key=lambda at: _worth_reading(engine, faces[at]))
    # The frame the name comes off has to look live by itself. It costs
    # 30 ms where another vector costs 427, and it closes the gap a
    # single pair leaves: the one frame identity is read from is also a
    # frame the spoof model was willing to vouch for.
    try:
        vouched = liveness.score(stretch.frames[best], faces[best]) >= LIVE_ENOUGH
    except Exception as error:  # noqa: BLE001
        # **A model that could not be run gives no name at all**, which is
        # not what a model that looked and refused gives. One of them has
        # something to say about the face and the other has nothing about
        # anything -- and putting a resident's name on the bus on the
        # strength of a broken model is not a warning, it is noise. It
        # also saves the 427 ms the namer would cost to say it.
        print(f"face worker: the named frame was not scored: {error}",
              file=sys.stderr)
        return None
    beside = _beside(engine, stretch, best)
    if beside is None:
        return None
    namer = engine.open_namer()
    read = {
        best: namer.vector(stretch.frames[best], faces[best]),
        beside: namer.vector(stretch.frames[beside], faces[beside]),
    }
    if engine.similarity(read[best], read[beside]) < BESIDE_ITSELF:
        return None
    # **Where the further reads may come from, and nothing more.** The
    # anchor, its vouch and the swap check are all settled upon above,
    # in the frames the liveness layer itself judged. A frame from
    # outside them may join the scoring only by resembling that anchor,
    # so a photograph held up while the exposure was still moving can
    # enter only if it resembles the living face that was judged -- in
    # which case it is a photograph of whoever is standing there, and it
    # names them and not somebody else.
    looking, anchor = stretch, best
    if wider is not None and wider is not stretch:
        at = _same_moment(wider, stretch.times[best])
        if at is not None:
            looking, anchor = wider, at
            moved = {}
            for which, vector in read.items():
                # Zero is a frame, so `or` would hand the first frame of
                # the run whatever the second read was.
                where = _same_moment(wider, stretch.times[which])
                moved[at if where is None else where] = vector
            read = moved
    reads, judged = _reads(
        engine, namer, liveness, looking, anchor, read, most, vouched,
        inside=frozenset(stretch.times),
    )
    return reads, vouched, judged


def _same_moment(stretch, when) -> int | None:
    """Where in ``stretch`` the frame taken at ``when`` sits, if it does.

    By the run's own clock rather than by counting, because the two
    stretches are the same run read to different lengths and nothing
    says the shorter one is a suffix of the longer.
    """
    for at, moment in enumerate(stretch.times):
        if moment == when:
            return at
    return None


def _reads(
    engine, namer, liveness, stretch, best, read, most, vouched, inside=None
):
    """The run read several times over, not once.

    **The frame that showed the face largest is still the first answer**:
    it is the one the spoof model was asked about, the one the box and
    the landmarks describe, and the one everything downstream falls back
    to. What changes is that it no longer answers alone.

    **Why it should not answer alone.** A cosine off one frame is one
    sample of something that moves with the turn of a head and the
    distance down a corridor. Measured at a real door on 28 December
    2026: **0.4116** off the single largest frame -- between a doubt of
    0.36 and a certainty of 0.51, so the answer was "a stranger" --
    where that same door's own calibration had measured the same person
    at 0.432 to 0.718 over seventy comparisons.

    **Why several reads and not one fused template.** The two bars this
    is weighed against were measured frame by frame: one read of a face
    against one enrolled photograph. Fuse the reads and the number
    handed to those bars is no longer on the scale they were taken on,
    and a calibration somebody measured at their own door would quietly
    stop meaning what it measured. So each read travels as it was taken.

    **Every read is vouched for, not just the first.** The rule this
    layer rests on is that the frame a name is read from is also a frame
    the spoof model was willing to vouch for. Reading four more frames
    while that vouch still covered one would have left four fifths of an
    identity attested by nothing. So each extra frame is scored on its
    own account, and a frame the model will not vouch for is not read at
    all. Where the anchor itself was not vouched for -- a photograph
    held up at the door, which is a warning worth sending -- nothing
    extra is read, and the reply says exactly what it used to say.

    **And every read is tied to the face in the box.** The box, the
    landmarks, the instant and the vouch all describe the anchor frame;
    a name arrived at from frames that are not plainly that same face
    would be two answers about two faces, which is the thing the whole
    binding exists to refuse. So a read must agree with the anchor at
    ``SAME_READ`` -- the published same-person figure for this model --
    and one that does not is dropped from the scoring rather than
    allowed to vote.

    *Dropped, and not treated as a swap.* Over a real arrival
    neighbouring frames of the same person agree to a median of 0.851
    but at worst to 0.266, far and blurry at one end of a walk and
    turned to the lock at the other. Refusing to name a run because one
    of its frames disagreed would turn away the people who live here;
    the geometric bindings above are what refuse a swap, and they have
    already passed before any of this is read.

    **What it costs is reads, and reads are the dear thing**: SFace is
    427 ms a face on one core and about a fifteenth of that under the
    add-on, and the spoof model 30 ms against 2. ``most`` is how many
    the caller is willing to pay for. The vector the swap check already
    computed is reused rather than taken again, so the second read costs
    a spoof score and no recognition at all.
    """
    out = [[float(one) for one in read[best]]]
    # **Which of the reads the liveness layer actually judged.** The
    # first always is: the anchor is chosen there. See the return.
    judged = [True]
    if not vouched:
        return out, 1
    faces, frames = stretch.faces, stretch.frames
    # **The budget counts what is spent, not what is kept.** A run where
    # frame after frame is refused -- by the spoof model, or for not
    # being the face in the box -- would otherwise walk the whole
    # stretch: 150 frames at 427 ms a read is a minute of one core for
    # an answer nobody is waiting for any more. Two reads are already in
    # hand, so ``most`` allows that many more; and a candidate costs a
    # spoof score to consider at all, so only so many are considered.
    taken = 0
    # The read the swap check already paid for comes first: it costs a
    # spoof score and no recognition, which is what makes a second read
    # free on an engine that can afford no more.
    free = [at for at in read if at != best]
    later = [at for at in _spread(engine, stretch, most, best) if at not in read]
    for at in free + later[: most * LOOKED_AT]:
        if len(out) >= most:
            break
        if at == best:
            continue
        try:
            # The spoof model first: 30 ms against the 427 a read costs
            # on one core, and a frame it will not vouch for is a frame
            # nothing is ever going to be read from.
            if liveness.score(frames[at], faces[at]) < LIVE_ENOUGH:
                continue
            vector = read.get(at)
            if vector is None:
                if taken >= max(0, most - 2):
                    break
                vector = namer.vector(frames[at], faces[at])
                taken += 1
            if engine.similarity(read[best], vector) < SAME_READ:
                continue
            out.append([float(one) for one in vector])
            judged.append(inside is None or stretch.times[at] in inside)
        except Exception as error:  # noqa: BLE001
            # One frame that could not be read is not a run that cannot
            # be named: the first read is already in hand.
            print(f"face worker: a frame gave no read: {error}", file=sys.stderr)
    # **The judged reads first, and how many of them there are.**
    #
    # A frame the liveness layer never judged may corroborate a name or
    # lower it, and may never be what carries it to certainty. No cap
    # would do: a median is a *value*, and one unjudged read can be the
    # middle one however few of them there are. So the two kinds travel
    # apart and the far side scores the judged ones on their own for
    # anything it is going to act on.
    #
    # The attack that makes this worth the trouble: somebody who
    # resembles a resident a little -- over the doubt bar, which is all
    # it takes -- holding that resident's photograph up while the
    # exposure is still settling, and being named with certainty for it.
    kept = [one for one, was in zip(out, judged, strict=True) if was]
    return kept + [
        one for one, was in zip(out, judged, strict=True) if not was
    ], len(kept)


def _beside(engine, stretch, best: int):
    """The nearest frame to ``best`` whose **face** is not a copy of it.

    A stream that sends the same picture twice would otherwise be
    compared against itself, which agrees perfectly and proves nothing --
    the check would pass on exactly the runs where it was least able to
    see anything. ``None`` when every face in the stretch is the same
    pixels, because then there is nothing to check against at all.

    **The face and not the frame**, because the face is all the namer is
    ever handed. A repeated picture with a clock burnt into its corner
    differs as a frame and is identical as a face, and that is precisely
    the case this exists to catch.
    """
    here = _face_of(stretch, best)
    # A box that fell entirely outside its frame leaves nothing to
    # compare, and nothing to name from either: the namer would be
    # handed the same emptiness.
    if not here.size:
        return None
    for step in range(1, len(stretch.frames)):
        for at in (best - step, best + step):
            if 0 <= at < len(stretch.frames) and not engine.same_picture(
                here, _face_of(stretch, at)
            ):
                return at
    return None


def _face_of(stretch, at: int):
    """The pixels of the face in frame ``at``: what the namer will read.

    Sliced, not copied, and clipped to the frame: a box reaching past an
    edge is ordinary at a doorstep, where somebody stands half out of
    shot.
    """
    frame = stretch.frames[at]
    left, top, wide, tall = (int(one) for one in stretch.faces[at].box)
    return frame[
        max(0, top) : max(0, top + tall), max(0, left) : max(0, left + wide)
    ]


def _unbroken(faces, times, step) -> bool:
    """Whether one face moved through these frames, rather than two.

    In space and in time both: a face that jumps, changes size at a
    stroke, or disappears for a moment and comes back is not one face as
    far as this is concerned. The time bar is generous -- a few frames'
    worth -- because a detector blinking once on a hard frame is ordinary,
    and a hole long enough to swap a face in is not.
    """
    if not step:
        # A clock that repeats or goes backwards gives no step, and
        # without one there is no telling a blink from a gap long enough
        # to change a face. Closed rather than open: the cost is a name
        # withheld, and the cost of the other way is a name invented.
        return False
    longest = step * HOLE_FRAMES
    for at in range(1, len(faces)):
        before, after = faces[at - 1], faces[at]
        # **Not merely "no longer than".** A gap of nothing is the same
        # picture sent twice and a gap below nothing is a clock that
        # went backwards, and neither is a face the detector followed
        # from one frame to the next. Both used to read as no gap at
        # all, which is the most continuous a track can look.
        gap = times[at] - times[at - 1]
        if not 0.0 < gap <= longest:
            return False
        size = max(before.box[2], before.box[3], after.box[2], after.box[3], 1)
        across = (
            (before.box[0] + before.box[2] / 2 - after.box[0] - after.box[2] / 2) ** 2
            + (before.box[1] + before.box[3] / 2 - after.box[1] - after.box[3] / 2) ** 2
        ) ** 0.5
        grew = abs(
            max(after.box[2], after.box[3]) - max(before.box[2], before.box[3])
        )
        if across / size > FURTHEST_JUMP or grew / size > FURTHEST_JUMP:
            return False
    return True


def _every(times, widest: float) -> int:
    """How often the detector is really asked, from this run's own clock.

    **Carrying the box between detections is what makes an answer arrive
    before the visitor does.** Measured on the numpy Home Assistant
    actually runs, a 6.5 s take at the calibrated size costs 7.79 s every
    frame and **4.92 s** every second frame -- 1.20 times real time
    against 0.76. More cores buy none of that: the same measurement found
    1.01x at two and 1.04x at four, because this is single-threaded work
    and the extra threads are a BLAS spinning.

    **What it costs is that the two measures which read landmarks see
    only the detections**, so this may never thin them past the step they
    refuse at. That is 0.2 s, so the frames must arrive at better than
    ten a second before every second one may be carried. This camera
    gives 12.6 and clears it; busy, it gives 9 and does not, and then the
    detector is asked about every frame as it always was.

    Decided from the clock the frames really came with rather than from a
    number written down here, because the number written down would be
    right until the day the tap slowed.
    """
    if len(times) < 2:
        return 1
    step = (times[-1] - times[0]) / (len(times) - 1)
    if not step > 0:
        return 1
    return 2 if step * 2 <= widest else 1


def answer(engine, models, header: dict, frames: list):
    """The verdict on one request's frames, at the bars it was sent with."""
    detector, liveness, *_ = models
    if len(models) > 2:
        detector = _measured(engine, models, header)
    bars = engine.Thresholds(**header["bars"])
    take = engine.Take.of(
        frames,
        header["times"],
        detector,
        # **The strictest bar any measure is held to**, not the loosest.
        # The stirring is *measured* down to 0.2 s apart, but the verdict
        # only lets it vouch for a living person down to `stir_step`, and
        # thinning the detections past that would silence the one measure
        # that spoke at this door while nothing said so. Speed is a
        # convenience; the verdict is the product.
        every=_every(
            header["times"], min(engine.landmark_step, bars.stir_step)
        ),
    )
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
    return verdict, _seen(engine, models, take, bool(count), liveness)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
