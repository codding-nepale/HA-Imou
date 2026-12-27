"""A clip replayed with every face boxed, as fast as it can be drawn.

**Why this exists.** The page used to answer a clip with one still
picture after fifteen seconds of silence, and on a landing with two
people on it the picture was empty -- because the run that produces it
keeps only frames carrying *exactly one* face. That rule belongs to the
verdict: a verdict is about one face, and "whose pulse is this?" has no
answer with three people in shot. It does not belong to a view whose
whole job is to show what the detector saw.

**How it keeps up.** Detection is the expensive thing -- 0.255 s a frame
at 640, 0.059 at 320, measured on the numpy Home Assistant actually
runs -- and a clip arrives at about twelve frames a second. So the two
are not done in step: a task detects, over and over, on **the most
recent frame there is**, while the playback loop draws the last boxes it
produced onto every frame. Nothing is queued and nothing waits: on a
fast machine the boxes are a frame old, on a slow one a third of a
second, and the video plays at its own speed either way.

That is also what the owner's own earlier project did, and what the
advice he quoted says: detect every so often, and carry what was found
between. Here "every so often" is not a number somebody chose; it is
however often the machine manages.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import Any, Sequence

from ..const import FACE_TAP_WIDTH

#: How ffmpeg's ``showinfo`` says when a frame it passed on was taken.
#: **Read, never worked out.** The rate a container declares is not the
#: rate it holds: this camera's clips say twenty a second, ffprobe
#: averages fifteen, and what comes out is about eleven and a half. Only
#: the frames' own clock is true, and it is true frame by frame.
_WHEN = __import__("re").compile(rb"\bpts_time:(-?[0-9]+(?:\.[0-9]+)?)")

_LOGGER = logging.getLogger(__name__)

#: How long the whole replay may take before it is stopped, however much
#: is left. A bound on a fault -- an ffmpeg that will not end, a worker
#: that stopped answering -- and not on the work: a clip is half a minute.
LONGEST = 300.0

#: What a clip is played at when it will not say. This camera's own
#: clips hold about twelve a second.
SUPPOSED = 12.0

#: How long boxes stay on screen after the look that found them. Long
#: enough to bridge the gap between two looks, short enough that
#: somebody who has walked out of shot does not keep a box hanging in
#: the corridor behind them.
#:
#: A look is three detections now -- the whole frame and two columns, so
#: that a face three times further down the corridor is found at all --
#: which is 0.78 s on the numpy Home Assistant runs, and the engine
#: rests as long as it looked. So a box is replaced about every 1.6 s,
#: and held for 1.5 it would blink out between its own refreshes.
HOLD = 2.4

#: The longest a look may be rested for afterwards. The rest itself is
#: as long as the look took, so the engine never takes more than half a
#: core for a view: looked at without pause, detection holds a core
#: solid and the video it is drawing on **skips frames**, which is the
#: one thing a replay must not do. The cap is for a look that hangs.
LONGEST_REST = 1.0

#: How long an in-flight look is given to come back when the replay
#: ends. **Cancelling one kills the worker the door uses**: the client
#: stops the process on any exception out of an exchange, cancellation
#: included, and the next visitor then waits for four models to load.
#: A look is a quarter of a second; this is several.
LET_GO = 2.0

#: The tallest frame this will decode to. A clip is a landing seen
#: through a peephole; anything this shape is not one, and the frame it
#: would make is measured in gigabytes.
TALLEST = 4320

#: What a frame is encoded at for the page. Below about 60 the letters on
#: the labels start to smear, and above about 85 the bytes double for
#: nothing a person can see on a doorstep picture.
QUALITY = 72


class WatchError(Exception):
    """Why a clip could not be replayed, in words to show somebody."""


def command(path: Path, width: int = FACE_TAP_WIDTH) -> tuple[str, ...]:
    """ffmpeg, told to hand the clip over frame by frame as it is.

    ``-fps_mode passthrough`` for the same reason the window read has it:
    a rawvideo output runs at a constant rate and **duplicates frames** to
    reach it where the file's own rate is lower, which this camera's
    clips are. A duplicate is the same picture with a later clock, and
    drawing it twice would show a face that did not move.
    """
    return (
        "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info",
        "-i", str(path), "-an",
        "-fps_mode", "passthrough",
        "-vf", f"scale={int(width)}:-2,showinfo",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    )


async def shape_of(
    path: Path, width: int = FACE_TAP_WIDTH
) -> tuple[int, int, float]:
    """The frame size and the clip's own rate, asked of ffprobe.

    Worked out from the byte count it would not be: five pictures of one
    height are also one picture of five times it, and the wrong answer is
    not an error but a picture of nothing that then gets studied.
    """
    process = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate",
        "-of", "csv=p=0:s=x", str(path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(20.0):
            said, _ = await process.communicate()
    except TimeoutError as error:
        process.kill()
        await process.wait()
        raise WatchError("the clip took too long to read") from error
    try:
        parts = said.decode().strip().split("x")
        wide, tall = int(parts[0]), int(parts[1])
    except (ValueError, IndexError, UnicodeDecodeError) as error:
        raise WatchError("the clip did not say what size it is") from error
    # A rate ffprobe gives as a fraction, and often as 0/0. Played too
    # fast, a replay is a flick-book nobody can read and the detector
    # never gets a second look at anybody.
    rate = SUPPOSED
    try:
        over, under = (float(one) for one in parts[2].split("/"))
        if under > 0 and 0.1 <= over / under <= 240:
            rate = over / under
    except (ValueError, IndexError, ZeroDivisionError):
        pass
    if not (0 < wide <= 8192 and 0 < tall <= 8192):
        raise WatchError(f"the clip says it is {wide}x{tall}")
    # The scale filter keeps the aspect and rounds the height to an even
    # number, which is what `-2` means.
    out = int(width)
    high = max(2, round(tall * out / wide / 2) * 2)
    # The source is bounded above; **the frame this would decode is what
    # costs memory**, and a clip one pixel wide and eight thousand tall
    # would make one of gigabytes out of a width of 640.
    if high > TALLEST:
        raise WatchError(f"the clip would decode to {out}x{high}")
    return out, high, rate


async def _timing(stream, times: asyncio.Queue) -> None:
    """Every ``pts_time`` ffmpeg announces, as it announces it.

    ``showinfo`` logs a frame as it passes the filter, which is before
    the output is written -- so a time is in hand by the time its frame
    is read. It also has to be read at all: a pipe nobody drains fills,
    and then ffmpeg stops.
    """
    while True:
        line = await stream.readline()
        if not line:
            return
        for found in _WHEN.findall(line):
            times.put_nowait(float(found))


async def frames_of(path: Path, width: int = FACE_TAP_WIDTH):
    """Every frame of the clip, in order, with the time it was taken.

    An async generator rather than a list: half a minute of this camera
    is hundreds of megabytes, and the page is shown the first frame long
    before the last one is decoded.

    The time is ``None`` where ffmpeg announced none -- it can run out
    of announcements before it runs out of frames -- and the caller
    falls back to the rate for that one.
    """
    import numpy as np

    wide, tall, _rate = await shape_of(path, width)
    block = wide * tall * 3
    process = await asyncio.create_subprocess_exec(
        *command(path, width),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=block * 2,
    )
    times: asyncio.Queue = asyncio.Queue()
    clock = asyncio.get_running_loop().create_task(
        _timing(process.stderr, times)
    )
    try:
        while True:
            raw = await process.stdout.readexactly(block)
            frame = np.frombuffer(raw, np.uint8).reshape(tall, wide, 3)
            frame.flags.writeable = False
            when = None
            with contextlib.suppress(asyncio.QueueEmpty):
                when = times.get_nowait()
            yield frame, when
    except asyncio.IncompleteReadError:
        return
    finally:
        clock.cancel()
        if process.returncode is None:
            process.kill()
        await process.wait()


class Latest:
    """The most recent frame, and the last boxes found in one.

    Deliberately not a queue. A queue would make the detector work
    through a backlog it can never catch up with, and every box it drew
    would be older than the one before. What is wanted is the opposite:
    the freshest answer available, however few of them there are.
    """

    def __init__(self) -> None:
        self.frame: Any = None
        self.boxes: list = []
        self.at = 0.0
        self.done = False
        self.looks = 0
        self.woken = asyncio.Event()

    def saw(self, frame: Any) -> None:
        self.frame = frame
        self.woken.set()

    def over(self) -> None:
        self.done = True
        self.woken.set()


async def looking(
    worker: Any, state: Latest, detect: dict | None, naming: Any = None
) -> None:
    """Detect on the newest frame there is, over and over, until told to stop.

    **The door comes first.** This shares the one worker a visitor's own
    run uses, and a debug view must never be the reason a doorbell waits:
    where somebody else is already queued for it, this stands aside and
    the drawing simply keeps the boxes it has.
    """
    while not state.done:
        await state.woken.wait()
        state.woken.clear()
        frame = state.frame
        if frame is None or state.done:
            continue
        if getattr(worker, "waiting", 0):
            # Nothing is set again here: the next frame wakes this, and
            # during a replay one is along within a tenth of a second.
            await asyncio.sleep(0.2)
            continue
        started = asyncio.get_running_loop().time()
        try:
            found = await worker.watch([frame], detect)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            # A worker that cannot look leaves the last boxes standing and
            # the clip playing. The page shows what the engine managed; it
            # does not stop being a video because a model fell over.
            _LOGGER.debug("VD1: a frame could not be looked at", exc_info=True)
            await asyncio.sleep(0.5)
            continue
        boxes, vectors = found
        rows = [tuple(row) for row in (boxes[0] if boxes else [])]
        mine = list(vectors[0]) if vectors else []
        if naming is not None:
            try:
                rows = await naming(rows, mine)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                # Nobody named is a drawing of unnamed boxes, which is
                # what this was before anybody could be named at all.
                _LOGGER.debug("VD1: the faces could not be named", exc_info=True)
        state.boxes = rows
        clock = asyncio.get_running_loop()
        state.at = clock.time()
        state.looks += 1
        # **Rest as long as the look took.** Asked without pause, the
        # detector holds a core solid, and the video it is drawing on
        # stutters -- the decode, the drawing, the encoding and Home
        # Assistant itself are all on the same machine. Half a core for
        # a debug view is enough to keep the boxes fresh and leaves the
        # other half to show them.
        await asyncio.sleep(min(max(0.0, clock.time() - started), LONGEST_REST))


def drawn(frame: Any, boxes: Sequence, said: Any = None, scale: float = 1.0):
    """``frame`` with each box drawn and labelled, ready to encode.

    ``said`` turns one box into the lines written beside it, so that the
    same drawing serves a view that knows nobody's name and one that
    knows everybody's.
    """
    import numpy as np

    from ..vision.detect import Face
    from . import overlay

    if not boxes:
        return frame
    marked = []
    for row in boxes:
        # The first five are the drawing; what follows them -- how live
        # the face looked, and whose it is -- belongs to ``said``, which
        # is handed the whole row.
        x, y, wide, tall, score = row[:5]
        face = Face(
            box=(int(x), int(y), int(wide), int(tall)),
            score=float(score),
            landmarks=np.zeros((5, 2), dtype="float32"),
        )
        marked.append((face, [] if said is None else list(said(row))))
    return overlay.draw_each(frame, marked, scale)


def encode(frame: Any) -> bytes:
    """One frame as JPEG. Blue first in, as the whole of ``vision`` counts."""
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(frame[:, :, ::-1]).save(out, "JPEG", quality=QUALITY)
    return out.getvalue()


async def over(
    hass: Any,
    worker: Any,
    path: Path,
    detect: dict | None = None,
    said: Any = None,
    naming: Any = None,
    width: int = FACE_TAP_WIDTH,
):
    """The clip, frame by frame as JPEG, with what was found drawn on it.

    The detector runs in its own task on whatever frame is newest, and
    this loop never waits for it: a frame goes out drawn with the last
    boxes there are. That is what makes a replay play rather than
    stutter, and it is the one honest way to show a machine that cannot
    look at every frame in time.

    Drawing and encoding go to a worker thread. They are numpy and
    libjpeg over a few hundred kilobytes, which is milliseconds -- but
    milliseconds on the event loop, every frame, is a stuttering Home
    Assistant.
    """
    _wide, _tall, rate = await shape_of(path, width)
    state = Latest()
    looker = hass.async_create_background_task(
        looking(worker, state, detect, naming), "imou_vd1_local_face_watch"
    )
    clock = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(LONGEST):
            # **The clock starts at the first frame, not before it.**
            # ffmpeg takes a second or two to open a file and fill a
            # pipe, and a schedule begun before that is already late by
            # the time anything comes out of it -- so the first seconds
            # play at whatever speed the encoder manages while the
            # replay catches up with itself. Measured: a burst at
            # sixty-four frames a second, then normal.
            began, count, first = None, 0, None
            async for frame, when in frames_of(path, width):
                if began is None:
                    began = clock.time()
                state.saw(frame)
                # **Boxes that are too old are no boxes.** Somebody who
                # walked out of shot must not leave one hanging in the
                # corridor behind them.
                fresh = (
                    list(state.boxes)
                    if clock.time() - state.at <= HOLD
                    else []
                )
                yield await hass.async_add_executor_job(
                    _one, frame, fresh, said
                )
                # **Played at the clip's own speed, not at the encoder's.**
                # Without this a half-minute clip goes past in seven
                # seconds -- measured, sixty-four frames a second -- which
                # is unreadable, and leaves the detector time to look at a
                # couple of dozen frames out of five hundred.
                #
                # On **the frames' own clock** where there is one, because
                # no declared rate is true here: these clips say twenty a
                # second, ffprobe averages fifteen, and about eleven and a
                # half come out. The rate is only for a frame ffmpeg
                # announced no time for.
                count += 1
                if when is not None:
                    first = when if first is None else first
                    ahead = began + (when - first) - clock.time()
                else:
                    ahead = began + count / rate - clock.time()
                if ahead > 0:
                    await asyncio.sleep(ahead)
    except TimeoutError as error:
        raise WatchError("the clip took too long to replay") from error
    finally:
        # Told to stop, then **given time to stop by itself**. Cancelling
        # a look in flight raises inside the client's exchange, and the
        # client answers any exception out of an exchange by killing the
        # worker -- the same worker the door uses. A replay that ended by
        # making the next visitor wait for four models to load would be a
        # debug tool breaking the thing it exists to debug.
        state.over()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            async with asyncio.timeout(LET_GO):
                await asyncio.shield(looker)
        looker.cancel()


def _one(frame: Any, boxes: list, said: Any) -> bytes:
    """Draw and encode, off the event loop."""
    return encode(drawn(frame, boxes, said))


#: The least a live view runs for once it has started. *"fais en sorte
#: qu'il tourne pendant 30 s minimum des que motion detected ou alors
#: jusqu'a plus de motion detected"* -- a rule about **stopping**, which
#: is what a battery peephole needs: long enough to see who came, and
#: not a minute of holding the camera awake for an empty landing.
AT_LEAST = 30.0

#: How long after the last motion a live view keeps going. Below this a
#: visitor who stands still -- reading a label, finding their keys --
#: would cut their own view off.
QUIET = 10.0


async def at_the_door(
    hass: Any,
    worker: Any,
    tap: Any,
    last_motion: Any,
    detect: dict | None = None,
    said: Any = None,
    naming: Any = None,
    still_awake: Any = None,
):
    """The live stream, frame by frame as JPEG, with every face boxed.

    The same machinery the replay uses, on the same frames the door's own
    run is judged from. What differs is only when it ends: **at least
    ``AT_LEAST``, and then as long as anything is still moving.**

    ``last_motion`` is asked each frame for when motion was last seen, or
    ``None`` where nothing knows. Nothing known means the view runs its
    minimum and stops, which is the quiet answer on a battery device.

    ``still_awake`` is asked each frame too. Always-on video is the
    owner's condition on the whole feature, and it can be turned off
    while somebody is watching: asked once at the start, this would hold
    a battery peephole awake for five minutes after the switch.
    """
    state = Latest()
    looker = hass.async_create_background_task(
        looking(worker, state, detect, naming), "imou_vd1_local_face_live"
    )
    clock = asyncio.get_running_loop()
    began = clock.time()
    try:
        async with asyncio.timeout(LONGEST):
            # Closed deliberately rather than whenever the garbage
            # collector gets to it: the `finally` inside it is what kills
            # the ffmpeg **and gives back the subscription that holds the
            # peephole awake**. On a battery device that is not a tidiness
            # question.
            async with contextlib.aclosing(tap.live()) as door:
                async for frame, _when in door:
                    state.saw(frame)
                    fresh = (
                        list(state.boxes)
                        if clock.time() - state.at <= HOLD
                        else []
                    )
                    yield await hass.async_add_executor_job(
                        _one, frame, fresh, said
                    )
                    if still_awake is not None and not still_awake():
                        return
                    if _over(clock.time() - began, last_motion()):
                        return
    except TimeoutError:
        return
    finally:
        state.over()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            async with asyncio.timeout(LET_GO):
                await asyncio.shield(looker)
        looker.cancel()


def _over(running: float, since: float | None) -> bool:
    """Whether a live view has run long enough and nothing is moving.

    Never before ``AT_LEAST``, whatever the motion says: a view that
    stopped the moment a sensor cleared would cut off at the very second
    somebody reaches the door, which is the second that matters.
    """
    if running < AT_LEAST:
        return False
    return since is None or since > QUIET
