"""Frames for the face engine, decoded only while somebody is looking.

The live path repackages the peephole's H.265 and decodes nothing, so pictures
cost a decoder of their own, about 0.17 of a core for as long as it is open. It
is therefore transient: a short-lived ffmpeg reads the MPEG-TS the pipeline
already fans out, for the seconds a run needs, and is killed.

It is one more subscriber of that stream and nothing else. It reads only as
fast as its ffmpeg takes the bytes, so a slow one falls behind in its own
bounded queue, which drops the oldest: the broadcast never waits for it.

Importing this brings in numpy, so whoever does should wait until the feature
is wanted.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..const import (
    FACE_MAX_BYTES,
    FACE_MAX_FRAMES,
    FACE_TAP_SLACK,
    FACE_TAP_START_TIMEOUT,
    FACE_TAP_WIDTH,
    PROBE_ANALYZEDURATION,
    PROBE_SIZE,
)

if TYPE_CHECKING:
    from ..local_stream import VD1Stream

_LOGGER = logging.getLogger(__name__)

# The frames come out blue first, which is what the whole of ``vision`` takes:
# a model that wants them the other way round swaps them itself, as its
# bundle's ``color_order`` says.
#
# ``showinfo`` says on stderr when each frame was taken and how large it is,
# just before the frame is written. ``passthrough`` keeps the two in step:
# left alone, ffmpeg repeats and drops frames to make the rate even.
#
# Two decoding threads. Left to itself ffmpeg takes one a core and holds back a
# frame for each: on sixteen cores that added 1.3 to 1.7 s to a take.
_COMMAND = (
    "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info",
    "-analyzeduration", PROBE_ANALYZEDURATION, "-probesize", PROBE_SIZE,
    "-threads", "2", "-f", "mpegts", "-i", "pipe:0", "-an",
    "-vf", f"scale={FACE_TAP_WIDTH}:-2,settb=AVTB,showinfo=checksum=0",
    "-fps_mode", "passthrough",
    "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
)
# From the start of the line: ffmpeg also prints what a stream says of itself,
# indented, and that must not be able to pass for a frame.
_NUMBERED = re.compile(rb"^\[Parsed_showinfo_\d+ @ [^\]]+\] n: *\d+ ")
# What follows that, for a line that describes a frame.
_FRAME = re.compile(rb"pts: *(-?\d+|NOPTS) .* s:(\d+)x(\d+) ")
# The time base ``settb=AVTB`` gives, in ticks a second.
_TICKS = 1_000_000
_LOG_TAIL = 5  # lines of ffmpeg's own, shown only when a take falls short
_LOG_LINE = 200  # characters of each
# How long an ffmpeg that closed its output is given to say how it ended.
_LAST_WORDS = 1.0
# How long a take waits for its subscription to give its place back.
_PARTING = 1.0
# How long a live view waits for the next frame before giving up on the
# stream. A peephole sends about twelve a second; several seconds of
# nothing is a pipeline that has stopped, not a slow one.
_BETWEEN = 8.0
# What ``_listen`` says of a frame line it cannot read.
_UNREADABLE = ()


class Tap:
    """Takes short runs of frames off the live stream."""

    def __init__(
        self,
        stream: VD1Stream,
        *,
        command: Sequence[str] = _COMMAND,
        start_timeout: float = FACE_TAP_START_TIMEOUT,
        slack: float = FACE_TAP_SLACK,
    ) -> None:
        self._stream = stream
        self._command = tuple(command)
        self._start_timeout = start_timeout
        self._slack = slack
        # Subscriptions still running: see ``_let_go``.
        self._leaving: set[asyncio.Task] = set()

    async def take(self, seconds: float) -> tuple[list[np.ndarray], list[float]]:
        """``seconds`` of pictures, and when each one was taken.

        **The call can last far longer than ``seconds``**, which is a span of
        the stream's time: the wake-up, the wait for a keyframe and ffmpeg's
        own delay come on top, and the times returned show none of it. The
        debug log says what each take really cost.

        The frames are ``(height, FACE_TAP_WIDTH, 3)`` ``uint8`` arrays, blue
        first. Each owns bytes nothing else will ever write to, and is
        read-only: they may be handed to ``Worker.ask``, which reads them as
        it sends them.

        The times are the stream's own, in seconds from the first frame, and
        not when the frames were read here: ffmpeg gives them out in bursts.
        ``seconds`` is measured on them. They are passed on as they came, so
        they can repeat, jump or go back where the pipeline reconnected.

        This wakes the peephole if it is asleep, and holds it while it takes.
        A take that falls short gives back what arrived and logs why. One
        that got nothing because the stream would not open raises what the
        stream raised.
        """
        loop = asyncio.get_running_loop()
        began = loop.time()
        process = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        frames: list[np.ndarray] = []
        times: list[float] = []
        tail: deque[str] = deque(maxlen=_LOG_TAIL)
        said: asyncio.Queue[tuple | None] = asyncio.Queue()
        over = asyncio.Event()
        feeder = listener = None
        short = None
        try:
            listener = asyncio.create_task(self._listen(process, said, tail))
            feeder = asyncio.create_task(
                self._feed(
                    self._stream.subscribe(keepalive=True),
                    process.stdin,
                    over,
                )
            )
            short = await self._collect(
                process, said, seconds, began, frames, times
            )
            if short is None:
                return frames, times
            # What ended it: the source's own end, or ffmpeg's.
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(_LAST_WORDS):
                    await process.wait()
            if short == "" and feeder.done():
                if (error := feeder.exception()) is not None:
                    if not frames:
                        raise error
                    short = f"the stream failed: {error}"
                elif feeder.result():
                    short = "the stream ended"
            if not short:
                short = f"ffmpeg stopped with exit code {process.returncode}"
            _LOGGER.warning(
                "VD1: only %d frames for the face engine, %s%s",
                len(frames),
                short,
                ("; ffmpeg said:\n" + "\n".join(tail)) if tail else "",
            )
            return frames, times
        finally:
            # First, and without waiting on anything, so that no cancellation
            # can come between this take and the end of its decoder.
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            _LOGGER.debug(
                "VD1: the tap took %d frames in %.1f s",
                len(frames),
                loop.time() - began,
            )
            await self._let_go(process, feeder, listener, over)

    async def live(self):
        """Frames off the stream, one at a time, for as long as they are read.

        **Not ``take``, and the difference is deliberate.** A take is
        bounded by what a *verdict* may hold -- ``FACE_MAX_FRAMES`` of
        them and ``FACE_MAX_BYTES`` of bytes -- because every frame of it
        is sent to the worker and kept until the run is judged. A view
        holds one frame at a time and shows it, so those bounds would end
        it after twelve seconds for no reason at all.

        Everything else is the same: the same command, the same
        subscription, the same clock. A view that disagreed with the door
        about what it sees would be worth nothing.

        Each frame comes with the stream's own time for it, in seconds
        from the first. The generator ends when the stream does, when
        ffmpeg stops, or when nothing has arrived for ``_BETWEEN``.
        """
        loop = asyncio.get_running_loop()
        process = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        tail: deque[str] = deque(maxlen=_LOG_TAIL)
        said: asyncio.Queue[tuple | None] = asyncio.Queue()
        over = asyncio.Event()
        feeder = listener = None
        first = None
        began = loop.time()
        try:
            listener = asyncio.create_task(self._listen(process, said, tail))
            feeder = asyncio.create_task(
                self._feed(
                    self._stream.subscribe(keepalive=True), process.stdin, over
                )
            )
            while True:
                waiting = self._start_timeout if first is None else _BETWEEN
                try:
                    info = await asyncio.wait_for(said.get(), waiting)
                except TimeoutError:
                    _LOGGER.debug(
                        "VD1: the live tap gave up after %.1f s", loop.time() - began
                    )
                    return
                if info is None or info == _UNREADABLE:
                    return
                pts, width, height = info
                size = width * height * 3
                # **A run is unbounded here; one frame is not.** The size
                # comes off ffmpeg's own output, and a stream claiming an
                # extreme shape -- 640 by six million, which `scale=640:-2`
                # will happily produce -- would be one allocation of
                # gigabytes. The bounded reader beside this checks the same
                # thing before reading; dropping the caps that bound a
                # *verdict* was never a reason to drop this one.
                if size > FACE_MAX_BYTES:
                    _LOGGER.warning(
                        "VD1: the live tap refused a %dx%d frame", width, height
                    )
                    return
                try:
                    data = await process.stdout.readexactly(size)
                except asyncio.IncompleteReadError:
                    return  # half a frame is no frame
                if pts is None:
                    continue  # a frame here has a time or is none
                if first is None:
                    first = pts
                    _LOGGER.debug(
                        "VD1: the live tap's first frame after %.1f s",
                        loop.time() - began,
                    )
                frame = np.frombuffer(data, np.uint8).reshape(height, width, 3)
                frame.flags.writeable = False
                yield frame, (pts - first) / _TICKS
        finally:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            await self._let_go(process, feeder, listener, over)

    async def close(self) -> None:
        """Ends the subscriptions still waiting to leave.

        **Only for a stream about to be shut down.** It cancels the
        subscriptions still on their way out, and cancelling a subscriber is
        what used to strand its queue on the stream's viewer list. That hole
        is closed on the stream's side now -- see ``VD1Stream._let_go`` --
        but the ordering still belongs to a shutdown: nothing else should be
        cancelling a reader that is already leaving.
        """
        leaving = list(self._leaving)
        for task in leaving:
            task.cancel()
        if leaving:
            await asyncio.wait(leaving, timeout=_PARTING)

    async def _collect(
        self,
        process: asyncio.subprocess.Process,
        said: asyncio.Queue,
        seconds: float,
        began: float,
        frames: list[np.ndarray],
        times: list[float],
    ) -> str | None:
        """Fills ``frames`` and ``times``. ``None`` once there is enough.

        Otherwise what cut the run short, empty where ffmpeg closed its side
        and the caller has to find out why.
        """
        loop = asyncio.get_running_loop()
        first = total = untimed = 0
        try:
            async with asyncio.timeout(self._start_timeout) as limit:
                while (info := await said.get()) is not None:
                    if info == _UNREADABLE:
                        # Its bytes are in the pipe: read on, and each frame
                        # after it would be given the time of the next.
                        return "a frame's description could not be read"
                    pts, width, height = info
                    size = width * height * 3
                    if total + size > FACE_MAX_BYTES:
                        return None
                    try:
                        data = await process.stdout.readexactly(size)
                    except asyncio.IncompleteReadError:
                        return ""  # half a frame is no frame
                    if pts is None:
                        # Read, so that the next line meets its own bytes,
                        # and left out: a frame here has a time or is none.
                        untimed += 1
                        _LOGGER.warning(
                            "VD1: the tap dropped %d without a time", untimed
                        )
                        continue
                    if not frames:
                        _LOGGER.debug(
                            "VD1: the tap's first frame after %.1f s",
                            loop.time() - began,
                        )
                        first = pts
                        limit.reschedule(loop.time() + seconds + self._slack)
                    total += size
                    # Over bytes of its own, which cannot be written to.
                    frames.append(
                        np.frombuffer(data, np.uint8).reshape(height, width, 3)
                    )
                    times.append((pts - first) / _TICKS)
                    if times[-1] >= seconds or len(frames) >= FACE_MAX_FRAMES:
                        return None
        except TimeoutError:
            if not frames:
                return f"no picture came in time ({self._start_timeout:g} s)"
            return f"the {seconds:g} s asked for did not come in time"
        return ""

    @staticmethod
    async def _listen(
        process: asyncio.subprocess.Process,
        said: asyncio.Queue,
        tail: deque[str],
    ) -> None:
        """Reads ffmpeg's stderr to its end, so that it is never held up."""
        try:
            async for line in process.stderr:
                if numbered := _NUMBERED.match(line):
                    if found := _FRAME.match(line, numbered.end()):
                        pts, width, height = found.groups()
                        said.put_nowait((
                            None if pts == b"NOPTS" else int(pts),
                            int(width),
                            int(height),
                        ))
                    else:
                        said.put_nowait(_UNREADABLE)
                elif b"Parsed_showinfo" not in line:
                    text = line[:_LOG_LINE].decode("utf-8", "replace")
                    tail.append(text.rstrip())
        finally:
            said.put_nowait(None)

    @staticmethod
    async def _feed(
        chunks: AsyncGenerator[bytes, None],
        stdin: asyncio.StreamWriter,
        over: asyncio.Event,
    ) -> bool:
        """The stream into ffmpeg, at ffmpeg's pace. True if the stream ended.

        Whatever this has not read waits in the subscriber's own queue, and is
        dropped there when the queue is full.
        """
        try:
            if over.is_set():
                return False  # given up on before it began: wake nothing
            async with contextlib.aclosing(chunks):
                async for chunk in chunks:
                    if over.is_set():
                        return False
                    try:
                        stdin.write(chunk)
                        await stdin.drain()
                    except OSError:
                        return False  # ffmpeg has gone
            return True
        finally:
            stdin.close()

    async def _let_go(
        self,
        process: asyncio.subprocess.Process,
        feeder: asyncio.Task | None,
        listener: asyncio.Task | None,
        over: asyncio.Event,
    ) -> None:
        """Gives back the subscription and reaps the decoder.

        **The feeder is never cancelled.** That rule was written when
        cancelling a subscriber stranded it: ``subscribe`` caught only
        ``Exception`` around the start, and its clean-up waited for a lock
        it could be cancelled on. Both are fixed in ``local_stream`` now, so
        a cancellation here would be survivable -- but it is still not what
        this wants. Being told the take is over lets the subscription leave
        by its own door, at the next chunk or when the stream ends, which
        with a live stream is at once.
        """
        over.set()
        if feeder is not None:
            self._leaving.add(feeder)
            feeder.add_done_callback(self._left)
        if listener is not None:
            listener.cancel()
            await asyncio.wait([listener])
            if not listener.cancelled():
                listener.exception()  # seen, whether or not it mattered
        process.stdin.close()
        # Read to the end: a process is not reaped while a pipe holds unread
        # output.
        await process.communicate()
        if feeder is not None:
            # So that a take usually returns with its place given back.
            # ``wait`` does not cancel what it stops waiting for.
            await asyncio.wait([feeder], timeout=_PARTING)

    def _left(self, task: asyncio.Task) -> None:
        self._leaving.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            _LOGGER.debug("VD1: the tap's subscription failed: %s", error)
