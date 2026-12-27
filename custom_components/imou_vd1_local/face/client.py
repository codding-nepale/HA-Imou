"""Home Assistant's side of the face worker: its whole life.

The worker is started when there is something to ask, asked one request at a
time, and killed once it has had nothing to do for a while, so that its
memory goes back to the system. It is also killed whenever an exchange with
it does not end well: a process that stalled, answered nonsense or answered
another question is not asked again.

``Worker.ask`` always gives back a ``Verdict``. Whatever stops the question
from being answered is an ``undetermined`` one whose ``why`` names it, marked
``refused`` in its conditions. Only the caller's own cancellation passes
through as itself.

Importing this brings in numpy, so whoever does should wait until the feature
is wanted.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
import signal
import socket
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..const import (
    DOMAIN,
    FACE_ANSWER_BASE,
    FACE_ANSWER_PER_FRAME,
    FACE_IDLE_TIMEOUT,
    FACE_MAX_BYTES,
    FACE_MAX_FRAMES,
    FACE_MAX_REPLY_HEADER,
    FACE_MAX_TEXT,
    FACE_MAX_WAITING,
    FACE_RUN_DIR,
    FACE_SCORE_PER_FRAME,
    FACE_SCORE_SIZES,
    FACE_SOCKET,
    FACE_START_TIMEOUT,
)
from ..vision.verdict import UNDETERMINED, Thresholds, Verdict
from . import protocol
from .calibrate import Reading

_LOGGER = logging.getLogger(__name__)

SCRIPT = Path(__file__).with_name("worker.py")

# All of Home Assistant's environment the worker is given. The rest holds,
# among other things, the Supervisor's token.
_ENVIRONMENT = (
    "PATH",
    "LD_LIBRARY_PATH",
    "PYTHONHOME",
    "PYTHONPATH",
    "LANG",
    "LC_ALL",
    "TZ",
)
# How long a process that hung up is given to say how it ended.
_LAST_WORDS = 1.0


class _Refusal(Exception):
    """Why this question gets no answer from the engine."""


@dataclasses.dataclass(frozen=True)
class Sighting:
    """What one run came back with: the verdict, and what was seen.

    ``boxes`` and ``landmarks`` describe the frame that showed the face
    **largest**, which is the one a name has the best chance of being
    read off, and ``at`` says when in the run that was. All three
    describe the same frame on purpose: a box about one picture and a
    name about another are two answers, and whoever reads them together
    is entitled to assume they belong together. What that costs is that
    the frame may not be the newest one, so anything drawing these says
    how old they are rather than implying they are now.

    ``vector`` is the identity of the one face the run was about, and
    ``None`` when there was not exactly one: a name put to the wrong one
    of two is worse than no name.

    The vector never leaves this process for anywhere but the comparison
    against the people enrolled here. It is not put on the bus, not drawn
    and not logged.
    """

    verdict: Verdict
    boxes: tuple[tuple[float, ...], ...] = ()
    landmarks: tuple[tuple[tuple[float, float], ...], ...] = ()
    vector: tuple[float, ...] | None = None
    #: Whether the one frame ``vector`` was read off passed the spoof
    #: model on its own account. A vector without it is still worth
    #: comparing -- "a picture of maman is at your door" is the warning
    #: an attack gives -- but it is never a certainty.
    vouched: bool = False
    #: When, on the run's own clock, the described frame was taken.
    at: float | None = None
    #: How far apart the eyes were, frame by frame, in the pixels of the
    #: frame. One a kept frame: a distance off a single one wobbles by
    #: 72 % at worst, and a running median over seven by 20 %.
    spacings: tuple[float, ...] = ()


class ScoringFailed(Exception):
    """A calibration got no scores, and this says why in words to show.

    Public, unlike ``_Refusal``: a person is standing at their door waiting
    for this, and the panel has to tell them something true.
    """


class Worker:
    """The one face worker of this Home Assistant. Keep a single one.

    ``close`` ends it for good, and is the owner's to call when the
    integration is unloaded.
    """

    def __init__(
        self,
        hass: Any,
        *,
        models: Path | None = None,
        command: Sequence[str] | None = None,
        idle: float = FACE_IDLE_TIMEOUT,
        start_timeout: float = FACE_START_TIMEOUT,
        answer_base: float = FACE_ANSWER_BASE,
        per_frame: float = FACE_ANSWER_PER_FRAME,
    ) -> None:
        self._models = models or Path(hass.config.path(DOMAIN, "models"))
        self._path = Path(hass.config.path(DOMAIN, FACE_RUN_DIR, FACE_SOCKET))
        # -P keeps the script's own directory off the worker's import path.
        self._command = list(command or (sys.executable, "-P", str(SCRIPT)))
        self._idle = idle
        self._start_timeout = start_timeout
        self._answer_base = answer_base
        self._per_frame = per_frame
        #: What the running worker said it could confine itself to.
        self.confinement: dict[str, str] = {}
        self._turn = asyncio.Lock()
        self._pending = 0
        # **Counted apart from the rest.** A debug replay asks over and
        # over for half a minute, and the queue this worker admits is one
        # deep: counted together, a page watching a clip would refuse the
        # verdict it asked for in the same breath -- and a visitor at the
        # door after it. The door never queues behind a view.
        self._watching = 0
        self._number = 0
        self._closed = False
        self._process: asyncio.subprocess.Process | None = None
        self._connection: protocol.Connection | None = None
        self._streams: tuple[asyncio.StreamReader, asyncio.StreamWriter] | None
        self._streams = None
        self._timer: asyncio.TimerHandle | None = None
        self._reaper: asyncio.Task | None = None

    @property
    def waiting(self) -> int:
        """How many questions are queued for this worker right now.

        Read by the debug replay, which stands aside for them: it shares
        the worker with the door, and a view must never be the reason a
        visitor's own run waits.
        """
        return self._pending

    @property
    def pid(self) -> int | None:
        """The running worker's process, or ``None``."""
        if self._process is None or self._process.returncode is not None:
            return None
        return self._process.pid

    async def ask(
        self,
        frames: Sequence[np.ndarray],
        times: Sequence[float],
        light: str,
        bars: Thresholds,
        detect: dict | None = None,
    ) -> Sighting:
        """What the engine makes of ``frames``, taken at ``times``.

        ``detect`` is what this door was measured to need -- a threshold
        and an input size, or nothing at all, which is what a door nobody
        calibrated sends and what every door sent before calibration
        existed.
        """
        try:
            self._check(frames, times)
            self._pending += 1
            self._disarm()
            try:
                async with self._turn:
                    return await self._exchange(
                        frames, times, light, bars, detect
                    )
            finally:
                self._pending -= 1
                self._arm()
        except _Refusal as refusal:
            why = str(refusal)
        # Nothing the caller would have to guess at. Cancellation is not an
        # Exception and goes through.
        except Exception as error:
            _LOGGER.debug("the face worker's exchange failed", exc_info=True)
            why = f"{type(error).__name__}: {error}"
        why = _cut(f"the face could not be judged: {why}")
        _LOGGER.warning("%s", why)
        return Sighting(verdict=Verdict(
            name=UNDETERMINED,
            score=0.0,
            why=why,
            signals={},
            words={},
            conditions={
                "refused": True,
                "light": light,
                "measured": bars.measured,
            },
            frames=0,
            seconds=0.0,
        ))

    async def score(
        self,
        frames: Sequence[np.ndarray],
        sizes: Sequence[int] = FACE_SCORE_SIZES,
    ) -> dict[int, list[Reading]]:
        """The best detection in each frame, at each input size.

        For calibration only: detection, at a floor low enough that the
        sweep afterwards can see where the bar belongs. Nothing is judged,
        nobody is recognised, and no picture comes back.

        **This one raises.** ``ask`` answers a refusal with an undetermined
        verdict, because a doorbell cannot wait for an exception to be
        handled; a calibration is a person standing at a door being told
        what is happening, and a reason it can show beats a shape it would
        have to guess at.
        """
        try:
            self._check(frames, [0.0] * len(frames))
            self._pending += 1
            self._disarm()
            try:
                async with self._turn:
                    return await self._exchange_scores(frames, sizes)
            finally:
                self._pending -= 1
                self._arm()
        except _Refusal as refusal:
            why = str(refusal)
        # Cancellation is not an Exception and goes through untouched.
        except Exception as error:
            _LOGGER.debug("the face worker's exchange failed", exc_info=True)
            why = f"{type(error).__name__}: {error}"
        raise ScoringFailed(_cut(f"the frames could not be scored: {why}"))

    async def watch(
        self, frames: Sequence[np.ndarray], detect: dict | None = None
    ) -> list[list[tuple[float, float, float, float, float]]]:
        """Every face of every frame, boxed, and nothing judged.

        For a debug view: no liveness, no identity, and **no one-face
        rule**. A verdict is about one face and refuses a landing with
        three people on it; a drawing is about what the detector saw, and
        two or three people is what it usually sees at this door.

        Raises, like ``score`` and unlike ``ask``: somebody is watching a
        picture and a reason beats a frozen image.
        """
        try:
            self._check(frames, [0.0] * len(frames))
            self._watching += 1
            self._disarm()
            try:
                async with self._turn:
                    return await self._exchange_boxes(frames, detect)
            finally:
                self._watching -= 1
                self._arm()
        except _Refusal as refusal:
            why = str(refusal)
        # Cancellation is not an Exception and goes through untouched.
        except Exception as error:
            _LOGGER.debug("the face worker's exchange failed", exc_info=True)
            why = f"{type(error).__name__}: {error}"
        raise ScoringFailed(_cut(f"the frames could not be looked at: {why}"))

    async def _exchange_boxes(
        self, frames: Sequence[np.ndarray], detect: dict | None
    ) -> list[list[tuple[float, float, float, float, float]]]:
        """One look and its answer. The caller holds the turn."""
        if self._closed:
            raise _Refusal("the worker has been closed")
        try:
            if self.pid is None or self._streams[0].at_eof():
                await self._stop()
                await self._start()
            self._number += 1
            timeout = self._answer_base + FACE_SCORE_PER_FRAME * len(frames)
            header = {
                **protocol.boxes_request(detect),
                "id": self._number,
                "budget": int(timeout) + 10,
            }
            try:
                reply, _ = await self._connection.ask(
                    header,
                    frames,
                    timeout=timeout,
                    max_header=FACE_MAX_REPLY_HEADER,
                )
            except protocol.ProtocolError as error:
                raise _Refusal(await self._what_happened(error, timeout)) from error
            if reply.get("id") != self._number:
                raise _Refusal(
                    "the worker answered another question, and its answer "
                    "was discarded"
                )
            if "refused" not in reply:
                boxes = protocol.boxes_from_header(reply)
                if len(boxes) != len(frames):
                    raise _Refusal(
                        f"asked about {len(frames)} frames and was told "
                        f"about {len(boxes)}"
                    )
                return boxes
        except BaseException:
            await self._stop()
            raise
        raise _Refusal(str(reply["refused"]))

    async def _exchange_scores(
        self, frames: Sequence[np.ndarray], sizes: Sequence[int]
    ) -> dict[int, list[Reading]]:
        """One scoring request and its answer. The caller holds the turn."""
        if self._closed:
            raise _Refusal("the worker has been closed")
        wanted = sorted({int(side) for side in sizes})
        if not wanted or any(side not in FACE_SCORE_SIZES for side in wanted):
            raise _Refusal(f"no such input size as {sizes!r:.80}")
        try:
            # One that died while it had nothing to do is simply replaced.
            if self.pid is None or self._streams[0].at_eof():
                await self._stop()
                await self._start()
            self._number += 1
            timeout = self._answer_base + FACE_SCORE_PER_FRAME * len(frames) * len(
                wanted
            )
            header = {
                **protocol.scores_request(wanted),
                "id": self._number,
                "budget": int(timeout) + 10,
            }
            try:
                reply, _ = await self._connection.ask(
                    header,
                    frames,
                    timeout=timeout,
                    max_header=FACE_MAX_REPLY_HEADER,
                )
            except protocol.ProtocolError as error:
                raise _Refusal(await self._what_happened(error, timeout)) from error
            if reply.get("id") != self._number:
                raise _Refusal(
                    "the worker answered another question, and its answer "
                    "was discarded"
                )
            if "refused" not in reply:
                readings = protocol.readings_from_header(reply.get("scores"))
                # Asked about two sizes and told about one, the sweep would
                # weigh an absence as a refusal to separate.
                if set(readings) != set(wanted):
                    raise _Refusal(
                        f"asked about {wanted} and was told about "
                        f"{sorted(readings)}"
                    )
                if any(len(rows) != len(frames) for rows in readings.values()):
                    raise _Refusal("a reading for every frame was not sent back")
                return {
                    side: [Reading(*row) for row in rows]
                    for side, rows in readings.items()
                }
        except BaseException:
            await self._stop()
            raise
        # It could not score this run, said why, and is still good for more.
        raise _Refusal(str(reply["refused"]))

    async def close(self) -> None:
        """Kills the worker, whatever it is doing, and starts no other."""
        self._closed = True
        self._disarm()
        # Before the turn, which the request in hand would hold until it had
        # its answer: killed, it gives the turn up at once.
        self._kill()
        async with self._turn:
            await self._stop()
        if self._reaper is not None:
            await self._reaper

    def _check(
        self, frames: Sequence[np.ndarray], times: Sequence[float]
    ) -> None:
        """What is refused without troubling the worker."""
        if self._closed:
            raise _Refusal("the worker has been closed")
        if len(frames) != len(times):
            raise _Refusal(f"{len(frames)} frames and {len(times)} times")
        if len(frames) > FACE_MAX_FRAMES:
            raise _Refusal(f"more than {FACE_MAX_FRAMES} frames")
        if sum(frame.nbytes for frame in frames) > FACE_MAX_BYTES:
            raise _Refusal(f"frames of more than {FACE_MAX_BYTES} bytes")
        if self._pending > FACE_MAX_WAITING:
            raise _Refusal("the worker is busy and others are already waiting")

    async def _exchange(
        self,
        frames: Sequence[np.ndarray],
        times: Sequence[float],
        light: str,
        bars: Thresholds,
        detect: dict | None = None,
    ) -> Sighting:
        """One request and its answer. The turn is the caller's to hold."""
        if self._closed:
            raise _Refusal("the worker has been closed")
        try:
            # One that died while it had nothing to do is simply replaced.
            if self.pid is None or self._streams[0].at_eof():
                await self._stop()
                await self._start()
            self._number += 1
            timeout = self._answer_base + self._per_frame * len(frames)
            header = {
                **protocol.request(light, bars, detect),
                "id": self._number,
                "budget": int(timeout) + 10,
                "times": [float(at) for at in times],
            }
            try:
                reply, _ = await self._connection.ask(
                    header,
                    frames,
                    timeout=timeout,
                    max_header=FACE_MAX_REPLY_HEADER,
                )
            except protocol.ProtocolError as error:
                raise _Refusal(await self._what_happened(error, timeout)) from error
            if reply.get("id") != self._number:
                raise _Refusal(
                    "the worker answered another question, and its answer "
                    "was discarded"
                )
            if "refused" not in reply:
                seen = protocol.seen_from_header(reply.get("seen") or {})
                return Sighting(
                    verdict=_bounded(
                        protocol.verdict_from_header(reply.get("verdict"), Verdict)
                    ),
                    boxes=tuple(tuple(one) for one in seen["boxes"]),
                    landmarks=tuple(
                        tuple(tuple(point) for point in one)
                        for one in seen["landmarks"]
                    ),
                    vector=None if seen["vector"] is None else tuple(seen["vector"]),
                    vouched=seen["vouched"],
                    at=seen["at"],
                    spacings=tuple(seen["spacings"]),
                )
        except BaseException:
            await self._stop()
            raise
        # It could not judge this run, said why, and is still good for more.
        raise _Refusal(str(reply["refused"]))

    async def _what_happened(
        self, error: protocol.ProtocolError, timeout: float
    ) -> str:
        if self._closed:
            return "the worker was closed while it was working"
        if isinstance(error.__cause__, TimeoutError):
            return f"no answer within {timeout:g} s, so the worker was killed"
        ended = await self._ended()
        return f"the worker died ({ended})" if ended else str(error)

    async def _ended(self) -> str | None:
        """How the worker's process ended, or ``None`` if it has not."""
        try:
            async with asyncio.timeout(_LAST_WORDS):
                code = await self._process.wait()
        except TimeoutError:
            return None
        if code >= 0:
            return f"exit code {code}"
        with contextlib.suppress(ValueError):
            return f"killed by {signal.Signals(-code).name}"
        return f"killed by signal {-code}"

    async def _start(self) -> None:
        """Starts a worker and waits for its first word.

        The socket is there for this and no longer: once the worker is
        connected its name is removed, and nothing is left to find.
        """
        listener = self._listen()
        arrival: asyncio.Task | None = None
        death: asyncio.Task | None = None
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self._command,
                str(self._path),
                str(self._models),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                env={
                    name: os.environ[name]
                    for name in _ENVIRONMENT
                    if name in os.environ
                },
            )
            if self._closed:
                raise _Refusal("the worker has been closed")
            arrival = asyncio.create_task(
                self._greet(listener, self._process.pid)
            )
            death = asyncio.create_task(self._process.wait())
            done, _ = await asyncio.wait(
                (arrival, death),
                timeout=self._start_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if arrival in done and arrival.exception() is None:
                return
            if self._closed:
                raise _Refusal("the worker was closed while it was starting")
            if death in done or arrival in done:
                ended = await self._ended()
                raise _Refusal(
                    f"the worker did not start ({ended})"
                    if ended
                    else f"the worker did not start: {arrival.exception()}"
                )
            raise _Refusal(
                f"the worker did not start within {self._start_timeout:g} s"
            )
        finally:
            listener.close()
            self._path.unlink(missing_ok=True)
            tasks = [task for task in (arrival, death) if task is not None]
            for task in tasks:
                task.cancel()
            # Gathered, so that the caller's own cancellation is not mistaken
            # for theirs and swallowed.
            await asyncio.gather(*tasks, return_exceptions=True)

    def _listen(self) -> socket.socket:
        """A socket only this user can reach, in a directory of its own."""
        directory = self._path.parent
        directory.mkdir(parents=True, exist_ok=True)
        # Set rather than asked for at creation, where the umask has a say,
        # and before the socket exists inside it.
        directory.chmod(0o700)
        self._path.unlink(missing_ok=True)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(self._path))
            self._path.chmod(0o600)
            listener.listen(1)
            listener.setblocking(False)
        except BaseException:
            listener.close()
            self._path.unlink(missing_ok=True)
            raise
        return listener

    async def _greet(self, listener: socket.socket, pid: int) -> None:
        """Takes the worker's connection, and nobody else's, and its hello."""
        loop = asyncio.get_running_loop()
        while True:
            link, _ = await loop.sock_accept(listener)
            if _peer(link) in (None, pid):
                break
            link.close()
        reader, writer = await asyncio.open_unix_connection(sock=link)
        self._streams = reader, writer
        hello, _ = await protocol.unpack(
            reader, max_payload=0, max_header=FACE_MAX_REPLY_HEADER
        )
        said = hello.get("hello")
        if not isinstance(said, dict):
            raise protocol.ProtocolError("not the worker's greeting")
        self.confinement = {
            _cut(str(key)): _cut(str(value))
            for key, value in list(said.items())[:8]
        }
        pinned = self.confinement.get("affinity", "not reported")
        if not pinned.isdigit():
            _LOGGER.warning("the face worker is not held to one core: %s", pinned)
        for name in ("core_dumps", "dumpable"):
            if (state := self.confinement.get(name, "off")) != "off":
                _LOGGER.warning("the face worker could be dumped: %s", state)
        self._connection = protocol.Connection(reader, writer)

    def _kill(self) -> None:
        if self._process is not None and self._process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._process.kill()

    async def _stop(self) -> None:
        """Ends the running worker, if there is one, and forgets it."""
        self._kill()
        process, streams = self._process, self._streams
        self._process = self._streams = self._connection = None
        if streams is not None:
            streams[1].close()
        if process is not None:
            await process.wait()

    def _disarm(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _arm(self) -> None:
        """Starts the idle window, once nobody is asking or waiting to."""
        self._disarm()
        if not (self._pending or self._watching) and self._process is not None:
            self._timer = asyncio.get_running_loop().call_later(
                self._idle, self._expire
            )

    def _expire(self) -> None:
        self._reaper = asyncio.get_running_loop().create_task(self._reap())

    async def _reap(self) -> None:
        async with self._turn:
            # Somebody may have asked between the timer and the turn.
            if not (self._pending or self._watching):
                await self._stop()


def _peer(link: socket.socket) -> int | None:
    """The process on the other end, where the kernel will say."""
    if not hasattr(socket, "SO_PEERCRED"):
        return None
    credentials = link.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
    )
    return struct.unpack("3i", credentials)[0]


def _cut(text: str) -> str:
    """``text`` as one line of a bearable length, fit for a log."""
    return "".join(
        one if one.isprintable() else " " for one in text[:FACE_MAX_TEXT]
    )


def _bounded(verdict: Verdict) -> Verdict:
    """The worker's verdict with every sentence and name cut to size."""
    return dataclasses.replace(
        verdict,
        why=_cut(verdict.why),
        signals={_cut(key): value for key, value in verdict.signals.items()},
        words={_cut(key): _cut(value) for key, value in verdict.words.items()},
        conditions={
            _cut(key): _cut(value) if isinstance(value, str) else value
            for key, value in verdict.conditions.items()
        },
    )
