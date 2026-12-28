"""Home Assistant's side of the face worker: its whole life.

The worker is started when there is something to ask, asked one request at a
time, and killed once it has had nothing to do for a while, so that its
memory goes back to the system. It is also killed whenever an exchange with
it does not end well: a process that stalled, answered nonsense or answered
another question is not asked again.

**Two of them can answer, and they are the same worker.** Where the add-on
is installed it is already running ``worker.py`` on an image where
onnxruntime can be imported, which is 19.9 times the detector's numpy speed
on this camera's frames; this process can only ever bring numpy, Home
Assistant OS being musl, for which onnxruntime publishes no wheel. So the
choice made here is between a socket somebody else is listening on and a
process of our own, never between two bodies of code -- and whenever the
first is not there, is not trusted, or goes wrong, the second answers. A
door that went blind because a container restarted is the failure this is
shaped around.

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
    FACE_ADDON_SOCKET,
    FACE_ANSWER_PER_FRAME,
    FACE_IDLE_TIMEOUT,
    FACE_MAX_BYTES,
    FACE_MAX_FRAMES,
    FACE_MAX_REPLY_HEADER,
    FACE_MOST_WATCHED,
    FACE_MAX_TEXT,
    FACE_MAX_WAITING,
    FACE_RUN_DIR,
    FACE_SCORE_PER_FRAME,
    FACE_SCORE_SIZES,
    FACE_SOCKET,
    FACE_START_TIMEOUT,
)
from ..vision.verdict import UNDETERMINED, Thresholds, Verdict
from . import doorway, greeting, protocol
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

#: Where the add-on's worker listens, if the add-on is installed.
#:
#: **The configuration directory, and Home Assistant is the one listening.**
#: It started the other way round, in ``/share``, because that is the only
#: directory the Supervisor mounts read-write into both containers. But
#: ``/share`` is the same ``/share`` for every add-on the owner installed,
#: and they all run as root: one of them could unlink that socket, bind its
#: own, and relay -- passing a handshake between the two real ends and then
#: reading every frame of the doorstep and rewriting every verdict.
#:
#: Here the socket is in Home Assistant's own configuration directory, which
#: the face add-on maps **read-only**. Measured on this machine rather than
#: assumed: through a read-only mount a process may ``connect`` to a unix
#: socket, and may not unlink one, create a file, or bind its own. So the
#: add-on can reach this and nothing can take its place -- and the add-on
#: needs no writable mapping at all any more.
#:
#: Neither container can spawn the other, so one of them has to call. It is
#: the add-on, into a socket the kernel holds its connection on until Home
#: Assistant wants a worker. An add-on that is not running has no connection
#: waiting, which is the same answer as no add-on at all and costs one
#: syscall to find out.
ADDON_SOCKET = FACE_ADDON_SOCKET

#: How long the add-on has to prove itself and say hello once its connection
#: is taken. It is a local socket and a greeting already written: what this
#: really bounds is a container that is starting, shutting down or wedged.
#:
#: **Five seconds and not two**, which is where this started, because the
#: two sides of being wrong are not the same size. Too long costs one
#: doorbell a few seconds before a worker of our own answers it; too short
#: costs the add-on ``ADDON_RETRY`` -- a quarter of an hour of numpy at
#: 19.9 times the detector's cost -- for being slow once. On a Raspberry
#: Pi with a cold page cache, a container that has just been started is
#: slow once: the add-on's reviewer asked for this number for that reason.
ADDON_TIMEOUT = 5.0

#: How long an add-on that was there and did not work is left alone. A
#: wedged container must cost its wait once rather than once a doorbell;
#: a quarter of an hour is far longer than a restart and far shorter than
#: a person's patience with an add-on they have just repaired.
#:
#: It is deliberately **not** started where there was simply no connection
#: waiting, nor where one had ended -- an add-on restarting -- since asking
#: again then costs one syscall, and an add-on installed this afternoon
#: should be judging by this evening without anything being restarted.
ADDON_RETRY = 900.0

#: How many of the add-on's calls are tried before giving up on this
#: doorbell. More than one because an add-on that restarted while its call
#: was queued leaves that call behind it and puts a new one in: both are
#: waiting, and only the second can be served. The same number the kernel
#: is asked to hold -- one list, in ``doorway``, because the socket may
#: have been made there.
QUEUED = doorway.QUEUED

#: How long the very first look waits for the add-on to call, and only the
#: first: until this door listened there was no socket to call, so nothing
#: is queued however well everything is working, and the first visitor
#: after a restart should not be the one who pays for that.
#:
#: Longer than the add-on's own gap between calls (0.5 s), so that a
#: running add-on is always found. A door without one pays it once per
#: restart and never again.
ADDON_CALL = 2.0


class _Refusal(Exception):
    """Why this question gets no answer from the engine."""


class _Broken(_Refusal):
    """A refusal the worker itself is the fault of, rather than the run's.

    The distinction decides whether the question is worth asking again of
    somebody else: a worker that died, stalled its stream or answered a
    question nobody asked has said nothing about these frames, whereas one
    that looked and refused has, and would refuse again.
    """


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
    #: Every read of that one face, the frame that showed it largest
    #: first, and ``vector`` is the first of them. They exist because the
    #: two naming bars were measured frame by frame -- one read against
    #: one enrolled photograph -- so the only honest way to use several
    #: is to ask that question several times and take the middle answer,
    #: never to fuse them into something the bars never saw.
    vectors: tuple[tuple[float, ...], ...] = ()
    #: How many of ``vectors`` the liveness layer judged. They come
    #: first. A read taken outside the judged frames may agree with a
    #: name or lower it; it may never be what carries one to certainty,
    #: because the frames it came from are the ones nothing vouched a
    #: living person over.
    judged: int = 0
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
        addon: Path | str | None = None,
        attach: float = ADDON_TIMEOUT,
        call: float = ADDON_CALL,
        retry: float = ADDON_RETRY,
    ) -> None:
        self._hass = hass
        self._models = models or Path(hass.config.path(DOMAIN, "models"))
        self._path = Path(hass.config.path(DOMAIN, FACE_RUN_DIR, FACE_SOCKET))
        #: Where the secret the add-on is proved by lives. Under the domain's
        #: own folder, which the add-on maps read-only and which an add-on
        #: that asked only for ``share`` cannot see at all.
        self._secrets = Path(hass.config.path(DOMAIN))
        # -P keeps the script's own directory off the worker's import path.
        self._command = list(command or (sys.executable, "-P", str(SCRIPT)))
        self._idle = idle
        self._start_timeout = start_timeout
        self._answer_base = answer_base
        self._per_frame = per_frame
        #: Where the add-on calls, and this is the end that listens. In the
        #: configuration directory, which the add-on maps read-only: it can
        #: connect to a socket there, and the kernel will let nothing
        #: replace one.
        self._listener_path = Path(
            addon if addon is not None else hass.config.path(DOMAIN, ADDON_SOCKET)
        )
        self._listener: socket.socket | None = None
        self._attach_timeout = attach
        self._first_call = call
        self._retry = retry
        #: Whether the worker in hand is the add-on's rather than ours.
        #: Ours has a process to kill; the add-on's has only a socket to
        #: let go of, and is nobody's to kill.
        self._attached = False
        #: When the add-on was last found to be there and not working, on
        #: the loop's own clock.
        self._waved: float | None = None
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
        """The running worker's process, or ``None``.

        ``None`` is also what a door answered by the add-on reports, and
        truthfully: there is no process of ours then, and the one on the
        other side of that socket is not ours to name or to kill.
        """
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
                    return await self._once_more(
                        lambda: self._exchange(frames, times, light, bars, detect)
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
            # Before anything is started: a size that reaches no model is
            # not worth an interpreter and a set of weights to be told no.
            wanted = _wanted(sizes)
            self._pending += 1
            self._disarm()
            try:
                async with self._turn:
                    return await self._once_more(
                        lambda: self._exchange_scores(frames, wanted)
                    )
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
    ) -> tuple[list, list]:
        """Every face of every frame, with a vector and a life each.

        For a debug view, and **with no one-face rule**: a verdict is
        about one face and refuses a landing with three people on it; a
        drawing is about what the detector saw, and two or three people
        is what it usually sees at this door.

        Each row is ``x, y, width, height``, the detector's score, and
        how live that face looked by itself -- ``-1`` where that could
        not be said. The vectors come back beside them, one a face, for
        the integration to put names to; an empty one is a face no vector
        could be taken from.

        **It is not a verdict and the page must not draw it as one.**
        The single-frame spoof model is the weaker of the two judgements
        this engine makes; the temporal layer needs a run of frames of
        one person, which a drawing over whatever is on screen is not.

        Raises, like ``score`` and unlike ``ask``: somebody is watching a
        picture and a reason beats a frozen image.
        """
        try:
            self._check(frames, [0.0] * len(frames))
            if len(frames) > FACE_MOST_WATCHED:
                # Said here rather than discovered as a reply too big to
                # read: see `FACE_MOST_WATCHED` for the arithmetic.
                raise _Refusal(
                    f"more than {FACE_MOST_WATCHED} frames to look at"
                )
            self._watching += 1
            self._disarm()
            try:
                async with self._turn:
                    return await self._once_more(
                        lambda: self._exchange_boxes(frames, detect)
                    )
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
    ) -> tuple[list, list]:
        """One look and its answer. The caller holds the turn and the worker."""
        try:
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
                raise (await self._failed(error, timeout)) from error
            if reply.get("id") != self._number:
                raise _Broken(
                    "the worker answered another question, and its answer "
                    "was discarded"
                )
            if "refused" not in reply:
                boxes, vectors = protocol.boxes_from_header(reply)
                if len(boxes) != len(frames):
                    raise _Broken(
                        f"asked about {len(frames)} frames and was told "
                        f"about {len(boxes)}"
                    )
                return boxes, vectors
        except BaseException:
            await self._stop()
            raise
        raise _Refusal(str(reply["refused"]))

    async def _exchange_scores(
        self, frames: Sequence[np.ndarray], wanted: Sequence[int]
    ) -> dict[int, list[Reading]]:
        """One scoring request and its answer. The caller holds the turn."""
        try:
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
                raise (await self._failed(error, timeout)) from error
            if reply.get("id") != self._number:
                raise _Broken(
                    "the worker answered another question, and its answer "
                    "was discarded"
                )
            if "refused" not in reply:
                readings = protocol.readings_from_header(reply.get("scores"))
                # Asked about two sizes and told about one, the sweep would
                # weigh an absence as a refusal to separate.
                if set(readings) != set(wanted):
                    raise _Broken(
                        f"asked about {wanted} and was told about "
                        f"{sorted(readings)}"
                    )
                if any(len(rows) != len(frames) for rows in readings.values()):
                    raise _Broken("a reading for every frame was not sent back")
                return {
                    side: [Reading(*row) for row in rows]
                    for side, rows in readings.items()
                }
        except BaseException:
            await self._stop()
            raise
        # It could not score this run, said why, and is still good for more.
        raise _Refusal(str(reply["refused"]))

    def wait_for_the_addon(self) -> None:
        """Start listening for the add-on now rather than at the first look.

        Nothing needs this: the socket is made when it is first wanted
        either way. What it buys is the half second between an add-on
        starting and its first call, taken while Home Assistant is setting
        up instead of while somebody is standing at the door -- and, worth
        more than that, an owner who can see in the add-on's log that the
        two found each other, without waiting for a visitor to prove it.
        """
        self._listening()

    async def close(self) -> None:
        """Kills the worker, whatever it is doing, and starts no other."""
        self._closed = True
        self._disarm()
        # Before the worker goes, so that an add-on calling in the meantime
        # is refused by the kernel rather than left holding a queued call
        # nobody will ever take.
        self._hang_up()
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
        try:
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
                raise (await self._failed(error, timeout)) from error
            if reply.get("id") != self._number:
                raise _Broken(
                    "the worker answered another question, and its answer "
                    "was discarded"
                )
            if "refused" not in reply:
                seen = protocol.seen_from_header(reply.get("seen") or {})
                return Sighting(
                    verdict=_judged_by(
                        _bounded(
                            protocol.verdict_from_header(
                                reply.get("verdict"), Verdict
                            )
                        ),
                        protocol.engine_from_header(reply.get("engine")),
                    ),
                    boxes=tuple(tuple(one) for one in seen["boxes"]),
                    landmarks=tuple(
                        tuple(tuple(point) for point in one)
                        for one in seen["landmarks"]
                    ),
                    vector=None if seen["vector"] is None else tuple(seen["vector"]),
                    vectors=tuple(tuple(one) for one in seen["vectors"]),
                    judged=seen["judged"],
                    vouched=seen["vouched"],
                    at=seen["at"],
                    spacings=tuple(seen["spacings"]),
                )
        except BaseException:
            await self._stop()
            raise
        # It could not judge this run, said why, and is still good for more.
        raise _Refusal(str(reply["refused"]))

    async def _once_more(self, ask):
        """``ask``, of a worker; and of one of our own if theirs broke.

        **Falling back rather than failing**, which is the whole of this
        feature's bargain with the add-on. A container can be restarted,
        updated or run out of memory in the middle of a doorbell, and
        every one of those ends an exchange the same way: the stream
        stops. Asked again of a worker started here, the visitor still
        gets an answer, a few seconds later and on numpy.

        Only ``_Broken`` is asked again, never a plain refusal. A worker
        that looked at the frames and said no has said something about
        them, and asking a second engine the same question in the hope of
        a different answer is not a fallback, it is shopping for one.

        Once only, and never the other way round: our own worker failing
        is not a reason to go looking for an add-on, and a second attempt
        on a third engine does not exist.
        """
        await self._ready()
        if not self._attached:
            return await ask()
        try:
            return await ask()
        except _Broken as broken:
            if self._closed:
                raise
            _LOGGER.warning(
                "the face add-on broke under this run (%s); it was asked "
                "again of a worker started here",
                broken,
            )
            # It answered the socket and went wrong, which is the costly
            # kind of failure: not tried again for a while. Waved off
            # first, so that choosing again cannot choose it again.
            self._wave_off()
            await self._stop()
            await self._ready()
            return await ask()

    async def _ready(self) -> None:
        """A worker to ask: the add-on's where there is one, ours where not.

        The choice is made whenever there is nothing in hand -- at the
        first question, and again after the idle window has let the last
        worker go. That is what lets an add-on installed this afternoon
        judge this evening's visitor with nothing restarted, and it is
        also why a door that loses its add-on recovers by itself.
        """
        if self._closed:
            raise _Refusal("the worker has been closed")
        if (
            self._connection is not None
            and not self._streams[0].at_eof()
            and (self._attached or self.pid is not None)
        ):
            return
        # One that died while it had nothing to do is simply replaced.
        await self._stop()
        if await self._attach():
            return
        try:
            await self._start()
        except BaseException:
            # A worker that never arrived is still a process, and leaving
            # it behind is how a door ends up with a dozen of them.
            await self._stop()
            raise

    async def _attach(self) -> bool:
        """Takes the add-on's worker, if one is waiting and proves itself.

        **Nothing is asked of the Supervisor**, here or anywhere: not
        whether it exists, not whether the add-on is installed, not
        whether it is running. Three questions with three answers that can
        each be wrong, standing in for the one question that cannot be --
        is there a worker on the other end of this connection, and does it
        say hello? An instance with no Supervisor at all has nothing
        waiting, which is the same answer as an add-on nobody installed,
        and needs no code of its own.

        **Home Assistant listens and the add-on calls**, and the kernel
        holds its call until this moment. So there is no connecting out and
        no waiting for a container that is not there: a door without the
        add-on finds an empty queue and goes on to start its own worker,
        for the cost of one syscall.

        The handshake is still run -- see ``greeting`` -- because what
        answers is handed the frames of somebody's doorstep and its reply
        becomes a verdict about who is standing at the door, and because
        the configuration directory is mapped by more than one kind of
        add-on.
        """
        if self._waved_off():
            return False
        listening = self._listening()
        if listening is None:
            return False
        listener, fresh = listening
        # Whatever is queued, in turn: the first may be an add-on that has
        # since restarted, and its replacement may be queued behind it.
        for which in range(QUEUED):
            link = await self._queued(listener, waiting=fresh and which == 0)
            if link is None:
                return False
            if await self._take(link):
                return True
            if self._waved_off():
                # That one did not simply turn out to be an ended call: it
                # cost the wait, and the next queued one would cost it
                # again. A wedged add-on with four calls waiting must not
                # be four times as expensive as one.
                return False
        return False

    async def _queued(
        self, listener: socket.socket, *, waiting: bool
    ) -> socket.socket | None:
        """A call the add-on has already made, or None.

        **Waited for exactly once**, the first time this door listens at
        all. Until then there was no socket for the add-on to call, so
        there is nothing queued however well everything is working, and
        answering "no add-on" would make the first visitor after a restart
        the one who pays for that. Afterwards a call is always already
        waiting, and the question costs a syscall.

        A door with no add-on pays that one wait once per restart, and
        nothing after it.
        """
        try:
            if waiting:
                async with asyncio.timeout(self._first_call):
                    link, _unused = await asyncio.get_running_loop().sock_accept(
                        listener
                    )
                    return link
            return listener.accept()[0]
        except (BlockingIOError, TimeoutError):
            # Nobody is waiting. The ordinary answer on most doors.
            return None
        except OSError as error:
            _LOGGER.debug("the add-on's call could not be taken: %s", error)
            return None

    async def _take(self, link: socket.socket) -> bool:
        """One queued caller: proved, greeted, and kept -- or let go of."""
        try:
            async with asyncio.timeout(self._attach_timeout):
                # Read, or written the first time, off the loop: it is a
                # file, and the loop does not touch files.
                secret = await self._hass.async_add_executor_job(
                    greeting.secret_at, self._secrets
                )
                reader, writer = await asyncio.open_unix_connection(sock=link)
                self._streams = (reader, writer)
                await greeting.offer(reader.readexactly, writer.write, secret)
                await self._hello(reader, writer)
        except greeting.Unproven as error:
            # An exchange that ended early is an add-on that restarted
            # while its call was queued: ordinary, and the next one in the
            # queue may be its replacement. Anything else is something that
            # held a connection here and could not prove whose it was.
            await self._stop()
            if error.ended_early:
                _LOGGER.debug("a queued call to the add-on had ended: %s", error)
                return False
            self._wave_off()
            _LOGGER.error(
                "something called the face engine at %s and could not prove "
                "it was the add-on (%s). No picture was sent to it. A worker "
                "started here will be used for the next %g s",
                self._listener_path,
                error,
                self._retry,
            )
            return False
        # Anything at all, and deliberately so: this is the one place
        # where the cost of being thorough is a door that goes blind. An
        # add-on reached for and not had is a worker started here, and no
        # exception from that reaching is worth a visitor's answer.
        # Cancellation is not an Exception and goes through.
        except Exception as error:  # noqa: BLE001
            # It was there, took the connection, and then went wrong.
            # That cost the wait, and waiting it again at every doorbell
            # is how a dead container becomes a slow door.
            await self._stop()
            self._wave_off()
            _LOGGER.warning(
                "the face add-on called %s and then did not work (%s); "
                "a worker started here will be used for the next %g s",
                self._listener_path,
                error,
                self._retry,
            )
            return False
        self._attached = True
        _LOGGER.debug("the face add-on's worker answered at %s", self._listener_path)
        return True

    def _listening(self) -> tuple[socket.socket, bool] | None:
        """The socket the add-on calls, and whether it was just made.

        Bound late rather than at set-up, so that a door whose owner never
        turns recognition on never makes one. Kept afterwards: the kernel
        queues the add-on's call on it, and rebinding would throw that
        call away.

        **Another Home Assistant entry may already own it.** One path, one
        listener, and the add-on serves one caller at a time anyway. A
        second door finds the name taken, says so once, and uses a worker
        of its own -- which is what it would have had before any of this.
        """
        if self._listener is not None:
            return self._listener, False
        path = self._listener_path
        # Opened at set-up, before anything heavy was loaded, so that the
        # add-on could call while Home Assistant was still starting. Its
        # calls are already queued on it: making a second socket here would
        # throw every one of them away.
        if (early := doorway.taken(self._hass, path)) is not None:
            self._listener = early
            return early, False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and not doorway.answering(path):
                # Ours, from a Home Assistant that is no longer running.
                path.unlink()
            listening = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listening.bind(str(path))
            # Set rather than asked for at creation: the umask has a say
            # there. It keeps out another user; the handshake is what keeps
            # out another add-on.
            path.chmod(0o600)
            listening.listen(QUEUED)
            listening.setblocking(False)
        except OSError as error:
            _LOGGER.info(
                "the face add-on cannot be waited for at %s (%s); a worker "
                "started here will be used",
                path,
                error,
            )
            return None
        self._listener = listening
        _LOGGER.debug("waiting for the face add-on to call at %s", path)
        return listening, True

    def _hang_up(self) -> None:
        """Stops waiting for the add-on, and leaves no name behind."""
        if self._listener is None:
            return
        self._listener.close()
        self._listener = None
        with contextlib.suppress(OSError):
            self._listener_path.unlink()

    def _wave_off(self) -> None:
        self._waved = asyncio.get_running_loop().time()

    def _waved_off(self) -> bool:
        """Whether the add-on is still inside the window it is left alone for."""
        return (
            self._waved is not None
            and asyncio.get_running_loop().time() - self._waved < self._retry
        )

    async def _failed(
        self, error: protocol.ProtocolError, timeout: float
    ) -> _Refusal:
        """The refusal this exchange is, and whether to ask somebody else.

        A stalled worker is **not** ``_Broken``. It has not said nothing
        about these frames; it has not finished saying it -- and asking a
        second engine would spend the whole budget again on a doorbell
        that has already waited it out once. A worker that died or whose
        stream stopped has said nothing, and that is worth asking again.
        """
        if self._closed:
            return _Refusal("the worker was closed while it was working")
        if isinstance(error.__cause__, TimeoutError):
            return _Refusal(
                f"no answer within {timeout:g} s, so the worker was killed"
            )
        if self._attached:
            # Nobody's process to wait on: the other end of this socket
            # is in another container and was never ours to reap.
            return _Broken(f"the add-on's worker stopped answering ({error})")
        ended = await self._ended()
        return _Broken(f"the worker died ({ended})" if ended else str(error))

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
        await self._hello(reader, writer)

    async def _hello(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """The first word of a worker, whichever of the two it is.

        **The same greeting from both**, because it is the same worker:
        what it managed to confine itself to is as worth knowing inside a
        container as outside one, and a reply that is not a greeting is
        as good a reason to walk away from an add-on as from a process.
        """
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
        """Ends whatever is answering, now, without waiting for it.

        A process of ours is killed outright. The add-on's is in another
        container and is nobody's here to kill, so what ends instead is
        our end of the socket -- which fails the exchange in flight at
        once rather than leaving it to hold the turn until its own
        timeout, minutes later. Unloading the integration waits on that
        turn.
        """
        if self._process is not None and self._process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._process.kill()
        if self._attached and self._streams is not None:
            self._streams[1].close()

    async def _stop(self) -> None:
        """Ends the running worker, if there is one, and forgets it."""
        self._kill()
        process, streams = self._process, self._streams
        self._process = self._streams = self._connection = None
        # Whatever is taken next is chosen again from scratch.
        self._attached = False
        if streams is not None:
            streams[1].close()
        if process is not None:
            await process.wait()

    def _disarm(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _arm(self) -> None:
        """Starts the idle window, once nobody is asking or waiting to.

        The add-on's connection is let go of on the same window as our own
        process, though it costs nothing to hold: it is what makes the
        choice between the two a thing this door keeps making, rather than
        one it made once at the first doorbell after a restart.
        """
        self._disarm()
        if not (self._pending or self._watching) and (
            self._process is not None or self._connection is not None
        ):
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


def _wanted(sizes: Sequence[int]) -> list[int]:
    """The input sizes a calibration may be scored at, or a refusal.

    Checked here, before a worker is chosen or started: the sizes are the
    asker's request and the worker's own list is what decides, so a size
    nobody runs is not worth an interpreter and a set of weights to be
    told no.
    """
    wanted = sorted({int(side) for side in sizes})
    if not wanted or any(side not in FACE_SCORE_SIZES for side in wanted):
        raise _Refusal(f"no such input size as {sizes!r:.80}")
    return wanted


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


def _judged_by(verdict: Verdict, engine: str | None) -> Verdict:
    """The verdict with the engine that reached it named in its conditions.

    **Beside ``measured``, and for the same reason it is there.** A
    verdict without the terms it was reached under claims a certainty
    this system has not got: the detector is 19.9 times faster under
    onnxruntime than under numpy on this camera's own frames, so the two
    engines can afford different numbers of frames in the same seconds,
    and a verdict from the slower one on fewer frames is not the same
    evidence. An owner reading a sighting afterwards can see which it was
    without guessing from the clock.

    Nothing is written where the worker named nothing: a run labelled
    with the engine it probably ran on cannot be told from one labelled
    with a measurement.
    """
    if engine is None:
        return verdict
    return dataclasses.replace(
        verdict, conditions={**verdict.conditions, "engine": engine}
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
