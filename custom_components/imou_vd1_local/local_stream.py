"""Local video stream for the VD1, exposed over HTTP (go2rtc / HA stream read it).

Pipeline, in the Home Assistant event loop:

  cloud: wake if asleep
    -> local 8086 connection (Digest with single-use nonce, HA2 over GET)
    -> strip the DHAV transport framing
    -> ffmpeg -c:v copy -f mpegts: repackage the H.265 as-is, to stdout
    -> a broadcaster fans ffmpeg's stdout out to every HTTP subscriber

An HTTP view streams `subscribe()`. The stream starts on the first subscriber
and stops after a grace delay once the last one leaves; the device then sleeps
by itself. TLS must be disabled cloud-side first (else 8086 rejects plaintext).

This HTTP approach is reliable in Home Assistant (unlike ffmpeg acting as an
RTSP server, which races on readiness): the web server is always up, and the
pipeline starts when a client actually connects.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import struct
import time
from collections import deque

from .charge import Refused
from .const import (
    CLOUD_STEP_TIMEOUT,
    CONNECT_TIMEOUT,
    STARTUP_BUDGET,
    RECONNECT_BUDGET,
    KEYFRAME_WAIT_MAX,
    RECONNECT_GRACE,
    PRIME_TIMEOUT,
    RENEW_RETRY,
    SESSION_RENEW,
    RECONNECT_PAUSE,
    STALL_TIMEOUT,
    LOCAL_USER,
    PORT_POLL_INTERVAL,
    PORT_PROBE_TIMEOUT,
    PREWARM_GRACE,
    PREWARM_TIMEOUT,
    PROBE_ANALYZEDURATION,
    PROBE_SIZE,
    VIDEO_PORT,
    WAKE_TIMEOUT,
)

_LOGGER = logging.getLogger(__name__)

PATH = "/live/realmonitor.xav?channel=1&subtype=0&method=0"
URI = "/live/realmonitor.xav?channel=1&subtype=0"
FRAME_MARKER = 0x24
FRAME_HEADER = 6
# The device announces 30 s; upkeep goes out twice as often, because one
# that goes astray costs the whole session and sending it costs nothing.
KEEPALIVE = 15.0
# Bytes waiting to be written to ffmpeg before we stop feeding it. Past
# this, the socket keeps being emptied but nothing is handed on: that is
# what stops the peephole cutting us off.
WRITE_BACKLOG_MAX = 4 * 1024 * 1024
QUEUE_MAX = 256  # ~chunks buffered per subscriber before dropping (live)
FFMPEG_LOG_TAIL = 20  # stderr lines kept, shown only if ffmpeg dies badly
# DHAV chunk header: magic, then a type byte. 0xfd opens a group of pictures
# (the I-frame), 0xfc continues it, 0xf0 is audio, 0xf1 is a filler block.
DHAV_MAGIC = b"DHAV"
DHAV_KEYFRAME = 0xFD
WAKE_EXPECTED = 8.0  # measured ~6 s; used for the loading percentage


def _digest(realm: str, nonce: str, password: str) -> str:
    ha1 = hashlib.md5(f"{LOCAL_USER}:{realm}:{password}".encode()).hexdigest()  # noqa: S324
    ha2 = hashlib.md5(f"GET:{URI}".encode()).hexdigest()  # noqa: S324
    return hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()  # noqa: S324


def _play(
    host: str,
    cseq: int,
    auth: str | None,
    method: str = "0",
    session: str = "",
) -> bytes:
    path = PATH.replace("method=0", f"method={method}")
    lines = [
        f"PLAY {path} HTTP/1.1",
        f"Host: {host}:{VIDEO_PORT}",
        f"Cseq: {cseq}",
        "Accpet-Sdp: Private",
        "User-Agent: Http Stream Client/1.0",
        "Connection: keep-alive",
        "Speed: 1.000000",
    ]
    if session:
        # The peephole hands out a Session-Id when it opens the stream, and
        # announces a KeepLive-Time of thirty seconds. Upkeep that does not
        # carry that id cannot be attributed to the session, so the device
        # treats it as unmaintained and hangs up — which it kept doing, after
        # fifty-five seconds one time and two minutes the next.
        lines.insert(3, f"Session-Id: {session}")
    if auth:
        lines.insert(3, f"Authorization: {auth}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode()


def _quoted(text: str, field: str) -> str:
    marker = f'{field}="'
    return text.split(marker, 1)[1].split('"', 1)[0] if marker in text else ""


def _header(headers: str, name: str) -> str:
    for line in headers.splitlines():
        if line.lower().startswith(f"{name.lower()}:"):
            return line.split(":", 1)[1].strip()
    return ""


def _wake(queue: asyncio.Queue[bytes | None]) -> None:
    """Tell one reader there are no more pictures coming.

    The sentinel has to get in even when the queue is full, and a reader
    that has fallen behind is exactly the one whose queue is full -- the
    face tap reads at the decoder's pace and fills its own. A plain
    `put_nowait` is dropped on the floor there, and that reader then drains
    what it has, parks on `queue.get()` and waits for ever, because by then
    the stream has forgotten it. Dropping the oldest chunk to make room is
    what the fan-out already does to stay live; here the sentinel is worth
    more than the frame it displaces.
    """
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(None)


class VD1Stream:
    """One on-demand local pipeline, fanned out to HTTP subscribers."""

    def __init__(
        self,
        hass_loop: asyncio.AbstractEventLoop,
        host_getter,
        password_getter,
        waker,
        cooldown: float,
        wake_gate,
        tls_off=None,
        on_stopped=None,
        codec: str = "h264",
        scale: str | None = "1920:1080",
        gate=None,
    ) -> None:
        self._loop = hass_loop
        self._on_stopped = on_stopped  # async () -> None, optional
        # charge.Gate, or None where nobody is keeping score (the tests that
        # only ask this class to build an ffmpeg command line). None never
        # refuses anything: a stream with no gate behaves exactly as before.
        self._gate = gate
        self._codec = codec
        self._scale = scale  # "WIDTH:HEIGHT" or None for native
        # The veil correction the last still asked for, as an ffmpeg filter.
        # None until a frame has been read, and None again whenever the
        # picture needs no help -- see levels.py.
        self._levels: str | None = None
        self._host_getter = host_getter
        self._password_getter = password_getter
        self._waker = waker
        self._cooldown = cooldown
        self._wake_gate = wake_gate
        self._tls_off = tls_off

        self._subscribers: set[asyncio.Queue[bytes | None]] = set()
        # Subset of _subscribers that counts as "someone is watching". Taps
        # (the snapshot grabber) read the stream without keeping it alive.
        self._viewers: set[asyncio.Queue[bytes | None]] = set()
        self._lock = asyncio.Lock()
        self._ffmpeg: asyncio.subprocess.Process | None = None
        self._pump: asyncio.Task | None = None
        self._fanout: asyncio.Task | None = None
        self._cooldown_task: asyncio.Task | None = None
        self._prewarm: asyncio.Task | None = None
        self._prewarm_result: asyncio.Future[bool] | None = None
        # When the warm-up may let go. Shared, so that asking again extends
        # the hold instead of starting a second one beside the first.
        self._hold_until = 0.0
        self._waking = False
        self._wake_started = 0.0
        self._streaming = False
        self._closed = False
        self._synced = False  # a keyframe has been seen on this run
        self._tls_done = False  # plaintext already arranged with the cloud
        self._progress = 0.0
        self._progress_target = 0.0
        self._progress_expected = 1.0
        self._progress_at = 0.0
        self._phase = "idle"
        self._last_output = 0.0
        self._reconnecting = False
        self._session_id = ""
        self._sync_since = 0.0
        self._stall_grace = 0.0
        # When this pipeline's ffmpeg was spawned, so that a run which never
        # produces a picture can be given a budget of its own. Zero when
        # there is no pipeline.
        self._pipeline_since = 0.0
        # The socket a connection attempt is using, while it is using it, so
        # that giving up on the attempt does not leave it open.
        self._opening: asyncio.StreamWriter | None = None

    @property
    def phase(self) -> str:
        """Where the start-up has got to, in words."""
        return self._phase

    @property
    def levels(self) -> str | None:
        """The veil correction the next encoder should open with."""
        return self._levels

    def set_levels(self, levels: str | None) -> None:
        """Record what the last still asked for.

        It reaches the picture when a pipeline next opens, not now: ffmpeg
        takes its filter graph at start-up and the only way to change one
        mid-run is a channel this integration cannot speak (see levels.py).
        Restarting the encoder to apply it would show the viewer a glitch,
        which costs more than the half-corrected minute it would save.
        """
        self._levels = levels

    @property
    def is_waking(self) -> bool:
        return self._waking

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    def _mark(
        self, value: float, target: float, expected: float, phase: str = ""
    ) -> None:
        """Record a real milestone, the ceiling to creep toward, and where
        the start-up has got to — so a failure can name the step it died on
        instead of just reporting that nothing came out."""
        if phase:
            self._phase = phase
        self._progress = value
        self._progress_target = target
        self._progress_expected = max(expected, 0.1)
        self._progress_at = time.monotonic()

    @property
    def wake_progress(self) -> int:
        """0-99 % loading progress while starting up (100 once pictures flow).

        Driven by the milestones the start-up actually passes — TLS setting,
        cloud wake-up, port opening, local connection, ffmpeg probe — and
        between two of them it creeps asymptotically toward the next one. So
        it always moves, never stalls on a single number, and never overtakes
        a step that has not happened yet.
        """
        if self._progress >= 100:
            return 100
        if not self._waking:
            return 0
        elapsed = time.monotonic() - self._progress_at
        # 1 - e^-t : reaches 63 % of the gap at the expected duration, then
        # keeps closing in without ever arriving. A slow step still moves.
        ratio = 1.0 - math.exp(-elapsed / self._progress_expected)
        value = self._progress + (self._progress_target - self._progress) * ratio
        return max(1, min(99, int(value)))

    @property
    def active(self) -> bool:
        return self._ffmpeg is not None

    @property
    def content_type(self) -> str:
        return "video/mp2t"

    async def subscribe(self, keepalive: bool = True):
        """Async generator of MPEG-TS bytes for one HTTP client.

        `keepalive=False` marks a **tap**: a reader that takes whatever is
        already flowing but never starts the pipeline and never holds it open.
        The snapshot grabber uses it. Without that distinction a dashboard
        thumbnail — which refreshes every few seconds, faster than the
        cool-down — cancels the shutdown timer on every refresh, and the
        peephole stays awake for as long as anyone has the page open.
        """
        queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=QUEUE_MAX)
        async with self._lock:
            if not keepalive and self._ffmpeg is None:
                return  # nothing to tap, and a tap must never wake the device
            if self._gate is not None and self._ffmpeg is None:
                # Refused now, in words, rather than in twenty-eight seconds
                # of silence and a 5XX. Only ever on something measured --
                # see charge.py -- and only where a pipeline would have to be
                # started: a reader joining one that is already producing
                # pictures is watching the door, whatever the gate believes.
                self._gate.check()
            if keepalive:
                if self._cooldown_task:
                    self._cooldown_task.cancel()
                    self._cooldown_task = None
                self._viewers.add(queue)
            self._subscribers.add(queue)
            if self._ffmpeg is None:
                try:
                    await self._start()
                except BaseException as exc:
                    # BaseException, not Exception: a cancellation is not an
                    # Exception, and this is where two of them land -- the
                    # first-chunk timeout in http_view, and the prewarm
                    # cancel at shutdown. Missing one costs the same as
                    # missing a failure: the queue stays in `_viewers`,
                    # `_viewers` is never empty again, no cool-down is ever
                    # armed, and the peephole never sleeps. Cleaned up here,
                    # while the lock is still held, rather than in a
                    # `finally` that would have to take it again -- a
                    # cancellation unwinding must not be given a second
                    # chance to be cancelled before the reader is let go of.
                    self._let_go(queue)
                    if isinstance(exc, Exception):
                        _LOGGER.warning("VD1: could not start stream: %s", exc)
                    raise
        try:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    return
                yield chunk
        finally:
            self._let_go(queue)

    def _let_go(self, queue: asyncio.Queue[bytes | None]) -> None:
        """Take one reader off the lists, and arm the cool-down if it was
        the last one watching.

        **Synchronous, and it takes no lock.** Both are deliberate, and the
        second one is the point: this runs on the path a cancellation
        unwinds through, and waiting for the lock there is a second chance
        to be cancelled before the reader is let go of. That window is not
        hypothetical -- `_reset` holds the lock while `_stop` waits up to
        five seconds for ffmpeg, and the fan-out wakes every reader during
        exactly that wait, so they all arrive at this point with the lock
        held by somebody else. One first-chunk timeout or client
        disconnect then, and the queue stays in `_viewers` for good: no
        cool-down is ever armed again and the peephole never sleeps.

        It needs no lock because it never awaits, so no other coroutine can
        run part-way through it. Running inside somebody else's critical
        section is safe in each case: a subscriber part-way through `_start`
        still has its own queue in `_viewers`, so nothing is wrongly
        arrived at as "last"; `async_shutdown` sets `_closed` before taking
        the lock, so nothing is re-armed behind it; and `_reset` only ends
        up arming the cool-down a few seconds earlier than the old code
        would have, for a pipeline that is already gone.
        """
        self._subscribers.discard(queue)
        was_viewer = queue in self._viewers
        self._viewers.discard(queue)
        if not self._viewers and self._cooldown_task is None and not self._closed:
            if was_viewer:
                _LOGGER.debug(
                    "VD1: last viewer left, sleeping in %.0f s", self._cooldown
                )
            self._cooldown_task = self._loop.create_task(
                self._cooldown_then_stop()
            )

    async def async_prewarm(
        self, timeout: float = PREWARM_TIMEOUT, grace: float = PREWARM_GRACE
    ) -> bool:
        """Bring the pipeline up *before* a consumer connects.

        Home Assistant's stream worker gives `av.open()` 30 s in total
        (`stream.const.SOURCE_TIMEOUT`) and go2rtc is stricter still. The cold
        start here — cloud wake-up, local Digest connection, ffmpeg's input
        probe — eats most of that budget, so the consumer gives up before the
        first byte ever arrives ("Immediate exit requested") and every retry
        pays the same cold start again.

        Warming up moves that wait outside their clock: this returns once
        bytes really flow, and holds the pipeline open for `grace` seconds so
        the consumer that connects next finds it hot. Returns False if the
        stream could not be brought up within `timeout`.

        Asking again while a hold is running pushes its deadline out rather
        than starting a second one, so a pointer resting on a dashboard card
        keeps the peephole up for as long as it stays there, and no longer.
        """
        if self._gate is not None and self._ffmpeg is None:
            # Asked before the hold is extended, so that a peephole nobody
            # may disturb is not held ready for a viewer who will be turned
            # away anyway. Everything else here is unchanged: False is the
            # answer this already gives for a pipeline that did not come up.
            if (why := self._gate.excuse()) is not None:
                _LOGGER.debug("VD1: not warming up: %s", why)
                return False
        self._hold_until = max(self._hold_until, time.monotonic() + grace)
        task, result = self._prewarm, self._prewarm_result
        # Being live already is not a reason to skip the hold. A pipeline
        # inside its cool-down is seconds away from stopping, and answering
        # "ready" there was how preparing could leave a viewer worse off than
        # not preparing at all: the press found it live, held nothing, the
        # cool-down ran out two seconds later, and the click that followed
        # paid the full cold start. The deadline above is what one more ask
        # extends; a run already under way carries it.
        if task is None or task.done():
            result = self._loop.create_future()
            self._prewarm_result = result
            self._prewarm = self._loop.create_task(self._prewarm_run(result))
        if self._streaming:
            return True
        if result is None:
            return False
        if timeout <= 0:
            # Caller cannot wait at all: the warm-up is launched, that is the
            # whole point. Used on the assistant path, where every second
            # before the answer is a second the device may give up on.
            return False
        try:
            # shield(): a timeout here must not kill the warm-up, so that a
            # retry a few seconds later finds the pipeline already up.
            return await asyncio.wait_for(asyncio.shield(result), timeout)
        except asyncio.TimeoutError:
            _LOGGER.debug("VD1: warm-up still not ready after %.0f s", timeout)
            return False

    async def _prewarm_run(self, result: asyncio.Future[bool]) -> None:
        """Hold one internal subscription until data flows, then let go.

        Bounded on purpose. Waiting here forever would keep a viewer on a
        pipeline that never produced a picture, so the cool-down could never
        fire, the dead pipeline was never torn down, and every later viewer
        attached to the corpse — the stream sat at 98% for good.
        """
        try:
            async with contextlib.aclosing(self.subscribe()) as chunks:
                try:
                    async with asyncio.timeout(PREWARM_TIMEOUT):
                        await anext(chunks)
                except (TimeoutError, StopAsyncIteration):
                    _LOGGER.debug(
                        "VD1: warm-up gave up after %.0f s, releasing the stream",
                        PREWARM_TIMEOUT,
                    )
                    return
                if not result.done():
                    result.set_result(True)
                async for _chunk in chunks:
                    # Re-read each time: an ask that lands while this runs
                    # pushes the deadline out rather than opening a run of
                    # its own.
                    if time.monotonic() >= self._hold_until:
                        break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: warm-up stopped: %s", exc)
        finally:
            if not result.done():
                result.set_result(False)

    async def _cooldown_then_stop(self) -> None:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(self._cooldown)
            async with self._lock:
                # Taps don't count: only a real viewer defers the sleep.
                if not self._viewers:
                    await self._stop()

    async def _start(self) -> None:
        """Bring the pipeline up, and leave no loading screen behind if not.

        Everything below sets `_waking`, which is what paints the spinner
        over the camera thumbnail. Only the rate-limit path used to clear it
        again, so any other failure — above all a peephole that never opens
        its port — left the overlay turning for ever, over a picture that
        would never refresh. Now a start that does not reach the first frame
        puts the entity back where it found it.
        """
        try:
            await self._start_pipeline()
        except BaseException:
            self._waking = False
            self._mark(0, 0, 1.0)
            raise

    async def _start_pipeline(self) -> None:
        self._waking = True
        self._wake_started = time.monotonic()
        self._streaming = False
        self._synced = False  # each run re-joins the stream mid-flight
        self._mark(1, 12, 2.0, "setting up the cloud side")

        # TLS has to be off for port 8086 to accept plaintext. It is a
        # setting, not a per-view action: applying it once per run is enough,
        # and a failed connection below puts it back on the to-do list. It is
        # started here and collected just before connecting, because it is a
        # round trip to the cloud and the first run after every restart used
        # to pay for it in front of the viewer. The wake-up hides it.
        tls_task = (
            self._loop.create_task(self._tls_off())
            if self._tls_off is not None and not self._tls_done
            else None
        )

        try:
            # The peephole's own port is the free, truthful test of whether
            # it is awake. The cloud status is polled every 30 minutes, so it
            # still reads "sleep" long after a doorbell press woke the device
            # — and a wake-up call would then be spent, and counted against
            # the hourly budget, for a device that was already serving.
            awake = await self._port_open()

            if awake:
                _LOGGER.debug("VD1 already awake: no wake-up call spent")
                self._mark(12, 68, 1.0, "already awake")
            else:
                # A shut port is the whole answer, and the cloud has no say
                # in it. Its status is polled every thirty minutes, so it
                # still reads "online" long after the peephole has gone back
                # to sleep — and letting it veto the wake-up meant every
                # second viewing inside that half hour connected to a device
                # that was not there, spending the viewer's entire budget
                # before anything had been asked of the peephole at all.
                if not self._wake_gate():
                    raise RuntimeError("wake-up rate limit reached")
                _LOGGER.debug("VD1: port shut, waking up")
                self._mark(12, 28, 3.0, "asking the cloud to wake the peephole")
                await self._waker()
                self._mark(
                    28, 68, WAKE_EXPECTED, "waiting for the peephole to open its port"
                )
                await self._await_port()
        except BaseException:
            # Giving up here must not leave the cloud call running with
            # nobody to collect its result.
            if tls_task is not None:
                tls_task.cancel()
            raise

        self._mark(68, 86, 4.0, "opening the local stream")

        # Bounded, all three of them, because this runs with the pipeline
        # lock held: every other viewer in the house is queued behind it.
        # Each call inside is already capped at thirty seconds by the cloud
        # library and the password can cost two of them, so an afternoon when
        # the cloud is slow used to shut the peephole out for a minute and a
        # half with the loading screen stuck on this very phase -- which is
        # the phase the owner's log shows at eighty-five percent, thirty-three
        # times in one minute.
        try:
            async with asyncio.timeout(CLOUD_STEP_TIMEOUT):
                if tls_task is not None:
                    with contextlib.suppress(Exception):
                        await tls_task
                        self._tls_done = True
                host = await self._host_getter()
                password = await self._password_getter()
        except (TimeoutError, asyncio.TimeoutError) as exc:
            if tls_task is not None:
                tls_task.cancel()
            # Plaintext may never have been arranged, so put it back on the
            # to-do list rather than let the next run assume it was done.
            self._tls_done = False
            raise RuntimeError(
                f"the cloud took longer than {CLOUD_STEP_TIMEOUT:.0f} s to say "
                "where the peephole is and how to log in"
            ) from exc
        args = self.encoder_args()
        _LOGGER.debug("VD1: starting stream, host=%s, args=%s", host, " ".join(args))
        self._ffmpeg = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._loop.create_task(self._log_ffmpeg(self._ffmpeg))
        self._last_output = self._pipeline_since = time.monotonic()
        self._pump = self._loop.create_task(self._pump_dhav(host, password))
        self._loop.create_task(self._watch_stall(self._ffmpeg))
        self._fanout = self._loop.create_task(self._fan_out(self._ffmpeg))

    def encoder_args(self) -> list[str]:
        """This stream's ffmpeg command, with the correction it last measured."""
        return self._ffmpeg_args(self._codec, self._scale, self._levels)

    @staticmethod
    def _ffmpeg_args(
        codec: str, scale: str | None, levels: str | None = None
    ) -> list[str]:
        """Build the ffmpeg command, output MPEG-TS on stdout.

        codec="copy": raw H.265, zero CPU, needs an HEVC decoder (scale ignored).
        codec="h264": transcode to H.264 (works on HomeKit, Alexa, all
          browsers), scaled to `scale` ("W:H" or None for native). VAAPI if
          /dev/dri is present, else software libx264 (CRF 23). Watching only.

        ``levels`` is the veil correction from levels.py, or None. It only
        ever joins a branch that already decodes and re-encodes, since there
        it costs a quarter of an encoder pass and on its own it would cost a
        whole one.
        """
        # The probe bounds decide the matter: left alone, ffmpeg analyses 5 s
        # of input before writing anything at all, which on its own eats a
        # sixth of the 30 s budget of Home Assistant's worker.
        base = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning",
            # igndts as well as genpts: when the peephole hangs up and we
            # reconnect, the source's timestamps restart from scratch, and
            # ffmpeg fed the old ones simply stops emitting. The assistant
            # chain already crosses the same restart this way, verified with
            # no decode errors at all.
            "-fflags", "+genpts+igndts",
            "-analyzeduration", PROBE_ANALYZEDURATION,
            "-probesize", PROBE_SIZE,
        ]
        tail = ["-an", "-f", "mpegts", "-muxdelay", "0.1", "pipe:1"]

        if codec == "copy":
            # Never the correction here. This branch hands the peephole's own
            # H.265 packets straight to the muxer: nothing is decoded, so
            # there are no pixels to filter, and asking for one would turn a
            # pipeline that costs nothing into a full decode and re-encode.
            # Whoever wants a corrected picture has to choose the H.264 codec.
            return [*base, "-f", "dhav", "-i", "pipe:0", "-c:v", "copy", *tail]

        if os.path.exists("/dev/dri/renderD128"):
            # And not here either. With -hwaccel_output_format vaapi the
            # frames live in GPU memory, and no software filter can read one:
            # ffmpeg refuses the graph outright ("Impossible to convert
            # between the formats supported by the filter"), measured. Making
            # it work means hwdownload, the filter, hwupload and an explicit
            # -vaapi_device, which is a round trip through system memory per
            # frame -- the whole of what the hardware path saves -- and the
            # download has to name the decoder's surface format, which is not
            # known here; naming the wrong one kills the encoder at runtime
            # ("Encode failed: Input/output error"), and that costs the live
            # view entirely. So this path keeps the picture it has always had.
            vf = f"scale_vaapi={scale}" if scale else None
            args = [
                *base,
                "-hwaccel", "vaapi",
                "-hwaccel_device", "/dev/dri/renderD128",
                "-hwaccel_output_format", "vaapi",
                "-f", "dhav", "-i", "pipe:0",
            ]
            if vf:
                args += ["-vf", vf]
            return [*args, "-c:v", "h264_vaapi", "-qp", "23", "-g", "10", *tail]

        args = [*base, "-f", "dhav", "-i", "pipe:0"]
        # One -vf carrying both. Given twice, ffmpeg keeps the last and drops
        # the first in silence, so the scale and the correction would take it
        # in turns depending on the order they were written in.
        chain = ",".join(part for part in (f"scale={scale}" if scale else "", levels or "") if part)
        if chain:
            args += ["-vf", chain]
        return [
            *args,
            "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
            "-crf", "23", "-g", "10",
            *tail,
        ]

    async def _log_ffmpeg(self, proc: asyncio.subprocess.Process) -> None:
        """Collect ffmpeg's diagnostics; raise the voice only if it dies badly.

        ffmpeg chatters: a decoder recovering from a mid-stream join can emit
        hundreds of lines in seconds. Relaying each one as a warning drowned
        the Home Assistant log and tripped its "logging too frequently"
        guard, for messages the pipeline recovers from on its own. So the
        running commentary goes to debug, the tail is kept, and it is shown
        only when the exit code says something actually failed.
        """
        tail: deque[str] = deque(maxlen=FFMPEG_LOG_TAIL)
        if proc.stderr is not None:
            with contextlib.suppress(Exception):
                async for line in proc.stderr:
                    text = line.decode("utf-8", "replace").rstrip()
                    if text:
                        tail.append(text)
                        _LOGGER.debug("ffmpeg: %s", text)
        rc = await proc.wait()
        # -15 is the SIGTERM we send ourselves when the last viewer leaves.
        if rc in (0, -15, 255):
            _LOGGER.debug("VD1: ffmpeg exited with code %s", rc)
            return
        _LOGGER.warning(
            "VD1: ffmpeg exited with code %s%s",
            rc,
            ("; last output:\n" + "\n".join(tail)) if tail else "",
        )

    async def _fan_out(self, proc: asyncio.subprocess.Process) -> None:
        """Read ffmpeg's MPEG-TS stdout and push to every subscriber queue."""
        assert proc.stdout is not None
        try:
            while self._ffmpeg is proc:
                chunk = await proc.stdout.read(32768)
                if not chunk:
                    break
                self._last_output = time.monotonic()
                self._stall_grace = 0.0
                self._reconnecting = False
                if not self._streaming:
                    # First picture out: only now is the loading screen done.
                    self._waking = False
                    self._streaming = True
                    self._mark(100, 100, 1.0, "streaming")
                    if self._gate is not None:
                        # A picture is the end of every argument about
                        # whether the peephole can show the door.
                        self._gate.pictures_arrived()
                    _LOGGER.debug(
                        "VD1: first frames out after %.1f s",
                        time.monotonic() - self._wake_started,
                    )
                for queue in list(self._subscribers):
                    if queue.full():
                        with contextlib.suppress(asyncio.QueueEmpty):
                            queue.get_nowait()  # drop oldest, stay live
                    with contextlib.suppress(asyncio.QueueFull):
                        queue.put_nowait(chunk)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: fan-out ended: %s", exc)
        finally:
            for queue in list(self._subscribers):
                _wake(queue)
            # ffmpeg is done, so this pipeline is over. Say so, or every
            # later viewer attaches to a process that stopped producing
            # and waits out its own budget against a corpse.
            if self._ffmpeg is proc:
                self._loop.create_task(self._reset(proc))

    async def _watch_stall(self, proc: asyncio.subprocess.Process) -> None:
        """End a run that went quiet -- or never spoke at all.

        The second half is the one that was missing, and it cost eleven
        hours. A pipeline whose session never opened sits here with
        ``_streaming`` False for ever: ffmpeg is alive and reading nothing,
        the fan-out waits on a stdout that will never fill, and the old
        ``continue`` below meant nothing ever tore it down. Every viewer that
        came afterwards found ``_ffmpeg`` set, skipped the start, attached to
        a corpse and waited out its own budget against it -- thirty-three
        times in the minute that was measured, and then until somebody
        reloaded the integration by hand.
        """
        while self._ffmpeg is proc:
            await asyncio.sleep(2)
            if not self._streaming:
                waited = time.monotonic() - self._pipeline_since
                if waited <= STARTUP_BUDGET:
                    continue
                _LOGGER.warning(
                    "VD1: no picture at all after %.0f s, stalled while %s; "
                    "giving up on this run rather than leaving it for the "
                    "next viewer to find",
                    waited,
                    self._phase,
                )
                await self._reset(proc)
                return
            if time.monotonic() < self._stall_grace:
                continue
            quiet = time.monotonic() - self._last_output
            if quiet > STALL_TIMEOUT:
                _LOGGER.warning(
                    "VD1: no pictures for %.0f s, restarting the stream", quiet
                )
                await self._reset(proc)
                return

    async def _reset(self, proc: asyncio.subprocess.Process) -> None:
        """Tear down a finished pipeline so the next viewer starts clean."""
        async with self._lock:
            if self._ffmpeg is proc:
                _LOGGER.debug("VD1: pipeline ended, resetting")
                await self._stop()

    async def _port_open(self, timeout: float = PORT_PROBE_TIMEOUT) -> bool:
        """Is the peephole serving? The free, instant test of being awake."""
        host = await self._host_getter()
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(host, VIDEO_PORT), timeout=timeout
            )
        except (OSError, asyncio.TimeoutError):
            return False
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        return True

    async def _await_port(self) -> None:
        deadline = time.monotonic() + WAKE_TIMEOUT
        while time.monotonic() < deadline:
            if await self._port_open():
                return
            await asyncio.sleep(PORT_POLL_INTERVAL)
        raise RuntimeError("VD1 did not open its port after wake-up")

    async def _pump_dhav(self, host: str, password: str) -> None:
        """Feed ffmpeg from the peephole, renewing the session before it cuts.

        The peephole closes at sixty seconds exactly — twice the thirty it
        announces as KeepLive-Time — and then refuses connections for
        minutes. Waiting for that cut cost a gap every minute and sometimes a
        long outage. So open the next session a quarter of a minute early,
        while the current one is still delivering, and switch to it; ffmpeg
        is fed without interruption and the picture never stops. If the
        device will not grant the replacement, fall back to reconnecting
        after the cut.
        """
        ffmpeg = self._ffmpeg
        if ffmpeg is None or ffmpeg.stdin is None:
            return

        opened = False
        deadline = 0.0
        renew_in = SESSION_RENEW
        session: tuple | None = None
        while self._ffmpeg is ffmpeg:
            if session is None:
                try:
                    session = await self._open_session(host, password)
                except Exception as exc:  # noqa: BLE001
                    if not opened:
                        _LOGGER.warning("VD1: could not open stream: %s", exc)
                        # Plaintext may be exactly what was missing.
                        self._tls_done = False
                        await self._stop()
                        return
                    if time.monotonic() > deadline:
                        _LOGGER.warning(
                            "VD1: the peephole would not take us back, "
                            "ending the run"
                        )
                        break
                    # _connect_stream spends seconds of its own retrying, but
                    # when it fails outright this would spin flat out against
                    # a device deliberately not answering yet.
                    await asyncio.sleep(RECONNECT_PAUSE)
                    continue
                opened = True

            reader, writer, upkeep = session
            cut = True
            try:
                cut = await self._feed_from(
                    reader, ffmpeg, time.monotonic() + renew_in
                )
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("VD1: pump interrupted: %s", exc)

            if self._ffmpeg is not ffmpeg or not self._viewers:
                await self._close_session(session)
                session = None
                break

            replacement = None
            head = b""
            if not cut:
                # Still delivering: take the next session in hand before
                # letting this one go, so nothing is ever unfed.
                _LOGGER.debug("VD1: renewing the session ahead of the cut")
                with contextlib.suppress(Exception):
                    replacement = await self._open_session(host, password)

                if replacement is not None:
                    # Let it run up to its own keyframe while this one keeps
                    # feeding. Switching anywhere else leaves the decoder
                    # with four seconds of undecodable frames — the freeze at
                    # every handover, and the flood of "Could not find ref
                    # with POC" that came with it.
                    primer = self._loop.create_task(self._prime(replacement[0]))
                    cut = await self._feed_from(
                        reader, ffmpeg, time.monotonic() + PRIME_TIMEOUT + 2,
                        switch=primer,
                    )
                    if primer.done():
                        head = primer.result()
                    else:
                        primer.cancel()
                    if head:
                        _LOGGER.debug(
                            "VD1: handing over on a keyframe (%d bytes primed)",
                            len(head),
                        )
                        renew_in = SESSION_RENEW
                    else:
                        # Switching to a session that never showed a keyframe
                        # is the four-second freeze all over again. Drop it,
                        # stay on the one still delivering, and come back for
                        # another in a few seconds.
                        _LOGGER.debug(
                            "VD1: replacement showed no keyframe, keeping the "
                            "current session"
                        )
                        await self._close_session(replacement)
                        renew_in = RENEW_RETRY
                        continue

            await self._close_session(session)
            session = replacement
            if session is not None and head:
                with contextlib.suppress(Exception):
                    ffmpeg.stdin.write(head)
            if session is None:
                self._reconnecting = True
                deadline = time.monotonic() + RECONNECT_BUDGET
                _LOGGER.debug("VD1: no session in hand, going back for more")

        if session is not None:
            await self._close_session(session)
        if self._ffmpeg is ffmpeg:
            _LOGGER.debug("VD1: the peephole stopped sending, ending the run")
            self._loop.create_task(self._reset(ffmpeg))

    async def _open_session(self, host: str, password: str) -> tuple:
        """One authenticated stream session, with its upkeep running."""
        reader, writer = await self._connect_stream(host, password)
        upkeep = self._loop.create_task(self._keepalive(writer, host))
        self._last_output = time.monotonic()
        self._stall_grace = time.monotonic() + RECONNECT_GRACE
        # The ceiling on the keyframe gate runs from here, not from the start
        # of the wake-up: a wake that takes ten seconds would otherwise have
        # spent it before a single byte arrived.
        self._sync_since = time.monotonic()
        _LOGGER.debug("VD1: local stream connected, feeding ffmpeg")
        if not self._streaming:
            self._mark(86, 98, 2.0, "waiting for pictures out of ffmpeg")
        return reader, writer, upkeep

    @staticmethod
    async def _close_session(session: tuple) -> None:
        _reader, writer, upkeep = session
        upkeep.cancel()
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()

    async def _feed_from(
        self, reader, ffmpeg, renew_at: float, switch=None
    ) -> bool:
        """Pictures from one session. True if it was cut, False if it is due.

        Returning on the renewal deadline leaves the connection alive, so the
        caller can line up its replacement before letting this one go.
        """
        buffer = bytearray()
        behind = False
        while self._ffmpeg is ffmpeg:
            if switch is not None and switch.done():
                return False  # the replacement has reached its keyframe
            if time.monotonic() >= renew_at:
                return False
            try:
                chunk = await asyncio.wait_for(reader.read(65536), timeout=2.0)
            except asyncio.TimeoutError:
                continue
            if not chunk:
                return True

            # Never let ffmpeg's pace decide how fast we read. Waiting on
            # drain() stopped us emptying the socket, the peephole's send
            # window filled, and it dropped the session. Read on regardless;
            # if the encoder falls far enough behind, feed it nothing for a
            # while and pick up again at the next keyframe.
            pending = 0
            with contextlib.suppress(Exception):
                pending = ffmpeg.stdin.transport.get_write_buffer_size()
            if pending > WRITE_BACKLOG_MAX:
                if not behind:
                    _LOGGER.warning(
                        "VD1: ffmpeg is %.1f MB behind; skipping frames to "
                        "keep the session", pending / 1048576
                    )
                    behind = True
                    buffer.clear()
                continue
            if behind:
                behind = False
                self._synced = False  # resume cleanly on the next keyframe
                self._sync_since = time.monotonic()
                _LOGGER.debug("VD1: ffmpeg caught up, resyncing")

            buffer += chunk
            self._demux(buffer, ffmpeg.stdin)
        return True

    async def _connect_stream(self, host: str, password: str):
        """One session, or a failure -- but never neither.

        The whole of it is under a timeout because three of the awaits inside
        have no bound of their own. ``open_connection`` waits out the
        kernel's SYN retries, two minutes or so, against a host that has gone
        off the network -- which is exactly what a peephole lifted off its
        mount does. ``drain`` waits on a peer whose window never opens, and
        ``wait_closed`` is inside a ``suppress`` that catches the exception it
        will not raise. Any one of them held this call open past the loop's
        own deadline, which is only looked at between attempts, and a pump
        stuck here neither opens a session nor reports that it could not:
        silence with no failure in the log, which is precisely what the
        owner's log shows.
        """
        self._opening = None
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT):
                return await self._attempt_connect(host, password)
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise OSError(
                f"the peephole granted no session in {CONNECT_TIMEOUT:.0f} s"
            ) from exc
        finally:
            # Giving up mid-attempt -- the timeout above, or the pipeline
            # being torn down -- leaves the socket it was using open, and
            # this peephole allows one session: a leaked one makes the next
            # attempt fail too, which is the outage this was meant to end.
            # Cleared by the attempt itself the moment it hands a connection
            # back, so a session that succeeded is never closed here.
            left, self._opening = self._opening, None
            if left is not None:
                left.close()

    async def _attempt_connect(self, host: str, password: str):
        last_exc: Exception | None = None
        deadline = time.monotonic() + CONNECT_TIMEOUT
        while time.monotonic() < deadline:
            try:
                reader, writer = await asyncio.open_connection(host, VIDEO_PORT)
                self._opening = writer
                writer.write(_play(host, 1, None))
                await writer.drain()
                headers = await self._read_headers(reader)
                realm = _quoted(_header(headers, "WWW-Authenticate"), "realm")
                nonce = _quoted(_header(headers, "WWW-Authenticate"), "nonce")
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()
                if not (realm and nonce):
                    raise OSError("no Digest challenge")

                reader, writer = await asyncio.open_connection(host, VIDEO_PORT)
                self._opening = writer
                auth = (
                    f'Digest username="{LOCAL_USER}", realm="{realm}", '
                    f'nonce="{nonce}", uri="{URI}", '
                    f'response="{_digest(realm, nonce, password)}"'
                )
                writer.write(_play(host, 2, auth))
                await writer.drain()
                headers = await self._read_headers(reader)
                first = headers.splitlines()[0] if headers else ""
                if "200" not in first:
                    writer.close()
                    raise OSError(f"PLAY refused: {first}")
                self._session_id = _header(headers, "Session-Id")
                _LOGGER.debug(
                    "VD1: session %s, upkeep every %s s announced",
                    self._session_id or "(none given)",
                    _header(headers, "KeepLive-Time") or "?",
                )
                sdp_len = int(_header(headers, "Private-Length") or 0)
                await self._skip(reader, sdp_len)
                # Handed over: from here the session belongs to the pump,
                # which closes it with ``_close_session``.
                self._opening = None
                return reader, writer
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                failed, self._opening = self._opening, None
                if failed is not None:
                    failed.close()
                await asyncio.sleep(1.0)
        raise last_exc or OSError("stream not opened")

    @staticmethod
    async def _read_headers(reader: asyncio.StreamReader) -> str:
        buf = b""
        while b"\r\n\r\n" not in buf and len(buf) < 65536:
            chunk = await asyncio.wait_for(reader.read(4096), timeout=8)
            if not chunk:
                break
            buf += chunk
        return buf.split(b"\r\n\r\n", 1)[0].decode("latin-1")

    @staticmethod
    async def _skip(reader: asyncio.StreamReader, count: int) -> None:
        while count > 0:
            chunk = await reader.read(min(count, 16384))
            if not chunk:
                return
            count -= len(chunk)

    async def _keepalive(self, writer: asyncio.StreamWriter, host: str) -> None:
        cseq = 2
        while True:
            await asyncio.sleep(KEEPALIVE)
            cseq += 1
            try:
                writer.write(
                    _play(host, cseq, None, method="2", session=self._session_id)
                )
                await writer.drain()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("VD1: session upkeep stopped: %s", exc)
                return

    @staticmethod
    def _keyframe_offset(payload: bytes) -> int | None:
        """Where a group of pictures opens in this payload, if it does."""
        pos = payload.find(DHAV_MAGIC)
        while pos != -1:
            if len(payload) > pos + 4 and payload[pos + 4] == DHAV_KEYFRAME:
                return pos
            pos = payload.find(DHAV_MAGIC, pos + 1)
        return None

    @staticmethod
    def _strip_transport(buffer: bytearray) -> list[bytes]:
        """Pull whole DHAV payloads out of the transport framing."""
        payloads: list[bytes] = []
        while True:
            if bytes(buffer[:8]) == b"HTTP/1.1":
                end = buffer.find(b"\r\n\r\n")
                if end == -1:
                    return payloads
                del buffer[: end + 4]
                continue
            if len(buffer) < FRAME_HEADER:
                return payloads
            if buffer[0] != FRAME_MARKER:
                nxt = buffer.find(bytes([FRAME_MARKER]), 1)
                if nxt == -1:
                    buffer.clear()
                    return payloads
                del buffer[:nxt]
                continue
            length = struct.unpack(">I", bytes(buffer[2:6]))[0]
            if length > 4 * 1024 * 1024:
                del buffer[:1]
                continue
            if len(buffer) < FRAME_HEADER + length:
                return payloads
            payloads.append(bytes(buffer[FRAME_HEADER : FRAME_HEADER + length]))
            del buffer[: FRAME_HEADER + length]

    def _demux(self, buffer: bytearray, out) -> None:
        for payload in self._strip_transport(buffer):
            # We join a running stream, so the first frames usually belong to
            # a group of pictures whose I-frame is already gone. Handing them
            # to ffmpeg produces nothing but "Could not find ref with POC" and
            # "Error constructing the frame RPS" — hundreds of lines a second
            # — until the next I-frame arrives and the decoder recovers. So
            # wait for that I-frame instead, and start there.
            if not self._synced:
                offset = self._keyframe_offset(payload)
                if offset is None:
                    # Never wait on this forever. ffmpeg recovers from a
                    # mid-group entry on its own — noisily, but it recovers —
                    # whereas a gate that never opens freezes the picture for
                    # good.
                    if time.monotonic() - self._sync_since < KEYFRAME_WAIT_MAX:
                        continue
                    _LOGGER.debug("VD1: no keyframe in time, feeding anyway")
                    self._synced = True
                else:
                    self._synced = True
                    _LOGGER.debug("VD1: keyframe found, decoding from here")
                    payload = payload[offset:]

            with contextlib.suppress(Exception):
                out.write(payload)

    async def _prime(self, reader) -> bytes:
        """Let a fresh session run up to its first keyframe, and return it.

        Switching to a new session at an arbitrary point leaves the decoder
        with nothing it can use until the peephole's next I-frame, which is
        close to four seconds away — the freeze seen at every handover. Read
        the new session here while the old one keeps feeding, and hand back
        its stream from the keyframe onward so the switch lands on a picture.
        """
        buffer = bytearray()
        collected = bytearray()
        deadline = time.monotonic() + PRIME_TIMEOUT
        while time.monotonic() < deadline:
            try:
                chunk = await asyncio.wait_for(reader.read(65536), timeout=2.0)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                break
            if not chunk:
                break
            buffer += chunk
            for payload in self._strip_transport(buffer):
                collected += payload
            offset = self._keyframe_offset(bytes(collected))
            if offset is not None:
                return bytes(collected[offset:])
        return b""

    async def _stop(self) -> None:
        if (
            self._gate is not None
            and self._pipeline_since
            and not self._streaming
            and not self._closed
        ):
            # A run that got as far as a pipeline and produced no picture at
            # all. That, and only that, is what the gate counts: a start that
            # never reached ffmpeg -- no wake-ups left, a port that stayed
            # shut -- is a device asleep, which this integration already has
            # words and a limiter for, and counting it here would leave the
            # peephole shut out for the one reason that has nothing to do
            # with it being able to see.
            self._gate.start_failed(self._phase)
        self._pipeline_since = 0.0
        self._waking = False
        self._streaming = False
        self._mark(0, 0, 1.0, "stopped")
        if self._pump:
            self._pump.cancel()
            self._pump = None
        if self._fanout:
            self._fanout.cancel()
            self._fanout = None
        if self._ffmpeg:
            with contextlib.suppress(ProcessLookupError):
                self._ffmpeg.terminate()
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(self._ffmpeg.wait(), timeout=5)
            self._ffmpeg = None
        for queue in list(self._subscribers):
            _wake(queue)
        _LOGGER.debug("VD1: stream stopped, device will sleep")
        # Not after shutdown: the config entry is gone, and the callback would
        # ask a dismantled coordinator to refresh.
        if self._on_stopped is not None and not self._closed:
            self._loop.create_task(self._on_stopped())

    async def async_shutdown(self) -> None:
        self._closed = True
        if self._prewarm:
            self._prewarm.cancel()
            self._prewarm = None
        async with self._lock:
            if self._cooldown_task:
                self._cooldown_task.cancel()
            # `_stop` is what wakes the readers: it puts `None` into every
            # queue still in `_subscribers`. Clearing first left it nothing
            # to put into, so a reader parked on `queue.get()` waited for
            # ever. The `cancel()` that used to release one was removed in
            # Task 5, and rightly -- cancelling a subscriber is what strands
            # its queue in the first place. So the order is the fix: wake
            # them, then forget them.
            await self._stop()
            self._subscribers.clear()
            self._viewers.clear()
