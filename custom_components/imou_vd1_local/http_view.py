"""HTTP view that serves the local MPEG-TS stream to go2rtc / HA's stream.

The URL carries an unguessable token and the view skips Home Assistant's
authentication, so that the stream worker and go2rtc can fetch it internally;
callers from outside the local network are refused regardless of the token.
The HTTP connection is the viewer lifecycle: it opens the pipeline on connect
and releases it on disconnect, after which the device sleeps.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import logging

from aiohttp import web
from homeassistant.components.http import HomeAssistantView

from .charge import Refused
from .const import FIRST_CHUNK_BUDGET, PROBE_ANALYZEDURATION, PROBE_SIZE
from .local_stream import QUEUE_MAX, VD1Stream

_LOGGER = logging.getLogger(__name__)

# The shape voice assistants agree on: H.264 Main, 1280x720, AAC audio.
# Home Assistant advertises exactly this to Alexa (alexa/capabilities.py
# declares HLS 1280x720 H264 AAC); Google's displays and HomeKit want the
# same H.264 baseline. Anything else is a promise their hardware will hold
# us to, even when a phone app lets it slide.
# A holding picture, encoded to the same shape the assistant stream will
# carry. It is written into the encoder first so the endpoint answers with
# real video within a second: go2rtc is given five seconds to negotiate
# WebRTC and Home Assistant's HLS worker thirty, while waking the peephole
# alone takes eight. Everything is scaled to 1280x720 before the encoder, so
# the switch from this to live pictures never changes its input geometry.
FILLER_SECONDS = "30"
FILLER_ARGS = [
    "ffmpeg", "-hide_banner", "-loglevel", "error",
    "-f", "lavfi", "-i", "color=c=0x101010:s=1280x720:r=10",
    "-t", FILLER_SECONDS,
    "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
    "-crf", "30", "-g", "10",
    "-profile:v", "main", "-level", "4.0", "-pix_fmt", "yuv420p", "-an",
    "-f", "mpegts", "-muxdelay", "0.1", "pipe:1",
]

ASSISTANT_ARGS = [
    "ffmpeg", "-hide_banner", "-loglevel", "warning",
    # The input switches from the holding picture to the live stream, which
    # restarts timestamps; regenerate them rather than trip over the jump.
    "-fflags", "+genpts+igndts",
    "-analyzeduration", PROBE_ANALYZEDURATION, "-probesize", PROBE_SIZE,
    "-f", "mpegts", "-i", "pipe:0",
    # The peephole has no microphone, but the advertised configuration
    # includes AAC, so a silent track is what makes the contract true.
    "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=44100",
    "-vf", "scale=1280:720",
    "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
    "-crf", "23", "-g", "10",  # a keyframe a second: the least delay a
    # segmented format allows, at about a third more bitrate on a link that
    # never leaves the machine.
    "-profile:v", "main", "-level", "4.0", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "64k",
    "-shortest",
    "-f", "mpegts", "-muxdelay", "0.1", "pipe:1",
]


def _is_local_caller(request: web.Request) -> bool:
    """True when the request comes from this machine or the local network.

    The token alone is not enough to keep this endpoint private: Home
    Assistant writes the full stream URL — token included — into every stream
    worker log line, and those logs get pasted into issues and forums. On an
    instance published through a tunnel or reverse proxy, a leaked token would
    hand a live view of the doorway to anyone on the internet. The readers we
    serve (HA's stream worker, go2rtc) are always local, so refusing anything
    that is not makes the leak harmless.
    """
    try:
        addr = ipaddress.ip_address(request.remote or "")
    except ValueError:
        return False
    return addr.is_loopback or addr.is_private or addr.is_link_local


_FILLER_CACHE: bytes | None = None


async def async_filler() -> bytes:
    """The holding picture, encoded once and kept for every later viewer."""
    global _FILLER_CACHE  # noqa: PLW0603 - one process-wide clip, built lazily
    if _FILLER_CACHE is None:
        proc = await asyncio.create_subprocess_exec(
            *FILLER_ARGS,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        data, _ = await proc.communicate()
        _FILLER_CACHE = data or b""
        _LOGGER.debug("VD1: holding picture ready (%d bytes)", len(_FILLER_CACHE))
    return _FILLER_CACHE


async def async_feed(stream: VD1Stream, proc: asyncio.subprocess.Process) -> None:
    """Hold an encoder fed: the waiting picture first, then live video.

    Without this an encoder stays silent through the cold start — eight
    seconds to wake the peephole, then the local connection and the probes —
    and every reader gives up long before the first frame. Here it has
    pictures from the first second, so the stream is negotiable immediately
    and simply turns into the real view.
    """
    assert proc.stdin is not None
    # Bounded, and dropping the oldest when full, exactly as the fan-out
    # does. An unbounded queue here would quietly undo that cap: a slow
    # encoder would let this grow at the bitrate of the stream, with nothing
    # to stop it.
    queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=QUEUE_MAX)

    def offer(item: bytes | None) -> None:
        if queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                queue.get_nowait()  # drop oldest, stay live
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(item)

    async def pull() -> None:
        try:
            async for chunk in stream.subscribe():
                offer(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: encoder source ended: %s", exc)
        finally:
            offer(None)

    puller = asyncio.get_running_loop().create_task(pull())
    try:
        filler = await async_filler()
        # MPEG-TS packets are 188 bytes; never split one. Roughly half a
        # second of the holding picture per turn keeps it near real time.
        step = max(188, (len(filler) // (int(FILLER_SECONDS) * 2) // 188) * 188)
        sent = 0
        chunk: bytes | None = None
        while True:
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=0.5)
                break
            except asyncio.TimeoutError:
                if sent < len(filler):
                    proc.stdin.write(filler[sent : sent + step])
                    await proc.stdin.drain()
                    sent += step
        _LOGGER.debug("VD1: live pictures reached the encoder")
        while chunk is not None:
            proc.stdin.write(chunk)
            await proc.stdin.drain()
            chunk = await queue.get()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        _LOGGER.debug("VD1: encoder feed ended: %s", exc)
    finally:
        puller.cancel()
        with contextlib.suppress(Exception):
            proc.stdin.close()


class VD1WatchView(HomeAssistantView):
    """Replays one clip as a stream of pictures, each with its faces boxed.

    **Why a stream of pictures and not a video file.** Encoding a video
    means finishing before anything is shown, and the thing to show is
    precisely that the engine is working: boxes appearing on people as
    the clip plays. ``multipart/x-mixed-replace`` is what a browser
    renders in an ``<img>`` without a player, a codec or a script, and
    it begins the moment the first frame is drawn.

    Behind a **signed path** rather than a secret of our own. An ``<img>``
    cannot carry a bearer token, and Home Assistant already mints
    short-lived signed URLs tied to the asking user for exactly this.
    """

    url = "/api/imou_vd1_local/watch/{entry_id}/{name:.+}"
    name = "api:imou_vd1_local:watch"
    requires_auth = True

    #: **How many replays may run at once, for the whole instance.** A
    #: signed URL is a bearer capability for ten minutes: whoever holds
    #: one -- out of a proxy log, a screenshot, a shared screen -- can
    #: open it again. Each replay forks an ffmpeg, holds tens of
    #: megabytes of raw frames and queues a draw on **Home Assistant's
    #: own executor**, the one every other integration uses. Two is one
    #: more than anybody watches at a time, and a hundred is a denial of
    #: service against the whole house.
    AT_ONCE = 2

    #: How many are running now. **A count rather than a semaphore**, and
    #: the difference matters: a semaphore can only be *asked* whether it
    #: is locked, and between that question and taking a place there is an
    #: await where every waiting request sees room. Counted, the test and
    #: the claim sit together with nothing between them, so the third
    #: request really is turned away rather than quietly queued.
    running = 0

    async def get(
        self, request: web.Request, entry_id: str, name: str
    ) -> web.StreamResponse:
        from .panel import clip_to_watch

        return await _replay(
            request, lambda hass: clip_to_watch(hass, entry_id, name)
        )


class VD1LiveWatchView(HomeAssistantView):
    """The door itself, live, with every face boxed as it is found.

    The replay's twin, and deliberately the same class underneath: a
    view of a recording that disagreed with a view of the door would be
    worth nothing. What differs is where the frames come from and when
    it ends -- see ``watching.at_the_door``.
    """

    url = "/api/imou_vd1_local/live/{entry_id}"
    name = "api:imou_vd1_local:live"
    requires_auth = True

    async def get(self, request: web.Request, entry_id: str) -> web.StreamResponse:
        from .panel import live_to_watch

        return await _replay(request, lambda hass: live_to_watch(hass, entry_id))


async def _replay(request: web.Request, make) -> web.StreamResponse:
    """One boxed stream, whether of a recording or of the door itself.

    One body on purpose: the two differ in where their frames come from
    and in when they end, and in nothing else. Written twice, the rights
    they are behind and the bound on how many may run would drift.
    """
    hass = request.app["hass"]
    user = request.get("hass_user")
    # Admin, like every other door onto the recogniser's innards. The
    # signature proves who asked; this decides whether they may.
    if user is None or not user.is_admin:
        raise web.HTTPNotFound
    if VD1WatchView.running >= VD1WatchView.AT_ONCE:
        # Before any work at all: refusing after forking an ffmpeg would
        # be the cost without the video. And said rather than queued -- a
        # page waiting behind two other views looks exactly like the
        # fault this was written to fix.
        raise web.HTTPServiceUnavailable(
            text="too many replays are already running"
        )
    # Claimed before anything can fail, and given back in one place: a
    # door that refused to open and kept the key would turn every later
    # caller away for ever.
    VD1WatchView.running += 1
    try:
        try:
            ready = await make(hass)
        except LookupError:
            raise web.HTTPNotFound from None

        response = web.StreamResponse(
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            }
        )
        await response.prepare(request)
        try:
            # Closed here rather than whenever the garbage collector gets
            # to it: the `finally` inside it is what kills the ffmpeg and
            # stops the looking, and a reader that walks away must not
            # leave either running.
            async with contextlib.aclosing(ready) as pictures:
                async for picture in pictures:
                    await response.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(picture)).encode()
                        + b"\r\n\r\n" + picture + b"\r\n"
                    )
        except (ConnectionResetError, asyncio.CancelledError):
            raise
        except Exception:  # noqa: BLE001
            # The page is watching a video. A fault here ends it; it does
            # not deserve a traceback in a log nobody reads, and there is
            # nothing to say to a response already half sent.
            _LOGGER.debug("VD1: a boxed stream ended early", exc_info=True)
    finally:
        VD1WatchView.running -= 1
    return response


class VD1StreamView(HomeAssistantView):
    """Streams MPEG-TS from one VD1 pipeline."""

    requires_auth = False
    cors_allowed = True

    def __init__(self, token: str, stream: VD1Stream) -> None:
        self._token = token
        self._stream = stream
        self.url = f"/api/imou_vd1_local/{token}"
        self.name = f"api:imou_vd1_local:{token}"

    async def get(self, request: web.Request) -> web.StreamResponse:
        if not _is_local_caller(request):
            _LOGGER.warning(
                "VD1: refused a non-local request for the stream from %s",
                request.remote,
            )
            # 404, not 403: a remote prober learns nothing about the path.
            raise web.HTTPNotFound

        # The response headers are held back until the first byte of video is
        # actually in hand. Sending "200 OK" straight away and then staying
        # silent through the cold start is what made Home Assistant's stream
        # worker sit on a dead connection until its 30 s budget ran out
        # ("Immediate exit requested"). A failure now surfaces as a plain 503,
        # which the consumer reports immediately and legibly.
        # "?tap=1" is the snapshot grabber: it reads along, but must not wake
        # the peephole nor keep it from going back to sleep.
        keepalive = request.query.get("tap") != "1"
        response: web.StreamResponse | None = None
        try:
            async with contextlib.aclosing(
                self._stream.subscribe(keepalive=keepalive)
            ) as chunks:
                # Give up before the reader does. A cold start that drags on —
                # a peephole slow to wake, a local connection that will not
                # open — used to leave this silent past the thirty seconds
                # Home Assistant's worker allows, which it reports as an
                # opaque "Immediate exit requested" and then retries, forever.
                # Answering 503 first says what happened, and backs it off
                # just the same.
                try:
                    async with asyncio.timeout(FIRST_CHUNK_BUDGET):
                        first = await anext(chunks)
                except (TimeoutError, StopAsyncIteration):
                    _LOGGER.warning(
                        "VD1: no video within %.0f s, giving up before the "
                        "reader does; stalled while %s (%d%%)",
                        FIRST_CHUNK_BUDGET,
                        self._stream.phase,
                        self._stream.wake_progress,
                    )
                    raise web.HTTPServiceUnavailable(
                        text="VD1 stream did not start in time"
                    ) from None

                response = web.StreamResponse()
                response.content_type = self._stream.content_type
                await response.prepare(request)
                await response.write(first)
                async for chunk in chunks:
                    await response.write(chunk)
        except Refused as refusal:
            # The one answer worth giving quickly. Before this, a peephole
            # that could not show the door kept the connection for
            # twenty-eight seconds and then handed the worker a 5XX with
            # nothing in it, which it retried, for ever. The sentence goes in
            # the body so whoever reads the stream -- a browser, a worker's
            # log, a curl from the owner -- gets the reason itself.
            _LOGGER.debug("VD1: refused the live view: %s", refusal.why)
            raise web.HTTPServiceUnavailable(text=refusal.why) from None
        except (ConnectionResetError, ConnectionError):
            pass
        except web.HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1 stream view ended: %s", exc)

        if response is None:
            raise web.HTTPServiceUnavailable(text="VD1 stream unavailable")
        return response


class VD1AssistantStreamView(HomeAssistantView):
    """The same live view, re-encoded into what voice assistants expect.

    Home Assistant advertises exactly one camera configuration to a voice
    assistant — for Alexa, HLS 1280×720 H.264 with AAC audio — and then
    serves whatever the camera happens to produce. Phone apps play anything
    they can decode, so the mismatch goes unnoticed there; the dedicated
    hardware holds the promise. An Echo Show, for one, fails with a
    connection error when it meets a 2880×1620 stream with no audio track
    at all.

    So this endpoint re-encodes to that common shape, silent AAC track
    included. It is a second encode, but a cheap one (measured at 9.6× real
    time on two cores: decoding H.264 costs far less than the HEVC decode
    already paid upstream), and it only runs while an assistant is watching.
    """

    requires_auth = False
    cors_allowed = True

    # One encoder per request, so the count is capped: a reconnect may briefly
    # overlap with the connection it replaces, nothing beyond that.
    MAX_ENCODERS = 2

    def __init__(self, token: str, stream: VD1Stream) -> None:
        self._stream = stream
        self._encoders = 0
        self.url = f"/api/imou_vd1_local/{token}/assistant"
        self.name = f"api:imou_vd1_local:{token}:assistant"

    async def get(self, request: web.Request) -> web.StreamResponse:
        if not _is_local_caller(request):
            _LOGGER.warning(
                "VD1: refused a non-local request for the assistant stream from %s",
                request.remote,
            )
            raise web.HTTPNotFound

        if self._encoders >= self.MAX_ENCODERS:
            _LOGGER.warning("VD1: too many assistant streams at once, refusing")
            raise web.HTTPServiceUnavailable(text="VD1 assistant stream busy")
        self._encoders += 1
        try:
            return await self._stream_to(request)
        finally:
            self._encoders -= 1

    async def _stream_to(self, request: web.Request) -> web.StreamResponse:
        proc = await asyncio.create_subprocess_exec(
            *ASSISTANT_ARGS,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        feeder = asyncio.get_running_loop().create_task(async_feed(self._stream, proc))
        response: web.StreamResponse | None = None
        try:
            assert proc.stdout is not None
            while True:
                chunk = await proc.stdout.read(32768)
                if not chunk:
                    break
                if response is None:
                    response = web.StreamResponse()
                    response.content_type = "video/mp2t"
                    await response.prepare(request)
                await response.write(chunk)
        except (ConnectionResetError, ConnectionError):
            pass
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1 assistant stream view ended: %s", exc)
        finally:
            feeder.cancel()
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                # An encoder that ignores SIGTERM would otherwise outlive the
                # request and hold a slot for good.
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("VD1: assistant encoder teardown: %s", exc)

        if response is None:
            _LOGGER.warning("VD1: the assistant stream produced nothing")
            raise web.HTTPServiceUnavailable(text="VD1 assistant stream unavailable")
        return response


