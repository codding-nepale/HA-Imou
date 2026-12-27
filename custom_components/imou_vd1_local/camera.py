"""Camera entity: local live view, with a saved last frame and a wake
percentage overlay while the stream is coming up."""

from __future__ import annotations

import io
import logging
import subprocess
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

from homeassistant.components.camera import (
    Camera,
    CameraEntityFeature,
    WebRTCClientConfiguration,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant, SupportsResponse, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_platform
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_track_time_interval
from datetime import timedelta

from . import VD1Runtime
from .const import (
    ATTR_BLOCKED,
    ATTR_PERCENT,
    ATTR_PHASE,
    ATTR_PREPARES,
    ATTR_WARMING,
    CONF_FACE_DEBUG,
    FACE_DEBUG_DATA,
    DOMAIN,
    FACE_OVERLAY_SECONDS,
    PREPARE_GRACE,
    PREWARM_ASSISTANT_TIMEOUT,
    PREWARM_VIEW_TIMEOUT,
    PROBE_ANALYZEDURATION,
    PROBE_SIZE,
    SERVICE_CAPABILITIES,
    SERVICE_PREPARE,
    SERVICE_RECORD,
    SERVICE_STOP_RECORD,
)
from .entity import VD1Entity
from .levels import track
from .recorder import RECORD_SCHEMA, async_recorder_for

if TYPE_CHECKING:
    from .vision.detect import Face
    from .vision.verdict import Verdict

_LOGGER = logging.getLogger(__name__)
SNAPSHOT_INTERVAL = timedelta(seconds=15)
# Home Assistant asks for a still this often when it serves the camera as a
# still stream. Twice a second is what turns the loading screen into an
# animation instead of a frozen picture.
# Four stills a second. At two the spinner jumped a hundred and eighty
# degrees between frames, which reads as a freeze rather than a turn.
FRAME_INTERVAL = 0.25
# A turn every two seconds: forty-five degrees per frame at that rate,
# slow enough to follow and fast enough to look alive.
SPINNER_PERIOD = 2.0
# While the peephole wakes, push the state this often so the interface
# fetches a new picture even on the paths that only refresh on a change.
WAKING_TICK = timedelta(milliseconds=500)
# Lower bound between two real frame grabs, each of which spawns ffmpeg.
GRAB_INTERVAL = 5.0
# The loading screen is drawn at this width: it is redrawn twice a second, and
# re-encoding a 2880-pixel-wide JPEG that often would cost far more than it is
# worth for a placeholder.
OVERLAY_WIDTH = 1280


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    runtime: VD1Runtime = hass.data[DOMAIN][entry.entry_id]
    primary = VD1Camera(runtime)
    async_add_entities([primary, VD1AssistantCamera(runtime, primary)])

    # The debug camera exists only while its toggle in the panel is on; a
    # change of it reloads the entry (panel.py), which brings this back here.
    # This is the one setting that creates and destroys an entity, so it is
    # the one that has to tidy up: left in the registry, the camera would stay
    # as a name a dashboard or an automation can be pointed at and that will
    # never answer.
    # `get`, not `[]`: on an installation with no Supervisor there is no
    # add-on, so no face recognition at all, and the setting is not in the
    # table to be read. Absent reads as off, which is what takes the camera
    # off the registry below rather than leaving a stale name behind.
    recorder = await async_recorder_for(hass, runtime, entry.entry_id)
    if recorder.store.settings(entry.entry_id).get(CONF_FACE_DEBUG):
        async_add_entities([VD1FaceDebugCamera(runtime, primary)])
    else:
        registry = er.async_get(hass)
        if old := registry.async_get_entity_id(
            "camera", DOMAIN, _face_debug_id(runtime)
        ):
            registry.async_remove(old)

    # All four are registered on the whole camera platform, and the debug
    # camera sits on that platform without being able to do any of them.
    # `required_features` is what tells them apart: the cameras for use
    # carry STREAM, the debug one carries nothing. Named outright it is
    # refused in words; aimed at every camera at once it is passed by and
    # the rest of the call still goes through. Without this, Home Assistant
    # reaches for a method that is not there and the automation stops on an
    # AttributeError.
    for_use = [CameraEntityFeature.STREAM]

    # Preparing belongs to the camera, not to a button beside it: it is the
    # same peephole, the same pipeline, and a dashboard card for a camera is
    # bound to the camera. So it is an action on this entity.
    entity_platform.async_get_current_platform().async_register_entity_service(
        SERVICE_PREPARE, None, "async_prepare", required_features=for_use
    )
    # Recording is an action on the camera as well, for the same reason.
    entity_platform.async_get_current_platform().async_register_entity_service(
        SERVICE_RECORD, RECORD_SCHEMA, "async_record", required_features=for_use
    )
    entity_platform.async_get_current_platform().async_register_entity_service(
        SERVICE_STOP_RECORD,
        None,
        "async_stop_record",
        required_features=for_use,
    )
    # Not an action on the peephole at all: it asks the cloud what this
    # model says it can do, and hands the answer back. It exists because a
    # setting that refuses without saying why leaves nobody anywhere to go.
    entity_platform.async_get_current_platform().async_register_entity_service(
        SERVICE_CAPABILITIES,
        None,
        "async_capabilities",
        required_features=for_use,
        supports_response=SupportsResponse.ONLY,
    )


class VD1Camera(VD1Entity, Camera):
    """Local live view. Pipeline runs only while the HTTP stream is read."""

    _attr_name = None
    _attr_supported_features = CameraEntityFeature.STREAM
    _attr_frame_interval = FRAME_INTERVAL

    def __init__(self, runtime: VD1Runtime) -> None:
        VD1Entity.__init__(self, runtime.coordinator)
        Camera.__init__(self)
        self._runtime = runtime
        self._attr_unique_id = f"{runtime.coordinator.device_id}_camera"
        self._last_image: bytes | None = None
        self._last_grab = 0.0
        # The running exposure estimate, carried from one still to the next
        # so that a visitor crossing the frame cannot move the levels on his
        # own. A value, not an object: see vision/exposure.py.
        self._levels_held = None
        # Blurred backdrop of the loading screen, kept between frames: it only
        # changes when a new picture is saved.
        self._overlay_src: bytes | None = None
        self._overlay_base = None
        # Whether the last tick saw it coming up, so the moment it stops
        # gets published too.
        self._was_waking = False

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self._register_snapshot_timer()

    def _register_snapshot_timer(self) -> None:
        # Keep a fresh last frame while streaming, so the card still shows the
        # last view once the device sleeps again.
        self.async_on_remove(
            async_track_time_interval(self.hass, self._snapshot, SNAPSHOT_INTERVAL)
        )
        # And keep the loading screen moving: some of the interface only asks
        # for a new picture when the entity says something changed, so a
        # still image would simply sit there.
        self.async_on_remove(
            async_track_time_interval(self.hass, self._tick_while_waking, WAKING_TICK)
        )

    @callback
    def _tick_while_waking(self, _now) -> None:
        waking = self._runtime.stream.is_waking
        # And once more on the way down. Writing only while waking meant the
        # last state ever published still said the peephole was coming up,
        # so the loading screen laid over the player had nothing to tell it
        # the wait was over and stayed there on top of the video.
        if waking or self._was_waking:
            self.async_write_ha_state()
        self._was_waking = waking

    async def _snapshot(self, _now) -> None:
        if self._runtime.stream.is_streaming:
            self._last_grab = time.monotonic()
            await self._async_grab()

    async def _async_grab(self) -> None:
        """One still: kept for the card, and read for what the light is doing."""
        frame = await self.hass.async_add_executor_job(
            self._grab_frame, f"{self._runtime.stream_url}?tap=1"
        )
        if not frame:
            return
        self._last_image = frame
        await self._async_follow_light(frame)

    async def _async_follow_light(self, frame: bytes) -> None:
        """Keep the veil correction in step with the setting and the light."""
        entry_id = self.coordinator.config_entry.entry_id
        recorder = await async_recorder_for(self.hass, self._runtime, entry_id)
        if not recorder.store.settings(entry_id)["steady_light"]:
            # Switched off: put the encoders back exactly where they were,
            # rather than leaving the last correction behind for ever.
            self._levels_held = None
            self._runtime.stream.set_levels(None)
            return
        await self.hass.async_add_executor_job(self._read_levels, frame)

    def _read_levels(self, jpeg: bytes) -> None:
        """Measure the still, and leave the correction for the next encoder.

        Off the event loop: it decodes a picture of up to 2880x1620. The
        result is not applied to this pipeline but to the one that opens
        next -- ffmpeg takes its filter graph at start-up, and restarting an
        encoder to change it would show the viewer a glitch.
        """
        try:
            import numpy as np
            from PIL import Image

            # Blue first, which is the order the vision layer counts in.
            picture = Image.open(io.BytesIO(jpeg)).convert("RGB")
            frame = np.asarray(picture)[:, :, ::-1].copy()
        except Exception as exc:  # noqa: BLE001 - a still is never worth the view
            _LOGGER.debug("VD1: could not read a still for its levels: %s", exc)
            return
        read = track(frame, self._levels_held, time.monotonic())
        if read is None:
            return
        self._levels_held, chain = read
        self._runtime.stream.set_levels(chain)

    @property
    def extra_state_attributes(self) -> dict[str, bool | int | str]:
        """Say that this camera can be made ready, and how far along it is.

        A dashboard card for a camera is bound to the camera, and that is
        the card a pointer comes to rest on before the click. The first flag
        is how the interface knows that resting there is worth something,
        with no entity id for anyone to write into a card.

        The rest is the waiting, told as it happens. The picture carries the
        same figures painted into it, but a picture is fetched once and then
        sits there: open the live view a second too early and you watch a
        frozen number. These travel the connection the interface already
        holds open, so the screen can count up by itself, smoothly, and get
        out of the way the moment there is video. They are published only
        while the peephole is coming up — a handful of seconds at a time,
        rather than a figure changing twice a second for ever.

        And when there is a reason not to ask anything of the peephole at
        all, that reason, in a sentence. It belongs here rather than only in
        a log: the card is where somebody looks when the doorway does not
        appear, and what they met before was a spinner that turned for
        twenty-eight seconds and then stopped meaning anything.

        See frontend/prepare.js.
        """
        stream = self._runtime.stream
        blocked = self._runtime.gate.excuse() if self._runtime.gate else None
        if not stream.is_waking:
            return (
                {ATTR_PREPARES: True}
                if blocked is None
                else {ATTR_PREPARES: True, ATTR_BLOCKED: blocked}
            )
        return {
            ATTR_PREPARES: True,
            ATTR_WARMING: True,
            ATTR_PERCENT: stream.wake_progress,
            ATTR_PHASE: stream.phase,
        }

    async def async_prepare(self) -> None:
        """Bring the live view up now, and hold it ready for a short while.

        Returns at once: the warm-up runs on its own, the thumbnail shows
        how far along it is, and the peephole goes back to sleep by itself
        if nobody comes to watch.
        """
        # Said out loud, because a warm-up already under way looks exactly
        # like one that never started: without this there is no way to tell
        # a pointer that reached the peephole from one that did not.
        _LOGGER.debug("VD1: asked to get ready (%s)", self.entity_id)
        await self._runtime.stream.async_prewarm(timeout=0.0, grace=PREPARE_GRACE)

    @property
    def is_streaming(self) -> bool:
        # Reflect the real pipeline so the state reads "streaming" while live
        # (instead of a static idle).
        return self._runtime.stream.is_streaming

    async def async_record(self, duration: int | None = None) -> None:
        """Record a clip to this Home Assistant; see recorder.py."""
        recorder = await async_recorder_for(
            self.hass, self._runtime, self.coordinator.config_entry.entry_id
        )
        await recorder.async_record(duration)

    async def async_stop_record(self) -> None:
        """End the recording in progress, if there is one."""
        recorder = await async_recorder_for(
            self.hass, self._runtime, self.coordinator.config_entry.entry_id
        )
        await recorder.async_stop()

    async def async_capabilities(self) -> dict:
        """What this model says it can do, in a form safe to paste.

        For the moment a setting refuses and nobody can say why: a VD1
        takes one value for its power mode, so always-on video cannot be
        left that way, and which property does leave it differs by model.
        Property names, whether each may be written, and the values each
        accepts. No device id, no address, no token.

        The subscription is reported beside them, because the other way
        this integration goes quiet is the cloud agreeing to send nothing
        -- and from the outside that looks exactly like a peephole that
        never detects anything.
        """
        cloud = self._runtime.cloud
        report = await cloud.async_capability_report(self.coordinator.device_id)
        try:
            report["subscription"] = await cloud.async_describe_message_callback()
        except Exception as exc:  # noqa: BLE001
            report["subscription"] = f"unreadable ({exc})"
        return report

    async def stream_source(self) -> str | None:
        """Start the pipeline, then hand the URL over without lingering.

        This call is on a short leash: Home Assistant allows it ten
        seconds flat and answers the interface with "Timeout getting
        stream source" the moment it runs over. A cold start takes longer
        than that on its own -- cloud wake, local connection, the
        peephole's next keyframe -- so waiting it out here turned every
        first click into a failure the interface then retried, which is
        where the thirty to forty seconds came from.

        So wait only long enough to come back hot when the peephole is
        already up, and otherwise let go. The warm-up carries on in the
        background, and the stream worker that opens this URL has its own
        thirty seconds, which the view spends holding the connection open
        until real video arrives.
        """
        if not await self._runtime.stream.async_prewarm(
            timeout=PREWARM_VIEW_TIMEOUT
        ):
            _LOGGER.debug("VD1: handing over a stream that is still warming up")
        return self._runtime.stream_url

    async def async_camera_image(
        self, width: int | None = None, height: int | None = None
    ) -> bytes | None:
        """Still image. Never wakes the device.

        - waking: the loading screen, redrawn on every call so it animates;
        - streaming: the saved frame, refreshed at most every GRAB_INTERVAL;
        - idle: the last saved frame.

        Home Assistant calls this twice a second while it serves the still
        stream, so nothing here may spawn a process on every call.
        """
        stream = self._runtime.stream
        if stream.is_waking:
            return await self.hass.async_add_executor_job(
                self._overlay, self._last_image, stream.wake_progress
            )
        if stream.is_streaming:
            now = time.monotonic()
            if now - self._last_grab >= GRAB_INTERVAL:
                self._last_grab = now
                await self._async_grab()
        return self._last_image

    @staticmethod
    def _grab_frame(url: str) -> bytes | None:
        try:
            out = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    # Same bounded probe as the pipeline: ffmpeg's default
                    # 5 s analysis would eat half the timeout below.
                    "-analyzeduration", PROBE_ANALYZEDURATION,
                    "-probesize", PROBE_SIZE,
                    "-i", url, "-frames:v", "1",
                    "-f", "image2", "-c:v", "mjpeg", "pipe:1",
                ],
                capture_output=True,
                timeout=10,
                check=False,
            )
            return out.stdout or None
        except (subprocess.TimeoutExpired, OSError):
            return None

    def _backdrop(self, last_image: bytes | None):
        """Blurred, darkened, downscaled backdrop — built once, then reused.

        Rebuilding this on every frame would mean decoding, blurring and
        rescaling a 2880×1620 JPEG twice a second. It only changes when a new
        picture is saved, so it is cached against the bytes it came from.
        """
        from PIL import Image, ImageFilter

        if self._overlay_base is not None and self._overlay_src is last_image:
            return self._overlay_base

        if last_image:
            base = Image.open(io.BytesIO(last_image)).convert("RGB")
            if base.width > OVERLAY_WIDTH:
                height = round(base.height * OVERLAY_WIDTH / base.width)
                base = base.resize((OVERLAY_WIDTH, height), Image.BILINEAR)
            base = base.filter(ImageFilter.GaussianBlur(6))
            base = Image.blend(base, Image.new("RGB", base.size, (0, 0, 0)), 0.45)
        else:
            base = Image.new("RGB", (OVERLAY_WIDTH, OVERLAY_WIDTH * 9 // 16), (18, 18, 18))

        self._overlay_src = last_image
        self._overlay_base = base
        return base

    def _overlay(self, last_image: bytes | None, percent: int) -> bytes | None:
        """The loading screen: percentage, progress bar, and a spinning arc.

        The arc is driven by the clock rather than by the percentage, so the
        screen keeps moving through a step that takes its time — a stalled
        number on a still picture reads as a freeze, not as waiting.
        """
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return last_image

        try:
            base = self._backdrop(last_image)
        except Exception:  # noqa: BLE001 - a corrupt saved frame must not break the view
            base = Image.new("RGB", (OVERLAY_WIDTH, OVERLAY_WIDTH * 9 // 16), (18, 18, 18))

        img = base.copy()
        draw = ImageDraw.Draw(img)
        w, h = img.size
        orange = (232, 147, 19)  # Imou brand orange

        text = f"{percent}%"
        try:
            from PIL import ImageFont

            font = ImageFont.load_default(size=int(h * 0.18))
        except Exception:  # noqa: BLE001
            font = None
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        cx, cy = w / 2, h / 2
        draw.text(
            (cx - tw / 2, cy - th / 2 - bbox[1]), text, fill=(255, 255, 255), font=font
        )

        # Arc turning at one revolution per second, independent of progress.
        radius = h * 0.24  # rings the number without reaching the bar
        start = (time.monotonic() / SPINNER_PERIOD * 360) % 360
        draw.arc(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            start=start,
            end=start + 90,
            fill=orange,
            width=max(3, int(h * 0.012)),
        )

        bar_w = int(w * 0.5)
        bx = int(cx - bar_w / 2)
        by = int(h * 0.88)
        thickness = max(6, int(h * 0.014))
        draw.rounded_rectangle(
            [bx, by, bx + bar_w, by + thickness], radius=thickness // 2,
            fill=(70, 70, 70),
        )
        filled = int(bar_w * max(0, min(100, percent)) / 100)
        if filled > 0:
            draw.rounded_rectangle(
                [bx, by, bx + filled, by + thickness], radius=thickness // 2,
                fill=orange,
            )

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return buf.getvalue()


class VD1AssistantCamera(VD1Camera):
    """The same peephole, in the shape voice assistants expect.

    Expose *this* entity to Alexa, Google or HomeKit rather than the main
    one: it is 1280×720 H.264 with a silent AAC track, the format their
    hardware insists on. The main camera keeps the full resolution for
    everything else, and only one pipeline ever runs — this entity feeds off
    the same one.

    Kept out of sight: it is plumbing for the assistants, not a second
    camera to put on a dashboard. Hidden in the registry, and deliberately
    *not* attached to the VD1 device — Home Assistant lists every entity of
    a device on its page, hidden ones included, where it would sit forever
    labelled "(Hidden) · Streaming" with nothing for anyone to do about it.

    It still appears under the integration's entities if you go looking, and
    that is where to unhide it should you ever want to watch it.

    WebRTC is left attached on purpose. Home Assistant 2026.11 added
    `Alexa.RTCSessionController`, and that is the interface an Echo Show
    now uses for live view; Home Assistant advertises it only when this
    entity's capabilities carry `StreamType.WEB_RTC`, which it reads once,
    at discovery time. Suppressing the provider to force HLS left Alexa
    holding `Alexa.CameraStreamController` alone: it asked for a playlist,
    was handed a working one, and never once fetched it. The HLS session
    below stays as the fallback for clients that do still read it.
    """

    # has_entity_name would prefix the device name, and there is no device
    # here; the name is spelled out so the entity id stays readable.
    _attr_has_entity_name = False
    _attr_entity_registry_visible_default = False

    def __init__(self, runtime: VD1Runtime, primary: VD1Camera) -> None:
        super().__init__(runtime)
        self._primary = primary
        self._attr_unique_id = f"{runtime.coordinator.device_id}_camera_assistant"
        device = runtime.coordinator.data
        name = device.device_name if device else "Imou VD1"
        self._attr_name = f"{name} assistants"

    @property
    def device_info(self) -> None:
        """No device on purpose — see the class docstring."""
        return None

    def _register_snapshot_timer(self) -> None:
        """No timer here: the main camera already keeps the frame we show."""

    async def async_camera_image(
        self, width: int | None = None, height: int | None = None
    ) -> bytes | None:
        return await self._primary.async_camera_image(width, height)

    @callback
    def _async_get_webrtc_client_configuration(self) -> WebRTCClientConfiguration:
        """Offer Alexa a relay alongside our own addresses.

        Home Assistant appends the instance-wide ICE servers to whatever
        this returns, so putting the relay here keeps it to this entity
        and leaves every other camera on the instance negotiating exactly
        as it did before.

        Without it, the only candidates on offer are this machine's own
        addresses. An Echo Show on another subnet, reaching Home Assistant
        only by its public name, cannot use a single one of them.
        """
        config = super()._async_get_webrtc_client_configuration()
        if (turn := self._runtime.turn) is not None:
            config.configuration.ice_servers.extend(turn.ice_servers())
        return config

    async def async_create_stream(self):
        """Hand out our own MPEG-TS playlist instead of Home Assistant's.

        Home Assistant's HLS is fragmented MP4 — `init.mp4` and `.m4s` — and
        an Echo Show will not play it, as it showed by fetching the playlist
        and then reporting the view unavailable. The camera helper only asks
        a stream for `add_provider`, `start` and `endpoint_url`, so a small
        stand-in is enough to point Alexa at MPEG-TS instead.
        """
        # This is also the first word we get that an assistant wants to
        # look: it arrives with the directive, well before anything fetches
        # a segment. So the warm-up starts here rather than on the first
        # fetch, and the chain is held ready for a while — the peephole needs
        # twelve seconds to produce a picture, and an Echo Show that finds an
        # empty playlist does not wait that long: it reports the camera
        # unavailable and comes back a minute later, cold again.
        await self._runtime.stream.async_prewarm(
            timeout=PREWARM_ASSISTANT_TIMEOUT, grace=PREPARE_GRACE
        )
        return _AssistantStream(self._runtime)

    async def stream_source(self) -> str | None:
        # Never make an assistant wait. Its directive has a budget of a few
        # seconds; blocking through a cold start the way the main camera
        # does gets the Echo Show answering "the camera is not responding,
        # a problem occurred with the device's skill". So give the warm-up a
        # brief head start — instant when the peephole is already awake —
        # then hand the URL over and let it finish in the background.
        if not await self._runtime.stream.async_prewarm(
            # Spelled out, so this and async_create_stream above cannot drift
            # apart: an assistant that asks twice should get the same hold
            # both times.
            timeout=PREWARM_ASSISTANT_TIMEOUT,
            grace=PREPARE_GRACE,
        ):
            _LOGGER.debug("VD1: assistant served a stream that is still warming up")
        return self._runtime.assistant_url


def _face_debug_id(runtime: VD1Runtime) -> str:
    return f"{runtime.coordinator.device_id}_camera_face_debug"


class VD1FaceDebugCamera(VD1Entity, Camera):
    """What the face engine saw, for working out why. For debugging, not use.

    **The only picture anything is drawn on**, and it carries a person's name:
    a snapshot of this entity, a notification attaching it or a dashboard
    showing it takes the name along. The peephole's own cameras are never
    drawn on, so nothing pointed at them can.

    **Diagnostic on purpose, do not tidy it away**: Home Assistant does not
    expose a diagnostic entity to voice assistants unless somebody asks for
    it, which keeps an Echo Show from being handed this picture.
    """

    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_translation_key = "face_debug"

    def __init__(self, runtime: VD1Runtime, primary: VD1Camera) -> None:
        VD1Entity.__init__(self, runtime.coordinator)
        Camera.__init__(self)
        self._runtime = runtime
        self._primary = primary
        self._attr_unique_id = _face_debug_id(runtime)
        # What the engine last saw, and when.
        self._sighting: tuple | None = None

    async def async_added_to_hass(self) -> None:
        """Say where this camera is, so a run can hand it what it saw.

        By device rather than by entry: a run holds the runtime, and the
        runtime holds the coordinator that knows the device. Put here and
        taken away below, so the shelf is empty exactly when the option is
        off and the entity does not exist.
        """
        await super().async_added_to_hass()
        self.hass.data.setdefault(FACE_DEBUG_DATA, {})[
            self._runtime.coordinator.device_id
        ] = self

    async def async_will_remove_from_hass(self) -> None:
        self.hass.data.get(FACE_DEBUG_DATA, {}).pop(
            self._runtime.coordinator.device_id, None
        )
        await super().async_will_remove_from_hass()

    @callback
    def show_sighting(
        self,
        faces: Sequence[Face],
        verdict: Verdict,
        name: str | None,
        frame_width: int,
        captured: float,
    ) -> None:
        """Puts what the engine saw on the stills of the next few seconds.

        ``frame_width`` is how wide the frames the engine was given were,
        and the scale is worked out from it **here**, against the still
        this camera is about to draw on. The caller cannot do that sum: the
        still's width depends on the encoder settings in force at the
        moment it is served, and a scale decided earlier would put every
        box in the wrong place with nothing to show that it had. ``captured`` is when the frames were taken, on
        ``time.monotonic``, and not when the answer came: the age written
        beside the box is counted from it. Pass the judged face alone for the
        verdict and the name to be written. Held in memory and nowhere else.
        """
        self._sighting = (
            tuple(faces), verdict, name, int(frame_width), captured,
            time.monotonic(),
        )

    async def async_camera_image(
        self, width: int | None = None, height: int | None = None
    ) -> bytes | None:
        """The peephole's still, with what was seen on it."""
        # Asked before the still is made, with no await in between: the
        # loading screen is nothing the engine saw.
        waking = self._runtime.stream.is_waking
        image = await self._primary.async_camera_image(width, height)
        if waking or not image or self._sighting is None:
            return image
        faces, verdict, name, frame_width, captured, shown = self._sighting
        now = time.monotonic()
        if now - shown > FACE_OVERLAY_SECONDS:
            self._sighting = None
            return image
        return await self.hass.async_add_executor_job(
            self._draw_sighting,
            image,
            faces,
            verdict,
            name,
            frame_width,
            now - captured,
        )

    @staticmethod
    def _draw_sighting(
        jpeg: bytes,
        faces: tuple[Face, ...],
        verdict: Verdict,
        name: str | None,
        frame_width: int,
        age: float,
    ) -> bytes:
        """A new JPEG with the overlay, or ``jpeg`` itself if it cannot be."""
        try:
            # Imported here: they bring numpy, and only this needs it.
            import numpy as np
            from PIL import Image

            from .face import overlay

            picture = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
            # Said here, from the two widths that really exist, and never
            # guessed: one pixel of the frames the engine saw is this many
            # pixels of the still about to be drawn on.
            #
            # No guard of its own against a width of nought or less:
            # `overlay.draw` refuses any scale that is not positive, and
            # that refusal is where the rule lives. A second copy here
            # would be a second place for it to drift.
            drawn = overlay.draw(
                picture[:, :, ::-1],
                faces,
                verdict,
                name,
                picture.shape[1] / frame_width,
                age=age,
            )
            out = io.BytesIO()
            Image.fromarray(drawn[:, :, ::-1].copy()).save(
                out, format="JPEG", quality=90
            )
            return out.getvalue()
        except Exception as exc:  # noqa: BLE001 - a debug picture, never the view
            # The kind only: what was being drawn carries a name.
            _LOGGER.debug("VD1: no face overlay, %s", type(exc).__name__)
            return jpeg


class _AssistantStream:
    """Stand-in for a Home Assistant Stream, serving our own HLS.

    Only the handful of methods `camera.helper.async_stream_endpoint_url`
    touches: it adds a provider, starts the stream, and asks for its URL.
    """

    def __init__(self, runtime: VD1Runtime) -> None:
        self._runtime = runtime
        self._url: str | None = None

    def add_provider(self, fmt: str, timeout: int | None = None) -> None:
        """Nothing to add: this stream only ever speaks HLS."""

    async def start(self) -> None:
        self._url = await self._runtime.hls.async_open()

    async def stop(self) -> None:
        """Sessions retire by themselves once nobody fetches them."""

    def endpoint_url(self, fmt: str) -> str:
        if self._url is None:
            raise HomeAssistantError("VD1 assistant stream was not started")
        return self._url
