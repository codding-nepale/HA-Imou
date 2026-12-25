"""Record the peephole to this Home Assistant's own disk.

A recording is a viewer like any other. It asks the one shared pipeline to
come up, waits until a real picture flows, holds the pipeline awake for the
length of the clip and lets go of it. It never opens a session of its own to
the device: the peephole closes its session at sixty seconds and then turns
connections away for minutes, so a second reader would break the live view.

Clips are written to ``<media>/imou_vd1_local/<slug>/AAAA-MM-JJ/HH-MM-SS.mp4``,
named from Home Assistant's local clock -- ``retention`` reads the dates back
on that same clock, so naming from anything else would skew the age bound.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from homeassistant.components.stream.const import (
    ATTR_STREAMS,
    DOMAIN as STREAM_DOMAIN,
    RECORDER_PROVIDER,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv
from homeassistant.util import dt as dt_util
from homeassistant.util import slugify
import probatio

from .const import (
    CODEC_COPY,
    CONF_VIDEO_CODEC,
    DEFAULT_VIDEO_CODEC,
    DOMAIN,
    EVENT_RECORDING_FAILED,
    PREWARM_TIMEOUT,
    RETRY_AFTER,
)
from .coordinator import STATE
from .estimate import battery_cost
from .retention import async_sweep
from .store import VD1Store

_LOGGER = logging.getLogger(__name__)

MEDIA_SUBDIR = "imou_vd1_local"
# One clip may not run for longer than an hour: a mistyped duration must not
# be able to fill the disk before the sweep ever gets a say.
MAX_CLIP_SECONDS = 3600
RECORD_SCHEMA = {
    "duration": probatio.All(cv.positive_int, probatio.Range(max=MAX_CLIP_SECONDS))
}
# Asked of the stream's buffer, which only exists on a stream that was
# already reading -- the one ``trigger.py`` holds ready. Home Assistant takes
# ``min(lookback / segment + 1, 5)`` segments of it, and a default instance
# runs low-latency HLS with a six-second target, so ten seconds asks for two:
# about twelve seconds before the trigger fired, eight with LL-HLS off.
# Over-asking costs nothing, Home Assistant clamps it. A stream opened for
# the occasion has no buffer at all and the whole block is skipped.
LOOKBACK = 10
# Battery readings kept in memory, oldest dropped first. Only readings that
# differ from the one before are kept, so this is far more than a battery can
# show between two charges -- and an instance left running for months still
# cannot grow the list without bound.
MAX_BATTERY_SAMPLES = 200
# The battery reading inside the official device model, and the attribute of
# the model that holds all its readings.
BATTERY = "battery"
SENSORS = "sensors"

_DATA = f"{DOMAIN}_recording"


class VD1Recorder:
    """Records clips for one config entry."""

    def __init__(
        self, hass: HomeAssistant, runtime, store: VD1Store, entry_id: str
    ) -> None:
        self._hass = hass
        self._runtime = runtime
        self._store = store
        self._entry_id = entry_id
        self._task: asyncio.Task[Path | None] | None = None
        self._stream: Any = None
        self._continuous: asyncio.Task[None] | None = None
        self._since: str | None = None
        self._missed = 0
        self._last_error: str | None = None
        self._last_error_at: str | None = None
        # (when, percent, awake seconds so far). The running total is stored
        # with each reading rather than kept on its own: once the deque starts
        # dropping its oldest readings, a lone total would still count the
        # hours they covered and make an hour awake look cheaper than it is.
        self._battery: deque[tuple[datetime, int, float]] = deque(
            maxlen=MAX_BATTERY_SAMPLES
        )
        self._awake = 0.0
        # How many things are keeping the peephole awake at once, and since
        # when the current stretch has been running. A clip recorded inside a
        # ``hold_ready`` is two holds over one stretch of awake time, and that
        # stretch is owed to the battery once, not twice.
        self._holds = 0
        self._hold_since: datetime | None = None

    @property
    def store(self) -> VD1Store:
        return self._store

    def root(self) -> Path:
        """The folder this entry's clips live in."""
        return self._root()

    async def async_sweep(self) -> None:
        """Apply the retention bounds now (after a clip, and on a timer).

        Also where a long hold is settled, because this is the one regular
        tick an entry has: ``hold_ready`` left on for a week never reaches a
        count of zero on its own, and the one setting the battery figure
        exists to warn about would be the one setting it could never see.
        """
        self.hold_settle()
        await self._sweep(self._store.settings(self._entry_id))

    # -- what the page and the automations may read --------------------------

    def status(self) -> dict[str, Any]:
        return {
            "recording": self._since is not None,
            "since": self._since,
            "missed": self._missed,
            "last_error": self._last_error,
            "last_error_at": self._last_error_at,
            "battery_cost": self._battery_cost(),
        }

    # -- one clip -------------------------------------------------------------

    async def async_record(self, seconds: int | None = None) -> Path | None:
        """Record one clip; returns its path, or None if there is none.

        Asking while a clip is being recorded joins it: a second reader of the
        pipeline would be a second session to the device.
        """
        task = self._task
        if task is None or task.done():
            task = self._task = self._hass.loop.create_task(self._record(seconds))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                return None  # stopped before there was a clip
            raise

    async def async_stop(self) -> bool:
        """End what is recording now, continuous mode included."""
        running = self._task is not None and not self._task.done()
        looping = self._continuous is not None
        await self.async_stop_continuous()
        await self._stop_clip()
        return running or looping

    async def _stop_clip(self) -> None:
        task = self._task
        if task is None or task.done():
            return
        stream = self._stream
        recorder = stream.outputs().get(RECORDER_PROVIDER) if stream else None
        if recorder is not None:
            # Let the writer finish: the file is closed properly, not cut.
            await stream.remove_provider(recorder)
        else:
            task.cancel()  # still waiting for the picture
        await asyncio.wait({task})

    async def _record(self, seconds: int | None) -> Path | None:
        settings = self._store.settings(self._entry_id)
        seconds = seconds or settings["clip_seconds"]
        # Asked before anything is spent. A peephole that cannot show the
        # door is not going to record it either, and the two attempts below
        # cost it a wake-up each and the owner seventy-five seconds of
        # waiting before saying so -- which is what the three missed
        # recordings of 25 December were made of. The reason is kept where
        # the page shows it, in place of "the camera did not come up".
        if (why := self._blocked()) is not None:
            self._miss(why)
            return None
        try:
            for attempt in (0, 1):
                if await self._wake(seconds):
                    break
                if attempt == 0:
                    _LOGGER.debug(
                        "VD1: no picture for the recording, trying once more in "
                        "%.0f s",
                        RETRY_AFTER,
                    )
                    await asyncio.sleep(RETRY_AFTER)
            else:
                self._miss("the camera did not come up")
                return None
            path = await self._write(seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._miss(str(exc) or type(exc).__name__)
            return None
        finally:
            self._since = None
        # A clip that came out whole ends the trouble: the last problem is
        # not what is happening now.
        self._last_error = self._last_error_at = None
        # The file is closed: only now may the sweep look at the folder.
        await self._sweep(settings)
        return path

    def _blocked(self) -> str | None:
        """Why this clip should not even be attempted, or None to go ahead.

        None whenever there is no gate at all, which is the same rule the
        gate itself keeps: not knowing is never a reason to refuse. Asked of
        the class first, like ``_sensors`` above, so that a runtime without
        one answers quietly instead of raising inside a recording.
        """
        gate = getattr(self._runtime, "gate", None)
        return None if gate is None else gate.excuse()

    async def _wake(self, seconds: int) -> bool:
        stream = self._runtime.stream
        if not await stream.async_prewarm(timeout=PREWARM_TIMEOUT):
            return False
        # Real bytes flow. Nothing more is asked of the pipeline: the stream
        # opened for the clip reads its HTTP view for as long as it records,
        # which is a viewer that lets go by itself. A longer hold could not be
        # cut short when the clip ends early, and would leave the peephole
        # awake with nobody watching.
        return True

    async def _write(self, seconds: int) -> Path:
        now = dt_util.now()
        path = self._root() / f"{now:%Y-%m-%d}" / f"{now:%H-%M-%S}.mp4"
        held = self._held_stream()
        stream = held or self._open_stream(self.source_url())
        self._stream = stream
        self._since = now.isoformat()
        self.hold_began()
        try:
            await stream.async_record(str(path), duration=seconds, lookback=LOOKBACK)
            size = await self._hass.async_add_executor_job(_size, path)
            if not size:
                raise RuntimeError("the recording produced no file")
        except BaseException:
            # A clip that did not come out whole is not left to fill the disk
            # unseen: neither it nor Home Assistant's temporary file stay.
            for leftover in (path, path.with_name(path.name + ".tmp")):
                with contextlib.suppress(OSError):
                    leftover.unlink(missing_ok=True)
            raise
        finally:
            self._stream = None
            if held is None:
                # Only what this clip opened is closed. A held stream belongs
                # to the trigger, which is still holding the peephole ready
                # on somebody's behalf and will let go in its own time.
                await self._close(stream)
            self.hold_ended()
        return path

    def _held_stream(self):
        """The stream the trigger is holding ready, or None.

        The seconds before a trigger fired exist only in the buffer of a
        stream that was already reading, and this device makes those seconds
        the ones worth having: movement reaches Home Assistant through the
        Imou cloud, so the word always arrives after the fact. A stream
        opened for the occasion has no buffer at all.
        """
        # Imported here, not at the top: trigger imports panel, and panel
        # imports this module.
        try:
            from .trigger import warm_stream

            return warm_stream(self._hass, self._entry_id)
        except Exception as exc:  # noqa: BLE001
            # A pre-roll is a nicety; a clip is not.
            _LOGGER.debug("VD1: could not ask for a stream held ready: %s", exc)
            return None

    def source_url(self) -> str:
        """The address a clip will read. Always H.264: raw H.265 is a file no
        browser will play.

        Public because the stream held ready has to read exactly this one:
        segments buffered from another address would be prepended to a file
        in a different codec.
        """
        entry = self._hass.config_entries.async_get_entry(self._entry_id)
        codec = (
            entry.options.get(CONF_VIDEO_CODEC, DEFAULT_VIDEO_CODEC)
            if entry
            else DEFAULT_VIDEO_CODEC
        )
        if codec == CODEC_COPY:
            return self._runtime.assistant_url
        return self._runtime.stream_url

    def _root(self) -> Path:
        media = self._hass.config.media_dirs.get("local")
        if not media:
            # A Home Assistant error, not a bare one: the three websocket
            # commands that ask for this folder have no handler of their own,
            # and anything else reaches the page as "Unknown error" with a
            # stack trace in the log -- while the recording path, through
            # ``_miss``, says what is actually wrong.
            raise HomeAssistantError("no media folder is configured")
        # Keyed on the device id, never on the name. A name is typed into the
        # Imou app: it is neither unique nor fixed. Two peepholes called the
        # same thing would share one folder, and then one entry's sweep --
        # which knows only its own keep-marks -- would delete clips the other
        # had pinned, which is the one thing pinning promises. A rename would
        # be worse still: at the next reload the whole library would be
        # orphaned, invisible to the page and outside both retention bounds,
        # on a disk whose filling takes Home Assistant down with it. Nothing
        # here needs to read well -- the page shows the entry's own title.
        device_id = self._runtime.coordinator.device_id
        return Path(media) / MEDIA_SUBDIR / (
            slugify(device_id) or slugify(self._entry_id)
        )

    def _open_stream(self, url: str):
        from homeassistant.components.camera.prefs import DynamicStreamSettings
        from homeassistant.components.stream import create_stream

        return create_stream(
            self._hass, url, {}, DynamicStreamSettings(), stream_label=DOMAIN
        )

    async def _close(self, stream) -> None:
        with contextlib.suppress(Exception):
            await stream.stop()
        streams = self._hass.data.get(STREAM_DOMAIN, {}).get(ATTR_STREAMS)
        if streams is not None and stream in streams:
            streams.remove(stream)

    async def _sweep(self, settings: dict[str, Any]) -> None:
        try:
            await async_sweep(
                self._hass,
                self._root(),
                self._store.kept(self._entry_id),
                settings["keep_days"],
                settings["keep_gigabytes"],
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("VD1: could not clean up old clips: %s", exc)

    def _miss(self, reason: str) -> None:
        # The stream addresses carry the access token: never repeat them.
        for url in (self._runtime.assistant_url, self._runtime.stream_url):
            reason = reason.replace(url, "<stream>")
        self._missed += 1
        self._last_error = reason
        self._last_error_at = dt_util.now().isoformat()
        _LOGGER.warning("VD1: a recording was missed: %s", reason)
        self._hass.bus.async_fire(
            EVENT_RECORDING_FAILED,
            {"entry_id": self._entry_id, "reason": reason},
        )

    # -- what holding the device awake costs its battery -----------------------

    def _battery_cost(self) -> list[float] | None:
        """``[low, high]`` percent of battery per hour awake, or None.

        None is the honest answer until the readings say otherwise, and the
        page words it: a figure nobody measured has no place on the screen
        that warns about keeping a battery device awake.

        Each reading carries the awake seconds counted up to it, so an
        estimate works out for itself how much of every interval was spent
        awake. Trimming the oldest readings away cannot disturb that: only
        differences between two kept readings are ever read.
        """
        try:
            cost = battery_cost(list(self._battery))
        except Exception as exc:  # noqa: BLE001
            # This rides inside the status the whole page is built from:
            # losing the figure is a shame, losing the page is a bug.
            _LOGGER.debug("VD1: could not work out the battery cost: %s", exc)
            return None
        return None if cost is None else [cost[0], cost[1]]

    def _sensors(self) -> dict[str, Any]:
        """The device model's sensors, empty when the model has none.

        Asked of the class first on purpose: ``getattr`` with a default also
        swallows an AttributeError raised from inside a real ``sensors``, and
        would turn a bug in the device model into a quiet "no reading".
        """
        data = self._runtime.coordinator.data
        if data is None:
            return {}
        if not hasattr(type(data), SENSORS) and SENSORS not in getattr(
            data, "__dict__", {}
        ):
            return {}  # a model with no sensors at all: ordinary, and quiet
        return data.sensors or {}

    def _level(self) -> int | None:
        """The battery as the last cloud poll left it, or None.

        Only what the coordinator already holds is read: asking the device
        would wake it, and waking it is the very thing this figure warns
        about. The model may carry no battery at all, or no value yet.
        """
        value = (self._sensors().get(BATTERY) or {}).get(STATE)
        try:
            # The cloud reports it as a number or as text.
            level = int(float(value))
        except (TypeError, ValueError, OverflowError):
            return None
        if not 0 <= level <= 100:
            # Not a percent, so not a reading. A spurious 255 kept as one
            # would be read as a vast fall, and then as a vast charge on the
            # way back -- the fall counted, the charge discarded, the high
            # end of the range poisoned for as long as the reading is kept.
            _LOGGER.debug("VD1: battery reported as %r, which is no percent", value)
            return None
        return level

    def _observe(self, when: datetime) -> None:
        """Note the battery, at a moment a hold is what keeps it awake."""
        level = self._level()
        if level is None:
            return
        if self._battery and self._battery[-1][1] == level:
            # The reading only moves one percent at a time, hours apart.
            # Keeping the ones that changed dates each step by when it first
            # showed, rather than by whichever clip happened to straddle it.
            return
        if not self._battery:
            # Awake seconds count from the first reading there is something
            # to compare against; what was held awake before it has none.
            self._awake = 0.0
        self._battery.append((when, level, self._awake))

    def hold_began(self) -> None:
        """Count one more thing keeping the peephole awake.

        Public, because a clip is no longer the only one: ``trigger.py``
        holds the device ready with no clip running, and those seconds cost
        the same battery as a clip's. Were they left out, every clip would
        read dearer than it is -- a cost is a fall divided by awake time, and
        the fall would be divided by a fraction of the hours that caused it.

        Pair every call with ``hold_ended``, in a ``finally``: a hold whose
        end is lost leaves the count above zero, and the stretch it opened
        then runs until some later hold closes it, banking hours nobody was
        recording. That reads *cheap*, which is the wrong way to be wrong.

        The wake-up before a clip is still not counted: it may fail and bring
        nothing up. Leaving it out under-counts the awake seconds, which
        mostly costs answers (an interval that looks less awake than it was
        is thrown out rather than mis-read) and otherwise reads a shade dear,
        by around two percent on ten-minute segments. Dear is the right way
        to be wrong here; it is still worth saying out loud in a file whose
        whole argument is about not overstating.
        """
        self._holds += 1
        self.hold_settle()

    def hold_ended(self) -> None:
        """One fewer thing keeping it awake; the stretch so far is banked.

        An end with no beginning cannot push the count below zero. It would
        never climb back to zero if it could, and the awake seconds would
        quietly stop being counted from then on.
        """
        self._holds = max(0, self._holds - 1)
        self.hold_settle()

    def hold_settle(self) -> None:
        """Bank the awake stretch that has just ended, and open the next.

        Called at every change in the count, not only when the last hold lets
        go, for two reasons. Overlap: a clip inside a ``hold_ready`` is two
        holds over one stretch of awake time, and settling at each change
        banks that stretch exactly once, by whichever hold closed it.
        Silence: a ``hold_ready`` left on for days never reaches a count of
        zero, so without a settle in between it would bank nothing and read
        no battery at all -- see ``async_sweep``, which settles on a timer.

        Never raises: the figure this feeds is never worth a lost clip.
        """
        try:
            now = dt_util.now()
            if self._hold_since is not None:
                # max(): Home Assistant's local clock can step back, over a
                # correction or an hour of daylight saving, and a stretch of
                # negative length would hand back seconds already banked.
                self._awake += max(0.0, (now - self._hold_since).total_seconds())
            self._hold_since = now if self._holds else None
            self._observe(now)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: could not account for the hold: %s", exc)

    # -- continuous ------------------------------------------------------------

    async def async_start_continuous(self) -> None:
        if self._continuous is None or self._continuous.done():
            self._continuous = self._hass.loop.create_task(self._loop())

    async def async_stop_continuous(self) -> None:
        loop, self._continuous = self._continuous, None
        if loop is None:
            return
        loop.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await loop
        await self._stop_clip()

    async def _loop(self) -> None:
        while True:
            seconds = self._store.settings(self._entry_id)["segment_seconds"]
            if await self.async_record(seconds) is None:
                # A segment that could not start is not retried at once: a
                # device with good reasons to be silent is left alone for a
                # whole segment before the next try.
                await asyncio.sleep(seconds)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


async def async_recorder_for(
    hass: HomeAssistant, runtime, entry_id: str
) -> VD1Recorder:
    """The recorder of this entry, made on first use.

    One store for the instance, one recorder per entry. A recorder left over
    from before a reload points at a pipeline that is gone, so it is replaced.
    """
    data = hass.data.setdefault(
        _DATA, {"lock": asyncio.Lock(), "store": None, "recorders": {}}
    )
    async with data["lock"]:
        if data["store"] is None:
            store = VD1Store(hass)
            await store.async_load()
            data["store"] = store
        recorder = data["recorders"].get(entry_id)
        if recorder is None or recorder._runtime is not runtime:
            if recorder is not None:
                await recorder.async_stop()
            recorder = VD1Recorder(hass, runtime, data["store"], entry_id)
            data["recorders"][entry_id] = recorder
        return recorder


async def async_release_recorder(hass: HomeAssistant, entry_id: str) -> None:
    """Stop and forget this entry's recorder, its continuous loop included."""
    data = hass.data.get(_DATA)
    if not data:
        return
    async with data["lock"]:
        recorder = data["recorders"].pop(entry_id, None)
    if recorder is not None:
        await recorder.async_stop()
