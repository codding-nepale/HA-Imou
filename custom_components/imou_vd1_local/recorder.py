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
from datetime import datetime
from pathlib import Path
from typing import Any

from homeassistant.components.stream.const import (
    ATTR_STREAMS,
    DOMAIN as STREAM_DOMAIN,
    RECORDER_PROVIDER,
)
from homeassistant.core import HomeAssistant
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
# Asked of the stream's buffer: Home Assistant clamps it to what is really
# there, and a stream we open for the occasion has none.
LOOKBACK = 0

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

    @property
    def store(self) -> VD1Store:
        return self._store

    def root(self) -> Path:
        """The folder this entry's clips live in."""
        return self._root()

    async def async_sweep(self) -> None:
        """Apply the retention bounds now (after a clip, and on a timer)."""
        await self._sweep(self._store.settings(self._entry_id))

    # -- what the page and the automations may read --------------------------

    def status(self) -> dict[str, Any]:
        return {
            "recording": self._since is not None,
            "since": self._since,
            "missed": self._missed,
            "last_error": self._last_error,
            "last_error_at": self._last_error_at,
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
        stream = self._open_stream(self._source_url())
        self._stream = stream
        self._since = now.isoformat()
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
            await self._close(stream)
        return path

    def _source_url(self) -> str:
        """Always H.264: raw H.265 is a file no browser will play."""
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
            raise RuntimeError("no media folder is configured")
        data = self._runtime.coordinator.data
        name = data.device_name if data else None
        slug = slugify(name or "") or slugify(self._runtime.coordinator.device_id)
        return Path(media) / MEDIA_SUBDIR / slug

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
