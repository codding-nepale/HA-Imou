"""What ``look`` does; it is offered by the package, which says why here.

It takes a few seconds of the peephole, has the worker judge them, and gives
back a ``Verdict``, **only while the peephole is in always-on video**. The
owner's condition, in his words: "la cam doit etre en AOV obligatoirement".

Nothing heavyweight is imported here: ``client``, ``frames`` and ``vision``
bring numpy, and arrive at the first run that gets as far as needing them.

Nothing here reads whether the feature is switched on, there being no switch
yet: whoever calls ``look`` has decided that it is.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect

from ..const import (
    DOMAIN,
    FACE_BARS_FILE,
    FACE_DATA,
    FACE_LOOK_SECONDS,
    FACE_MAX_TEXT,
    FACE_MAX_WAITING,
    FACE_MODELS,
    POWER_MODE_AOV,
    POWER_MODE_DATA,
    SIGNAL_POWER_MODE,
)
from ..push import _signal

if TYPE_CHECKING:
    from ..vision.verdict import Verdict

_LOGGER = logging.getLogger(__name__)

# What a run needs, none of it imported before one does.
_ENGINE = (
    ".client",
    ".frames",
    "..vision.conditions",
    "..vision.fetch",
    "..vision.verdict",
)
# At most about this many frames are read to tell daylight from infrared.
_LIGHT_SAMPLE = 15


class _Run:
    """One call of ``look`` in hand, and why it was given up, if it was."""

    def __init__(self) -> None:
        self.task: asyncio.Task | None = None
        self.abandoned: str | None = None
        #: Whether the bars it is judged by were measured at this door.
        self.measured = False

    def abandon(self, why: str) -> None:
        """Ends the run. Once: a second cancel would cut its cleaning short."""
        if self.abandoned is None:
            self.abandoned = why
            self.task.cancel()


class _Faces:
    """What the feature holds between two runs, for the whole instance."""

    def __init__(self) -> None:
        #: The one worker, made at the first question.
        self.worker: Any = None
        self.runs: dict[str, set[_Run]] = {}
        self.taps: dict[str, Any] = {}


async def look(hass: HomeAssistant, entry: ConfigEntry) -> Verdict:
    """What the peephole of ``entry`` sees of whoever stands there, if anyone.

    Always a ``Verdict``. Whatever stops the question being answered is an
    ``undetermined`` one whose ``why`` names it, marked ``refused`` in its
    conditions. Only the caller's own cancellation passes through as itself.

    It can take a minute or more: see ``FACE_LOOK_SECONDS``.
    """
    runtime = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if runtime is None:
        return await _refused(hass, "the integration is not set up")
    if _mode(hass, entry) != POWER_MODE_AOV:
        return await _refused(
            hass,
            "face recognition is unavailable: the peephole is not known to be "
            "in always-on video",
        )
    faces: _Faces = hass.data.setdefault(FACE_DATA, _Faces())
    runs = faces.runs.setdefault(entry.entry_id, set())
    # Refused here, and not by the worker after a wake-up and a take.
    if len(runs) > FACE_MAX_WAITING:
        return await _refused(hass, "other runs are already in hand")

    run = _Run()

    @callback
    def _mode_changed() -> None:
        if _mode(hass, entry) != POWER_MODE_AOV:
            run.abandon(
                "the peephole was no longer known to be in always-on video "
                "during the run"
            )

    # Listening from the same step of the loop as the check above, so that no
    # change can fall between the two.
    unlisten = async_dispatcher_connect(
        hass,
        _signal(SIGNAL_POWER_MODE, runtime.coordinator.device_id),
        _mode_changed,
    )
    run.task = asyncio.create_task(_judge(hass, entry, runtime, faces, run))
    runs.add(run)
    try:
        try:
            # ``wait``, so that the run's own cancellation, which is an
            # abandonment, is not mistaken for the caller's.
            await asyncio.wait([run.task])
        except asyncio.CancelledError:
            run.task.cancel()
            await asyncio.wait([run.task])
            raise
        # Even where the answer is already there: a run that lost its
        # precondition is abandoned, not finished.
        if run.abandoned is not None:
            if not run.task.cancelled():
                run.task.exception()  # seen, and of no interest now
            return await _refused(hass, run.abandoned, run.measured)
        return run.task.result()
    finally:
        unlisten()
        runs.discard(run)


async def async_release(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Lets go of everything the feature holds for ``entry``.

    **Before the stream is shut down**, which forgets its subscribers without
    telling them: one still waiting for a chunk would then wait for ever.

    The worker goes with the last entry to be unloaded.
    """
    faces: _Faces | None = hass.data.get(FACE_DATA)
    if faces is None:
        return
    runs = list(faces.runs.pop(entry.entry_id, ()))
    for run in runs:
        run.abandon("the integration was unloaded during the run")
    if runs:
        await asyncio.wait([run.task for run in runs])
    if (tap := faces.taps.pop(entry.entry_id, None)) is not None:
        await tap.close()
    if not hass.data.get(DOMAIN) and faces.worker is not None:
        worker, faces.worker = faces.worker, None
        await worker.close()


async def _judge(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: Any,
    faces: _Faces,
    run: _Run,
) -> Verdict:
    """One run, from the models to the worker's answer."""
    try:
        client, frames_, conditions, fetch, verdict = [
            await _import(hass, name) for name in _ENGINE
        ]
        # The worker checks no digest. This does, and downloads what is not
        # there, before the peephole is woken for nothing.
        for name in FACE_MODELS:
            await fetch.async_fetch_model(hass, name)
        bars = await hass.async_add_executor_job(
            verdict.Thresholds.load,
            Path(hass.config.path(DOMAIN, FACE_BARS_FILE)),
        )
        run.measured = bars.measured

        tap = faces.taps.get(entry.entry_id)
        if tap is None:
            tap = faces.taps[entry.entry_id] = frames_.Tap(runtime.stream)
        pictures, times = await tap.take(FACE_LOOK_SECONDS)
        if not pictures:
            return await _refused(
                hass, "the peephole gave no picture", bars.measured
            )
        step = -(-len(pictures) // _LIGHT_SAMPLE)
        light = await hass.async_add_executor_job(
            conditions.light_of, pictures[::step], bars.daylight
        )

        if faces.worker is None:
            faces.worker = client.Worker(hass)
        return await faces.worker.ask(
            pictures, times, light, bars, await _measured_at(hass, runtime, entry)
        )
    # Cancellation is not an Exception and goes through.
    except Exception as error:
        _LOGGER.debug("VD1: a face run failed", exc_info=True)
        return await _refused(
            hass, f"{type(error).__name__}: {error}", run.measured
        )


async def _measured_at(
    hass: HomeAssistant, runtime: Any, entry: ConfigEntry
) -> dict | None:
    """What the detector was measured to need at this door, or ``None``.

    ``None`` is what a door nobody calibrated sends, and it is what every
    door sent before the calibration existed: the worker then uses the
    numbers the model was shipped with. The measurement is an override,
    never a requirement.

    A failure to read the settings is not a reason to refuse a visitor --
    the bundle's own figures still work, they are merely not this door's.
    """
    try:
        from ..const import CONF_FACE_SIZE, CONF_FACE_THRESHOLD
        from ..recorder import async_recorder_for

        recorder = await async_recorder_for(hass, runtime, entry.entry_id)
        settings = recorder.store.settings(entry.entry_id)
    except Exception:  # noqa: BLE001
        _LOGGER.debug("VD1: no calibration could be read", exc_info=True)
        return None
    return {
        "threshold": settings.get(CONF_FACE_THRESHOLD),
        "size": settings.get(CONF_FACE_SIZE),
    }


def _mode(hass: HomeAssistant, entry: ConfigEntry) -> int | None:
    """The power mode the switch last published, ``None`` where it has not."""
    return (hass.data.get(POWER_MODE_DATA) or {}).get(entry.entry_id)


async def _import(hass: HomeAssistant, name: str) -> Any:
    """A module that brings numpy, imported off the event loop."""
    return await hass.async_add_import_executor_job(
        importlib.import_module, name, __package__
    )


async def _refused(
    hass: HomeAssistant, why: str, measured: bool = False
) -> Verdict:
    """The one shape of a refusal, which is a ``Verdict`` like any answer."""
    verdict = await _import(hass, "..vision.verdict")
    why = "".join(
        one if one.isprintable() else " "
        for one in f"the face was not judged: {why}"[:FACE_MAX_TEXT]
    )
    _LOGGER.info("VD1: %s", why)
    return verdict.Verdict(
        name=verdict.UNDETERMINED,
        score=0.0,
        why=why,
        signals={},
        words={},
        conditions={"refused": True, "measured": measured},
        frames=0,
        seconds=0.0,
    )
