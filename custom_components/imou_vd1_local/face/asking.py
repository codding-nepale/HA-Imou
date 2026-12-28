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
import dataclasses
import importlib
import logging
import time
from pathlib import Path
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect

from ..const import (
    CONF_FACE_DISTANCE_FIT,
    DOMAIN,
    FACE_BARS_FILE,
    FACE_DATA,
    FACE_DEBUG_DATA,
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
        # When the frames were taken, not when the answer came back. The
        # engine takes the better part of a minute, and an age counted
        # from the answer would call a minute-old box current.
        captured = time.monotonic()
        sighting = await faces.worker.ask(
            pictures, times, light, bars, await _measured_at(hass, runtime, entry)
        )
        return await _name_and_show(
            hass, entry, runtime, sighting, pictures, captured
        )
    # Cancellation is not an Exception and goes through.
    except Exception as error:
        _LOGGER.debug("VD1: a face run failed", exc_info=True)
        return await _refused(
            hass, f"{type(error).__name__}: {error}", run.measured
        )


async def _name_and_show(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: Any,
    sighting: Any,
    pictures: Any,
    captured: float,
) -> Verdict:
    """Who it was, and the drawing of it on the camera meant for debugging.

    Two answers in one, because that is how the question is really asked:
    not "is somebody there" and separately "who", but **"is it them, and
    were they really there"**. A picture of the person who lives here held
    up to the peephole is the attack this whole layer exists for, and it
    must never come back wearing the same words as that person walking up.

    What is added to the verdict's conditions travels on the bus: the
    outcome, who it was and how close. **The vector does not.** It is
    compared here against the people enrolled on this machine and goes no
    further -- not on the bus, not in a log, not drawn.
    """
    verdict = sighting.verdict
    if verdict.conditions.get("refused"):
        return verdict

    naming = await _import(hass, ".naming")
    named, best = await who(hass, entry, runtime, sighting)

    outcome = naming.outcome(
        named,
        verdict.name,
        judged=bool(sighting.boxes),
        crowded=int(verdict.conditions.get("crowded") or 0),
        vouched=sighting.vouched,
    )
    # **Who it was is only actionable if they were really there.** A
    # photograph of the person who lives here, held up to the peephole,
    # matches as surely as they do -- that is what a photograph is. Saying
    # "person: maman, certain: true" about it would hand the one field an
    # automation acts on to whoever is holding the picture, and the
    # liveness layer would have done its work for nothing.
    sure = outcome == naming.KNOWN_LIVE
    metres = await _distance(hass, runtime, entry, sighting, pictures)
    verdict = dataclasses.replace(
        verdict,
        conditions={
            **verdict.conditions,
            "outcome": outcome,
            # Only a match this was sure of is published as who it was. A
            # resemblance worth asking about travels under a name that
            # says so, because an automation reading "person" will act on
            # it and "probably maman" is not a fact to act on.
            "person": named.person_id if sure else None,
            # Who the face resembled, when that is not a fact to act on:
            # a doubtful match, or a sure one the engine would not call
            # living. The name is still worth showing a person.
            "maybe_person": None if sure or named is None else named.person_id,
            "certain": sure,
            "resembles": round(float(best), 4),
            # How big the face was that the score came off, in the pixels
            # of the frame the engine read. See `naming.face_px`.
            "face_px": naming.face_px(sighting),
            # How far away they stood, in metres. **Absent rather than
            # null** where there is nothing to say -- a door nobody
            # measured for distance, a run too short to take a median
            # over, a face out at the edge of the fisheye -- which is most
            # doors and most runs. It rides on the conditions because that
            # is what already reaches the bus: a sensor reading the run's
            # own words cannot drift from the run it describes.
            **({} if metres is None else {"metres": metres}),
        },
    )
    try:
        # `sure` itself, not a second reading of the same question. Two
        # gates for one decision drift, and these two already had: the
        # drawing would have written a name over a photograph.
        await _show(
            hass, entry, runtime, sighting, verdict, named, pictures,
            captured, sure,
        )
    # A picture for debugging must never be able to take the place of the
    # answer. Whatever goes wrong drawing one, the verdict still stands.
    except Exception:  # noqa: BLE001
        _LOGGER.debug("VD1: nothing could be drawn for debugging", exc_info=True)
    return verdict


async def who(
    hass: HomeAssistant, entry: ConfigEntry, runtime: Any, sighting: Any
) -> tuple[Any, float]:
    """Which of the enrolled people the face resembles, and how closely.

    Public because two callers need the very same answer: a run at the
    door, and a clip tried in the debug page. Two copies of this would be
    two opinions about who lives here, and a debug tool that disagrees
    with production is worse than none.

    **The vector is compared here and goes no further** -- not on the bus,
    not in a log, not drawn. Failing to compare is not a reason to refuse
    a visitor: it comes back as nobody, which is what it is.
    """
    naming, people_ = [
        await _import(hass, name) for name in (".naming", "..people")
    ]
    if sighting.vector is None:
        return None, 0.0
    try:
        store = await people_.async_store(hass)
        certain, doubt = await _bars_for_people(hass, runtime, entry)
        # **Every read of the face, not just the first.** Each is scored
        # the way one read has always been scored and the middle answer
        # is taken, because the two bars were measured frame by frame and
        # a number arrived at any other way would not be on their scale.
        # A worker one version back sends one read, and then this is
        # exactly what it was.
        reads = getattr(sighting, "vectors", ()) or (sighting.vector,)
        return naming.closest_of(
            [_np().asarray(one, dtype="float32") for one in reads],
            {person["id"]: store.vectors(person["id"]) for person in store.people()},
            certain,
            doubt,
            # How many of them the liveness layer judged. None of them
            # named is every one of them judged, which is what a worker
            # that never read outside the judged frames means.
            getattr(sighting, "judged", None) or len(reads),
        )
    except Exception:  # noqa: BLE001
        _LOGGER.debug("VD1: nobody could be compared against", exc_info=True)
        return None, 0.0


async def naming_each(
    hass: HomeAssistant, entry: ConfigEntry, runtime: Any, vectors: Sequence[Any]
) -> list[str | None]:
    """A name for each of ``vectors``, or ``None`` where nobody is known.

    The same comparison and the same two bars a run at the door uses --
    ``naming.closest`` and the people enrolled on this machine -- so that
    a drawing never disagrees with the verdict underneath it.

    **Read once for the whole frame, not once a face.** A landing with
    three people on it would otherwise open the people file three times
    for every look, several times a second.

    Only a *certain* match is named. A resemblance below the upper bar is
    "this looks like them, and somebody should be asked", which is a
    sentence a box on a video cannot carry; it is drawn as nobody.

    Failing to compare is nobody, never a refusal: the drawing goes on
    with unnamed boxes, which is what it had before anybody could be
    named at all.
    """
    naming, people_ = [
        await _import(hass, name) for name in (".naming", "..people")
    ]
    out: list[str | None] = [None] * len(vectors)
    if not any(len(one) for one in vectors):
        return out
    try:
        store = await people_.async_store(hass)
        certain, doubt = await _bars_for_people(hass, runtime, entry)
        people = list(store.people())
        enrolled = {one["id"]: store.vectors(one["id"]) for one in people}
        called_ = {one["id"]: one.get("name") for one in people}
    except Exception:  # noqa: BLE001
        _LOGGER.debug("VD1: nobody could be compared against", exc_info=True)
        return out
    for at, vector in enumerate(vectors):
        if not len(vector):
            continue
        try:
            found, _score = naming.closest(
                _np().asarray(vector, dtype="float32"), enrolled, certain, doubt
            )
        except Exception:  # noqa: BLE001
            _LOGGER.debug("VD1: a face could not be compared", exc_info=True)
            continue
        if found is not None and found.certain:
            out[at] = called_.get(found.person_id)
    return out


async def called(hass: HomeAssistant, person_id: str) -> str | None:
    """The name of an enrolled person, or None if they are not one."""
    people_ = await _import(hass, "..people")
    store = await people_.async_store(hass)
    person = store.person(person_id)
    return None if person is None else person.get("name")


def runtime_of(hass: HomeAssistant, entry: ConfigEntry) -> Any:
    """What this entry set up, or None when it is not set up."""
    return hass.data.get(DOMAIN, {}).get(entry.entry_id)


def shared(hass: HomeAssistant) -> Any:
    """What the feature holds for the whole instance: the one worker."""
    return hass.data.setdefault(FACE_DATA, _Faces())


async def _show(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: Any,
    sighting: Any,
    verdict: Any,
    named: Any,
    pictures: Any,
    captured: float,
    sure: bool,
) -> None:
    """Put what was seen on the camera meant for debugging, if there is one.

    **On that camera and on no other.** Everything the debug camera was
    built on stands: the cameras for use are incapable of carrying a
    drawn name, not merely configured not to.

    A name is drawn on exactly the same terms it is published on --
    ``sure`` is handed in rather than worked out again. "Probably maman"
    written over a face reads as "maman" to everyone who glances at it,
    and a glance is all a picture ever gets; so does a name written over
    a photograph of her.
    """
    camera = _debug_camera(hass, runtime)
    if camera is None or not sighting.boxes:
        return
    detect = await _import(hass, "..vision.detect")
    faces = [
        detect.Face(
            box=tuple(int(one) for one in box),
            score=1.0,
            landmarks=_np().asarray(marks, dtype="float32"),
        )
        for box, marks in zip(sighting.boxes, sighting.landmarks)
    ]
    name = None
    if sure and named is not None:
        name = await _person_called(hass, named.person_id)
    # The width the boxes are in. The camera works the scale out from it
    # against the still it is about to draw on -- said, never guessed.
    camera.show_sighting(
        faces, verdict, name, int(pictures[-1].shape[1]), captured
    )


def _debug_camera(hass: HomeAssistant, runtime: Any) -> Any:
    """The face debug camera of this entry, or None when it is switched off."""
    return (hass.data.get(FACE_DEBUG_DATA) or {}).get(
        runtime.coordinator.device_id
    )


async def _person_called(hass: HomeAssistant, person_id: str) -> str | None:
    return await called(hass, person_id)


async def _bars_for_people(
    hass: HomeAssistant, runtime: Any, entry: ConfigEntry
) -> tuple[float, float]:
    """The two bars the owner set, as cosines rather than percentages.

    **Read closed.** The page refuses a doubt at or above the certain --
    the band between them is the whole reason there are two -- but a
    settings file is a file, and one edited by hand or left behind by a
    future mistake could carry them the wrong way round. Inverted, the
    lower number would become the bar a name is said on, which is the one
    direction nothing should drift in by accident. So the stricter of the
    two stands as the certain bar whatever the file says.
    """
    from ..recorder import async_recorder_for

    recorder = await async_recorder_for(hass, runtime, entry.entry_id)
    settings = recorder.store.settings(entry.entry_id)
    certain = float(settings["face_certain"]) / 100.0
    doubt = float(settings["face_doubt"]) / 100.0
    return max(certain, doubt), doubt


def _np():
    import numpy as np

    return np


def _fitted(settings: dict) -> Any | None:
    """This door's distance fit, as ``distance.Fit``, or ``None``.

    Settings are a file on disk and a file is not a promise. Read loosely,
    a focal length of ``"sixty"`` or of nought reaches a division; refused
    here, it reaches nothing, and the sensor stays unavailable rather than
    quoting a corridor nobody measured.
    """
    from . import distance

    held = settings.get(CONF_FACE_DISTANCE_FIT)
    if not isinstance(held, dict):
        return None
    try:
        focal = float(held["focal_px"])
        residual = float(held.get("residual", 0.0))
        points = int(held.get("points", 0))
    except (KeyError, TypeError, ValueError):
        return None
    if not focal > 0.0:
        return None
    return distance.Fit(focal_px=focal, residual=residual, points=points)


def _how_far(sighting: Any, fitted: Any, width: int, height: int) -> float | None:
    """How far away whoever was judged stood, in metres, or ``None``.

    **Over the run's frames, never over one of them.** Measured on a real
    arrival, the distance read off a single frame moves 4.9 % between
    neighbouring frames and as much as 72 %, which at two metres is a metre
    and a half of nonsense on a figure shown to a tenth; a running median
    over seven brings that to 0.1 %. So this wants the eye spacing of every
    frame the run kept, and a run that carried none says nothing.

    ``None`` is the answer far more often than a number: no fit at this
    door, too few frames with a face in them, or a face out at the edge
    where the fisheye bends worst.
    """
    from . import distance

    # No guard on ``fitted`` here. ``steady`` refuses a fit that is missing
    # or that missed, and a second gate for one decision is how the two end
    # up disagreeing -- there is exactly one place that decides whether a
    # fit may be divided by, and it is the module that fitted it.
    spacings = tuple(getattr(sighting, "spacings", None) or ())
    boxes = tuple(getattr(sighting, "boxes", None) or ())
    return distance.steady(
        spacings,
        fitted,
        distance.off_centre(boxes[0] if boxes else None, width, height),
    )


async def _distance(
    hass: HomeAssistant,
    runtime: Any,
    entry: ConfigEntry,
    sighting: Any,
    pictures: Any,
) -> float | None:
    """How far away, when this door has been measured for it.

    A failure to read the settings is not a reason to refuse a visitor, any
    more than it is for the detector's own bars: the run stands, and this
    one field of it is simply not there.
    """
    try:
        from ..recorder import async_recorder_for

        recorder = await async_recorder_for(hass, runtime, entry.entry_id)
        settings = recorder.store.settings(entry.entry_id)
        height, width = pictures[-1].shape[:2]
    except Exception:  # noqa: BLE001
        _LOGGER.debug("VD1: no distance could be read", exc_info=True)
        return None
    return _how_far(sighting, _fitted(settings), int(width), int(height))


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


def in_always_on_video(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Whether the peephole is awake enough to be looked at.

    The owner's own condition on the whole feature, in his words: « la
    cam doit etre en AOV obligatoirement ». Public because the debug
    view has to ask it too, and asking it twice in two places is how the
    two come to disagree.
    """
    return _mode(hass, entry) == POWER_MODE_AOV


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
