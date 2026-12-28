"""Measuring the detector's threshold at the door it is installed at.

Two phases, and the second one is the point. **Near**: somebody stands at
the peephole and looks at it, so every frame holds a face by construction.
**Far**: the same person steps to the end of the corridor and stays there
-- the same scene, the same light, the same radiators and door frames,
with only the face taken out of reach.

That second phase is not an empty corridor, deliberately. It is the harder
test and the one that matters, because a door must not react to somebody
passing at a distance. It also removes any need to check that a box landed
on a face: whatever else in the scene scores highly is *still there*
during the far phase, so a bar that raises nothing then has already
excluded it. The guarantee comes from holding the scene still.

The arithmetic is in ``calibrate.py`` and knows nothing of Home Assistant.
This module is the errands: waking the peephole, taking the frames,
handing them to the worker a few at a time, and writing down what was
decided.

**Why a few at a time.** The worker answers one request at a time, and a
calibration is a minute or more of work. A doorbell pressed in the middle
of one must not wait out the whole thing, so the frames go over in small
batches and the worker's turn is given up between each: a run arriving
mid-calibration waits for one batch, not for the measurement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from statistics import median
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from ..const import (
    CONF_FACE_DISTANCE_FIT,
    CONF_FACE_NAMING_CALIBRATION,
    DOMAIN,
    FACE_CALIBRATION_DATA,
    FACE_CALIBRATION_SECONDS,
    FACE_DATA,
    FACE_FURTHEST_STAND,
    FACE_LIVE_ENOUGH,
    FACE_MODELS,
    FACE_MOST_WATCHED,
    FACE_NEAREST_STAND,
    FACE_SCORE_BATCH,
    FACE_SCORE_SIZES,
    FACE_THRESHOLD_FLOOR,
    POWER_MODE_AOV,
)
from . import distance
from .asking import _Faces, _import, _measured_at, _mode, runtime_of, shared

_LOGGER = logging.getLogger(__name__)

NEAR = "near"
FAR = "far"
PHASES = (NEAR, FAR)
#: The third step, which is not a phase: it takes no frames and wakes
#: nothing. Both stands have already been walked by the time it is asked.
HOW_FAR = "distance"

#: The bundle whose own threshold is the ceiling, and whose input size the
#: measurement may change.
DETECTOR = "yunet"


class CalibrationError(Exception):
    """Why a calibration got no further, in words a person can be shown."""


@dataclass
class _Calibration:
    """One door's measurement, between the phase that starts it and the
    answer somebody accepts or throws away."""

    near: dict[int, list] = field(default_factory=dict)
    far: dict[int, list] = field(default_factory=dict)
    near_frames: int = 0
    far_frames: int = 0
    choice: Any = None
    #: What the same two stands came to once a tape measure was put to
    #: them, or ``None`` while nobody has. Kept beside the choice because
    #: it is the same two stands: see ``how_far``.
    fit: Any = None
    fit_from: dict[str, Any] = field(default_factory=dict)
    #: What the naming bars were measured to be, between the measurement
    #: and somebody accepting it. A different question from the two above
    #: -- whose face, not whether there is one -- and it needs nobody to
    #: stand anywhere, so it is held here and measured on its own.
    bars: Any = None


def _held(hass: HomeAssistant) -> dict[str, _Calibration]:
    return hass.data.setdefault(FACE_CALIBRATION_DATA, {})


def forget(hass: HomeAssistant, entry_id: str) -> None:
    """Throws away a half-finished measurement. Called when the entry goes."""
    _held(hass).pop(entry_id, None)


async def measure(
    hass: HomeAssistant, entry: ConfigEntry, phase: str
) -> dict[str, Any]:
    """One phase: wake the peephole, take frames, and score them.

    ``near`` is kept and answers with what it saw. ``far`` is weighed
    against the ``near`` already in hand and answers with the choice --
    which may be a refusal, and a refusal is a result, not a failure.
    """
    if phase not in PHASES:
        raise CalibrationError(f"no such phase as {phase!r:.40}")
    runtime = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if runtime is None:
        raise CalibrationError("the integration is not set up")
    if _mode(hass, entry) != POWER_MODE_AOV:
        raise CalibrationError(
            "the peephole is not known to be in always-on video, so no "
            "frames can be taken"
        )
    held = _held(hass)
    state = held.get(entry.entry_id)
    if phase == FAR and (state is None or not state.near):
        raise CalibrationError("nothing was measured close up first")
    # One at a time, per door. Two pages open on the same peephole, or one
    # impatient second click, would otherwise wake it twice and take two
    # runs of frames for one measurement -- and this runs on a battery.
    running: set[str] = hass.data.setdefault(FACE_CALIBRATION_DATA + "_running", set())
    if entry.entry_id in running:
        raise CalibrationError("a calibration of this peephole is already in hand")
    running.add(entry.entry_id)
    try:
        return await _measure(hass, entry, phase, runtime, held, state)
    finally:
        running.discard(entry.entry_id)


async def _measure(
    hass: HomeAssistant,
    entry: ConfigEntry,
    phase: str,
    runtime: Any,
    held: dict[str, _Calibration],
    state: _Calibration | None,
) -> dict[str, Any]:
    """The phase itself. The caller holds this door's turn."""

    client, frames_, fetch, calibrate = [
        await _import(hass, name)
        for name in (".client", ".frames", "..vision.fetch", ".calibrate")
    ]
    # Before the peephole is woken for nothing. The digest is checked here
    # and the directories come back, so the detector's own meta can be read
    # from the one that was verified rather than from a guessed path.
    bundles = {
        name: await fetch.async_fetch_model(hass, name) for name in FACE_MODELS
    }

    tap = frames_.Tap(runtime.stream)
    try:
        pictures, _times = await tap.take(FACE_CALIBRATION_SECONDS)
    finally:
        await tap.close()
    if not pictures:
        raise CalibrationError("the peephole gave no picture")

    readings = await _score_in_batches(hass, client, pictures)

    # The take and the scoring together are a minute or more, and the
    # peephole can be reloaded or taken out of always-on video inside it.
    # A near phase written down then would be weighed, later, against a far
    # phase of a different peephole or a different power mode -- two runs
    # told apart by nothing.
    if hass.data.get(DOMAIN, {}).get(entry.entry_id) is not runtime:
        raise CalibrationError("the peephole was reloaded during the measurement")
    if _mode(hass, entry) != POWER_MODE_AOV:
        raise CalibrationError(
            "the peephole left always-on video during the measurement"
        )

    if phase == NEAR:
        held[entry.entry_id] = _Calibration(
            near=readings, near_frames=len(pictures)
        )
        return {
            "phase": NEAR,
            "frames": len(pictures),
            # Nothing is decided yet. This only lets the page say whether
            # it is worth walking to the far end at all.
            "anything_seen": any(
                reading.score > 0 for rows in readings.values() for reading in rows
            ),
        }

    state.far_frames = len(pictures)
    # Kept, and not only weighed. The far phase is a person standing at the
    # end of the corridor, so its readings carry that person's eyes as
    # surely as the near ones do -- which is the whole of what `how_far`
    # needs, and is why measuring a distance costs no second take.
    state.far = readings
    ceiling = await _ceiling(hass, bundles[DETECTOR])
    state.choice = await hass.async_add_executor_job(
        calibrate.choose, state.near, readings, ceiling, FACE_THRESHOLD_FLOOR
    )
    return {
        "phase": FAR,
        "frames": len(pictures),
        "near_frames": state.near_frames,
        "choice": _plain(state.choice),
    }


async def how_far(
    hass: HomeAssistant, entry: ConfigEntry, near_metres: Any, far_metres: Any
) -> dict[str, Any]:
    """What the two stands already taken come to in metres, or a refusal.

    **Nothing is taken and nothing is woken.** The owner stood at the door
    and then at the end of the corridor for the threshold measurement, and
    the detector returned the two eyes with every face it found on the way,
    so both points of this fit were in hand before anybody asked for it.
    All that is missing is how far away those two stands were, and only the
    person who walked them knows that -- a metre stick, a floor-tile count,
    the corridor measured once with a tape.

    Two points, and **the fit's own residual is the gate**: a tape read off
    by a metre, somebody who leaned in, a second person standing in, or a
    face out where the fisheye bends worst all look alike from here and all
    of them show up in the residual rather than in the answer.

    What comes back is a refusal as readily as a figure, and a refusal is a
    result: ``fit`` is ``None`` when there was nothing to divide by, and
    carries ``good: False`` when the two stands do not describe one lens.
    """
    state = _held(hass).get(entry.entry_id)
    if state is None or not state.near or not state.far:
        raise CalibrationError(
            "no stand was measured to put a distance to: both phases of a "
            "calibration have to be walked first"
        )
    near, far = _stand(near_metres), _stand(far_metres)
    if far <= near:
        raise CalibrationError(
            "the far stand has to be further away than the near one"
        )
    size = _size_of(state)
    near_eyes, far_eyes = _eyes(state.near[size]), _eyes(state.far[size])
    state.fit = distance.fit([(near_eyes, near), (far_eyes, far)])
    state.fit_from = {
        "size": size,
        "near": {"metres": near, "eyes_px": near_eyes},
        "far": {"metres": far, "eyes_px": far_eyes},
    }
    return {
        "phase": HOW_FAR,
        **state.fit_from,
        "fit": _fit_plain(state.fit),
        "why": _why_far(state.fit, near, far, near_eyes, far_eyes),
    }


def _stand(metres: Any) -> float:
    """One distance somebody says they stood at, or a refusal.

    Bounded on both sides because this is typed in: a peephole sees a
    landing, not a field, and a stand of nought metres is divided by.
    """
    try:
        stand = float(metres)
    except (TypeError, ValueError):
        stand = float("nan")
    # Written this way round so that a number that is not one fails it:
    # every comparison against NaN is false.
    if not FACE_NEAREST_STAND <= stand <= FACE_FURTHEST_STAND:
        raise CalibrationError(
            f"{metres!r:.20} is not a distance somebody stood at -- a stand "
            f"is between {FACE_NEAREST_STAND} and {FACE_FURTHEST_STAND} metres"
        )
    return stand


def _size_of(state: _Calibration) -> int:
    """The input size whose readings are taken as being of the face.

    The eye spacing is in the source frame whatever the detector ran at, so
    any size gives about the same number. The one that separated is the one
    whose readings were *shown* to be the face rather than the corridor, so
    it is preferred, and the cheapest is the fallback when nothing did.
    """
    chosen = getattr(state.choice, "size", None)
    if chosen in state.near and chosen in state.far:
        return int(chosen)
    both = set(state.near) & set(state.far)
    if not both:
        raise CalibrationError("the two stands were not scored at one size")
    return min(both)


def _eyes(readings: Any) -> float:
    """How far apart the eyes were over one stand, in pixels of the frame.

    The median of the frames that held a face. A stand is eight seconds of
    somebody standing still, and the odd frame of it is a blink, a turn
    away, or the detector having found a door frame instead.
    """
    seen = [one.eyes_px for one in readings if one.eyes_px > 0]
    return round(median(seen), 1) if seen else 0.0


def _fit_plain(fitted: Any) -> dict[str, Any] | None:
    """A ``Fit`` as the page reads it, or ``None`` where there is none."""
    if fitted is None:
        return None
    return {
        "focal_px": round(fitted.focal_px, 1),
        "residual": round(fitted.residual, 4),
        "points": fitted.points,
        "good": fitted.good,
    }


def _why_far(
    fitted: Any, near: float, far: float, near_eyes: float, far_eyes: float
) -> str:
    """Why the distance was fitted or refused, in words to show somebody."""
    stands = (
        f"{near_eyes} px at {near} m and {far_eyes} px at {far} m"
    )
    if fitted is None:
        return (
            f"the eyes were never far enough apart to divide by -- {stands}, "
            f"where {distance.SMALLEST_SPACING:.0f} px is the least a tenth "
            "of a metre can be read from"
        )
    if not fitted.good:
        return (
            f"the two stands miss one another by {fitted.residual * 100:.0f}% "
            f"-- {stands} -- so one of those four numbers is not what it says "
            "it is, and which one cannot be told from here"
        )
    return (
        f"{stands}, which agree to {fitted.residual * 100:.0f}% about one "
        "lens and one pair of eyes"
    )


async def forget_distance(
    hass: HomeAssistant, entry: ConfigEntry, recorder: Any
) -> dict:
    """Throws the fitted distance away, and with it the sensor.

    The owner who moves house, changes door or lends the peephole to
    somebody with a different face is better served by an entity that has
    gone unavailable than by one still quoting their old corridor.
    """
    return await recorder.store.async_set(
        entry.entry_id, {CONF_FACE_DISTANCE_FIT: None}
    )


async def accept(hass: HomeAssistant, entry: ConfigEntry, recorder: Any) -> dict:
    """Writes down the measurement, with the evidence behind it.

    **Only this writes** ``face_detect_calibration``. The page may set the
    threshold by hand, and doing so clears the evidence: a number somebody
    typed must never wear the proof of a measured one.
    """
    state = _held(hass).get(entry.entry_id)
    if state is None or state.choice is None:
        raise CalibrationError("there is no measurement to accept")
    choice = state.choice
    if choice.threshold is None:
        raise CalibrationError(
            f"nothing was measured that could be used: {choice.why}"
        )
    # Checked again here, and not because `choose` is doubted: this is the
    # one writer that does not pass through the page's own validation, and
    # two writers that disagree about a bound is how one of them ends up
    # setting what the other would have refused.
    if not FACE_THRESHOLD_FLOOR <= choice.threshold <= 1.0:
        raise CalibrationError(
            f"a threshold of {choice.threshold} is outside what may be set"
        )
    at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    changes: dict[str, Any] = {
        "face_detect_threshold": float(choice.threshold),
        "face_detect_size": int(choice.size),
        "face_detect_calibration": {
            "at": at,
            "why": choice.why,
            "near_frames": state.near_frames,
            "far_frames": state.far_frames,
            **choice.evidence,
        },
    }
    # Only a fit that holds together. A fit whose two stands disagree is
    # written nowhere, because the only thing that reads this key offers a
    # sensor on the strength of it, and "measured" is what that sensor
    # claims by existing at all.
    if state.fit is not None and state.fit.good:
        changes[CONF_FACE_DISTANCE_FIT] = {
            **_fit_plain(state.fit),
            "at": at,
            "size": state.fit_from["size"],
            "near_metres": state.fit_from["near"]["metres"],
            "near_eyes_px": state.fit_from["near"]["eyes_px"],
            "far_metres": state.fit_from["far"]["metres"],
            "far_eyes_px": state.fit_from["far"]["eyes_px"],
        }
    written = await recorder.store.async_set(entry.entry_id, changes)
    forget(hass, entry.entry_id)
    return written


async def _score_in_batches(
    hass: HomeAssistant, client: Any, pictures: list
) -> dict[int, list]:
    """Every frame scored, a few at a time, so a doorbell is not shut out."""
    faces = _worker(hass, client)
    gathered: dict[int, list] = {size: [] for size in FACE_SCORE_SIZES}
    for at in range(0, len(pictures), FACE_SCORE_BATCH):
        batch = pictures[at : at + FACE_SCORE_BATCH]
        try:
            part = await faces.score(batch, FACE_SCORE_SIZES)
        except client.ScoringFailed as failed:
            raise CalibrationError(str(failed)) from failed
        for size, rows in part.items():
            gathered[size].extend(rows)
    return gathered


def _worker(hass: HomeAssistant, client: Any) -> Any:
    """The one worker of this Home Assistant, made if it is not there yet.

    The same one the doorbell uses, on purpose: two would be two copies of
    every model in memory, on a machine that is often small.
    """
    faces: _Faces = hass.data.setdefault(FACE_DATA, _Faces())
    if faces.worker is None:
        faces.worker = client.Worker(hass)
    return faces.worker


async def _ceiling(hass: HomeAssistant, bundle: Any) -> float:
    """The model's own threshold, read from the bundle just verified.

    A measurement may lower the bar, never raise it above what the model
    was shipped with: the calibration is there to suit a door, not to make
    the detector claim more than its author did.
    """
    import json

    def read() -> float:
        meta = json.loads((bundle / "graph.json").read_text())["meta"]
        return float(meta["score_threshold"])

    return await hass.async_add_executor_job(read)


def _plain(choice: Any) -> dict[str, Any]:
    """A ``Choice`` as the page reads it."""
    return {
        "size": choice.size,
        "threshold": choice.threshold,
        "why": choice.why,
        "measured": choice.measured,
        "evidence": choice.evidence,
    }


# -- how sure before a name is said -------------------------------------------
#
# The phases above measure the detector: *is there a face*. This measures
# the recogniser: *whose is it*. It needs nobody to stand anywhere, because
# the evidence is already on the disk -- every clip this door recorded.


#: How many clips to read, newest first. Enough to find a crowd on the
#: landing, few enough that a calibration is minutes and not an evening.
MOST_CLIPS = 20

#: How many frames of each. The pairs come from frames running, so this is
#: a stretch of a clip rather than a sample of it; thinner and a face
#: walking past would never overlap itself from one to the next.
FRAMES_EACH = 24

#: Frames in one question to the worker. Its reply carries a vector a face,
#: so the reply header is the bound -- see `FACE_MOST_WATCHED`.
AT_A_TIME = FACE_MOST_WATCHED


async def measure_bars(
    hass: HomeAssistant, entry: ConfigEntry, recorder: Any
) -> Any:
    """Where the naming bars belong at this door, from what it has recorded.

    **The pairing production makes, and not an easier one.** Every face
    is compared with the *enrolled photographs*, because that is what the
    door does. Two sightings of each other are a far easier question: at
    one real door they agreed to a median of 0.812 where the same person
    against their own photograph came to 0.612, and bars measured on the
    easy pairing would be set a fifth too high and name nobody.

    **Labelled without anybody labelling.** A track is one person -- boxes
    that carry over from frame to frame cannot be two -- so if any one of
    its faces clearly resembles somebody enrolled, every face in it is
    theirs, the far and blurred ones included. A face in the same frame
    as that track is somebody else, whoever that is.

    **And the enrolled photographs against each other too.** Two of one
    person are a positive, two of two people a negative: the strongest
    labels there are, since a human put them there. One person with one
    photograph gives neither, which is why the clips come first and not
    instead.
    """
    # Through `_import`, like every other heavy thing here: these pull in
    # numpy and ffmpeg's wrappers, and an import is a file read that the
    # event loop may not do.
    calibrate, _client, _replay, retention = [
        await _import(hass, name)
        for name in (".calibrate", ".client", ".replay", "..retention")
    ]
    runtime = runtime_of(hass, entry)
    faces: _Faces = shared(hass)
    if faces.worker is None:
        faces.worker = _client.Worker(hass)
    detect = await _measured_at(hass, runtime, entry)
    enrolled = await _enrolled_vectors(hass)

    root = recorder.root()
    # **`retention` and not `recorder`.** Listing what is on the disk
    # belongs to the module that decides what stays there, and asking
    # the recorder for it raised `AttributeError` on every real door
    # since this was written -- which no test could see, because the
    # test built a module of its own and put a `clips` on it. The two
    # sides agreed with each other and neither agreed with the
    # integration.
    found = await hass.async_add_executor_job(retention.clips, root)
    same: list[float] = []
    others: list[float] = []
    read = 0
    for clip in list(reversed(found))[:MOST_CLIPS]:
        try:
            frames, _times = await _replay.frames_of(
                root / clip.name, FRAMES_EACH, FACE_CALIBRATION_SECONDS
            )
        except _replay.ReplayError as refused:
            _LOGGER.debug("VD1: %s was not read: %s", clip.name, refused)
            continue
        seen: list[list[tuple[list[float], list[float]]]] = []
        for at in range(0, len(frames), AT_A_TIME):
            batch = frames[at : at + AT_A_TIME]
            try:
                boxes, vectors = await faces.worker.watch(batch, detect)
            except Exception as error:  # noqa: BLE001
                # **Empty frames, not no frames.** Skipping them would put
                # the frame after the gap next to the frame before it, and
                # two boxes that happen to land in the same place would be
                # joined into one track across a hole. A track is one
                # person only while nothing is missing from it.
                _LOGGER.debug("VD1: a batch was not looked at: %s", error)
                seen.extend([] for _ in batch)
                continue
            for rows, mine in zip(boxes, vectors, strict=False):
                seen.append([
                    (list(row[:4]), list(mine[one]) if one < len(mine) else [])
                    for one, row in enumerate(rows)
                    # **Only faces the spoof model vouched for.** A
                    # photograph of a resident held up at the door looks
                    # like that resident, so it would be labelled as them
                    # and counted among the faces a bar has to admit --
                    # dragging the bar down towards what a photograph
                    # scores. One that could not be weighed is left out
                    # too: unknown is not vouched for.
                    if row[5] >= FACE_LIVE_ENOUGH
                ])
        read += 1
        one, two = calibrate.pairs_against(seen, enrolled)
        same.extend(one)
        others.extend(two)

    photos_same, photos_others = _photo_pairs(enrolled, calibrate)
    found_bars = calibrate.choose_bars(
        same + photos_same, others + photos_others
    )
    found_bars.evidence.update(
        clips_read=read,
        from_clips={"same": len(same), "others": len(others)},
        from_photos={"same": len(photos_same), "others": len(photos_others)},
    )
    state = _held(hass).setdefault(entry.entry_id, _Calibration())
    state.bars = found_bars
    return found_bars


async def _enrolled_vectors(hass: HomeAssistant) -> dict[str, list[list[float]]]:
    """Every enrolled person's vectors, or nothing where they cannot be read.

    Read once for the whole calibration: every clip is compared against
    these, and opening the people file per clip would be the same answer
    twenty times over.
    """
    people_ = await _import(hass, "..people")
    try:
        store = await people_.async_store(hass)
        return {
            one["id"]: [list(vector) for vector in store.vectors(one["id"])]
            for one in store.people()
        }
    except Exception:  # noqa: BLE001
        _LOGGER.debug("VD1: the enrolled photographs were not read", exc_info=True)
        return {}


def _photo_pairs(held: dict[str, list[list[float]]], calibrate: Any):
    """What the enrolled photographs say about each other.

    One person with one photograph says nothing. Two photographs of that
    person are a positive; a second person makes negatives. The strongest
    labels there are -- a human put them where they are -- and the
    scarcest.
    """
    same: list[float] = []
    others: list[float] = []
    names = sorted(held)
    for at, who in enumerate(names):
        mine = held[who]
        for i in range(len(mine)):
            for j in range(i + 1, len(mine)):
                same.append(calibrate._cosine(mine[i], mine[j]))
        for other in names[at + 1 :]:
            for vector in mine:
                for theirs in held[other]:
                    others.append(calibrate._cosine(vector, theirs))
    return same, others


async def accept_bars(
    hass: HomeAssistant, entry: ConfigEntry, recorder: Any
) -> dict:
    """Writes the two bars down, with the evidence behind them.

    Refuses a measurement that refused itself: a door where strangers
    score as highly as residents has no bar worth writing, and writing one
    anyway is how a number nobody measured comes to look settled.
    """
    state = _held(hass).get(entry.entry_id)
    bars = getattr(state, "bars", None) if state else None
    if bars is None:
        raise CalibrationError("there is no measurement to accept")
    if not bars.measured:
        raise CalibrationError(f"nothing was measured that could be used: {bars.why}")
    if not 1 <= bars.doubt < bars.certain <= 100:
        raise CalibrationError(
            f"bars of {bars.doubt} and {bars.certain} are outside what may be set"
        )
    at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    written = await recorder.store.async_set(
        entry.entry_id,
        {
            "face_certain": int(bars.certain),
            "face_doubt": int(bars.doubt),
            CONF_FACE_NAMING_CALIBRATION: {
                "at": at, "why": bars.why, **bars.evidence
            },
        },
    )
    state.bars = None
    return written
