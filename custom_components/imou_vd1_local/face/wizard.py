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
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from ..const import (
    DOMAIN,
    FACE_CALIBRATION_DATA,
    FACE_CALIBRATION_SECONDS,
    FACE_DATA,
    FACE_MODELS,
    FACE_SCORE_BATCH,
    FACE_SCORE_SIZES,
    FACE_THRESHOLD_FLOOR,
    POWER_MODE_AOV,
)
from .asking import _Faces, _import, _mode

_LOGGER = logging.getLogger(__name__)

NEAR = "near"
FAR = "far"
PHASES = (NEAR, FAR)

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
    near_frames: int = 0
    far_frames: int = 0
    choice: Any = None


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
    written = await recorder.store.async_set(
        entry.entry_id,
        {
            "face_detect_threshold": float(choice.threshold),
            "face_detect_size": int(choice.size),
            "face_detect_calibration": {
                "at": datetime.now(timezone.utc)
                .astimezone()
                .isoformat(timespec="seconds"),
                "why": choice.why,
                "near_frames": state.near_frames,
                "far_frames": state.far_frames,
                **choice.evidence,
            },
        },
    )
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
