"""The whole recogniser, run again over a clip already recorded.

Not a reduced version for files: the same detection, the same liveness,
the same comparison against the people enrolled here, at the threshold
this door was measured at. The point of a debug that runs on a recording
is to see what the production path would have said, so it has to **be**
the production path -- and the few pieces that could have been copied
are called rather than copied, because a debug tool that disagrees with
production is worse than no debug tool.

**What a recording costs the answer** is set out in ``replay``: the
micro-motion and parallax of a real person survive it, so this is nothing
like filming a screen, but the compression flattens the tiny colour
changes a pulse is read from. A clip can therefore come back undetermined
where the live run said live. That is said beside every answer rather
than hidden, because the one thing nobody must conclude from a clip is
that the liveness layer is broken.

What comes back includes the same picture the debug camera would have
drawn -- boxes, verdict, name, from the same module -- so that one
algorithm is never looked at through two different drawings.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from ..const import (
    DOMAIN,
    FACE_BARS_FILE,
    FACE_LOOK_SECONDS,
    FACE_MAX_FRAMES,
    FACE_MODELS,
    FACE_THRESHOLD_FLOOR,
)
from . import asking

_LOGGER = logging.getLogger(__name__)

#: How many frames of a clip are weighed. Enough for the temporal
#: measures to have something to read, few enough that trying a clip
#: takes seconds rather than the minute a run at the door does.
MOST_FRAMES = 48

#: What a clip is taken to last when nothing says. The recorder's own
#: default length.
ASSUMED_SECONDS = 30.0

#: Said with every answer from a file, every time.
CAVEAT = (
    "A recording is not a screen -- movement and parallax survive it -- "
    "but the compression flattens the colour changes a pulse is read "
    "from. Undetermined here can still be live at the door."
)


class TryError(Exception):
    """Why a clip could not be tried, in words to show somebody."""


async def on_clip(
    hass: HomeAssistant,
    entry: ConfigEntry,
    path: Path,
    seconds: float | None = None,
) -> dict[str, Any]:
    """Run the recogniser over the clip at ``path`` and say what it made of it.

    ``path`` is the caller's to have checked. **Nothing here takes a name
    off a wire and joins it to a folder**: this is handed a file already
    shown to be one of ours and already shown to be inside the media
    folder, by the same two checks every other clip command uses.
    """
    runtime = asking.runtime_of(hass, entry)
    if runtime is None:
        raise TryError("the integration is not set up")

    client, replay, fetch, verdict_, naming, conditions = [
        await asking._import(hass, name)
        for name in (
            ".client",
            ".replay",
            "..vision.fetch",
            "..vision.verdict",
            ".naming",
            "..vision.conditions",
        )
    ]
    for name in FACE_MODELS:
        await fetch.async_fetch_model(hass, name)

    faces = asking.shared(hass)
    if faces.worker is None:
        faces.worker = client.Worker(hass)
    detect = await asking._measured_at(hass, runtime, entry)
    try:
        frames, times = await _window(
            hass, faces.worker, replay, path, seconds or ASSUMED_SECONDS, detect
        )
    except replay.ReplayError as refused:
        raise TryError(str(refused)) from refused

    bars = await hass.async_add_executor_job(
        verdict_.Thresholds.load,
        Path(hass.config.path(DOMAIN, FACE_BARS_FILE)),
    )
    light = await hass.async_add_executor_job(
        conditions.light_of, frames[:: max(1, len(frames) // 8)], bars.daylight
    )

    sighting = await faces.worker.ask(frames, times, light, bars, detect)
    verdict = sighting.verdict
    if verdict.conditions.get("refused"):
        raise TryError(verdict.why)

    named, best = await asking.who(hass, entry, runtime, sighting)
    outcome = naming.outcome(
        named,
        verdict.name,
        judged=bool(sighting.boxes),
        crowded=int(verdict.conditions.get("crowded") or 0),
        vouched=sighting.vouched,
    )
    # The same gate the live path uses, for the same reason: a photograph
    # of whoever lives here matches as surely as they do.
    sure = outcome == naming.KNOWN_LIVE
    name = await asking.called(hass, named.person_id) if sure else None
    return {
        "outcome": outcome,
        "person": named.person_id if sure else None,
        "maybe_person": None if sure or named is None else named.person_id,
        "certain": sure,
        "resembles": round(float(best), 4),
        # How big the face was that the score came off. See `naming.face_px`.
        "face_px": naming.face_px(sighting),
        "name": verdict.name,
        "why": verdict.why,
        "signals": dict(verdict.signals),
        "words": dict(verdict.words),
        "conditions": dict(verdict.conditions),
        "frames": len(frames),
        "spread": replay.spread(times),
        "caveat": CAVEAT,
        "picture": await _drawn(hass, frames, times, sighting, verdict, name),
        # Offered, not kept: nothing is enrolled until somebody picks a
        # person for it.
        "sighting": await _held(hass, entry, replay, path, sighting, outcome),
    }


async def _held(
    hass: HomeAssistant,
    entry: ConfigEntry,
    replay: Any,
    path: Path,
    sighting: Any,
    outcome: str,
) -> str | None:
    """Keep the face this clip showed, at the clip's own size.

    **Why go back to the file at all.** The engine reads a clip at the
    tap's width, where a face at this door measures 15 to 93 px --
    measured over a real arrival, not one frame of twenty-three reaches
    the 112 px a sample must have to be kept as somebody's. At the file's
    own size, twenty-two of twenty-five do. The pixels were in the file
    the whole time; this fetches the single frame that matters.

    **The same moment, not a nearby one.** ``at`` is when the vector was
    read, so the frame held is the frame the answer is about rather than
    whatever was on screen when it finished.

    Whatever goes wrong here costs the offer and nothing else: the
    verdict, the name and the drawing are already made.
    """
    if not sighting.boxes or sighting.at is None:
        return None
    sightings = await asking._import(hass, ".sightings")
    try:
        still = await replay.still_at(path, sighting.at)
        return sightings.keep(
            hass,
            entry.entry_id,
            still,
            outcome,
            # Nothing vouched for the frame the vector was read off, so
            # there is nothing here worth keeping as somebody's face --
            # the same answer as a run that bound no identity at all,
            # for the same reason.
            sighting.vector if sighting.vouched else None,
        )
    except Exception:  # noqa: BLE001
        _LOGGER.debug("VD1: a clip's own frame could not be kept", exc_info=True)
        return None


async def _window(
    hass: HomeAssistant,
    worker: Any,
    replay: Any,
    path: Path,
    seconds: float,
    detect: Any,
) -> tuple[list, list[float]]:
    """The part of the clip worth judging, at the clip's own rate.

    **Spreading frames over a recording cannot exercise what this tool
    exists to show.** The pulse refuses past an eighth of a second
    between frames and the landmark measures past a fifth, while the 48
    frames this used to take across a thirty-second clip are six tenths
    of a second apart. Every temporal measure then refused by
    construction, and the only thing a clip could ever test was
    detection, identity and the single-frame model.

    So: two passes. The first is the old spread, and it is asked nothing
    but **where the face is largest** -- detection alone, which is cheap.
    The second reads ``FACE_LOOK_SECONDS`` ending at that moment, at the
    clip's own frame rate, which is what the door itself reads: a run is
    taken as somebody arrives, so the biggest face belongs at the end.

    A clip nothing was found in is judged as it always was, over the
    spread -- there is no moment to centre on, and the answer is going to
    be "nobody" either way.
    """
    spread, times = await replay.frames_of(path, MOST_FRAMES, seconds)
    size = int((detect or {}).get("size") or 0) or None
    try:
        readings = await worker.score(spread, (size,) if size else ())
    except Exception:  # noqa: BLE001
        _LOGGER.debug("VD1: a clip could not be swept", exc_info=True)
        return spread, times
    rows = max(readings.values(), key=len, default=[])
    # **The biggest face this door would have believed**, not the biggest
    # box the sweep could find.
    #
    # The sweep detects at the worker's calibration floor -- 0.05, which
    # is right for a pass whose whole job is to measure where a threshold
    # belongs. Picking the largest box it returns, without once looking
    # at the score beside it, means a doorframe or a radiator that scored
    # 0.11 can be larger than a face and take the window with it.
    #
    # It did. Measured on one real arrival, 27 December 2026: the window
    # landed on 21.1 to 28.7 s of a clip whose visitor was in frame from
    # 3.1 s, and the run came back "not one of 36 frames carried a single
    # face" -- true of those 36, and nothing to do with the detector.
    # Held to the door's own bar the sweep picks 11.9 s instead, a face
    # of 94 px scoring 0.84, and the window it opens there carries eleven
    # frames of her through to the judging.
    #
    # **And a sweep that believed nothing still opens a window.** Holding
    # the choice to the door's bar made a second way to lose the clip: at
    # 1.6 frames a second the sweep can miss every moment the visitor
    # cleared 0.7, and falling back to the spread then throws the clip
    # away -- those 48 frames are 0.625 s apart against a widest_step of
    # 0.2, so the judge refuses them before a measure is taken. Measured
    # on this door's own recordings, 28 December 2026: three clips of
    # five came back "nobody" with exactly 48 frames, which is the
    # spread. So the bar chooses among the believed, and where nothing
    # was believed the **surest** box is taken instead of the biggest --
    # which is the half of this that keeps a doorframe out of the window.
    bar = float((detect or {}).get("threshold") or FACE_THRESHOLD_FLOOR)
    seen = [
        at for at in range(min(len(rows), len(times))) if rows[at].face_px
    ]
    worth = [at for at in seen if rows[at].score >= bar]
    if worth:
        biggest = max(worth, key=lambda at: rows[at].face_px)
    elif seen:
        biggest = max(seen, key=lambda at: (rows[at].score, rows[at].face_px))
    else:
        return spread, times
    start = max(0.0, times[biggest] - FACE_LOOK_SECONDS)
    return await replay.window_of(
        path, start, FACE_LOOK_SECONDS, FACE_MAX_FRAMES
    )


def _frame_at(frames: list, times: list[float], when: float | None) -> int:
    """Which of the weighed frames the described box was found in.

    ``Sighting`` says it plainly: the box, the landmarks and ``at`` all
    describe **the frame that showed the face largest**, which is rarely
    the last one of a run. Drawing that box on any other frame paints a
    rectangle where nobody is -- over a doorframe, over the corridor,
    over the wall -- and the owner reads it as the machine seeing things.

    ``-1`` where the instant is unknown: there is nothing better to do
    than the newest frame, and a run that carried no instant carried no
    box either.
    """
    both = min(len(frames), len(times))
    if when is None or not both:
        return -1
    return min(range(both), key=lambda at: abs(times[at] - when))


async def _drawn(
    hass: HomeAssistant,
    frames: list,
    times: list[float],
    sighting: Any,
    verdict: Any,
    name: str | None,
) -> str | None:
    """The frame the face was found in, with what was found drawn on it.

    The same drawing the debug camera makes, from the same module. A
    picture is the least important thing here, so whatever goes wrong
    making one, the answer still stands.
    """
    if not sighting.boxes:
        return None
    overlay, detect = [
        await asking._import(hass, one) for one in (".overlay", "..vision.detect")
    ]

    def draw() -> str:
        import numpy as np
        from PIL import Image

        found = [
            detect.Face(
                box=tuple(int(one) for one in box),
                score=1.0,
                landmarks=np.asarray(marks, dtype="float32"),
            )
            for box, marks in zip(sighting.boxes, sighting.landmarks)
        ]
        # One for one: the boxes are in the pixels of these very frames,
        # and this draws on **the one they were found in** -- so an age
        # of zero is the truth rather than a claim.
        drawn = overlay.draw(
            np.asarray(frames[_frame_at(frames, times, sighting.at)]),
            found,
            verdict,
            name,
            1.0,
            age=0.0,
        )
        out = io.BytesIO()
        Image.fromarray(drawn[:, :, ::-1].copy()).save(out, "JPEG", quality=85)
        return base64.b64encode(out.getvalue()).decode()

    try:
        return await hass.async_add_executor_job(draw)
    except Exception:  # noqa: BLE001
        _LOGGER.debug("VD1: a clip could not be drawn", exc_info=True)
        return None
