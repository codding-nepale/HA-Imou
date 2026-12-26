"""Choosing the detector's threshold from what was measured at one door.

Pure arithmetic: no frames, no numpy, no models, no files. It is given the
best score of each frame of two phases and says what to use, or that it
will not say.

**Why this exists.** The bundle carries ``score_threshold = 0.9`` because
that is OpenCV's own default, written for benchmark precision on frontal
portraits. Measured against a real arrival at a real door, it found the
face on 19 of 140 frames; 0.5 found it on 82, with no false alarm at all
on 144 frames where no face was readable. The right number is a property
of the door, not of the model, so it is measured where the software is
installed.

**Why the second phase is a person standing far away** rather than an
empty corridor: it is the harder test, and it is the one that matters --
a door must not react to somebody passing at a distance. It also removes
the need to check that a box landed on the face. Anything else in the
scene that scores highly -- a radiator, a door frame, a light fitting --
is *still there* during the far phase, so a threshold that raises nothing
then has already excluded it. The guarantee comes from holding the scene
still.

**Refusing is a result.** A threshold invented from a measurement that did
not separate grants a confidence nobody earned, to a system that may one
day open a door.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import Any, Sequence

# How far above the worst false alarm a reading must sit before it counts
# as the face rather than as the scene. Also the floor under the chosen
# threshold, so that it never rests exactly on the cliff it was measured
# against.
MARGIN = 0.05

# How much of the near phase must separate before a size is believed. Under
# this the person was there and the detector mostly did not see them, which
# no threshold fixes.
LEAST_SEEN = 0.30

# The smallest face, **in the source frame**, worth handing the recogniser:
# SFace aligns to 112x112, so below it the crop is an upscale of nothing.
#
# In the source frame and not at the detector's input, and the difference
# decides the answer: at the door this was measured at, the face is about
# 290 px in the source and 32 px at a 320 input. Detection works well at
# 32, because the network is looking for a face in its own frame; the
# recogniser is handed the 290, because the box is mapped back and the crop
# taken from the full-size picture. Judging the input size instead would
# have rejected 320 at the one door where it was proved to work.
SMALLEST_FACE = 112.0


@dataclass(frozen=True)
class Reading:
    """The best detection in one frame, at one input size.

    ``face_px`` is that detection's larger side **in the source frame**.
    ``eyes_px`` is how far apart the two eyes were in that same frame,
    which costs nothing: the detector returns five landmarks with every
    face it finds, so the gap between two of them is already computed by
    the time anything else looks at the picture. ``face/distance.py``
    turns it into metres, once a door has been measured.

    A frame with nothing in it reads ``Reading(0.0, 0.0, 0.0)``: it is
    evidence too, and the phase it belongs to is what gives it meaning.
    """

    score: float
    face_px: float
    eyes_px: float = 0.0


@dataclass(frozen=True)
class Choice:
    """What to use, or a refusal. ``why`` is always set, in plain words.

    On a refusal ``size`` and ``threshold`` are both ``None``: nothing that
    reads this can mistake a failed measurement for a measured number.
    ``evidence`` carries what was measured either way, so that a panel can
    show *why* rather than assert.
    """

    size: int | None
    threshold: float | None
    why: str
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def measured(self) -> bool:
        return self.threshold is not None


def _weigh(
    near: Sequence[Reading],
    far: Sequence[Reading],
    ceiling: float,
    floor: float,
) -> dict[str, Any]:
    """One size, weighed on its own. Always returns its evidence."""
    far_max = max((r.score for r in far), default=0.0)
    bar = far_max + MARGIN
    usable = [r for r in near if r.score > bar]
    seen = len(usable) / len(near) if near else 0.0
    found: dict[str, Any] = {
        "near_frames": len(near),
        "far_frames": len(far),
        "far_max": round(far_max, 4),
        "separated": len(usable),
        "separated_share": round(seen, 4),
        "threshold": None,
        "refused": None,
    }
    if not near or not far:
        found["refused"] = "no frames were taken"
        return found
    if seen < LEAST_SEEN:
        found["refused"] = "the face was seen too rarely to tell it from the scene"
        return found
    face = median(r.face_px for r in usable)
    found["face_px"] = round(face, 1)
    if face < SMALLEST_FACE:
        found["refused"] = "the face is too small at this distance to be recognised"
        return found
    middle = median(r.score for r in usable)
    found["near_median"] = round(middle, 4)
    # Halfway between the worst the scene offered and the ordinary sighting
    # of a face: as low as it can go without nearing the one, as high as it
    # can without losing the other. Then held inside the bounds the caller
    # sets -- never under the floor, never over what the model shipped with.
    threshold = round(min(max((far_max + middle) / 2, bar, floor), ceiling), 3)
    found["threshold"] = threshold
    found["seen_at_threshold"] = sum(1 for r in near if r.score >= threshold)
    found["false_alarms_at_threshold"] = sum(1 for r in far if r.score >= threshold)
    # **The clamps can disagree with the measurement, and then the
    # measurement wins.** `min` runs last, so a ceiling below `far_max +
    # MARGIN` drags the bar back down to where the scene reaches it: a door
    # whose radiator scores 0.90, against a model shipped at 0.90, would
    # come out "measured" while the page said nothing was raised at a
    # distance and something was. Counted rather than reasoned about,
    # because the count is the claim being made.
    if found["false_alarms_at_threshold"]:
        found["threshold"] = None
        found["refused"] = (
            "no bar both sees the face and ignores what stands at a distance"
        )
    return found


def choose(
    near: dict[int, Sequence[Reading]],
    far: dict[int, Sequence[Reading]],
    ceiling: float,
    floor: float,
) -> Choice:
    """The size and threshold to use at this door, or a refusal.

    ``near`` and ``far`` hold one list of readings a frame per candidate
    input size, both phases having been scored from the same frames.
    ``ceiling`` is the bundle's own ``score_threshold``: a measurement may
    lower the bar, never raise it above what the model was shipped with.
    ``floor`` is how far down it may go: below it the detector starts
    answering about the corridor rather than about a face, and that is the
    same bound the settings page enforces by hand. Both writers share it,
    so neither can set what the other would have refused.

    **The cheapest size that separates wins.** The smaller is a quarter of
    the work for the same face, so it is tried first and the larger one is
    the fallback rather than the default.
    """
    weighed = {
        size: _weigh(near.get(size, ()), far.get(size, ()), ceiling, floor)
        for size in sorted(set(near) | set(far))
    }
    evidence: dict[str, Any] = {
        "by_size": weighed, "ceiling": ceiling, "floor": floor,
    }
    for size, found in weighed.items():  # sorted, so the cheapest first
        if found["threshold"] is not None:
            share = found["seen_at_threshold"] / found["near_frames"]
            return Choice(
                size=size,
                threshold=found["threshold"],
                why=(
                    f"the face was seen on {found['seen_at_threshold']} of "
                    f"{found['near_frames']} frames at {size} px "
                    f"({share * 100:.0f}%), and nothing was raised on "
                    f"{found['far_frames']} frames at a distance"
                ),
                evidence=evidence,
            )
    reasons = "; ".join(
        f"{size} px: {found['refused']}" for size, found in weighed.items()
    )
    return Choice(
        size=None,
        threshold=None,
        why=(
            f"nothing was measured that could be trusted -- {reasons}"
            if reasons
            else "nothing was measured"
        ),
        evidence=evidence,
    )
