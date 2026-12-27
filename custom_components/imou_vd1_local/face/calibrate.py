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

import math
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


# -- how sure before a name is said ------------------------------------------
#
# The detector's bar above is about *whether there is a face*. These two are
# about *whose it is*, and they were never measured: 75 and 55 were written
# down before anything had been weighed, and the const file said so. At one
# real door that 75 named nobody at all -- the same person, filmed by their own
# peephole and compared with their enrolled photograph, scored 0.420 to
# 0.589.
# A bar nothing can reach is not a strict setting; it is a feature that is
# off and says nothing about being off.


#: SFace's own line between one person and another, as its authors publish
#: it and as `portrait.py` already uses it when it decides whether two
#: photographs are of the same person. A measurement at one door may ask
#: for more than this; it may never ask for less, because below it the
#: model itself makes no claim.
PUBLISHED_SAME = 0.363

#: How many pairs of each kind before a measurement is worth more than the
#: published line. Twenty of each is not statistics -- it is enough to
#: notice that a door is unlike the benchmark, which is all this claims.
ENOUGH_PAIRS = 20


@dataclass(frozen=True)
class Bars:
    """How sure to say a name, and how sure to bother asking. Or a refusal.

    ``certain`` and ``doubt`` are whole percentages, the way the settings
    hold them, with ``doubt`` always below ``certain``. On a refusal both
    are ``None`` and ``why`` says what was missing, so that nothing can
    mistake an unmeasured door for a measured one.
    """

    certain: int | None
    doubt: int | None
    why: str
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def measured(self) -> bool:
        return self.certain is not None


def _at(rows: Sequence[float], which: float) -> float:
    """The value ``which`` of the way up a sorted list."""
    kept = sorted(rows)
    return kept[min(len(kept) - 1, max(0, int(which * len(kept))))]


def choose_bars(
    same: Sequence[float],
    others: Sequence[float],
    published: float = PUBLISHED_SAME,
) -> Bars:
    """Where the two bars belong at this door, or a refusal.

    ``same`` holds similarities between two sightings of **one** person and
    ``others`` between sightings of **two** people. Both are cosines, and
    how they were labelled is the caller's business -- what matters here is
    that neither label can be wrong, because a bar built on a guess is the
    thing this exists to replace.

    **The lower bar keeps strangers out.** It sits above everything two
    different people scored, so that a resemblance which only a stranger
    could produce is never even asked about. Never below the model's own
    published line either: under that, SFace makes no claim and neither
    may this.

    **The upper bar lets the household in.** It sits at the bottom of the
    range one person scores against themselves, less a little, so that a
    bad day -- a hat, the light behind them -- is still them.

    **And if the two cross, nothing is measured.** A door where strangers
    score as highly as residents has no bar that is both safe and useful,
    and saying so is the honest answer. The published line stands, the
    owner is told, and nobody is named on the strength of a number that
    separates nothing.
    """
    evidence: dict[str, Any] = {
        "same_pairs": len(same),
        "other_pairs": len(others),
        "published": published,
    }
    if len(same) < ENOUGH_PAIRS or len(others) < ENOUGH_PAIRS:
        return Bars(
            None,
            None,
            f"too little to measure: {len(same)} pairs of one person and "
            f"{len(others)} of two, where {ENOUGH_PAIRS} of each are needed",
            evidence,
        )
    # The worst a stranger managed, less the top hundredth so that one odd
    # pair cannot set the bar for the door.
    strangers = _at(others, 0.99)
    # The worst the same person managed, less the bottom tenth for the same
    # reason: a blurred frame is not what the household should be judged by.
    household = _at(same, 0.10)
    evidence.update(
        strangers_p99=round(strangers, 4),
        household_p10=round(household, 4),
        strangers_max=round(max(others), 4),
        same_median=round(_at(same, 0.5), 4),
    )
    doubt = max(strangers, published)
    # **Against the worst a stranger managed, not against its hundredth.**
    # The percentile is there so that one odd pair cannot set the lower
    # bar; it must not become a way of stepping over the very pairs that
    # matter. With thirty negatives the two are the same number, and the
    # hole does not show; with a thousand, the percentile would discard
    # the ten nearest misses and the upper bar could land below them.
    worst = max(others)
    if household <= doubt or household <= worst:
        return Bars(
            None,
            None,
            f"strangers reach {worst:.3f} and the same person falls to "
            f"{household:.3f}: there is no bar between them at this door",
            evidence,
        )
    # **Rounded up, and checked again once rounded.** What is measured is
    # a cosine and what is kept is a whole percent, and the gap between
    # them is not decoration: a household holding 0.554 against a stranger
    # at 0.553 passes every test above and rounds to 55, which is a bar of
    # 0.55 -- underneath the stranger it was meant to clear. So both bars
    # round away from the faces they admit, and the upper one is put above
    # the worst stranger a second time, in the units it will be stored in.
    certain, doubt = _whole(household), _whole(doubt)
    # Rounding up is what keeps the kept bar above the worst stranger:
    # `household` already clears it, and a ceiling only raises. Putting
    # that second check here as well was a guard that could not fail,
    # which a mutation run said plainly.
    certain = max(certain, doubt + 1)
    if certain > 100:
        return Bars(
            None, None, "the bar would be above anything a cosine can be", evidence
        )
    return Bars(
        certain,
        doubt,
        f"two people reached {worst:.3f} at most and one person held "
        f"{household:.3f} at worst, over {len(same)} and {len(others)} pairs",
        evidence,
    )


def _whole(cosine: float) -> int:
    """A cosine as the whole percentage the settings keep, 1 to 100.

    Upwards, never to the nearest. A bar kept lower than the one measured
    admits faces the measurement excluded, and that is the only direction
    this can be wrong in that costs anything.
    """
    return min(100, max(1, math.ceil(cosine * 100)))


#: How much two boxes must share, from one frame to the next, to be one
#: person walking rather than two people passing. The same number the
#: worker uses to decide that two columns saw one face.
ONE_TRACK = 0.3


#: How alike one face of a track must be to an enrolled person before the
#: whole track is taken to be them. Generous on purpose: this is not the
#: bar being measured, it is only what sorts the evidence, and a track is
#: one person whatever any single frame of it scored. At one real door the
#: nearest anybody else came to a resident was 0.103, so a tenth of this.
LABEL_AT = 0.45


def tracks_of(frames: Sequence[Sequence[tuple[Sequence[float], Sequence[float]]]]):
    """Which faces are one person walking: a list of ``(frame, face)`` each.

    Joined across frames running, by boxes that overlap. A face cannot be
    exchanged for another between two frames a fraction of a second apart
    without the boxes parting, so a track is one person and nobody has to
    say who.
    """
    where: dict[tuple[int, int], int] = {}
    tracks: list[list[tuple[int, int]]] = []
    for at, faces in enumerate(frames):
        for one, (box, vector) in enumerate(faces):
            if not len(vector):
                continue
            joined = None
            if at:
                for other, (was, had) in enumerate(frames[at - 1]):
                    if not len(had) or (at - 1, other) not in where:
                        continue
                    if _overlap(box, was) > ONE_TRACK:
                        joined = where[(at - 1, other)]
                        break
            if joined is None:
                joined = len(tracks)
                tracks.append([])
            where[(at, one)] = joined
            tracks[joined].append((at, one))
    return tracks


def pairs_against(
    frames: Sequence[Sequence[tuple[Sequence[float], Sequence[float]]]],
    enrolled: dict[str, Sequence[Sequence[float]]],
    label_at: float = LABEL_AT,
):
    """The pairs the door really makes: a face seen, against a face enrolled.

    **This and not two sightings of each other.** At one real door, two
    frames of one approach agreed to a median of 0.812 while the same
    person against their own enrolled photograph came to 0.612 -- a studio
    portrait and a corridor at dusk are not the same picture of anybody.
    Bars measured on the easy pairing would be set a fifth too high and
    name nobody, which is the fault this whole calibration exists to end.

    **Labelled without anybody labelling.** A track is one person, so if
    any one of its faces clearly resembles somebody enrolled, every face
    in it is theirs -- the far, blurred ones included, which are exactly
    the ones a bar has to admit. And a face in the same frame as that
    track belongs to somebody else, whoever that is: a negative of the
    very kind production makes, and the only kind worth counting.
    """
    positives: list[float] = []
    negatives: list[float] = []
    named: list[tuple[list[tuple[int, int]], str]] = []
    for track in tracks_of(frames):
        best, whose = 0.0, None
        for at, one in track:
            vector = frames[at][one][1]
            for person, theirs in enrolled.items():
                for ref in theirs:
                    score = _cosine(vector, ref)
                    if score > best:
                        best, whose = score, person
        if whose is not None and best >= label_at:
            named.append((track, whose))
    for track, whose in named:
        here = {at for at, _one in track}
        mine = {(at, one) for at, one in track}
        for at, one in track:
            for ref in enrolled[whose]:
                positives.append(_cosine(frames[at][one][1], ref))
        for at in here:
            for one, (_box, vector) in enumerate(frames[at]):
                if (at, one) in mine or not len(vector):
                    continue
                for ref in enrolled[whose]:
                    negatives.append(_cosine(vector, ref))
    return positives, negatives


def pair_up(frames: Sequence[Sequence[tuple[Sequence[float], Sequence[float]]]]):
    """Two kinds of pair from what a clip showed, with labels that hold.

    ``frames`` is one list a frame, oldest first, of ``(box, vector)`` for
    every face found in it -- which is what ``Worker.watch`` gives back.

    **Same person, by construction.** Two frames running, boxes that
    overlap: a face cannot be exchanged for another between them without
    the boxes parting. Nobody has to say who it was.

    **Two people, by construction.** Two faces in *one* frame: nobody is
    in two places at once. This is the stronger of the two labels and the
    scarcer -- it needs a landing with more than one person on it, which
    is exactly what this door sees and a benchmark does not.

    A face with no vector is left out of both: it cannot be compared, and
    that is not the same as being far away.
    """
    same: list[float] = []
    others: list[float] = []
    for at, faces in enumerate(frames):
        kept = [(box, vector) for box, vector in faces if len(vector)]
        for one in range(len(kept)):
            for other in range(one + 1, len(kept)):
                others.append(_cosine(kept[one][1], kept[other][1]))
        if at == 0:
            continue
        before = [(box, vector) for box, vector in frames[at - 1] if len(vector)]
        for box, vector in kept:
            for was, had in before:
                if _overlap(box, was) > ONE_TRACK:
                    same.append(_cosine(vector, had))
    return same, others


def _overlap(one: Sequence[float], other: Sequence[float]) -> float:
    """How much two boxes share, over what they cover together."""
    left = max(one[0], other[0])
    top = max(one[1], other[1])
    right = min(one[0] + one[2], other[0] + other[2])
    bottom = min(one[1] + one[3], other[1] + other[3])
    if right <= left or bottom <= top:
        return 0.0
    both = (right - left) * (bottom - top)
    whole = one[2] * one[3] + other[2] * other[3] - both
    return both / whole if whole > 0 else 0.0


def _cosine(one: Sequence[float], other: Sequence[float]) -> float:
    """How alike two vectors are, between -1 and 1.

    In plain Python, because this module is read by a calibration and not
    by a frame loop: a hundred faces is five thousand pairs, which is
    nothing, and keeping numpy out of here keeps it testable on its own.
    """
    if len(one) != len(other) or not one:
        return 0.0
    both = sum(a * b for a, b in zip(one, other))
    first = sum(a * a for a in one) ** 0.5
    second = sum(b * b for b in other) ** 0.5
    if not first or not second:
        return 0.0
    return max(-1.0, min(1.0, both / (first * second)))
