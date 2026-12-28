"""Which of the enrolled people a face is, if any.

The worker returns a vector and never a name: the record of who lives
here belongs on Home Assistant's side of the socket, and sending
everybody's biometrics into a subprocess on every request is the wrong
direction for them to travel. So the comparing happens here, with the
same ``similarity`` the faces page already uses on a photograph somebody
offers -- the same measure on a face from a frame instead of one from a
file.

**Two bars, and the gap between them is the point.** Above ``certain`` a
face is taken for the person without asking. Between ``doubt`` and
``certain`` it is a resemblance worth putting to somebody, which is a
different answer from either. Below ``doubt`` it is nobody -- and the
best score is still reported, because "no match" and "no match, and the
closest was 0.72" are different things to whoever reads it.

Nothing here decides anything. It says who the face most resembles and
how much; what that is worth is the caller's to judge.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Any, Mapping, Sequence

import numpy as np

from ..vision.embed import similarity


@dataclass(frozen=True)
class Named:
    """The closest enrolled person to one face, and how close.

    ``certain`` says which side of the upper bar the resemblance fell:
    ``True`` is "this is them", ``False`` is "this looks like them, and
    somebody should be asked".
    """

    person_id: str
    similarity: float
    certain: bool


def closest(
    vector: np.ndarray,
    enrolled: Mapping[str, Sequence[np.ndarray]],
    certain: float,
    doubt: float,
) -> tuple[Named | None, float]:
    """The person ``vector`` most resembles, and the best score seen.

    The score comes back whether or not anybody was named: a run that
    matched nobody at 0.72 and one that matched nobody at 0.11 are the
    same answer and very different news.

    A person is scored at their **best** photograph, not their average.
    Somebody enrolled three times -- once in a hat, once at night -- is
    not less themselves for having been photographed badly once, and the
    whole reason to keep several is that one of them will be the one that
    looks like today.
    """
    return closest_of([vector], enrolled, certain, doubt)


def closest_of(
    reads: Sequence[np.ndarray],
    enrolled: Mapping[str, Sequence[np.ndarray]],
    certain: float,
    doubt: float,
    judged: int | None = None,
) -> tuple[Named | None, float]:
    """The same question, asked of every read of a face, middle answer kept.

    **Why several reads and not one fused vector.** The two bars this is
    weighed against are measured frame by frame: one read of a face
    against one enrolled photograph. Average the reads into a template
    first and the number put to those bars is no longer on the scale
    they were taken on -- a door measured at 0.51 would quietly become a
    door calibrated at something else. So each read is scored exactly as
    a single read has always been scored, and the **median** of those
    scores is the answer.

    **Why the median and not the best.** The best of several draws
    climbs with every extra draw, which is a slow way to let a stranger
    in. The median of several draws sits where one draw sits, with less
    scatter: it cannot reach where a single read could not, and it stops
    one unlucky frame from deciding. Measured at a real door on 28
    December 2026: one read gave 0.4116, between a doubt of 0.36 and a
    certainty of 0.51, where that door's own calibration had measured
    the same person at 0.432 to 0.718 over seventy comparisons.

    **The first read is the face in the box**, and it has to resemble
    whoever is named. Everything a run publishes about where the face
    was -- the box, the landmarks, the instant, the picture kept to be
    enrolled from -- describes that one frame, so a name reached over
    its head would be two answers about two faces. It is held only to
    ``doubt``, the bar below which nothing is claimed at all: the whole
    reason to read a run several times is that one read is noisy, and
    insisting the first one be *good* would give the noise back its vote.

    **A read the liveness layer never judged may lower a score or agree
    with it, and may never be what carries it to certainty.** ``judged``
    says how many of ``reads`` were taken from the frames a living
    person was weighed over; they come first. The score reported is the
    median of all of them, so an odd read still pulls an answer down.
    Certainty is asked of the judged ones alone.

    The attack that buys: somebody who resembles a resident a little --
    over the doubt bar, which is all it takes -- holding that resident's
    photograph up while the exposure is still settling, and being named
    with certainty for it. No cap on the unjudged reads would do, because
    a median is a *value*: one of them can be the middle one however few
    there are.

    Each person is still scored at their **best** photograph.
    """
    best: Named | None = None
    best_score = -1.0
    first = 0.0
    for person_id, vectors in sorted(enrolled.items()):
        for other in vectors:
            try:
                kept = np.asarray(other, dtype=np.float32)
                scores = [similarity(one, kept) for one in reads]
            except (ValueError, TypeError):
                # A stored vector of the wrong shape or length is left out
                # rather than allowed to raise in the middle of a run. It
                # cannot be compared, which is not the same as being far
                # away, so it is not scored at all.
                continue
            if not scores:
                continue
            score = float(median(scores))
            if score > best_score:
                best_score = score
                first = scores[0]
                weighed = scores if judged is None else scores[: max(1, judged)]
                best = Named(
                    person_id=person_id,
                    similarity=score,
                    certain=score >= certain
                    and float(median(weighed)) >= certain,
                )
    if best is None or best.similarity < doubt or first < doubt:
        return None, best_score if best_score > -1.0 else 0.0
    return best, best_score


# -- who, and whether they were there ----------------------------------------
#
# Two questions, and the answer is both at once. The owner put it in three
# cases: "it really is X and it is not a fake", "it really looks like X but
# it is a fake", and "nobody we know".
#
# **The middle one is the whole reason the liveness layer exists.** Somebody
# holding a photograph of the person who lives here is not a near miss of
# "known": it is the attack, and it must never be shown in the same words,
# the same colour or the same sentence as a visitor walking up. Anything
# that reads them as alike -- a single "recognised" flag, a name with a
# footnote -- is a key cut for whoever held the photograph.

#: Somebody enrolled here, and a living person.
KNOWN_LIVE = "known_live"
#: Somebody enrolled here, and **not** a living person: a picture of them
#: held up to the peephole.
KNOWN_SPOOF = "known_spoof"
#: Somebody enrolled here, and whether they were really there could not be
#: decided -- which at night, in infrared, is the ordinary answer rather
#: than a fault.
KNOWN_UNSURE = "known_undetermined"
#: A living person nobody here knows.
STRANGER_LIVE = "stranger_live"
#: A picture of somebody nobody here knows.
STRANGER_SPOOF = "stranger_spoof"
#: Nobody here knows them, and whether they were there is undecided.
STRANGER_UNSURE = "stranger_undetermined"
#: No face was there to ask about.
NOBODY = "nobody"
#: Faces were there, but never one alone to be judged. Not "nobody": the
#: difference between an empty doorstep and two people on it is the whole
#: of what somebody reading this needs to know.
SEVERAL = "several"

_BY_LIFE = {
    "live": (KNOWN_LIVE, STRANGER_LIVE),
    "spoof": (KNOWN_SPOOF, STRANGER_SPOOF),
    "undetermined": (KNOWN_UNSURE, STRANGER_UNSURE),
}


def outcome(
    named: Named | None,
    liveness: str,
    judged: bool = True,
    crowded: int = 0,
    vouched: bool = True,
) -> str:
    """One answer out of who they are and whether they were there.

    ``liveness`` is the verdict's own ``name``. ``judged`` is whether any
    frame held one face to be judged, and ``crowded`` how many held more
    than one.

    **An empty doorstep and two people on it are not the same answer.** A
    run that found nobody is ``NOBODY``; a run that found people but never
    one alone is ``SEVERAL``, because reporting that as "nobody" would
    hide a second person standing behind the first -- which is one of the
    ways a face is made to answer for another.

    A face between the two bars -- a resemblance worth asking about, not a
    certainty -- counts as **not known** here. This answer is read by
    things that act; "probably maman" is a sentence for a person to weigh,
    not a state for a door to be opened on.

    ``vouched`` is whether the single frame the name was read off passed
    the spoof model on its own account. **It can lower an answer and
    never raise one.** A run whose frames measured a living person over
    their whole length, but whose one named frame nothing would vouch
    for, is not a certainty -- and it is not a stranger either, which is
    what refusing the name outright used to make of it. An accusation
    survives it untouched: "a picture of maman is at your door" is the
    one sentence an attack in progress gives, and softening it to
    "somebody unknown" would throw that away.
    """
    if not judged:
        return SEVERAL if crowded else NOBODY
    known = named is not None and named.certain
    # Only where there *is* a name. The geometric refusals -- two people,
    # a hole in the track, a picture repeated -- withhold the vector and
    # leave nothing vouched for, and reading that as a doubt about the
    # run would quietly stop "a real person nobody knows is at the door"
    # from ever being said again whenever two people are on the step.
    if named is not None and not vouched and liveness == "live":
        liveness = "undetermined"
    pair = _BY_LIFE.get(liveness)
    if pair is None:
        # A liveness this does not know is not treated as the safest of the
        # ones it does; it is treated as undecided, which is what it is.
        pair = _BY_LIFE["undetermined"]
    return pair[0 if known else 1]


def face_px(sighting: Any) -> int | None:
    """The larger side of the box a name was read off, or ``None``.

    Published beside every match score, because it is a fact about that
    score. Measured over a real arrival at the width the engine reads at,
    the face here is 15 to 93 px and the recogniser aligns to 112: not
    one frame of a real visit is handed the size it wants, so every
    comparison is made on a crop that was enlarged to reach it. What that
    costs was measured too -- the vector moves by 0.021 on the frame
    production names from, a tenth of the gap between doubt and certainty
    -- which is why the take is not decoded wider. It is not nothing,
    though, and somebody reading a score is entitled to know it.
    """
    boxes = getattr(sighting, "boxes", None) or ()
    if not boxes:
        return None
    try:
        return int(round(max(float(boxes[0][2]), float(boxes[0][3]))))
    except (TypeError, ValueError, IndexError):
        return None
