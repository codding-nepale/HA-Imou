"""What one measure of a few seconds of video answers.

Several measures read the same run of frames, each on its own and each able
to come back with nothing: the pulse in the skin, the stirring of a face that
is never quite still, the parallax of a head turning, the moiré a screen
leaves. Any of them can find itself with nothing to measure -- there is no
colour under infrared, a run can be too short, a head may never turn -- and
that answer is not the same as "I looked, and there was none of it".

The two are kept apart here, in the one shape all of them answer in, because
the verdict has to weigh them differently: a measure that could not be taken
is absent from the reckoning, while a measure taken and come back empty is
evidence against a living face.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Signal:
    """What one measure found, and in what words.

    ``score`` runs from 0.0, none of what this measure looks for, to 1.0, as
    much of it as this measure can see. The scale is shared on purpose: the
    verdict weighs several of these against each other, and a measure
    answering on a scale of its own could not be weighed at all.

    ``score`` is ``None`` when the measure could not be taken here, and then
    it is not a zero and must never be read as one. ``why`` always says, in
    words a person can read, what was measured or what stopped it.
    """

    score: float | None
    why: str
