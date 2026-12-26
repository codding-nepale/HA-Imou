"""How far away they are, from what the detector already measured.

**No second model, and no extra work at all.** YuNet returns five
landmarks with every face it finds -- right eye, left eye, nose, two mouth
corners -- so the distance between the eyes, in pixels, is already
computed by the time anything else looks at the frame. A depth model would
be another graph over every frame; this is a subtraction and a division.

The relation is the pinhole one::

    distance = real_eye_spacing * focal_px / eye_spacing_px

and the reason it cannot simply be written down is twofold.

**A peephole is a fisheye.** A VD1 sees about 160 degrees, so a pinhole
focal length is wrong by a lot, and wrong differently in the middle of the
picture than at its edge.

**And nobody's eyes are the average.** Adults run roughly 55 to 72 mm
apart, which is a thirteen per cent error before the lens is considered at
all.

So neither number is assumed. The two are folded into one ``focal_px``
fitted **at the door**, from readings taken at distances the owner
measured with a tape. What it really stands for is "how many pixels apart
*this person's* eyes are at one metre, through *this* lens" -- which is
all the arithmetic ever needs, and is honest about being a property of the
installation rather than of optics.

**Refusing is a result here too.** Points that do not describe one lens, a
face too small for its eyes to be told apart, a face out at the edge where
the fisheye bends worst: each gives ``None`` rather than a number nobody
measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Any, Sequence

#: The smallest eye spacing, in pixels of the source frame, worth dividing
#: by. Below it one pixel of landmark error moves the answer by more than a
#: twentieth of itself, and the answer is shown to a tenth of a metre.
SMALLEST_SPACING = 20.0

#: How far a fitted point may sit from the curve before the points are said
#: not to describe one lens. A proportion, not a distance: 20 cm out at
#: four metres is the same quality of fit as 5 cm out at one.
WORST_RESIDUAL = 0.15

#: How many frames a figure is taken over. **Never one.** Measured on a
#: real arrival: the distance read off a single frame wobbles by 4.9 %
#: between neighbouring frames and by as much as 72 %, which at two metres
#: is a metre and a half of nonsense on a reading shown to a tenth. A
#: running median over seven brings that to 0.1 % and 20 % -- the 20 %
#: being moments when the person really was moving, which is a figure
#: changing rather than a figure wrong.
#:
#: Seven frames is a little over half a second at the clock this camera
#: runs at. Longer would be steadier and would lag a walk.
OVER_FRAMES = 7

#: How far from the middle of the picture a face may be and still be
#: measured, as a share of the half-diagonal. A fisheye compresses hardest
#: at its edge, which is where the pinhole relation this rests on is
#: furthest from true.
FURTHEST_OUT = 0.80


@dataclass(frozen=True)
class Fit:
    """What one door's lens and one household's eyes come to together.

    ``focal_px`` is the product of the two, in pixel-metres: eye spacing in
    pixels times distance in metres, which the pinhole relation holds
    constant. ``residual`` is the worst proportional miss over the points
    it was fitted from, and ``points`` how many there were.
    """

    focal_px: float
    residual: float
    points: int

    @property
    def good(self) -> bool:
        return self.residual <= WORST_RESIDUAL


def fit(points: Sequence[tuple[float, float]]) -> Fit | None:
    """One ``Fit`` from ``(eye_spacing_px, metres)`` pairs, or ``None``.

    Two points are enough and more are better. ``None`` when there are
    fewer than two usable ones, or when the fit comes to nothing -- a tape
    measure read wrongly, a second person standing in, or a face at the
    edge of the fisheye all look alike from here, and all of them show up
    in the residual rather than in the answer.
    """
    kept = [
        (float(spacing), float(metres))
        for spacing, metres in points
        if spacing >= SMALLEST_SPACING and metres > 0.0
    ]
    if len(kept) < 2:
        return None
    # The median rather than the mean: one point taken while somebody
    # leaned in, or one tape measure read off by a metre, should move the
    # answer by nothing and show up in the residual instead.
    focal = median(spacing * metres for spacing, metres in kept)
    if focal <= 0.0:
        return None
    worst = max(
        abs(focal / spacing - metres) / metres for spacing, metres in kept
    )
    return Fit(focal_px=focal, residual=worst, points=len(kept))


def metres(
    eyes_px: float, fitted: Fit | None, out_of_middle: float = 0.0
) -> float | None:
    """How far away, or ``None`` where this must not pretend to know.

    ``out_of_middle`` is how far the face sits from the centre of the
    picture, as a share of the half-diagonal: 0 in the middle, 1 at the
    corner. Past ``FURTHEST_OUT`` the fisheye has bent the geometry too far
    for the straight-line relation underneath this to mean anything.
    """
    if fitted is None or not fitted.good:
        return None
    if eyes_px < SMALLEST_SPACING or out_of_middle > FURTHEST_OUT:
        return None
    return fitted.focal_px / eyes_px


def off_centre(box: Any, width: float, height: float) -> float:
    """Where a face stood in the picture, as a share of the half-diagonal.

    ``box`` is ``(x, y, width, height)`` as the detector returned it, in the
    pixels of the frame. 0 is the middle of the picture and 1 its corner,
    which is what ``metres`` wants for ``out_of_middle``.

    **An unusable box reads 1, not 0.** Reading it as "in the middle" would
    let exactly the runs nothing is known about through the one gate that
    keeps the fisheye's worst corner from being quoted to a tenth of a
    metre -- a figure derived from a shape nobody checked is worse than
    none.
    """
    try:
        x, y, across, down = (float(one) for one in box)
        half_x, half_y = float(width) / 2.0, float(height) / 2.0
    except (TypeError, ValueError):
        return 1.0
    # Both sides, not merely the diagonal they make: a frame no pixels wide
    # still has a half-diagonal if it is tall, and a face would be placed
    # across a picture that does not exist.
    if half_x <= 0.0 or half_y <= 0.0:
        return 1.0
    corner = (half_x**2 + half_y**2) ** 0.5
    out = (
        (x + across / 2.0 - half_x) ** 2 + (y + down / 2.0 - half_y) ** 2
    ) ** 0.5
    share = out / corner
    # NaN in, 1 out. `min(nan, 1.0)` is NaN, and every comparison against
    # NaN is false -- so a box carrying one would have sailed through the
    # one gate that keeps the fisheye's worst corner from being quoted to
    # a tenth of a metre, which is the opposite of what is written above.
    if not isfinite(share):
        return 1.0
    return min(share, 1.0)


def steady(
    spacings: Sequence[float], fitted: Fit | None, out_of_middle: float = 0.0
) -> float | None:
    """How far away, over the last few frames rather than the last one.

    ``spacings`` is the eye spacing of each frame of a run, oldest first,
    with ``0.0`` where no face was found. The answer is the median of the
    last ``OVER_FRAMES`` that carried one -- the end of the run, because
    "how far away are they" means now, not on average while they walked.

    ``None`` when fewer than ``OVER_FRAMES`` frames carried a face: a
    median over two of them is barely a median, and this is the figure a
    person reads off a sensor and believes.
    """
    seen = [float(one) for one in spacings if one and one >= SMALLEST_SPACING]
    if len(seen) < OVER_FRAMES:
        return None
    return metres(median(seen[-OVER_FRAMES:]), fitted, out_of_middle)
