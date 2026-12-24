"""Lifting the shadows a single curve cannot reach, for a still picture only.

When the corridor's timed light fires, the far doorway goes white and the
walls beside it sit in the bottom of the scale. ``vision/exposure.py`` takes
the veil off and puts the brightness back, but it has one curve for the whole
frame, so whatever it gives the walls it gives the doorway too, and the
doorway has nowhere left to go. Only 5.9% of the worst of these frames is
truly lost to white: the rest is not lost, it is squashed, and squashed by
different amounts in different corners.

This reads each corner on its own. The picture's brightness is smoothed into
a *base* -- a guided filter, which follows a real edge and smooths everything
either side of it -- and the base alone is raised by a power. Every pixel is
then multiplied by the ratio the base asked for, so the texture rides on top
untouched in proportion: what a person reads as contrast, the difference
between neighbouring pixels over the level they sit at, comes out where it
went in. Measured on the owner's three frames, 0.0676 to 0.0694, 0.0502 to
0.0502, 0.0848 to 0.0847, while the shadow level rises by a tenth to a
seventh. Putting the texture back by addition instead -- the obvious reading
of "untouched" -- halves that ratio, 0.0676 to 0.0372, because a fixed number
of counts laid on a brighter background is less to see, not more.

**What is clipped stays clipped.** The doorway is 13% and 15% of two of these
frames, already at 255 when they arrive, and nothing here brings any of it
back: the door stays white. What this buys is that a visitor standing in
front of that white is read against walls that have their tones. Nothing may
push a channel on to the top of the scale that was not there already, and
that is arithmetic rather than hope -- every pixel's scale is held to the
room it has left.

**Stills only, and it cannot go on the live stream.** Each pixel's lift
depends on its neighbours, so no lookup table can express it and ffmpeg has
no filter that does; putting it on the stream would mean pulling every frame
into Python and handing it back, which a small box cannot do thirty times a
second. This is for the dashboard's picture, the notification's snapshot and
the patch a face is recognised from.

**And never for the frames the liveness layer reads.** A gain that varies
across the picture is worse for them than one that does not: ``pulse.py``
reads a count or two of colour across a face and ``motion.py`` fractions of a
pixel, and a lift that differs between a cheek and the wall behind it invents
exactly the difference they are looking for. Raw pixels go to liveness,
always.

What it costs, on an Intel Core 7 240H, over fifteen runs. A Raspberry Pi 4
class core is four to six times slower and the bracketed figures are that
estimate, not a Pi measurement.

* 77 ms at 2880x1620, worst of twenty runs 85 [310-460 ms], peak 44 MB
  against a 14 MB frame, or 30 MB if the caller passes ``out`` and lets it
  work in place.
* 15 ms at 1280x720, worst 17 [59-89 ms].
* 2.6 ms on a 160x160 face patch, worst 2.8 [10-16 ms].
* ``weigh`` costs nothing measurable: it reads two measurements and no
  pixels at all. The two ``look`` calls behind them are a millisecond each
  when they are told the light, and twenty-one when they are not.

So unlike ``exposure``, this one is **not free and wants a switch**: at the
device's own resolution it is five times what the whole of ``exposure``
costs and holds three times the frame in working memory. On a stream-sized
still and on a face patch it is small enough to leave on. The figure belongs
in the panel and the README beside the switch, which are not this module's to
write.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .exposure import BLANK, QUIET, VISIBLE, Exposure
from .wrapper import check_frame

# The base's radius, as a share of the picture's short side. Swept from 0.02
# to 0.30 on the owner's veiled frame: the shadow level it reaches moves by
# 1.5 counts across that whole range, so this is not a knob in disguise. What
# it has to be is a share and not a count, or the same scene would be read
# differently at a face patch's size and at the device's own.
REACH = 0.08

# Counts. How far apart a neighbourhood's pixels must stand before the base
# follows them instead of smoothing over them -- the guided filter's own
# term, written as the step it answers to rather than as its square. Swept
# from 4 to 90 counts: the shadow level moves by 1.9 counts across all of it.
EDGE = 20.0

# The longest side the base is worked out at. It is a smoothed picture, so it
# does not need the pixels: swept from 50 to 512 on a 523-wide frame, the
# answer stops moving by 100 and never moves again, and this is twice that.
# It is also what makes the whole thing affordable -- the filter runs on a
# two-hundredth of the frame and only the multiplying is done on all of it.
COARSE = 200

# Rows at a time when the lift is applied, as in ``exposure``: at the
# device's own size the frame does not fit in cache and nothing else about
# this needs the whole of it at once.
BLOCK = 128

# Counts. The grain is read as a median of whole numbers through a fixed
# mask, so it can only land on multiples of this -- one over 0.6745 times
# six -- and a true grain of 1.73 counts can read as 1.48. Reckoning the cap
# from the reading alone lets that step through twice over, once in the
# stretch before this and once here: measured over a sweep of unevenly lit
# scenes it left 3.5 counts where three are allowed. The cap is set against
# the reading plus the step, which is the largest the truth can be.
GRANULAR = 1.0 / (0.6745 * 6.0)

# The narrowest power the search will look at. Not a limit on the result --
# the grain cap does that -- only the bottom of the bracket, and no frame
# measured here has asked for less than 0.6.
STEEPEST = 0.05


@dataclass(frozen=True)
class Lift:
    """What to do about the shadows of one scene, before any pixel is read.

    ``target`` is the brightness the picture had when the camera sent it, in
    counts, and the lift stops there: this layer puts back what the veil's
    removal took and does not go on to brighten a scene on its own account.

    ``most`` is the largest a pixel may be multiplied by, which is the grain
    this layer will show over the grain that was found -- the same reckoning
    ``exposure`` makes, because it is the same risk.

    ``why`` says which of them decided, in words, whether or not there is
    anything to do.
    """

    target: float
    most: float
    why: str

    @property
    def changes_nothing(self) -> bool:
        """Whether applying this would hand the frame straight back."""
        return self.most <= 1.0


def weigh(sent: Exposure, held: Exposure) -> Lift:
    """What the shadows of this scene may be given, from the measurements alone.

    Two readings, because two different questions are being asked of them.
    ``sent`` is the frame as the camera sent it and says how bright the
    picture was before anything touched it, which is where the lift stops.
    ``held`` is the frame as this layer receives it, after the veil has come
    off, and says how much grain there is to magnify -- which is not the same
    number, because the stretch has already multiplied it. Capping against
    the first instead lets the two gains compound: measured over a sweep of
    unevenly lit scenes, it left 4.2 counts of grain where three are allowed.

    Everything here can be decided without touching a pixel. How far the lift
    actually goes cannot -- it depends on how dark the corners are, which is
    what the base is for -- and that is worked out in ``lighten``.
    """
    # Nothing a frame measures is ever anything but a finite count, but an
    # estimate carried across a broken clock is, and every comparison below
    # answers False to a number that is not one -- so a reading like that
    # would pass every refusal and come out as a scale of nothing, which the
    # cast to whole counts then turns into whatever the machine felt like.
    # The same guard the stretch keeps, for the same reason.
    if not all(
        math.isfinite(reading)
        for reading in (*sent.bright, held.grain, held.flat)
    ):
        return _nothing("a reading this would be weighed on is not a number")

    # The same first question as the stretch asks, and for the same reason:
    # the cap below is reckoned from the grain, so a grain that could not be
    # read is a cap that was never set. A frame its camera has already
    # smoothed flat reads zero, and zero taken at face value is the most
    # permissive cap there is.
    if held.flat > BLANK:
        return _nothing(
            f"{held.flat:.0%} of the picture has no difference between "
            "neighbouring pixels, so the grain a lift would magnify could "
            "not be read"
        )

    noise = max(held.grain + GRANULAR, QUIET)
    most = VISIBLE / noise
    if most <= 1.0:
        return _nothing(
            f"{noise:.1f} counts of grain is already as much as this layer "
            "will show"
        )

    target = sum(sent.bright) / 3.0
    if not 0.0 < target < 255.0:
        return _nothing("the picture had no brightness of its own to put back")

    return Lift(
        target=target,
        most=most,
        why=(
            f"the shadows may be brought back to {target:.0f} counts, by at "
            f"most {most:.1f} times, over {noise:.1f} counts of grain"
        ),
    )


def lighten(
    frame: np.ndarray, plan: Lift, *, out: np.ndarray | None = None
) -> np.ndarray:
    """``frame`` with its dark corners raised, or ``frame`` itself untouched.

    ``frame`` is the picture **after** ``exposure.correct``, and ``plan`` is
    weighed from the measurement of the picture **before** it: the brightness
    being put back is the camera's own, not the stretched one's.

    Nothing is copied when nothing is done, as in ``exposure``: where the
    picture is evenly lit the power comes out at one and the caller's array
    comes straight back. Pass ``out`` to write into an array already held.
    """
    check_frame(frame)
    if plan.changes_nothing:
        return _hand_back(frame, out)

    height, width = frame.shape[:2]
    step = max(1, round(max(height, width) / COARSE))
    small = frame[::step, ::step].astype(np.float32).mean(axis=2)
    np.maximum(small, 1e-3, out=small)
    base = _base(small)

    power = _power_for(base, plan.target)
    if power >= 1.0:
        # The stretch has already put the picture back where the camera had
        # it. There is nothing left for the corners to be given.
        return _hand_back(frame, out)

    scale = 255.0 * np.power(base / 255.0, power)
    np.divide(scale, base, out=scale)
    # Only an upper bound is needed. A power under one on a value under 255
    # can only come out above it, so the lift is never a dimming and there is
    # nothing to hold it up from.
    np.minimum(scale, plan.most, out=scale)
    if float((scale * base - base).max()) <= VISIBLE:
        # Nowhere in the picture would move further than the least a person
        # can see, so the whole of the work below would be for nothing.
        return _hand_back(frame, out)

    return _spread(frame, scale, out)


def _nothing(why: str) -> Lift:
    """A plan that lifts nothing, and the words for why it does not."""
    return Lift(target=0.0, most=1.0, why=why)


def _hand_back(frame: np.ndarray, out: np.ndarray | None) -> np.ndarray:
    if out is None:
        return frame
    if out is not frame:
        out[...] = frame
    return out


def _box(plane: np.ndarray, radius: int) -> np.ndarray:
    """The mean over a square of ``2 * radius + 1``, by running sums.

    One pass per direction whatever the radius is, so a wide window costs no
    more than a narrow one, and the edge of the picture is held rather than
    counted short.
    """
    high, wide = plane.shape
    running = np.cumsum(plane, axis=0, dtype=np.float32)
    first = np.clip(np.arange(high) - radius - 1, -1, high - 1)
    last = np.clip(np.arange(high) + radius, 0, high - 1)
    above = np.where((first < 0)[:, None], 0.0, running[first])
    down = (running[last] - above) / (last - first)[:, None]
    running = np.cumsum(down, axis=1, dtype=np.float32)
    first = np.clip(np.arange(wide) - radius - 1, -1, wide - 1)
    last = np.clip(np.arange(wide) + radius, 0, wide - 1)
    left = np.where((first < 0)[None, :], 0.0, running[:, first])
    return (running[:, last] - left) / (last - first)[None, :]


def _base(small: np.ndarray) -> np.ndarray:
    """The picture's brightness with its texture smoothed out of it.

    He, Sun and Tang's guided filter, with the picture guiding itself. Where
    a neighbourhood is flat it comes back as that neighbourhood's mean; where
    it holds a real step it comes back as the picture. That is what keeps a
    halo off the doorway: smoothing across the edge instead would give the
    wall beside it a lift meant for the wall and the doorway at once.
    Measured on a hard black-to-white edge: the lift either side of it varies
    by 3 counts at this radius, which is under the least this project calls
    visible, and by nothing at all at a quarter of it.
    """
    radius = max(1, round(REACH * min(small.shape)))
    middle = _box(small, radius)
    spread = np.maximum(_box(small * small, radius) - middle * middle, 0.0)
    follow = spread / (spread + EDGE * EDGE)
    return _box(follow, radius) * small + _box((1.0 - follow) * middle, radius)


def _power_for(base: np.ndarray, target: float) -> float:
    """The power that brings the base's own average up to ``target``.

    Nothing is chosen here: the brightness to reach is the one the camera
    sent, and the power follows from it. That is what makes this layer
    self-limiting -- on an evenly lit scene the stretch has already reached
    that brightness and the answer is one, which is to say no lift at all.

    Found by halving the bracket, since the average of a power is not a power
    of the average and does not invert; twenty-four halvings put it inside a
    millionth. Each guess is weighed over the two hundred and fifty-six
    levels the base can be rounded to rather than over its pixels, because
    the only thing wanted of it is an average: on a face patch that is the
    difference between nine milliseconds and one, and the rounding moves the
    brightness it lands on by under half a count.
    """
    levels = np.arange(256, dtype=np.float64) / 255.0
    counts = np.bincount(
        np.clip(base, 0.0, 255.0).astype(np.uint8).ravel(), minlength=256
    ).astype(np.float64)
    counts /= counts.sum()
    if float(levels @ counts) * 255.0 >= target:
        return 1.0
    low, high = STEEPEST, 1.0
    for _ in range(24):
        middle = (low + high) / 2.0
        if float(np.power(levels, middle) @ counts) * 255.0 < target:
            high = middle
        else:
            low = middle
    return (low + high) / 2.0


def _between(small: int, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where each of ``length`` places falls between ``small`` of them."""
    at = (np.arange(length, dtype=np.float32) + 0.5) * (small / length) - 0.5
    at = np.clip(at, 0, small - 1)
    below = at.astype(np.int32)
    return below, np.minimum(below + 1, small - 1), (at - below).astype(np.float32)


def _spread(
    frame: np.ndarray, scale: np.ndarray, out: np.ndarray | None
) -> np.ndarray:
    """Multiply ``frame`` by ``scale``, which is smaller and has to be spread.

    The scale map is as smooth as the base it came from, so carrying it up to
    the frame's own size by straight-line interpolation loses nothing, and
    doing it a block of rows at a time is what keeps this off the far side of
    what a small box can hold: at the device's own size the alternative is
    three more copies of the frame in float.
    """
    height, width = frame.shape[:2]
    low, high, share = _between(scale.shape[1], width)
    columns = scale[:, low] + (scale[:, high] - scale[:, low]) * share[None, :]
    low, high, share = _between(scale.shape[0], height)
    if out is None:
        out = np.empty_like(frame)
    for top in range(0, height, BLOCK):
        rows = slice(top, min(top + BLOCK, height))
        under = columns[low[rows]]
        over = columns[high[rows]]
        here = under + (over - under) * share[rows][:, None]
        band = frame[rows].astype(np.float32)
        # Nothing that was below the top of the scale may be put on to it, so
        # each channel is allowed only the room it has left. A channel
        # already at 255 asks for less than one and is held at one instead,
        # which leaves it where it is: it is lost whatever happens to it, and
        # holding it back would only darken what is already white.
        room = 254.49 / np.maximum(band, 1e-3)
        np.maximum(room, 1.0, out=room)
        np.minimum(room, here[:, :, None], out=room)
        np.multiply(band, room, out=band)
        out[rows] = np.clip(band, 0, 255).astype(np.uint8)
    return out
