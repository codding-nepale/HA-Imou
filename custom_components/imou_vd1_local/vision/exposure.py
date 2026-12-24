"""What state the picture is in, and putting it back on scale when it is not.

Light scattering inside a peephole's optics lays a veil over every pixel:
flare adds the same light everywhere, so nothing in the frame is darker than
what the glass is adding, and the whole lower half of the scale goes unused
while the picture is squashed into what is left above it. On one of this
camera's frames nothing is darker than 113 counts and the standard deviation
has fallen to 42.7, with only 15% of the pixels genuinely lost in a blown
doorway: the other 85% still have their detail, merely crushed together.

That is an affine map -- light added, range squashed -- and so its remedy is
an affine map back. Nothing here is a curve, a local operator or a judgement
about what the scene ought to look like. Subtract the light that was added,
rescale what is left, and stop.

The whole of generalising it is knowing when not to do it. A corridor light
switches on, the sun comes round, the sensor goes to infrared at dusk, the
camera wakes with its exposure not yet settled, and in between all of that
the picture is simply fine. **A frame that is already good comes back bit for
bit unchanged**, by a dead zone and not by a nudge that rounds to nothing.

Three refusals carry that, and each is a measurement rather than a setting:

* the correction must be worth seeing -- if the curve would move no pixel
  further than ``VISIBLE`` counts, there is nothing to do;
* there must be a picture to stretch -- a frame whose whole range is its own
  grain is a wall at night or a lens cap, and stretching it magnifies the
  sensor and nothing else;
* the grain must survive it -- the gain multiplies the noise exactly as it
  multiplies the signal, so it is capped by how much grain was found.

**None of this may ever touch the frames the liveness layer reads.**
``vision/pulse.py`` measures a count or two of colour change across a face
and ``vision/motion.py`` measures fractions of a pixel of movement. Both read
differences this correction is far larger than, and both would be ruined by
it in opposite directions: a per-channel lift fabricates exactly the colour
separation a pulse is, and a gain that moves between frames scales a stirring
that was not there. This layer is for the picture a person looks at and for
the frames identification is run on, where a veil costs recognition. It is
not for anything that measures a difference over time.

What runs where. Deciding and applying are two calls on purpose. The live
picture is corrected inside ffmpeg -- Python cannot touch thirty frames a
second on a small box without costing lag -- so what the pipeline wants is
the numbers, and ``Stretch.colorlevels`` hands them over in the shape the
``colorlevels`` filter asks for. Applying the curve here is for a still and
for a face patch, which are asked for seconds apart and not thirty times a
second.

What it costs, measured on an Intel Core 7 240H, over forty runs each, worst
case within a tenth of the mean -- there is no spike in here to be felt as a
stutter. A Raspberry Pi 4 class core is the weakest thing that plausibly runs
Home Assistant and is four to six times slower; the figures in brackets are
that estimate and not a Pi measurement.

* ``look`` 1.0 ms at 2880x1620, 1.0 at 1280x720, 0.8 on a 160x160 face patch
  [4-6 ms]. Near enough the same at every size, because it reads a fixed
  sample and not the frame; the frame's size only chooses the stride.
* ``follow`` and ``decide`` under 0.01 ms. They touch no pixels at all.
* ``correct`` 16 ms at 2880x1620, 3.2 at 1280x720, 0.11 on a face patch
  [65-100 ms, 13-19 ms, 0.5 ms]. One shared curve, which is the night case,
  is 13 ms, 2.6 ms and 0.08 ms. This is the whole of the expense and it is a
  lookup over every pixel, so it is the frame's size and nothing else.
* Memory: ``look`` allocates 0.6 MB whatever the frame; ``correct`` allocates
  a second frame, 14 MB at the device's own size, unless ``out`` is given.

There is no setting to turn this off, on purpose. Measuring is a millisecond
and the live path costs nothing here at all; a switch for that would be
clutter nobody should ever touch. The one figure worth knowing before wiring
it up is the 16 ms a full-resolution still costs, which belongs on an
executor thread and not on the event loop.

Threads. Everything here is a function over values; the running estimate is a
frozen ``Estimate`` the caller holds and passes back, so there is no instance
for two threads to race over and this can be called from an executor without
a lock. Nothing logs, reads or waits on the frame path. Where the correction
cannot be decided -- no history, a scene it refuses, a frame it cannot read
anything from -- the answer is the frame itself, at once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .conditions import DAYLIGHT, INFRARED, chroma
from .wrapper import check_frame

# How much of each channel the correction may push off each end of the scale.
# Measured on the owner's three frames: at a half of one per cent they reach
# the contrast he verified by hand, 42.7 to 74 on the worst of them; at a
# fifth of a per cent they reach 5% less of it, and at one per cent they take
# twice as many pixels to the bottom for 2% more.
SPILL = 0.005

# Counts. The smallest change worth making to a picture and the most grain
# this layer will leave in one -- one number, because they are the same
# question asked from either side. Its one end is measured: the heaviest
# correction the owner approved by hand leaves 2.1 counts of grain behind.
# How many counts a person actually sees is nobody's measurement here, so the
# headroom above that 2.1 is provisional and belongs to calibration.
VISIBLE = 3.0

# Counts. A floor under the measured grain: a stretch magnifies the step of
# the scale itself as surely as it magnifies the sensor, so a frame that
# reads as perfectly clean is still treated as carrying one count.
QUIET = 1.0

# A frame of nothing but grain spans about five times its own grain between
# the half-percentile and its mirror -- measured from 4.8 to 6.7 over grain
# from a half count to twenty, and 5.2 to 7.2 on a flat night wall with a
# faint gradient on it. The owner's frames span 124 to 215 times theirs.
# Sixteen sits between, far from both.
BARE = 16.0

# Seconds. How long the estimate takes to cover 63% of a drift. In seconds
# and not in frames because this camera sends thirty a second when it is idle
# and nine when it is busy, and a window counted in frames would mean three
# different things. The value itself is provisional: it is a trade between
# following the sun and pumping as a visitor crosses the frame, and only a
# real door can settle it.
SETTLING = 2.0

# Counts. Above this, a change is a light switching on rather than a drift,
# and the estimate jumps to it instead of crawling. Measured from both sides:
# over forty frames of one scene with a count of grain and a one per cent
# exposure wobble the black point wanders 1.4 counts from frame to frame on
# average and 5 at worst, while the corridor's own light moves it by 37 and by
# 46 counts between the owner's three frames.
STEP = 12.0

# Below this much colour a frame is the night sensor's and is corrected on one
# shared curve. The least colourful of the owner's three daylight frames
# measures 0.052 and a grey plate with one to six counts of grain measures
# 0.006 to 0.035. Where this is wrong it is wrong on the safe side: a shared
# curve lifts the veil too, and only declines to take its colour off with it.
COLOURLESS = 0.04

# How many pixels the measurement reads. Swept against the whole frame on
# both the owner's 512-pixel frames and the device's native 2880 by 1620: at
# thirty thousand sampled pixels the anchors stop moving, which leaves a
# hundred and fifty of them below the low one; at eight thousand they wander
# by a count and at a thousand by six.
SAMPLE = 32_000

# How many three-by-three blocks the grain is read from, which needs far
# fewer: every pixel of a block speaks to it, where an anchor is a count in
# the tail of a histogram. Swept over the owner's three frames and over grain
# from a half count to fourteen, at two seeds: from every pixel down to eight
# thousand blocks the answer never moves by more than the one quantisation
# step this estimate has, 0.25 counts. At two thousand it moves by that step
# often enough to notice, and it costs 0.5 ms instead of 1.9.
GRAIN_SAMPLE = 8_000

# Rows at a time when the curve is applied. Measured at 2880 by 1620: 20 ms
# in blocks against 30 ms in one pass, the difference being whether a row of
# the output is still in cache when the next channel is written into it.
BLOCK = 128


@dataclass(frozen=True)
class Exposure:
    """What one frame says about the light it was taken in.

    ``floor`` and ``ceiling`` are per channel in the frame's own order, blue
    first, and in counts: the level nothing in the channel falls below and
    the level nothing rises above, each with ``SPILL`` of the channel allowed
    outside it. The veil is ``floor``; a frame with none of it reads near 0.

    ``crushed`` and ``blown`` are the shares of all channel values already
    stopped at the bottom and the top of the scale -- detail that is gone
    before this layer sees it and that no correction brings back.

    ``span`` is the contrast actually present: the narrowest channel's
    distance from its floor to its ceiling, in counts out of 255.

    ``grain`` is the sensor's noise in counts, read from how far neighbouring
    pixels stand apart where neither has stopped answering.

    ``light`` is ``DAYLIGHT`` or ``INFRARED``. At night the three channels
    carry the same light, and a correction that gave them three curves would
    manufacture colour out of the difference between their noise.
    """

    floor: tuple[float, float, float]
    ceiling: tuple[float, float, float]
    crushed: float
    blown: float
    span: float
    grain: float
    light: str


@dataclass(frozen=True)
class Stretch:
    """The correction to apply, as numbers before it is applied to anything.

    ``floor`` and ``ceiling`` are per channel in the frame's own order, blue
    first, in counts: the level to map to 0 and the level to map to 255.
    ``strength`` says how much of the full correction these already carry,
    from 0.0 for none of it to 1.0 for all; it is reported rather than
    applied again, since the two levels have been moved by it already.

    These are the whole of the decision. ``colorlevels`` hands them to ffmpeg
    and ``correct`` applies them here, from the same two numbers per channel.
    Whether the two land on the same count for every pixel depends on how
    ffmpeg rounds, which is not measured here and should not be assumed.
    """

    floor: tuple[float, float, float]
    ceiling: tuple[float, float, float]
    strength: float
    why: str

    @property
    def changes_nothing(self) -> bool:
        """Whether applying this would hand the frame straight back."""
        return self.strength == 0.0

    def colorlevels(self) -> dict[str, float]:
        """These levels as ffmpeg's ``colorlevels`` filter wants them.

        The filter names its channels red first and takes them from 0.0 to
        1.0; frames here are blue first and in counts. Both conversions are
        done once, here, so that nobody downstream does one of them.

        Held to 0.0 and 1.0 whatever it is asked for. These numbers end up in
        an argument to another program, and one that came back outside the
        range it promised would be a filter string nobody wrote.
        """
        blue, green, red = self.floor
        top_blue, top_green, top_red = self.ceiling

        def share(level: float) -> float:
            return min(1.0, max(0.0, level / 255.0))

        return {
            "rimin": share(red),
            "gimin": share(green),
            "bimin": share(blue),
            "rimax": share(top_red),
            "gimax": share(top_green),
            "bimax": share(top_blue),
        }


NOTHING = Stretch(
    floor=(0.0, 0.0, 0.0),
    ceiling=(255.0, 255.0, 255.0),
    strength=0.0,
    why="the picture is already as good as this layer could make it",
)


@dataclass(frozen=True)
class Estimate:
    """The running estimate, which the caller holds between frames.

    A value and not an attribute of anything: two cameras, or two threads on
    one camera, cannot interfere through it, and there is no instance whose
    lifetime anyone has to reason about. ``at`` is the clock of the frame it
    was last updated from, in seconds.
    """

    floor: tuple[float, float, float]
    ceiling: tuple[float, float, float]
    grain: float
    light: str
    at: float


def look(frame: np.ndarray, *, spill: float = SPILL) -> Exposure:
    """Measure what state ``frame`` is in.

    Reads a strided sample of about ``SAMPLE`` pixels rather than all of
    them, so the cost is the same for a face patch and for a full frame from
    the device. The anchors are taken from the sample's histogram, which
    gives them exactly rather than by interpolation and makes the promise
    about how much is spent at each end an arithmetic fact about the counts.
    """
    check_frame(frame)
    height, width = frame.shape[:2]
    step = max(1, int(math.sqrt(height * width / SAMPLE)))
    # The grain and the colour are both averages over the whole picture and
    # want a fraction of the pixels an anchor does, which is a count in the
    # tail of a histogram. Rounded rather than floored for the same reason:
    # the anchors want at least their count of pixels, these only about it.
    coarse = max(1, round(math.sqrt(height * width / GRAIN_SAMPLE)))
    sample = frame[::step, ::step]

    floor: list[float] = []
    ceiling: list[float] = []
    crushed = 0
    blown = 0
    total = 0
    for channel in range(3):
        counts = np.bincount(
            np.ascontiguousarray(sample[:, :, channel]).ravel(), minlength=256
        )
        seen = int(counts.sum())
        below = np.cumsum(counts) / seen
        # The share of the channel at or above each level, which is what the
        # promise at the top end is made about.
        above = 1.0 - np.concatenate(([0.0], below[:-1]))
        low = np.flatnonzero(below <= spill)
        high = np.flatnonzero(above <= spill)
        # Where more of the channel than the spill has already stopped at an
        # end, the anchor goes to the end itself and nothing new is lost
        # there: a blown doorway keeps exactly the pixels it had.
        floor.append(float(low[-1]) if low.size else 0.0)
        ceiling.append(float(high[0]) if high.size else 255.0)
        crushed += int(counts[:2].sum())
        blown += int(counts[254:].sum())
        total += seen

    coarser = frame[::coarse, ::coarse]
    return Exposure(
        floor=(floor[0], floor[1], floor[2]),
        ceiling=(ceiling[0], ceiling[1], ceiling[2]),
        crushed=crushed / total,
        blown=blown / total,
        span=min(top - low for low, top in zip(floor, ceiling)),
        grain=_grain(frame, coarse),
        light=DAYLIGHT if chroma(coarser) > COLOURLESS else INFRARED,
    )


def decide(estimate: Estimate) -> Stretch:
    """What correction the running estimate asks for, or ``NOTHING``.

    No pixels: whoever holds the estimate can re-derive the filter's numbers
    at any time without a frame in hand.
    """
    noise = max(estimate.grain, QUIET)

    if estimate.light == INFRARED:
        # One curve for all three. The night sensor carries the same light in
        # each channel, so three curves would differ only by whichever way
        # the grain happened to fall in each channel's tail: over sixty
        # draws of a grey night frame at one count of grain, two came out
        # with three different curves. The harm each time is small -- the
        # colour in the frame multiplied by 3.26 rather than by the 3.00 a
        # shared curve gives -- but it is a difference between channels that
        # the scene did not put there and that changes from frame to frame,
        # which on a live picture is a shimmer. One curve takes the
        # possibility away rather than bounding it. Averaged rather than
        # taken from one channel so that no channel's noise decides for the
        # others.
        shared_floor = sum(estimate.floor) / 3.0
        shared_ceiling = sum(estimate.ceiling) / 3.0
        floor = (shared_floor,) * 3
        ceiling = (shared_ceiling,) * 3
    else:
        # The veil is light added by the glass and it is coloured -- 36 counts
        # between the channels on the owner's worst frame -- so it comes off
        # each channel separately. The top of the scale is shared, because a
        # channel that falls short of it falls short through the scene having
        # little of that colour, not through the scale being squashed, and
        # stretching each channel to its own top is a white balance: it reads
        # a red door as a grey one, 0.006 chroma against 0.245.
        floor = estimate.floor
        ceiling = (max(estimate.ceiling),) * 3

    span = min(top - low for low, top in zip(floor, ceiling))

    if span <= BARE * noise:
        return NOTHING

    # The gain multiplies the grain exactly as it multiplies the picture, so
    # the most it may be is the grain this layer will show over the grain it
    # found. Blending the two levels towards the ends of the scale by
    # ``strength`` scales the span the same way, which inverts in closed form.
    # A scene already grainier than ``VISIBLE`` comes out of that with a
    # strength at or below nothing and is refused on the next line, since
    # there is no gain above one that would not make it worse.
    room = 255.0 - span
    strength = (
        1.0 if room <= 0 else min(1.0, 255.0 * (1.0 - noise / VISIBLE) / room)
    )
    if strength <= 0.0:
        return NOTHING

    floor = tuple(low * strength for low in floor)
    ceiling = tuple(255.0 - (255.0 - top) * strength for top in ceiling)

    # The curve is a straight line, so the furthest it moves any pixel is at
    # one end of the scale or the other. Under what this layer calls visible,
    # there is nothing here worth the risk of doing.
    moved = 0.0
    for low, top in zip(floor, ceiling):
        if top <= low:
            return NOTHING
        gain = 255.0 / (top - low)
        moved = max(moved, abs(low * gain), abs((255.0 - low) * gain - 255.0))
    if moved <= VISIBLE:
        return NOTHING

    return Stretch(
        floor=floor,
        ceiling=ceiling,
        strength=strength,
        why=(
            f"a veil of {min(floor):.0f} to {max(floor):.0f} counts over "
            f"{noise:.1f} counts of grain"
        ),
    )


def follow(
    estimate: Estimate | None, exposure: Exposure, at: float
) -> tuple[Estimate, Stretch]:
    """Carry the estimate forward to ``at``, and say what to apply now.

    ``at`` is a clock in seconds, the frame's own. Between frames the
    estimate moves a share of the way towards what was just measured, the
    share being set by how long it has been and not by how many frames have
    gone by.

    A change larger than ``STEP`` is not a drift and is not crawled to: the
    estimate is put where the measurement is and the smoothing carries on
    from there. The first frame of all is the same case and is handled by the
    same branch, which it can be because one frame's reading is already a
    count over thirty thousand pixels and not a fit to a handful of them.
    """
    if estimate is None:
        return _jump(exposure, at)
    if at < estimate.at:
        # The stream's clock repeats and goes backwards across a reconnect.
        return _jump(exposure, at)
    if exposure.light != estimate.light:
        # Day and night are not corrected by the same shape of curve, so
        # there is nothing to smooth between them.
        return _jump(exposure, at)
    if _furthest(estimate, exposure) > STEP:
        return _jump(exposure, at)

    share = 1.0 - math.exp(-(at - estimate.at) / SETTLING)
    moved = Estimate(
        floor=_towards(estimate.floor, exposure.floor, share),
        ceiling=_towards(estimate.ceiling, exposure.ceiling, share),
        grain=estimate.grain + (exposure.grain - estimate.grain) * share,
        light=exposure.light,
        at=at,
    )
    return moved, decide(moved)


def curve(stretch: Stretch) -> np.ndarray:
    """``stretch`` written out as the ``(3, 256)`` table it really is.

    Every value a ``uint8`` channel can hold, mapped once, so that applying
    it to a frame is a lookup rather than arithmetic on millions of pixels,
    and so that what ffmpeg is told and what is done here can be compared.
    """
    scale = np.arange(256, dtype=np.float32)
    table = np.empty((3, 256), np.uint8)
    for channel, (low, top) in enumerate(zip(stretch.floor, stretch.ceiling)):
        if top <= low:
            table[channel] = np.arange(256, dtype=np.uint8)
        else:
            table[channel] = np.clip(
                np.rint((scale - low) * (255.0 / (top - low))), 0, 255
            ).astype(np.uint8)
    return table


def correct(
    frame: np.ndarray, stretch: Stretch, *, out: np.ndarray | None = None
) -> np.ndarray:
    """``frame`` with ``stretch`` applied, or ``frame`` itself if it changes nothing.

    Nothing is copied when nothing is done: the caller's array comes straight
    back, which is what "a good frame is left alone" has to mean if it is to
    mean anything. Pass ``out`` to write into an array already held -- the
    frame itself, to spend no second copy of it -- when a copy is wanted
    anyway.
    """
    check_frame(frame)
    if stretch.changes_nothing:
        if out is None:
            return frame
        if out is not frame:
            out[...] = frame
        return out

    table = curve(stretch)
    if out is None:
        out = np.empty_like(frame)
    # A row block at a time, so a block of the output is still in cache while
    # the second and third channels are written into it. One shared curve is
    # a single lookup over the whole block, which is both the night case and
    # the faster one.
    shared = np.array_equal(table[0], table[1]) and np.array_equal(table[1], table[2])
    for top in range(0, frame.shape[0], BLOCK):
        band = frame[top : top + BLOCK]
        into = out[top : top + BLOCK]
        if shared:
            # Taken through a scratch rather than into ``into`` directly,
            # since ``out`` may be ``frame`` and a lookup cannot be trusted
            # to read a pixel before it has written over it.
            into[...] = np.take(table[0], band)
        else:
            for channel in range(3):
                into[:, :, channel] = np.take(table[channel], band[:, :, channel])
    return out


def _grain(frame: np.ndarray, step: int) -> float:
    """The sensor's noise in counts, read from three-by-three blocks of pixels.

    Immerkaer's mask -- a difference of differences in both directions at
    once -- because what has to be kept out of this is the picture. A plain
    difference between neighbouring pixels reads a textured wall as grain:
    measured at 14.7 counts on a scene with no noise in it at all, where this
    reads 0.25. Blocks are taken a stride apart but their nine pixels really
    are adjacent, so what stands between them is the sensor.

    Pixels stopped at an end of the scale are left out, since they cannot
    move however the light changes: half a frame burnt to white would
    otherwise halve the reading and let the correction stretch twice as far.
    """
    block = [[frame[down::step, across::step] for across in range(3)] for down in range(3)]
    high = min(part.shape[0] for row in block for part in row)
    wide = min(part.shape[1] for row in block for part in row)
    if high == 0 or wide == 0:
        return 0.0
    block = [[part[:high, :wide].astype(np.int16) for part in row] for row in block]
    stirred = (
        block[0][0]
        + block[0][2]
        + block[2][0]
        + block[2][2]
        - 2 * (block[0][1] + block[2][1] + block[1][0] + block[1][2])
        + 4 * block[1][1]
    )
    answering = np.ones(stirred.shape, bool)
    for row in block:
        for part in row:
            answering &= (part > 1) & (part < 254)
    live = np.abs(stirred)[answering]
    if live.size == 0:
        return 0.0
    # 0.6745 takes a median absolute deviation to a standard deviation; 6 is
    # the root of the mask's own sum of squares, which is what it multiplies
    # the noise by.
    return float(np.median(live)) / (0.6745 * 6.0)


def _jump(exposure: Exposure, at: float) -> tuple[Estimate, Stretch]:
    estimate = Estimate(
        floor=exposure.floor,
        ceiling=exposure.ceiling,
        grain=exposure.grain,
        light=exposure.light,
        at=at,
    )
    return estimate, decide(estimate)


def _furthest(estimate: Estimate, exposure: Exposure) -> float:
    """The largest counts any one anchor has moved since the estimate was made."""
    return max(
        max(abs(held - seen) for held, seen in zip(estimate.floor, exposure.floor)),
        max(abs(held - seen) for held, seen in zip(estimate.ceiling, exposure.ceiling)),
    )


def _towards(
    held: tuple[float, float, float],
    seen: tuple[float, float, float],
    share: float,
) -> tuple[float, float, float]:
    return (
        held[0] + (seen[0] - held[0]) * share,
        held[1] + (seen[1] - held[1]) * share,
        held[2] + (seen[2] - held[2]) * share,
    )
