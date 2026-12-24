"""The pulse of a face, read from the colour of its skin.

Blood under the skin takes more green light than red, so a face's colour
moves a little with every beat of the heart -- a count or two of a camera's
scale, which is why it is read from the average of a patch of skin and never
from a pixel. A still picture of a face has no heart in it, and a panel
replaying a video does not carry one through, since its own refresh and the
compression on the way destroy it. That is what makes this the signal a
replayed video would have to defeat, and why it is worth measuring at all.

The measure is POS, *plane orthogonal to skin* (Wang, den Brinker, Stuijk and
de Haan, 2017). Each channel is set against its own level over the run, and
the three are then combined so that whatever moved all of them together --
a lamp dimming, a cloud, the camera's own exposure -- cancels, and what is
left is the part that moved them apart, which is blood.

But blood is not the only thing that moves the three channels apart, and this
is the limit worth stating before anything else. A printed face is ink laid
in dots that differ from channel to channel; slide that sheet under the
camera by a fifth of a pixel -- which is all a hand holding it does -- and
every pixel takes a different share of its neighbours in every channel. What
comes out of the projection then is indistinguishable, in colour alone, from
a beating heart: read from the face by itself, a print wobbling by a pixel
scored 0.96 where a living face scores 0.98. A panel's refresh is the same
story told faster: at 28.8, 29, 31.2, 33, 58.8, 59, 61.2, 89 or 121 swings a
second, none of which thirty frames a second can see, what folds down into
the band scored 0.98 as well.

So the face is not read alone. The same reading is taken from the rim of its
own box -- hair, ears, the doorway behind the head -- and taken off. Light
falls on both; a hand moves both; blood reaches only the face. That is the
whole of the defence against those two, and it is a comparison rather than a
bar, so nothing has to be invented for it. What it cannot catch is a spoof
that moves the face and leaves its surroundings still, and nothing read from
colour could: a face cut from a photograph and waved on its own is left to
micro-motion and parallax, which were put in the design for exactly that.

A rim only witnesses while there is something on it to witness with. Blown
out by the sky behind a visitor, crushed to black, or simply blank -- a white
mount around a photograph, a plain wall -- it has nothing but grain in it,
the subtraction takes off nothing, and the measure quietly goes back to
reading the face alone, which is where a screen scores 0.99. So the rim is
asked first whether it can see: its pixels must stand further apart from each
other than they do from themselves a frame later, and they must not all have
stopped at an end of the scale. A rim that cannot see is not a low score, it
is no reading at all.

What comes back is how much more of the face's trace leans into the band a
heart beats in than the rim's does, from 0.0 to 1.0. Noise alone has no rate
and so favours no band: it scores around zero, and so does a face whose
colour swings at a rate no heart beats at.

The rates are read where the frames really fall, by Lomb and Scargle's
least-squares periodogram, and not off an even time base laid under them.
This measure did lay one, by interpolation, and it failed open: interpolation
is a low-pass filter whose knee follows the real spacing of the frames, so
wherever a battery peephole's stream stalls it turned the grain of the sensor
into something band-limited -- correlated at 0.69 from one sample to the next
where the frames themselves were correlated at 0.01 -- with its knee inside
the heart's band, while thinning the power above the band that the measure
uses as its reference. Both halves of the comparison moved the wrong way at
once, and a photograph of a face scored up to 0.80 on a stalling clock where
a living face scores 0.98. Fitting sines at the instants the frames were
really taken invents nothing between them, and the clock no longer leans the
answer either way.

A run has to be long enough for any of this to mean anything. The comparison
is a mean over the rates inside the band against a mean over those outside,
and on a short or slow run there are a handful of each: at nine frames a
second over two seconds a single rate carried the whole outside of the band,
and a photograph of a face scored 0.997. Such runs are refused rather than
answered -- about three and a half seconds at thirty frames a second, six at
fifteen, twelve at nine.

Nothing here is calibration. Where the bar between a pulse and no pulse lies
is a number for a real door to settle, and it lives with the other bars.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .conditions import DAYLIGHT, INFRARED
from .detect import Face
from .signal import Signal
from .wrapper import check_frame

# The band a human heart beats in, in hertz: 0.7 to 4.0 is 42 to 240 beats a
# minute. It is written down here because it comes from physiology rather than
# from this project, unlike every bar the verdict uses, which calibration at a
# real door has to measure.
SLOWEST_HEART = 0.7
FASTEST_HEART = 4.0

# A run no longer than one beat of the slowest heart cannot show that beat,
# and a frequency measured over a single cycle is a guess at one. Longer than,
# not as long as: the rates are read in whole multiples of one over the run,
# so a run of exactly one beat puts its lowest rate on the floor of the band
# and leaves nothing below it to set the band against.
_SHORTEST_RUN = 1 / SLOWEST_HEART

# Shannon: frames further apart than half a beat of the fastest heart cannot
# tell that heart from anything quicker, which folds back into the band and is
# read there as a pulse. It also leaves nothing above the band to compare the
# band against.
_WIDEST_STEP = 1 / (2 * FASTEST_HEART)

# Frames spread evenly ask for about one rate per two frames. Four rates a
# frame is eight times that, which takes a run eight times longer than its own
# frames cover: a run that is mostly gap, which is refused and says so. It
# bounds how far the rates may outrun the frames, and with that the work, by
# holding the fitting to four rates per frame rather than however many a
# broken clock asks for; it does not bound the work on its own, which grows
# with the frames as well -- three thousand frames take 157 ms and 36 MB a
# matrix here, and a run from a doorstep is a tenth of that.
_RATES_PER_FRAME = 4

# How far the answer is allowed to wander on grain alone before the run is
# refused. Measured over thirty-five run lengths, from 9 to 30 frames a
# second and 1.5 to 12 seconds, with sixty photographs of grain and nine
# living faces in each: at or under this, every length kept the worst
# photograph below the weakest living face. Above it they cross -- twenty
# frames a second over three seconds put a living face at 0.32 under grain
# at 0.36 -- and far above it the measure is worthless: at nine frames a
# second over two seconds a single rate carries the whole outside of the
# band and a photograph reached 0.997.
#
# It costs length. A run must last about three and a half seconds at thirty
# frames a second, six at fifteen, twelve at nine. Whoever holds the camera
# awake should know that the slower it runs the longer it must run for.
_WIDEST_SCATTER = 0.175

# How far the rim's detail must stand above the sensor's grain for the rim to
# be worth anything as a reference. A rim with nothing on it measures exactly
# one -- its pixels differ from each other by what they differ from
# themselves a frame later, which is grain and nothing else -- and there the
# subtraction below takes off nothing at all: a wobbling print scored 0.96
# and a screen 0.99, against 0.98 for a living face. Twice that is asked.
#
# It is a floor and not a sufficiency. Measured by thinning the mount a print
# is laid on, keeping the sensor's grain where it was, with four wobbles from
# a fifth of a pixel to one and three seeds each: a rim eleven times the
# grain held the worst of them to 0.13, nine times to 0.25, six to 0.40, and
# two to 0.45. A living face reads 0.56 to 0.78. The bar for calling a pulse
# a pulse has therefore to sit above a half, and a rim that is barely there
# is worth saying out loud to whoever calibrates this.
_LEAST_WITNESS = 2.0


def pulse(
    frames: Sequence[np.ndarray],
    faces: Sequence[Face],
    times: Sequence[float],
    light: str,
) -> Signal:
    """Whether the face in this run of frames has a heart behind it.

    ``frames`` are ``(height, width, 3)`` ``uint8``, their channels in blue,
    green, red order; ``faces`` holds the one face of each frame and ``times``
    the instant each frame was taken, in seconds; ``light`` is what
    ``conditions.light_of`` said of the run.

    The score is how far the colour of the skin leans into the band a heart
    beats in, from 0.0 to 1.0. It is ``None`` when the pulse cannot be
    measured here at all: under infrared, over a run too short or too slow to
    hold a beat, with a clock that repeats or goes backwards, over a run whose
    frames leave most of it unfilmed, or on a face with no light on it. That
    is an answer, not a failure.

    Raises ``ValueError`` on a run that does not hold together: lists of
    different lengths, a light nobody knows, a frame of the wrong shape, or a
    face whose box the frame does not hold.
    """
    if not len(frames) == len(faces) == len(times):
        raise ValueError(
            f"{len(frames)} frames, {len(faces)} faces and {len(times)} "
            "timestamps are not one run"
        )
    if light not in (DAYLIGHT, INFRARED):
        raise ValueError(
            f"the light must be {DAYLIGHT!r} or {INFRARED!r}, not {light!r}"
        )
    if light != DAYLIGHT:
        # Nothing is read from the frames at all here: a pulse looked for in
        # the grey noise of an infrared sensor is the worst thing this whole
        # layer could find, since nothing downstream can tell it from a real
        # one.
        return Signal(
            None, "infrared frames carry no colour to read a pulse from"
        )
    if len(times) < 2:
        return Signal(
            None, f"a run of {len(times)} frames is too short to hold a beat"
        )

    clock = np.asarray(times, dtype=np.float64)
    # Before the span and the rate, both of which a backwards or repeated
    # timestamp turns into a number that means nothing in particular.
    if not (np.isfinite(clock).all() and (np.diff(clock) > 0).all()):
        return Signal(None, "the clock of these frames repeats or goes back")
    span = float(clock[-1] - clock[0])
    if span <= _SHORTEST_RUN:
        return Signal(None, f"{span:.2f} s is too short to hold a beat")
    # The median, not the mean: a stream that stalls once leaves one enormous
    # gap, and the mean would call the whole run slow for it.
    step = float(np.median(np.diff(clock)))
    if step >= _WIDEST_STEP:
        return Signal(
            None,
            f"{1 / step:.1f} frames a second is too slow for a pulse",
        )
    # One rate per one over the run, as a spectrum of it would have, and one
    # rate short of half the frame rate: above that a rate is the mirror of
    # one below it and says nothing the frames have not already said.
    count = int(np.ceil(span / (2 * step))) - 1
    if count > _RATES_PER_FRAME * len(frames):
        return Signal(
            None,
            f"{count} rates from {len(frames)} frames: this run is mostly gap",
        )

    rates = np.arange(1, count + 1) / span
    inside = (rates >= SLOWEST_HEART) & (rates <= FASTEST_HEART)
    # How far the answer would wander on grain alone, with this many rates on
    # each side of the comparison. Each side is a mean of ragged numbers, and
    # a comparison of two such means says more about the raggedness than
    # about the face unless both are gathered over enough of them.
    #
    # Enough *of its own*: frames hold half their number of rates between
    # them and no more, whatever is asked for, so over a run longer than the
    # frames cover the rates repeat each other and must be counted down to
    # what the frames really carry. Counted as asked, a run of sixty frames
    # spread over eight seconds looked as well measured as a hundred and
    # twenty over four, and it is not: grain reached 0.34 there and a living
    # face fell to 0.33, which is the two of them meeting.
    told_apart = min(1.0, len(frames) / 2 / count)
    scatter = float(
        np.sqrt(1 / inside.sum() + 1 / (~inside).sum())
        / (2 * np.sqrt(told_apart))
    )
    if scatter > _WIDEST_SCATTER:
        return Signal(
            None,
            f"{inside.sum()} rates in the band and {(~inside).sum()} outside "
            "cannot tell a pulse from the grain",
        )

    skin, around, witness = _patches(frames, faces)
    # A rim with nothing on it witnesses nothing. Blown out by the sky behind
    # a visitor, crushed to black, or simply blank -- a white mount around a
    # photograph, a plain wall -- it reads as grain whatever falls on the
    # face beside it, the subtraction below takes off nothing, and the
    # measure goes back to reading the face alone, which a screen defeats.
    # It says so instead: no reference, no reading.
    if witness < _LEAST_WITNESS:
        return Signal(
            None,
            "the rim of the face's box is too blank to tell light from blood",
        )
    levels, rim_levels = skin.mean(axis=0), around.mean(axis=0)
    if not ((levels > 0).all() and (rim_levels > 0).all()):
        return Signal(None, "there is no light on the face to read a colour")

    face = _band_share(
        _periodogram(_project(skin / levels, clock), clock, rates), inside
    )
    # The same reading taken from the rim of the box, which is hair, ears and
    # whatever stands behind the head. Light reaches both; blood reaches only
    # the face. Anything shared -- a panel's refresh folded down into the
    # band by the frame rate, a printed sheet wobbling under the camera --
    # moves both readings together and is taken off here, where no bar has to
    # be invented for it.
    rim = _band_share(
        _periodogram(_project(around / rim_levels, clock), clock, rates),
        inside,
    )
    return Signal(
        max(0.0, face - rim),
        f"read from {len(frames)} frames over {span:.1f} s",
    )


def _patches(
    frames: Sequence[np.ndarray], faces: Sequence[Face]
) -> tuple[np.ndarray, np.ndarray, float]:
    """A sample per frame from the face's middle and from its rim, and how
    much of a witness that rim is.

    Whole patches averaged into three numbers each, because the colour a beat
    moves is smaller than the noise of a single pixel. The rim is the rest of
    the box around that middle, and it is read for the same things so that
    what is in both can be told from what is only in the face.

    Only pixels off both ends of the scale are read. A pixel at 0 or at 255
    has stopped answering: the light may change and it will not move, so a
    rim of them would sit there looking undisturbed through anything.

    The witness is the rim's own detail against the sensor's grain: how far
    its pixels stand apart, over how far they stand apart from what they were
    a frame earlier. A rim with something on it keeps its detail from frame
    to frame and that ratio is large; a blank rim has nothing but grain and
    the two are the same number. It matters because a rim with no detail
    cannot show a sheet of paper sliding over it, and a rim with none of its
    pixels still answering cannot show a light flickering on it; either way
    it is no reference at all, which is a thing to say out loud rather than
    to subtract nothing from the face and call the face clean.
    """
    skin = np.empty((len(frames), 3), dtype=np.float64)
    around = np.empty((len(frames), 3), dtype=np.float64)
    detail = np.empty(len(frames), dtype=np.float64)
    grain: list[float] = []
    before: tuple[np.ndarray, np.ndarray] | None = None
    for at, (frame, face) in enumerate(zip(frames, faces)):
        check_frame(frame)
        box, middle = _bounds(frame, face.box)
        inside_box = frame[box[0] : box[1], box[2] : box[3]]
        is_middle = np.zeros(inside_box.shape[:2], dtype=bool)
        is_middle[
            middle[0] - box[0] : middle[1] - box[0],
            middle[2] - box[2] : middle[3] - box[2],
        ] = True
        if is_middle.all():
            raise ValueError(
                f"the face's box {face.box} is too small to have a rim"
            )
        answering = ((inside_box > 0) & (inside_box < 255)).all(axis=2)
        held = inside_box[is_middle & answering]
        whole_rim = inside_box[~is_middle]
        answers = answering[~is_middle]
        rim = whole_rim[answers]
        # A patch with nothing left answering is read whole, so that its
        # level is still a number; the witness below is what refuses it.
        skin[at] = (held if len(held) else inside_box[is_middle]).mean(axis=0)
        around[at] = (rim if len(rim) else whole_rim).mean(axis=0)
        detail[at] = _spread(rim)
        # What a frame of the rim differs from the frame before it by, over
        # the pixels both of them still answer with. A detector's box moves
        # and its crop can change size, so only the pairs that line up are
        # asked. Grain counts twice over two frames, which is the root of two.
        if before is not None and before[0].shape == whole_rim.shape:
            both = answers & before[1]
            if both.any():
                # In counts, not in the frame's own unsigned type, where one
                # count below another is two hundred and fifty five above it.
                moved = whole_rim[both].astype(np.float64) - before[0][both]
                grain.append(_spread(moved) / np.sqrt(2))
        before = (whole_rim, answers)
    return skin, around, _witness(detail, grain)


def _witness(detail: np.ndarray, grain: list[float]) -> float:
    """How far the rim's detail stands above the grain of the sensor.

    One for a rim with nothing on it, since then its pixels differ from each
    other by exactly what they differ from themselves by a moment later. More
    for a rim with anything at all on it, and nothing at all for a rim whose
    pixels have all stopped answering or stopped moving.
    """
    if not grain:
        return 0.0
    standing, shaking = float(np.median(detail)), float(np.median(grain))
    # A rim that does not change by so much as a count from frame to frame
    # is no witness either, whatever is drawn on it: it is a rim whose pixels
    # have all stopped at an end of the scale, or a picture with no grain in
    # it at all, which no sensor sends. Both are a flat refusal here rather
    # than a division by nothing.
    return standing / shaking if shaking > 0 else 0.0


def _spread(pixels: np.ndarray) -> float:
    """How far a patch's pixels stand apart, in counts, over its channels."""
    return float(pixels.std(axis=0).mean()) if len(pixels) else 0.0


def _bounds(
    frame: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Where ``box`` and its middle fall in ``frame``, each cut down to it.

    Each is ``(first row, last row, first column, last column)``, the last of
    each pair one past the end, as a slice takes them.

    The middle is the middle half of the box in each direction, a quarter of
    its area: cheeks and nose. The rest of the box is hair, ears and whatever
    stands behind the head, which has no pulse in it and moves with the light
    and with anything else going on in the room. The middle is kept by where
    it is rather than by its colour, since a skin colour nobody measured
    would read some faces and not others.

    Every edge is held inside the frame, the far ones as well as the near:
    an edge still negative when it is used as a slice counts back from the
    other side of the frame, and a box wholly off to the left would be read
    as the whole room instead of refused.
    """
    x, y, width, height = box
    if not (width > 0 and height > 0):
        raise ValueError(f"the face's box must have a size, not be {box}")
    rows, cols = frame.shape[:2]
    whole = (*_within(y, y + height, rows), *_within(x, x + width, cols))
    left, top = x + width // 4, y + height // 4
    middle = (
        *_within(top, top + max(1, height // 2), rows),
        *_within(left, left + max(1, width // 2), cols),
    )
    if middle[0] == middle[1] or middle[2] == middle[3]:
        raise ValueError(
            f"the middle of the face's box {box} is not in the frame"
        )
    return whole, middle


def _within(first: int, last: int, end: int) -> tuple[int, int]:
    """``first`` and ``last`` brought inside ``0`` to ``end``, in order."""
    return min(max(first, 0), end), min(max(last, 0), end)


def _project(normalised: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """One trace from a run of normalised blue, green, red samples.

    The POS projection, on the channels in the order the stream sends them.
    """
    blue, green, red = (
        _detrend(normalised[:, channel], clock) for channel in range(3)
    )
    # The two directions POS projects on. Light falling on skin moves the
    # three channels together, and neither of these two carries that: what
    # survives them is the part of the colour that moved apart.
    apart = green - blue
    across = green + blue - 2 * red
    spread = float(across.std())
    # The weight POS tunes so that what the two still share cancels between
    # them. With nothing to weigh there is nothing to cancel either.
    weight = float(apart.std()) / spread if spread > 0 else 0.0
    return apart + weight * across


def _detrend(values: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """``values`` with their straight line through time taken out.

    The light on a doorstep is not the same at the end of a few seconds as at
    the start -- the camera settles its own white balance, if nothing else --
    and a colour that walks across the run is not a rate at all. Left in, it
    spreads itself over every frequency, the heart's band among them.
    """
    when = clock - clock.mean()
    level = values - values.mean()
    square = float((when * when).sum())
    slope = float((when * level).sum()) / square if square > 0 else 0.0
    return level - slope * when


def _periodogram(
    trace: np.ndarray, clock: np.ndarray, rates: np.ndarray
) -> np.ndarray:
    """The power of ``trace`` at each rate, at the instants it was sampled.

    Lomb and Scargle's least-squares periodogram: at every rate, the best
    fitting sine and cosine at the times the frames were really taken. Where
    the frames are evenly spaced it answers as a spectrum of them would; where
    they are not -- and a battery peephole's frames are not -- it still reads
    the clock it was given instead of a made-up one.
    """
    values = trace - trace.mean()
    turn = 2 * np.pi * rates[:, None] * clock[None, :]
    # The shift in time that leaves the sine and the cosine of a rate
    # independent of each other, so that the two can be fitted one at a time.
    # It is Lomb and Scargle's own step and it is kept as they wrote it,
    # though on the clocks a doorstep sends it moves the answer by a
    # thousandth: an evenly spaced run needs no shift at all.
    square = 2 * turn
    shift = np.arctan2(
        np.sin(square).sum(axis=1), np.cos(square).sum(axis=1)
    ) / 2
    turn -= shift[:, None]
    cosine, sine = np.cos(turn), np.sin(turn)
    return 0.5 * (
        (cosine @ values) ** 2 / (cosine * cosine).sum(axis=1)
        + (sine @ values) ** 2 / (sine * sine).sum(axis=1)
    )


def _band_share(power: np.ndarray, inside: np.ndarray) -> float:
    """How far ``power`` leans into the heart's band, from 0.0 to 1.0.

    The power inside the band against the power outside it, each divided by
    how many rates it was gathered over. Divided, because the band is a fixed
    slice of hertz out of a spectrum as wide as the frame rate: without it the
    same trace would score higher the slower the camera ran. What is left is
    0.0 when the band holds no more than anywhere else, which is what noise
    gives, and 1.0 when it holds everything.
    """
    # Both sides hold rates. The lowest is one over a run that is longer than
    # one beat of the slowest heart, so it falls below the band; and the rates
    # run in steps smaller than that, so they cannot step over a band 3.3 Hz
    # wide without landing in it.
    within = power[inside].sum() / inside.sum()
    without = power[~inside].sum() / (~inside).sum()
    if within + without == 0:
        # A colour that never moved at all: a photograph of one, under a
        # steady light, with no grain on the sensor. There is no pulse in it,
        # and saying so is not the same as refusing to look.
        return 0.0
    return float(max(0.0, (within - without) / (within + without)))
