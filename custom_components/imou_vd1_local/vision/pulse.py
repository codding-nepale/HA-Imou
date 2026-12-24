"""The pulse of a face, read from the colour of its skin.

Blood under the skin takes more green light than red, so a face's colour
moves a little with every beat of the heart -- a count or two of a camera's
scale, which is why it is read from the average of a patch of skin and never
from a pixel. A printed photograph has no such movement in it, and a screen
does not carry one through, since the panel's refresh and the compression on
the way destroy it. That is what makes this the signal a replayed video would
have to defeat, and why it is worth measuring at all.

The measure is POS, *plane orthogonal to skin* (Wang, den Brinker, Stuijk and
de Haan, 2017). Each channel is set against its own level over the run, and
the three are then combined so that whatever moved all of them together --
a lamp dimming, a cloud, the camera's own exposure -- cancels, and what is
left is the part that moved them apart, which is blood.

What comes back is how much more of that trace's power lies in the band a
heart beats in than outside it, from 0.0 to 1.0. Noise alone has no rate and
so favours no band: it scores around zero, and so does a face whose colour
swings at a rate no heart beats at.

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
# frames cover: a run that is mostly gap. Past there the work of fitting every
# rate at every frame grows with no bound while the answer rests on less and
# less, so it is refused and says so. A guard on what can honestly be read,
# measured against nothing: no run from a doorstep comes near it.
_RATES_PER_FRAME = 4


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

    samples = _skin(frames, faces)
    levels = samples.mean(axis=0)
    if not (levels > 0).all():
        return Signal(None, "there is no light on the face to read a colour")

    rates = np.arange(1, count + 1) / span
    power = _periodogram(_project(samples / levels, clock), clock, rates)
    return Signal(
        _band_share(power, rates),
        f"read from {len(frames)} frames over {span:.1f} s",
    )


def _skin(
    frames: Sequence[np.ndarray], faces: Sequence[Face]
) -> np.ndarray:
    """One blue, green, red sample per frame, from the middle of each face.

    A whole patch averaged into three numbers, because the colour a beat
    moves is smaller than the noise of a single pixel.
    """
    samples = np.empty((len(frames), 3), dtype=np.float64)
    for at, (frame, face) in enumerate(zip(frames, faces)):
        check_frame(frame)
        patch = _middle(frame, face.box)
        samples[at] = patch.reshape(-1, 3).mean(axis=0, dtype=np.float64)
    return samples


def _middle(
    frame: np.ndarray, box: tuple[int, int, int, int]
) -> np.ndarray:
    """The middle half of ``box`` in each direction, cut down to the frame.

    The rim of a face's box is hair, ears and whatever stands behind the head,
    none of which has a pulse and all of which moves with the light and with
    anything else going on in the room. The middle quarter of its area is
    cheeks and nose. Kept by where it is rather than by its colour, since a
    skin colour nobody measured would read some faces and not others.
    """
    x, y, width, height = box
    if not (width > 0 and height > 0):
        raise ValueError(f"the face's box must have a size, not be {box}")
    rows, cols = frame.shape[:2]
    left, top = x + width // 4, y + height // 4
    # Every edge held inside the frame, the far ones as well as the near:
    # an edge still negative when it is used as a slice counts back from the
    # other side of the frame, and a box wholly off to the left would be read
    # as the whole room instead of refused.
    first_col, last_col = _within(left, left + max(1, width // 2), cols)
    first_row, last_row = _within(top, top + max(1, height // 2), rows)
    patch = frame[first_row:last_row, first_col:last_col]
    if patch.size == 0:
        raise ValueError(
            f"the middle of the face's box {box} is not in the frame"
        )
    return patch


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


def _band_share(power: np.ndarray, rates: np.ndarray) -> float:
    """How far ``power`` leans into the heart's band, from 0.0 to 1.0.

    The power inside the band against the power outside it, each divided by
    how many rates it was gathered over. Divided, because the band is a fixed
    slice of hertz out of a spectrum as wide as the frame rate: without it the
    same trace would score higher the slower the camera ran. What is left is
    0.0 when the band holds no more than anywhere else, which is what noise
    gives, and 1.0 when it holds everything.
    """
    inside = (rates >= SLOWEST_HEART) & (rates <= FASTEST_HEART)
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
