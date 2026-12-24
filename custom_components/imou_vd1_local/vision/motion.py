"""The stirring of a face, read from where its landmarks fall.

A face held still is never still. The head sways on the neck, the eyes drift
and come back, the mouth settles: the five points a detector puts on a face
move a little against each other from one frame to the next, and they go on
doing it for as long as the face is there. A printed photograph has none of
that, however it is held.

What is measured here is only the part of that movement which no movement of
the face as one rigid thing can account for. A print carried past the door
slides, turns and grows as it comes nearer, and all three are taken out
before anything is read: what is left is how the landmarks moved against each
other, which is the face stirring. It is counted in sizes of the face itself
-- in how far its five points stand from their own centre, which is about a
quarter of the width the detector boxes -- so that a visitor at the end of
the path is not called a photograph for being small on the sensor.

The detector's own grain is taken out too, and that is the other half of the
measure. A landmark is never put in quite the same place twice, so a
photograph on a tripod still shows a scatter of a pixel or so, and a measure
that read a size of movement would read that scatter as life. The grain is
independent from one frame to the next and a stir is not -- a face has hardly
moved in a thirtieth of a second -- so the size of the jump between
neighbouring frames says how much of the scatter is grain, and that much is
subtracted, together with the margin by which that subtraction is itself
uncertain over a run of so many frames. Without the margin the measure reads
its own scatter, which is a share of the grain and so grows with it: a
photograph of a face in poor light, whose landmarks the detector cannot hold
to better than a few pixels, scored up to 0.72 where a living face scores
0.95. With it, nothing is called a stir that does not stand clear of the
grain, and a photograph comes back at nothing.

That subtraction is also what keeps an uneven clock from leaning the answer.
The grain cancels because it is independent, and whether the next frame came
a thirtieth of a second later or six seconds later does not change that. A
stall costs something -- over a fifth of a second a face really has moved,
so part of the stir is subtracted away with the grain -- and it costs it in
the safe direction, lowering a living face rather than raising a photograph.

**What this cannot catch, and what has to catch it instead.** A flat thing
turned about its own axis, or bent in the hand, deforms as no rigid movement
does, and is read here as stirring: ten degrees of tilt pass under the grain
and read as nothing, twenty read 0.49, thirty 0.70 and forty-five 0.85.
Telling a plane turning from a head turning is the parallax's work, not this
measure's. A video of a real face replayed on a screen stirs exactly as the
face in the recording did, and nothing in the movement of the landmarks says
it is a recording; what catches that is the moiré of the panel and the pulse
the panel cannot carry. A high score here is evidence of a face that moves,
never on its own evidence of a living one, and the verdict weighs it
accordingly.

**And what it does not see.** Only the part of the stirring slower than a
quarter of the frame rate survives the subtraction; faster than that, a face
is as unlike itself from one frame to the next as the grain is and goes with
it. Faster still -- above half the frame rate -- a movement folds back down
the way any undersampled thing does and can be read as a slow stir it never
had. Both are why the frames are refused when they come too far apart at
all, and why a low score from a short or slow run says less than the same
score from a long even one.

Nothing here is calibration. Where the bar between a stir and no stir lies is
a number for a real door to settle, and it lives with the other bars.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .detect import Face
from .signal import Signal

# How far the landmarks of a living face stir, for the score to read a half.
# In sizes of the face: one hundredth of how far its points stand from their
# own centre, which on a face two hundred pixels wide is half a pixel.
# Nobody has measured what a visitor at a real door gives, so this is
# provisional and belongs to calibration with the bars. It sets where the
# scale bends and nothing else, since whether a score is enough to believe is
# the verdict's to say and not this measure's.
_ORDINARY_STIR = 0.01

# How far the subtraction below lands from zero on a run that is nothing but
# grain, as a fraction of the grain itself: measured over six hundred runs of
# five landmarks at each of six lengths, from eight frames to three hundred,
# where it scattered about zero with this standard deviation divided by the
# square root of the frame count, and strayed as far as four of them. It does
# not depend on how large the grain is, nor on how evenly the frames were
# clocked, both of which were measured as well.
_GRAIN_SCATTER = 0.40

# How many of those to take off before anything is called a stir. Without any
# the measure reads its own scatter, and the scatter is a share of the grain,
# so a photograph of a face in poor light -- where the detector cannot hold a
# landmark to better than a few pixels -- scored up to 0.72 where a living
# face scores 0.95.
#
# Five and not four, which is the whole of what the far tail costs. At four,
# a photograph scored nothing on 1999 runs of eight frames out of 2000 and
# 0.65 on the one left, which is a living face's score: rare and large, the
# shape of thing a handful of seeds never meets and a patient caller meets
# soon enough. At five, four thousand runs at each of five lengths from eight
# frames to a hundred and twenty gave not one score above zero, while a
# living face still reads 0.92 over twelve frames and 0.95 over a hundred and
# twenty. What it costs is the faintest stirring on the shortest runs, where
# there was never much to read.
_SURE = 5

# The grain is taken out by averaging it away over the frames, and over a
# handful of frames there is nothing to average: the margin above then eats
# the whole measure, and what little answer is left is the scatter of the
# grain read as a stir or as its absence by luck. Eight is provisional, and
# measured only against this project's own fixtures.
_FEWEST_FRAMES = 8

# A run shorter than this has not given a face time to stir, and a face that
# has not stirred yet is not a photograph. Provisional: how long a real
# visitor takes to show the movement this reads is for a real door to say.
_SHORTEST_RUN = 0.5

# An eighth of a second, which is eight frames a second. A stir is told from
# the grain by two frames being close enough together that the face has
# hardly moved between them, and the subtraction takes away everything that
# has moved by a quarter of its own cycle or more: what this reads is the
# part of the stirring slower than a quarter of the frame rate, and nothing
# above it. Measured over sixty frames at each rate, a face whose landmarks
# wander between half a hertz and two -- which is a face settling rather than
# drifting -- reads 0.86 at seven frames a second and exactly nothing at
# five, where a photograph also reads nothing. A zero that cannot tell those
# two apart is not an answer but a refusal pretending to be one, so below
# this the run is refused in words instead. Provisional, as the span is: how
# fast a real visitor's face stirs is for a real door to say, and the slower
# it turns out to be, the more cautious this bar will have been.
_WIDEST_STEP = 0.125

# Fewer than three points a similarity fits exactly, leaving nothing over to
# read as a stir. A detector that gave two would make every face a living
# one, so it is refused rather than answered.
_FEWEST_POINTS = 3


def micro_motion(
    faces: Sequence[Face], times: Sequence[float]
) -> Signal:
    """How much the landmarks of this face stirred, from 0.0 to 1.0.

    ``faces`` holds the one face of each frame of a run and ``times`` the
    instant each frame was taken, in seconds.

    The score is how far the landmarks moved against each other, in sizes of
    the face, over and above the detector's own grain. It is ``None`` when
    the stirring cannot be measured here at all: over a run of too few
    frames, too short to stir in, or too slow for a stir to look like
    anything but grain, with a clock that repeats or goes backwards, or on a
    face whose landmarks have no size to be measured against. That is an
    answer, not a failure, and a run that could not be measured is not a
    photograph.

    Raises ``ValueError`` on a run that does not hold together: lists of
    different lengths, or landmarks that are not points of two, that differ
    in number from frame to frame, or that are not numbers.
    """
    if len(faces) != len(times):
        raise ValueError(
            f"{len(faces)} faces and {len(times)} timestamps are not one run"
        )
    if len(faces) < _FEWEST_FRAMES:
        return Signal(
            None,
            f"a run of {len(faces)} frames is too short to tell a stir "
            "from the grain",
        )

    clock = np.asarray(times, dtype=np.float64)
    # Before the span and the rate, both of which a backwards or repeated
    # timestamp turns into a number that means nothing in particular.
    if not (np.isfinite(clock).all() and (np.diff(clock) > 0).all()):
        return Signal(None, "the clock of these frames repeats or goes back")
    span = float(clock[-1] - clock[0])
    if span < _SHORTEST_RUN:
        return Signal(None, f"{span:.2f} s is too short for a face to stir in")
    # The median, not the mean: a stream that stalls once leaves one enormous
    # gap, and the mean would call the whole run slow for it.
    step = float(np.median(np.diff(clock)))
    if step > _WIDEST_STEP:
        return Signal(
            None,
            f"{1 / step:.1f} frames a second is too slow to tell a stir "
            "from the grain",
        )

    # A point of the frame as one complex number, because a similarity -- a
    # turn, a size and a place, which is every way a rigid face can differ
    # from one frame to the next -- is one complex multiplication and one
    # complex addition, and the fit below is then a single division.
    points = _landmarks(faces)
    centred = points - points.mean(axis=1, keepdims=True)
    # The face's own size, as the landmarks themselves give it rather than as
    # the box does: the box is whole pixels and is redrawn every frame, while
    # these are the points the stir is read from in the first place. The
    # median over the run, so that one frame where the detector lost the face
    # does not set the size of everything.
    size = float(np.median(np.sqrt((np.abs(centred) ** 2).mean(axis=1))))
    if size <= 0:
        return Signal(
            None, "these landmarks have no size to measure a stir against"
        )

    left = _residual(centred) / size
    # About each landmark's own place over the run: a landmark the fit never
    # quite accounts for sits a little off in every frame, and sitting off is
    # not moving.
    spread = float((np.abs(left - left.mean(axis=0)) ** 2).mean())
    jump = float((np.abs(np.diff(left, axis=0)) ** 2).mean())
    # Independent scatter jumps twice its own variance from frame to frame,
    # so half the jump is what the grain contributes to the spread, and what
    # is left is the part that moved as a face moves. The cancelling is never
    # exact over a run of finite length, so the margin goes with it: what is
    # claimed as a stir is only what stands clear of the grain's own
    # uncertainty, and anything below that is read as nothing at all.
    margin = _SURE * _GRAIN_SCATTER * jump / (2 * np.sqrt(len(faces)))
    stir = float(np.sqrt(max(0.0, spread - jump / 2 - margin)))
    return Signal(
        stir / (stir + _ORDINARY_STIR),
        f"read from {len(faces)} frames over {span:.1f} s",
    )


def _landmarks(faces: Sequence[Face]) -> np.ndarray:
    """The landmarks of the run, a row of complex points per frame."""
    first = np.asarray(faces[0].landmarks)
    if first.ndim != 2 or first.shape[1] != 2 or len(first) < _FEWEST_POINTS:
        raise ValueError(
            f"a face's landmarks must be {_FEWEST_POINTS} points of two or "
            f"more, not an array of {first.shape}"
        )
    points = np.empty((len(faces), len(first)), dtype=np.complex128)
    for at, face in enumerate(faces):
        marks = np.asarray(face.landmarks, dtype=np.float64)
        if marks.shape != first.shape:
            raise ValueError(
                f"the landmarks of frame {at} are {marks.shape}, where the "
                f"first frame's are {first.shape}"
            )
        if not np.isfinite(marks).all():
            raise ValueError(
                f"frame {at} has a landmark that is not a number"
            )
        points[at] = marks[:, 0] + 1j * marks[:, 1]
    return points


def _residual(centred: np.ndarray) -> np.ndarray:
    """What is left of each frame once the run's own shape is taken out.

    Every frame is fitted with the shape the whole run agrees on, turned,
    sized and placed as that frame best wants it. A face carried past the
    door as a rigid thing is then accounted for exactly, and what comes back
    is the part of its landmarks that moved against each other.
    """
    shape = _shape(centred)
    return centred - _fit(centred, shape)[:, None] * shape[None, :]


def _shape(centred: np.ndarray) -> np.ndarray:
    """The constellation the frames of this run agree on, up to a similarity.

    One frame's landmarks are enough to start from and are not enough to
    finish with: they carry that frame's own grain, and a face whose size or
    angle changes across the run then shows the grain of the starting frame
    as a movement growing and turning with it. A print carried up the path to
    the door, fourfold larger and a quarter turn round by the time it
    arrives, scored 0.84 that way, which is a living face's score; averaged
    over the frames it scores nothing.

    One averaging is all it takes. Running it twice, three times and ten
    times moved no answer in this project's fixtures by a ten-thousandth,
    including a print turned right over as it was carried, so the second is
    not taken.
    """
    radii = np.abs(centred).sum(axis=1)
    shape = centred[int(np.argmax(radii > 0))]
    weight = _fit(centred, shape)
    carried = float((np.abs(weight) ** 2).sum())
    if carried == 0:
        return shape
    # The shape nearest every frame at once, each frame counting for as much
    # as it was fitted at: a frame the detector shrank to nothing has nothing
    # to say about what the face looks like.
    return (weight.conj() @ centred) / carried


def _fit(centred: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """The turn and size that bring ``shape`` nearest each frame.

    One complex number per frame, which is the least-squares similarity:
    there is no need to separate the angle from the scale, since neither is
    read, only what the pair of them leaves behind.
    """
    square = float((np.abs(shape) ** 2).sum())
    if square == 0:
        return np.zeros(len(centred), dtype=np.complex128)
    return (centred @ shape.conj()) / square
