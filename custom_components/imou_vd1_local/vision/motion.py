"""The stirring of a face, read from where its landmarks fall.

A face held still is never still. The head sways on the neck, the eyes drift
and come back, the mouth settles: the five points a detector puts on a face
move a little against each other from one frame to the next, and they go on
doing it for as long as the face is there. A printed photograph has none of
that, however it is held.

What is measured here is only the part of that movement which no movement of
a **flat** thing can account for. A print carried past the door slides,
turns and grows as it comes nearer; turned away from the camera it narrows;
dragged past a rolling shutter it leans, because the rows are read one after
another and it has moved on by the time the last one is. Every one of those
is an affine map of what the camera sees -- a turn, a size, a stretch and a
lean -- and all of them are fitted and taken out before anything is read.
What is left is how the landmarks moved against each other in a way no flat
thing could have moved. It is counted in sizes of the face itself, in how far
its five points stand from their own centre, so that a visitor at the end of
the path is not called a photograph for being small on the sensor.

Fitting the stretch and the lean as well as the turn and the size is what
closed this measure's two largest holes. A print tilted thirty degrees in the
hand read 0.65 and one tilted forty-five read 0.82, against a living face's
0.94; a print waved in front of a rolling shutter read 0.53. Both read
nothing now. It costs a living face about a hundredth of its score and a
faint stir about five, and it costs one of the five landmarks' worth of
freedom: an affine map has three of the points a face carries in it, so three
landmarks it would fit exactly and every face would pass for a flat thing
moving, which is why four is the fewest this will read.

The detector's own grain is taken out too, and that is the other half of the
measure. A landmark is never put in quite the same place twice, so a
photograph on a tripod still shows a scatter of a pixel or so, and a measure
that read a size of movement would read that scatter as life. Two frames a
fifth of a second apart tell the one from the other: over that long the grain
has forgotten itself and a face has not, so how far the landmarks jump
between such a pair says how much of their scatter is grain, and that much is
subtracted, along with the margin by which the subtraction is itself
uncertain over a run of so many pairs.

**A fifth of a second, counted in seconds and not in frames, and that is the
whole of this measure's safety.** It began by comparing neighbouring frames,
which says only that the grain forgets itself in exactly one frame -- and
anything that outlived one frame was then read as life. A stream delivering a
frame twice, which this integration's own ffmpeg invites by regenerating
timestamps over whatever content arrives, made a print in poor light score
0.87; a night camera's denoising made it 0.78; grain that merely drifts, 0.75;
one landmark put wrong for six frames by a reflection on glass, 0.80.

The gap asked for is a fifth of a second and the gap realised is whatever the
frames allow, which is not always the same thing: 0.200 s at thirty, fifteen,
ten and five frames a second, but 0.167 at twelve and six, 0.222 at nine,
0.250 at eight, 0.267 at seven and a half, and **0.143 at seven**, where the
frame nearest a fifth of a second away is simply the next one. The pair gap
that was realised goes out with the score for that reason, since what the
measure can and cannot see moves with it.

The grain is taken as the **largest** jump at any gap up to that one, not the
jump at the lag alone, and that is what keeps a looping clip out. A few
seconds of video playing round and round on a phone has no jump at all
between two frames a whole period apart, so when the period divides the gap
there is nothing to subtract and the clip's own scatter all reads as
stirring: 0.91 against a living face's 0.94, surviving as much fresh grain
again on top, and the lag it has to divide is a named constant in a public
repository. Seven shorter gaps are looked at besides, and a clip that hides
from all of them would have to come round faster than an eighth of the lag --
quicker than any frame this reads, which is the same picture twice over, and
that is dropped before any of this.

Pairing by elapsed time is also what keeps an uneven clock from leaning the
answer. A stall does not widen the comparison, as counting six frames along
would: the pair is still the two frames nearest a fifth of a second apart,
and a pair that can only be found across a six-second hole is dropped rather
than used.

**What this cannot catch, and what has to catch it instead.**

* **Paper that bends.** A flat thing is accounted for exactly; a curling
  print is not flat. A curl moves the landmarks by the square of their
  height, and no affine map has a square in it: a slight curl reads 0.43 and
  a pronounced one 0.79. It is handed to the parallax with a warning rather
  than a promise, since a curled print will not pass a planar test either.
  The pulse and the moiré are what have to catch this one.
* A video of a real face replayed on a screen stirs exactly as the face in
  the recording did, and nothing in the movement of the landmarks says it is
  a recording. What catches that is the moiré of the panel and the pulse the
  panel cannot carry.
* **Grain that stays correlated for longer than the pairs are apart is read
  as a face, and this is a hole and not a wobble.** Nothing purely temporal
  can separate them. What matters is how long the correlation lasts in
  seconds: a camera's own denoising over three frames is nothing at all at
  thirty frames a second, where three frames last a tenth of a second, and at
  seven frames a second two frames of it read 0.85 at worst and above 0.6 on
  every run of twenty. Ten frames a second with five frames of denoising and
  ten pixels of grain reads 0.93 -- a living face reads 0.94. The size of the
  grain is the multiplier: at ten frames a second a three-frame average reads
  0.06 with half a pixel of grain and 0.26 with ten. A slow stream, a large
  grain, poor light and denoising switched on are four names for one
  condition, and that condition is night, when the pulse abstains and this
  signal carries the weight. Even the device's own jittery clock, which
  averages sixteen frames a second, reads 0.70 with five frames of denoising
  on it.

A high score here is evidence of a face that moves, never on its own evidence
of a living one, and the verdict weighs it accordingly.

**And what it does not see.** Only the part of the stirring slower than a
quarter of the gap between the pairs survives the subtraction, since a face
that has turned right round between two paired frames is as unlike itself as
the grain is. A deformation faster than half the frame rate folds back down
the way any undersampled thing does and can be read as a slow stir it never
had. A low score from a short run therefore says less than the same score
from a long one, and the words carry the frames, the seconds, the pairs and
how far apart they fell, so that the verdict can tell them apart.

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

# How far apart the two frames of a pair are meant to be, in seconds. Long
# enough that the detector's grain has forgotten itself, short enough that a
# face has not: everything that stays like itself for this long is read as
# stirring, and everything that does not is subtracted away as grain. A fifth
# of a second was chosen by measuring both sides. Shorter -- a tenth -- and a
# landmark put wrong for six frames still scored 0.73; longer -- a quarter --
# and only stirring slower than one a second survives at all. Provisional:
# how long a real detector's error stays like itself, and how fast a real
# visitor's face stirs, are both for a real door to say.
_GRAIN_LAG = 0.2

# How far from that a pair may fall and still be used, as a ratio each way:
# from a tenth of a second to two fifths. Inside it the frames nearest the
# lag are taken, so a camera's own rate hardly matters; outside it there is
# no pair, which is how a six-second hole in the stream stops being compared
# with anything.
_PAIR_WINDOW = 2.0

# How many gaps the grain is looked for at: the lag, and the shorter ones at
# every eighth of it from two eighths up. Eight because a picture coming
# round again has to hide from all of them at once, which takes a period
# dividing every one of those gaps -- an eighth of the lag, twenty-five
# milliseconds -- and a picture that comes round that fast is the same frame
# twice, which is dropped before any of this is reached.
_LOOKS = 8

# The largest the subtraction below lands on a run of nothing but grain, as a
# fraction of the grain itself times the square root of what the run holds.
# Measured over twenty-four hundred runs of five landmarks, from eleven
# frames at five a second to a hundred and twenty at thirty, where it
# scattered about zero with a standard deviation of 0.68 and never exceeded
# 3.0, whatever the size of the grain; five is taken, which leaves three
# standard deviations over.
#
# What the run holds is counted as the pairs times the landmarks less three,
# because an affine fit uses three of the points a frame carries, so three
# landmarks say nothing at all and five say two landmarks' worth. Measured at
# four, five and eight landmarks the scatter of the normalised statistic is
# the same -- 0.70, 0.68 and 0.67 -- which is what a bound shared between
# them needs; the worst of twenty-four hundred runs at each was 4.4, 3.0 and
# 2.2, and four landmarks is the floor for that reason as well.
_GRAIN_BOUND = 5.0

# When the landmarks are not grainy but wild, the comparison of two second
# moments stops meaning anything: a handful of gross errors can carry either
# side of it. Rather than be robust to a shape of error nobody has measured,
# the run is refused when it is visibly there: more than this share of the
# jumps above twenty times the middling jump nearby. Twenty and not ten,
# which was where it sat while the fit was a similarity: an affine fit leaves
# fewer degrees of freedom and a livelier tail with them, and at ten the
# honest were refused one run in seven. Measured again at twenty: a living
# face is refused on none of fifteen hundred runs, a photograph on none, an
# error with no finite variance on three runs in ten, and a landmark mislaid
# for six frames on every run but one in five -- and nothing that gets
# through any of those scores above a fifth at all. It is a refusal and not
# a score, so nothing is accused by it.
#
# A rule on the largest single jump was measured beside this one and is not
# kept: by itself it let four percent of the mislaid-landmark runs through
# where this lets a tenth of a percent, and added to this one it changed
# nothing that could be measured.
_WILD_TIMES = 20.0
_WILD_SHARE = 0.03
# Blocks over the run, never more than there are pairs to put in them: an
# empty block has no middling jump, and a median of nothing is not a number,
# which compares false against every bar and would wave the whole rule
# through in silence.
_WILD_BLOCKS = 4

# Pairs, not frames: at thirty frames a second the pairs overlap and say less
# than their number suggests, and the run has to be long enough in seconds
# whatever the rate. Below ten pairs there is nothing to average the grain
# away over. Both measured: two seconds reads a living face at 0.86 and up
# from five frames a second to thirty -- 0.92 once there are three seconds of
# it -- while a single second reads nothing at all on the slower seeds of the
# same face, which is a zero that means only that the run was too short.
_FEWEST_PAIRS = 10
_SHORTEST_RUN = 2.0

# Frames further apart than the lag itself leave the camera to choose how far
# apart the pairs are, which is the one thing this measure holds for itself:
# at four frames a second every pair is a quarter of a second rather than a
# fifth, and the stirring of a face begins to be subtracted away with the
# grain. Five frames a second still reads a living face at 0.92 over four
# seconds; four reads nothing on the slower seeds. Provisional, as the lag
# is and for the same reason.
_WIDEST_STEP = _GRAIN_LAG

# An affine fit uses three of the points a face carries, so three landmarks
# it fits exactly and every face would read as a flat thing moving: nothing
# would ever be left over, and nothing would ever be refused for it either.
# Four is the fewest that leaves anything to read, and the detector gives
# five. The one short of it is the fail-open direction, which is why the
# count is checked rather than assumed.
_FEWEST_POINTS = 4


def micro_motion(faces: Sequence[Face], times: Sequence[float]) -> Signal:
    """How much the landmarks of this face stirred, from 0.0 to 1.0.

    ``faces`` holds the one face of each frame of a run and ``times`` the
    instant each frame was taken, in seconds.

    The score is how far the landmarks moved against each other, in sizes of
    the face, over and above the detector's own grain. It is ``None`` when
    the stirring cannot be measured here at all: over a run of too few
    frames, too short to stir in, or too slow for a pair to fall where it
    should, with a clock that repeats or goes backwards, on a face whose
    landmarks have no size to be measured against, or on one whose landmarks
    are too wild for a comparison of their scatter to mean anything. That is
    an answer, not a failure, and a run that could not be measured is not a
    photograph.

    Raises ``ValueError`` on a run that does not hold together: lists of
    different lengths, or landmarks that are not points of two, that differ
    in number from frame to frame, or that are not numbers.
    """
    if len(faces) != len(times):
        raise ValueError(
            f"{len(faces)} faces and {len(times)} timestamps are not one run"
        )
    # Read before anything is refused, so that landmarks the caller has got
    # wrong are answered as the caller's mistake rather than quietly excused
    # by a run that was too short or badly clocked anyway.
    points = _landmarks(faces) if faces else None
    if len(faces) <= _FEWEST_PAIRS:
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

    # A frame delivered twice is one frame, whatever the clock says. The
    # stream's timestamps are regenerated over whatever content arrives, so a
    # device sending the same picture twice reads as a camera running twice
    # as fast as it is; dropped here, the clock describes the content again.
    repeated = np.zeros(len(points), dtype=bool)
    repeated[1:] = (points[1:] == points[:-1]).all(axis=1)
    points, clock = points[~repeated], clock[~repeated]
    said = f"{len(faces)} frames"
    if repeated.any():
        said += f", {int(repeated.sum())} of them repeats,"
    if len(points) <= _FEWEST_PAIRS:
        return Signal(
            None, f"{said} is too short to tell a stir from the grain"
        )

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

    centred = points - points.mean(axis=1, keepdims=True)
    # The face's own size, as the landmarks themselves give it rather than as
    # the box does: the box is whole pixels and is redrawn every frame, while
    # these are the points the stir is read from in the first place. Each
    # frame at its own size and not the run's, because a visitor walks up the
    # path: their face is four times as wide at the door as at the gate, and
    # measured against one size for the whole run the near frames would stir
    # four times as far as the far ones for doing the same thing -- which
    # read as landmarks too wild to be grain, and refused an ordinary caller.
    size = np.sqrt((np.abs(centred) ** 2).mean(axis=1))
    if not (size > 0).all():
        return Signal(
            None, "these landmarks have no size to measure a stir against"
        )

    left = _residual(centred) / size[:, None]
    first, second = _pairs(clock)
    if len(first) < _FEWEST_PAIRS:
        return Signal(
            None,
            f"only {len(first)} pairs of frames {_GRAIN_LAG} s apart: too "
            "few to tell a stir from the grain",
        )
    jumped = np.abs(left[second] - left[first]) ** 2
    # Each jump against what the jumps nearby are worth, in a few blocks over
    # the run rather than over the whole of it: a face carried nearer stirs
    # further in pixels at the end than at the start without anything being
    # wrong, and measured against one middling jump for the whole run that
    # ordinary approach reads as wildness and refuses an ordinary caller.
    blocks = np.array_split(jumped, min(_WILD_BLOCKS, len(jumped)))
    middling = np.array([np.median(block) for block in blocks])
    if (middling > 0).all():
        against = np.concatenate(
            [block / middle for block, middle in zip(blocks, middling)]
        )
        wild = float((against > _WILD_TIMES).mean())
        if wild > _WILD_SHARE:
            return Signal(
                None,
                "these landmarks jump too wildly for their scatter to be "
                "read as grain",
            )

    # Both halves of the comparison over exactly the same frames, each
    # counted as often as it was paired. A frame with no partner near the lag
    # -- the two at the ends of every run, and any the far side of a gap --
    # would otherwise raise the spread while raising nothing that is taken
    # off it, and one landmark put thirty pixels wrong in one such frame read
    # as a stir of 0.62 where the same thing in a paired frame read nothing.
    # Counted this way the two agree exactly, pair by pair: the jump of a
    # pair is the scatter of its first frame plus the scatter of its second,
    # and those two frames are precisely what the spread is averaged over.
    apart = float(np.median(clock[second] - clock[first]))
    used = np.concatenate([first, second])
    stayed = left[used]
    # About each landmark's own place over the run: a landmark the fit never
    # quite accounts for sits a little off in every frame, and sitting off is
    # not moving.
    spread = float((np.abs(stayed - stayed.mean(axis=0)) ** 2).mean())
    jump = float(jumped.mean())
    # The grain is the largest the landmarks are seen to jump at any gap up
    # to the lag, and not the jump at the lag alone. A picture that comes
    # round again -- a few seconds of video looped on a phone, which is the
    # whole of the attack -- has no jump at all between two frames a whole
    # period apart, and with nothing to take off, every bit of the content's
    # own scatter was read as stirring: a print in poor light looped every
    # six frames scored 0.88 where a living face scores 0.94, and loops of
    # two, three, four, six and seven frames all did the same. Looking at
    # seven shorter gaps as well costs an honest run almost nothing, since
    # its landmarks jump further the longer one waits, and costs a loop
    # everything: to hide from all of them a picture would have to come round
    # faster than an eighth of the lag -- twenty-five milliseconds, quicker
    # than any frame this reads -- which is the same frame twice over, and
    # that is dropped before any of this.
    for part in range(2, _LOOKS):
        nearer, further = _pairs(clock, _GRAIN_LAG * part / _LOOKS)
        if len(nearer) < _FEWEST_PAIRS:
            continue
        if float(np.median(clock[further] - clock[nearer])) > apart:
            continue
        jump = max(
            jump, float((np.abs(left[further] - left[nearer]) ** 2).mean())
        )
    # Scatter that has forgotten itself by the time the second frame is taken
    # jumps twice its own variance, so half the jump is what the grain
    # contributes to the spread, and what is left is the part that was still
    # like itself a fifth of a second later. The cancelling is never exact
    # over a run of finite length, so the margin goes with it: what is
    # claimed as a stir is only what stands clear of the grain's own
    # uncertainty, and anything below that is read as nothing at all.
    # Counted over the pairs and not over the frames: the unpaired frames
    # are in neither half of the comparison, so they carry no weight in how
    # uncertain it is. On the clocks here the two differ by at most a
    # fifteenth, which is too little for any test to tell apart and is in
    # the direction that claims more than it has measured, which is why it
    # is written down instead.
    margin = _GRAIN_BOUND * jump / (
        2 * np.sqrt(len(first) * (points.shape[1] - _FEWEST_POINTS + 1))
    )
    stir = float(np.sqrt(max(0.0, spread - jump / 2 - margin)))
    return Signal(
        stir / (stir + _ORDINARY_STIR),
        f"read from {said} over {span:.1f} s, {len(first)} pairs "
        f"{apart:.3f} s apart",
    )


def _pairs(
    clock: np.ndarray, lag: float = _GRAIN_LAG
) -> tuple[np.ndarray, np.ndarray]:
    """Each frame with the frame nearest ``lag`` later, where there is one.

    By elapsed time rather than by counting frames along, so that the
    comparison is the same fifth of a second whether the stream is running at
    thirty frames a second or has stalled to five. Where the nearest frame is
    too close or too far -- across a hole in the stream, or at the end of the
    run -- there is no pair and nothing is compared.
    """
    later = np.searchsorted(clock, clock + lag, side="left")
    nearer = np.clip(later - 1, 0, len(clock) - 1)
    later = np.clip(later, 0, len(clock) - 1)
    first = np.arange(len(clock))
    wanted = clock + lag
    second = np.where(
        np.abs(clock[nearer] - wanted) < np.abs(clock[later] - wanted),
        nearer,
        later,
    )
    gap = clock[second] - clock[first]
    kept = (
        (second > first)
        & (gap >= lag / _PAIR_WINDOW)
        & (gap <= lag * _PAIR_WINDOW)
    )
    return first[kept], second[kept]


def _landmarks(faces: Sequence[Face]) -> np.ndarray:
    """The landmarks of the run, a row of complex points per frame.

    A point of the frame as one complex number, because a similarity -- a
    turn, a size and a place, which is every way a rigid face can differ from
    one frame to the next -- is one complex multiplication and one complex
    addition, and the fit below is then a single division.
    """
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
    sized, stretched and leaned as that frame best wants it. A face carried
    past the door as a rigid thing is then accounted for exactly, and so is a
    flat thing turned away from the camera or dragged past a rolling shutter,
    both of which stretch and lean what the camera sees without any part of
    them moving against any other part. What comes back is the movement no
    flat thing could have made.

    A turn and a size together are one complex multiplication, ``w * s``;
    adding ``v * conj(s)`` to it is every affine map there is, since the two
    between them reach any stretch and any lean. Both are least-squares and
    both are linear, so the pair of them is a two-by-two system whose matrix
    is the same for every frame of the run: one solve, and then two products
    a frame.
    """
    shape = _shape(centred)
    square = float((np.abs(shape) ** 2).sum())
    mirrored = complex((shape * shape).sum())
    # The matrix is singular exactly when the landmarks lie on one straight
    # line, where a stretch across that line is not determined by anything.
    matrix = np.array(
        [[square, np.conj(mirrored)], [mirrored, square]], dtype=np.complex128
    )
    wanted = np.stack(
        [centred @ shape.conj(), centred @ shape], axis=0
    )
    if abs(np.linalg.det(matrix)) <= 0:
        return centred - _fit(centred, shape)[:, None] * shape[None, :]
    turn, lean = np.linalg.solve(matrix, wanted)
    return (
        centred
        - turn[:, None] * shape[None, :]
        - lean[:, None] * shape.conj()[None, :]
    )


def _shape(centred: np.ndarray) -> np.ndarray:
    """The constellation the frames of this run agree on, up to a similarity.

    One frame's landmarks are enough to start from and are not enough to
    finish with: they carry that frame's own grain, and a face whose size or
    angle changes across the run then shows the grain of the starting frame
    as a movement growing and turning with it. A print carried up the path to
    the door, fourfold larger and a quarter turn round by the time it
    arrives, scored 0.38 that way where it should score nothing, and 0.84
    before the pairs were taken a fifth of a second apart; averaged over the
    frames it scores nothing.

    The shape is the one the frames agree on up to a **similarity**, which
    is not the same problem as the affine fit it is then used for, and it
    does not generalise for free. Measured rather than assumed: with the
    affine fit in place, no averaging at all leaves a print carried up the
    path at 0.36 and one turned right round at 0.78, where both should read
    nothing; one averaging brings both to nothing exactly; and two, three and
    ten agree with one to four decimal places on every fixture here. One is
    taken, and the second is not.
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
