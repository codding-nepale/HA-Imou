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

**The parallax below answers the other half of the question**, and the two
are complementary rather than alike. The stirring asks whether the landmarks
moved in a way no flat thing could have moved; the parallax asks whether they
moved **as a head does, with depth**, which is a question about the shape of
the thing and not about the kind of its movement. A print that never bends
answers the first with nothing and the second with nothing, by two separate
routes; a head that never turns answers the first and refuses the second.

What it reads is the nose. Of the five points a detector gives, the eyes and
the two corners of the mouth lie within two millimetres of one plane and the
nose stands twenty-six in front of it: that one point is the whole of the
depth five landmarks can show. As the face turns, the nose swings across the
plane of the other four, and how far it swings for how much the face turned
is the depth of the thing, in sizes of its own face.

**A plane is modelled projectively and not affinely, and that was measured
rather than chosen.** A plane at the range a print is held at in front of a
door viewer's very wide lens does not project affinely: the half nearer the
lens grows and the far half shrinks. Measured on a print of a face turned
thirty degrees each way, in sizes of the face, against a real head at half a
metre which leaves 0.240:

    distance     100     200     300     600    1000 mm
    affine     0.194   0.097   0.065   0.033   0.020
    projective 0.00007 0.00002 0.00001 0.000002 0.0000007

The affine residual is simply perspective, and it falls as one over the
distance: at a hundred millimetres a flat print leaves four fifths of what a
living head leaves. Put through the rest of this measure, with the detector's
ordinary half-pixel of grain over it, **an affine model scores that print
0.74 against a living face's 0.80** -- and 0.60 at two hundred millimetres,
0.50 at three hundred, 0.33 at six hundred. No bar separates those, and every
one of them is a false "live", which is the dangerous direction.

Five points of a plane carry two numbers that no projective view of that
plane can change, and those are what is read, so a plane leaves nothing at
any distance or tilt: 0.000 at every distance above, against 0.77 for the
head. The price is that eight of the ten numbers a frame carries go on the
fit, and that a lens which bends straight lines is not projective: in the far
corner of a strongly barrel-distorted field a print leaves a little, 0.18 at
forty degrees off the axis under a distortion heavier than a real viewer's.

**What it cannot do, in order of how much it matters.**

* **A print bent into a curve is not a plane and reads as depth.** Twenty
  millimetres of sagitta across a face's width -- a deliberate curl, not an
  accident of holding -- reads 0.65 where a head reads 0.75. This is the
  attack this measure does not stop, and the stirring does not stop it
  either: the same curl reads as stirring there. The pulse and the moire are
  what have to catch it.
* A face that never turns is refused and not accused, and the turn has to be
  worth something. Swept over twelve runs at each of ten turns and two
  grains: under ten degrees every run is refused, whatever the detector's
  steadiness; at twelve degrees one head in twelve is read; at fifteen, ten
  in twelve with a steady detector and seven in twelve with two pixels of
  grain, and the thinnest of those reads 0.36 rather than the 0.75 a clear
  one reads; at twenty and above every run is read, at 0.69 to 0.77. **A
  turn of twenty degrees is what this measure wants; fifteen is where it
  begins; below ten it has nothing to say.** The flat print is refused on
  exactly the same runs and read as 0.000 on all the others, so the refusal
  costs the living face and never the photograph. A visitor walking up the
  path grows without turning, and growing in front of a wide lens
  foreshortens a face by a few degrees' worth without any turn at all, which
  is why the swing is measured against what the detector's own unsteadiness
  would have shown and refused when it does not stand clear of it.
* **Which axis the face turned about cannot be told from five points.** A
  face narrowed by a turn and one heightened by a nod are the same five
  points unless you already know what that face looks like square-on. Both
  are tried and the better taken, and the second look is paid for in the
  margin rather than argued away.
* A video of a real face replayed on a screen turns as the recorded head did
  and reads as a head. The moire of the panel is what catches that.
* A run that is thin is refused rather than scored, and the refusal falls on
  the living face before the photograph: a stream that stalls to five frames
  a second for three quarters of its length still reads a print as flat and
  refuses a head, because a head leaves more behind for the margin to allow
  for than a plane does.

**What all of this rests on, said plainly.** Every number above comes from
landmarks computed through a pinhole with the divide by depth in it, from the
canonical five-point head in millimetres, and not from a real detector
looking at a real person. It could not be otherwise here: the owner's frames
are of an empty corridor and no model file is in this repository. What that
buys is that the geometry is not in question -- a plane really does project
projectively, and the separation above is optics rather than statistics. What
it does not buy is the one thing a real run would show, which is how a real
detector's five points really behave on a face that is turning: this file
models that error as grain of several shapes, and the ledger's own lesson is
that a fixture built by someone who already believes the measure always
agrees with it. **The first real frames of a visitor turning their head
should be put through this before any bar is set.**

**Depth from the walk rather than from a turn was measured here and is not
in this file.** The trigger is motion in a corridor, so a visitor is already
coming at the lens, and a head was expected to deform as it neared -- the
nose closing faster than the ears -- while a print carried closer grew as a
similarity. Of the five points a detector gives, the only one out of the
plane is the nose, and the nose sits at the lateral centre of a face, so a
thing closing along its own line of sight closes **without deforming**.
Measured on the canonical head through a pinhole: a walk from two metres to
half a metre dead on the axis, fourfold larger by the end, leaves 0.000 --
which is a print's own answer -- while the same walk three hundred
millimetres to one side leaves 0.72, and crossing the field at one metre
without approaching at all leaves 0.70. Such a measure reads the face's
**bearing**; a walk supplies one only by changing it.

Read anyway, it does separate: on the owner's own arrival a living person
leaves 2.58 of a face where thirty-six flat prints carried up her own path
-- through this peephole's own lens, laid into its own corridor and read by
the real detector -- leave a deepest 1.14 and a median of nothing. It is
still not here, for three things measured beside that one. 2.58 is three
times the 0.85 a real head can show at this door, and neither the lens
(0.056 on a flat print through a field half again as wide), nor motion blur
(a deepest 0.24 on prints smeared by a whole frame's travel), nor the
renderer accounts for the difference. A panel replaying that same arrival
leaves 1.0 to 1.6, and the gap there is the renderer's own losses rather
than anything about the attack. And the stirring above reads the same
arrival 0.961 against those same prints' median 0.000 -- so a second
measure that speaks where the first speaks, and is defeated by the same
replay, is one measure counted twice, which is the opposite of what a
verdict wanting two witnesses needs. The numbers, and which of them came
from a real camera, are in
``docs/superpowers/records/2026-12-27-depth-from-the-approach.md``.

Nothing here is calibration. Where the bar between a stir and no stir lies,
and where the bar between flat and deep lies, are numbers for a real door to
settle, and they live with the other bars.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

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

#: The same bar under a name a caller may use. Whoever decides how often
#: to ask the detector has to know where these two measures stop being
#: able to read anything: thin the frames they see past this and they
#: refuse. Refusing is honest, but it is also the loss of the only
#: measure that spoke for a living person at this door.
WIDEST_STEP = _WIDEST_STEP

# An affine fit uses three of the points a face carries, so three landmarks
# it fits exactly and every face would read as a flat thing moving: nothing
# would ever be left over, and nothing would ever be refused for it either.
# Four is the fewest that leaves anything to read, and the detector gives
# five. The one short of it is the fail-open direction, which is why the
# count is checked rather than assumed.
_FEWEST_POINTS = 4

# A projective map of a plane has eight numbers in it, and four points of two
# coordinates give it eight: with four landmarks a plane fits anything at all
# and every head would read as flat. Five leave two numbers over, and those
# two are the whole of what the parallax reads. The detector gives five.
_PLANE_POINTS = 5

# What a nose is worth, in sizes of the face: how far the nose stands out of
# the plane the eyes and the mouth corners lie in, over how far those points
# stand from their own centre. Twenty-six millimetres against a face whose
# points scatter about forty-two from their centre is a little over a half,
# and measured on fixtures built from those millimetres a head reads from
# 0.23 to 0.73 depending on how far it turned and how steadily the detector
# held it. The millimetres come from the world -- they are the canonical
# five-point head every pose estimator carries -- and the rest is this
# measure's own arithmetic, so the number is as provisional as the fixtures.
# It is used to say when a run could not have shown a nose even if one had
# been there, which is a refusal and never a score.
_NOSE_STANDS = 0.5

# Where the scale bends: half a nose. A head reads 0.48 and up, a flat thing
# 0.0, and what lies between is for the verdict and for calibration to weigh.
_ORDINARY_DEPTH = 0.25

# How long the foreshortening is smoothed over, in seconds, and how many
# times its own scatter the swing must stand clear of before it is read as a
# turn at all. Four was measured both ways: at three a motionless face passes
# for a turning one on twelve runs in fifty-six, and at six a head turning
# twenty degrees with a pixel of grain is refused. At four, a motionless face
# is refused on every run from a quarter of a pixel of grain to ten, and a
# head turning fifteen degrees or more is read.
_SMOOTHING = 0.3
_TURN_BOUND = 4.0

# And how far the face has to have turned before the answer means anything at
# all, in degrees, however steady the detector was. Standing clear of the
# grain is not enough on its own: a visitor walking up the path towards the
# door grows, and growing in front of a wide lens changes the shape of the
# face by a few degrees' worth of foreshortening without any turn at all,
# which read as a turn that had happened and then as a face found flat. Ten
# degrees was measured from both sides: a visitor walking half the way to the
# door reads seven, a face held square reads nothing, and a head turning
# fifteen degrees reads ten.
_FAINTEST_TURN = 10.0

# How long a stretch of the run the detector's error is allowed to be of one
# mind over, in seconds. Longer than a camera's own denoising and shorter
# than any turn, so that grain is counted once per stretch and a turn is not
# broken up. The same fifth of a second the stirring takes its grain at, and
# for the same reason; swept from a twentieth of a second to a whole one over
# drifting, denoised, heavy-tailed and lopsided grain on a flat print, where
# the worst leak moves between 0.00 and 0.10 and the living face between 0.61
# and 0.67 -- so this is not a knob in disguise. What is NOT free is the
# blocking itself: counted as one block over the whole run, which is what
# taking no account of the run's clock would give, the same fakes read 0.16
# to 0.42, because a sum over the whole run cancels itself and leaves a
# margin far too small to cover grain that drifts.
_BLOCK = _GRAIN_LAG

# How many times its own uncertainty the lean must stand clear of before any
# depth is claimed. Measured over fifteen hundred runs of a flat print -- at
# four distances from a hundred and fifty millimetres to eight hundred, four
# turns each way, four grain sizes, and six shapes of grain: plain, one that
# drifts with nine tenths and with nineteen twentieths of itself carried
# forward, a night camera's five-frame denoising, an error with no finite
# variance, and one landmark five times worse than the other four. At five
# the worst any of those reached was 0.12 and none passed 0.2, while a head
# turning fifteen degrees or more kept 0.50. At three a drifting detector
# reaches 0.53; at eight a head turning fifteen degrees is lost altogether.
_DEPTH_BOUND = 5.0

# Pairs are not enough for the parallax: a direction has to be found in the
# run before anything is measured along it, and a turn has to be followed
# through its own rise and fall. Measured from both sides at five frames a
# second, which is what this stream falls to when it stalls: a head is read
# on eight runs in twelve at sixteen frames and on twelve in twelve at
# nineteen, at 0.54 and up, and under sixteen it is never read at all. A
# print is refused on the same runs and reads 0.000 on all the longer ones.
# Twenty was carried over from a design that split the run in half, which
# this no longer does, and it cost every run between sixteen and twenty
# frames -- a stalled stream over three seconds -- for nothing measurable.
# Fifteen is too few, as the other floors in this file are written: sixteen
# is the shortest run that is read.
_FEWEST_FRAMES = 15


class _Run(NamedTuple):
    """A run of landmarks that has survived every question about the run."""

    points: np.ndarray
    clock: np.ndarray
    said: str
    span: float
    centred: np.ndarray
    size: np.ndarray


#: Where the nose sits in front of the plane of the eyes, as a share of
#: the distance between the eyes. Averaged over the anthropometric
#: tables this is a little over half, and it is the only number
#: ``turn_of`` needs to read a nose's sideways offset as an angle. It is
#: a model of a face and not a measurement of anybody's: noses differ,
#: so a reading is worth a bucket rather than a degree, which is all
#: anything here asks of it.
NOSE_FORWARD = 0.55


def turn_of(landmarks) -> float:
    """Which way this one face is turned, and how far, from five points.

    In degrees: ``0`` is square to the camera, and positive is the
    face's own left, which is the right-hand side of the picture.

    **Degrees and not a ratio**, because the ratio this is read from is
    the *tangent* of the angle -- the nose's offset grows as the sine
    while the eyes' spacing shrinks as the cosine -- and a tangent runs
    away past forty-five degrees, where the difference between a
    three-quarter view and a profile is exactly what is being asked
    about. The arctangent gives the turn back, and it is the same unit
    ``_FAINTEST_TURN`` is written in a few hundred lines below.

    **The nose is the only one of the five points that leaves the
    plane**, and this file's own account of depth says so: as a face
    turns, the nose swings across the plane of the other four, and how
    far it swings for how much the face turned is the depth five points
    can show. Here that swing is read straight -- the nose's offset from
    the midpoint between the eyes, projected onto the line between them,
    in units of how far apart they are.

    **Along the eye line, and not along the picture's own sideways**, so
    that a head tipped over reads the same as a head held level: the eye
    line is the face's own axis and, as ``_facing`` puts it, moves with
    nothing.

    **In units of the eyes' spacing**, so that a face at the end of a
    corridor reads the same as one at the door.

    ``0.0`` where the five points are not five finite points, or where
    the eyes fall on each other: no reading at all, rather than a
    reading nobody can stand behind.

    **How much to trust the number.** How far a nose stands in front of
    the eyes differs from face to face, so ``NOSE_FORWARD`` is a model
    of a face rather than a measurement of anybody's, and a reading is
    worth a bucket rather than a degree. A nose a fifth deeper than the
    model reads about a fifth of the angle short of the truth, which
    moves a three-quarter view within its bucket and does not move it
    out.

    **And it says nothing about a nod.** A face narrowed by a turn and
    one heightened by a nod are the same five points, which is written a
    few hundred lines below -- and is why nothing built on this offers
    an up or a down.
    """
    points = np.asarray(landmarks, dtype="float64")
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return 0.0
    right_eye, left_eye, nose = points[0], points[1], points[2]
    along = left_eye - right_eye
    apart = float(np.hypot(*along))
    if apart <= 0.0:
        return 0.0
    middle = (right_eye + left_eye) / 2.0
    swung = float((nose - middle) @ along) / (apart * apart)
    return float(np.degrees(np.arctan(swung / NOSE_FORWARD)))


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
    settled = _settle(
        faces,
        times,
        fewest=_FEWEST_PAIRS,
        apart="tell a stir from the grain",
        doing="stir in",
        against="a stir",
    )
    if isinstance(settled, Signal):
        return settled
    points, clock, said, span, centred, size = settled

    left = _residual(centred) / size[:, None]
    first, second = _pairs(clock)
    if len(first) < _FEWEST_PAIRS:
        return Signal(
            None,
            f"only {len(first)} pairs of frames {_GRAIN_LAG} s apart: too "
            "few to tell a stir from the grain",
        )
    jumped = np.abs(left[second] - left[first]) ** 2
    if _wild(jumped):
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


def parallax(faces: Sequence[Face], times: Sequence[float]) -> Signal:
    """How much depth the landmarks showed as the face turned, 0.0 to 1.0.

    ``faces`` holds the one face of each frame of a run and ``times`` the
    instant each frame was taken, in seconds.

    The score is how far the nose was found to stand out of the plane of the
    eyes and the mouth corners, in sizes of the face, read from how that
    standing-out rose and fell with the turn. A photograph, a print and a
    screen are flat and read 0.0; a head reads about a half, and the scale
    bends at ``_ORDINARY_DEPTH``.

    It is ``None`` when the depth cannot be measured here at all: over a run
    of too few frames, too short or too slow, with a clock that repeats or
    goes backwards, on landmarks with no size or too wild to fit a plane
    through, on a face that never turned far enough for a nose to show, or
    where the detector's own unsteadiness is worth more than a nose. A run
    that could not be measured is not a photograph.

    Raises ``ValueError`` on a run that does not hold together, and on faces
    carrying fewer than five landmarks: a projective map of a plane has eight
    numbers in it and four points give it eight, so with four every face
    would read as flat.
    """
    settled = _settle(
        faces,
        times,
        fewest=_FEWEST_FRAMES,
        apart="tell a plane from a head",
        doing="turn in",
        against="depth",
        least_points=_PLANE_POINTS,
    )
    if isinstance(settled, Signal):
        return settled
    points, clock, said, span, centred, size = settled

    shaped = centred / size[:, None]
    flat = np.stack([shaped.real, shaped.imag], axis=2)
    left = _off_plane(flat)
    square, shaky = _facing(flat, clock)

    # The one direction the whole run is most left over in, which for a head
    # is the nose against the plane of the other four points.
    #
    # Finding it in one half of the run and measuring it in the other was
    # written first and then taken out, because it defends nothing here: a
    # direction found in the same frames it is measured in does find itself
    # in grain -- one landmark the detector cannot hold is a direction of its
    # own, steady over a whole run -- but what that gives is a standing-out
    # that is the same in every frame, and reading the lean against the turn
    # rather than the standing-out itself already throws that away. Measured
    # on a print with one landmark five and twenty times worse than the rest,
    # on one the detector mislays for six frames at a time, on drifting grain
    # and on a night camera's denoising, the two agree at 0.000 everywhere;
    # on a living face the halves cost up to a twentieth of the score for
    # having only half the run to find the direction in.
    along = left @ np.linalg.svd(left, full_matrices=False)[2][0]
    # Across that direction nothing of a turn can appear, so what is there is
    # the detector's own unsteadiness, measured in the measure's own units.
    beside = (left ** 2).sum(axis=1) - along ** 2
    # Taking the unsteadiness off is a definition and not a defence, and that
    # is worth saying rather than implying: whatever the detector does by the
    # same amount in every frame lands in the intercept of the lean below and
    # not in the lean itself, so leaving it in changes no answer measured
    # here -- not on a print at four distances, nor under grain made twenty
    # times worse on the turned frames than on the square ones, which is the
    # one shape of error that could have ridden in on the turn. What it buys
    # is that the number means what its name says.
    stood = along ** 2 - beside
    steady = np.sqrt(float(beside.mean()))

    # Which of the two axes the face turned about cannot be told from five
    # points: a face narrowed by a turn and a face heightened by a nod are
    # the same five points, and only knowing what this face looks like
    # square-on would separate them -- which is knowing the answer. So both
    # are tried and the better taken, and the price of the second look is
    # paid in the margin: the bound below was measured with both tried.
    windows = max(span / _SMOOTHING, 1.0)
    tried: list[tuple[float, float, float]] = []
    swings: list[float] = []
    for facing in (square, 1.0 - square):
        top = float(facing.max())
        if top <= 0:
            continue
        # How far the face is turned in each frame, as the sine of the angle
        # squared, against the most square-on frame of the run. Squared and
        # not rooted on purpose: a turn of a few degrees shortens a face by
        # the square of the angle, so this is what is linear in what is
        # being asked for, and taking a root here is what turned a fifth of
        # a percent of noise into four degrees of turn that never happened.
        turned = np.clip(1 - facing / top, 0, 1)
        spread = turned - turned.mean()
        offered = float(spread @ spread)
        # What the same unsteadiness would have offered on a face that never
        # turned at all. The windows overlap, so what counts is how many of
        # them the run holds and not how many frames.
        real = offered - _TURN_BOUND ** 2 * windows * (shaky / top) ** 2
        swung = np.degrees(np.arcsin(min(1.0, np.sqrt(float(turned.max())))))
        swings.append(swung)
        if offered <= 0 or real <= 0 or swung < _FAINTEST_TURN:
            continue
        leaning = float(spread @ (stood - stood.mean()) / offered)
        # How far from zero the same lean could have fallen on grain alone,
        # from what this very run has left over once the lean is taken out.
        # Not from the across-axis reading, which was tried and let a
        # drifting detector through: grain that wanders over two thirds of a
        # second wanders in step with a turn, and the across-axis reading,
        # being an average, does not know how long it stays in step.
        over = stood - stood.mean() - leaning * spread
        margin = _DEPTH_BOUND * _conspiring(spread * over, clock) / offered
        tried.append((leaning, margin, swung))
    if not tried:
        return Signal(
            None,
            f"this face turned {max(swings, default=0.0):.0f} degrees at "
            "most about either axis, too little for a nose to show against "
            "the plane of the eyes and mouth, or no more than the "
            "detector's own unsteadiness would have shown",
        )
    # Depth is not how far the nose stood out, which grain alone would
    # answer, but how much of its standing-out rose and fell with the turn.
    # Whatever the detector does steadily -- a landmark it always puts a
    # little wrong, a nose it never quite finds -- is the same in a turned
    # frame as in a frontal one and lands in the intercept, not here.
    leaning, margin, swung = max(tried, key=lambda got: got[0] - got[1])
    depth = float(np.sqrt(max(leaning - margin, 0.0)))
    # To say that a nose was looked for and not found, it has to be the case
    # that it would have been seen -- about **either** axis, since which one
    # the face turned about is exactly what cannot be told. One axis read
    # steadily and the other hardly read at all is not a flat face; it is a
    # face half looked at, and it is answered as such.
    least = float(np.sqrt(max(got[1] for got in tried)))
    if depth == 0.0 and (len(tried) < 2 or least > _NOSE_STANDS):
        return Signal(
            None,
            f"the landmarks here are steady to {steady:.3f} of a face, which "
            f"would hide a nose: the least depth this run could have shown "
            f"is {least:.2f} and a nose is about {_NOSE_STANDS:.1f}",
        )
    return Signal(
        depth / (depth + _ORDINARY_DEPTH),
        # What was answered, and not only how much: the stirring above reads
        # the same five points and answers a different question, and a
        # verdict holding four scores has to be able to tell them apart. The
        # depth is given as it was measured, in sizes of the face, because
        # the score it is bent into is a scale of this file's own choosing
        # and the bare number is what calibration will want.
        f"the nose stood {depth:.2f} of a face out of the plane of the eyes "
        f"and the mouth, read from {said} over {span:.1f} s, a turn of "
        f"{swung:.0f} degrees, landmarks steady to {steady:.3f} of a face",
    )


def _settle(
    faces: Sequence[Face],
    times: Sequence[float],
    *,
    fewest: int,
    apart: str,
    doing: str,
    against: str,
    least_points: int = _FEWEST_POINTS,
) -> _Run | Signal:
    """What both measures need of a run, or the reason there is nothing.

    Every refusal here is about the run and not about the face in it, so both
    measures ask for them in the same order and in the same words, and the
    only difference is what they say they cannot do: a stir from the grain,
    or a plane from a head.
    """
    if len(faces) != len(times):
        raise ValueError(
            f"{len(faces)} faces and {len(times)} timestamps are not one run"
        )
    # Read before anything is refused, so that landmarks the caller has got
    # wrong are answered as the caller's mistake rather than quietly excused
    # by a run that was too short or badly clocked anyway.
    points = _landmarks(faces, least_points) if faces else None
    if len(faces) <= fewest:
        return Signal(
            None, f"a run of {len(faces)} frames is too short to {apart}"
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
    if len(points) <= fewest:
        return Signal(None, f"{said} is too short to {apart}")

    span = float(clock[-1] - clock[0])
    if span < _SHORTEST_RUN:
        return Signal(None, f"{span:.2f} s is too short for a face to {doing}")
    # The median, not the mean: a stream that stalls once leaves one enormous
    # gap, and the mean would call the whole run slow for it.
    step = float(np.median(np.diff(clock)))
    if step > _WIDEST_STEP:
        return Signal(
            None, f"{1 / step:.1f} frames a second is too slow to {apart}"
        )

    centred = points - points.mean(axis=1, keepdims=True)
    # The face's own size, as the landmarks themselves give it rather than as
    # the box does: the box is whole pixels and is redrawn every frame, while
    # these are the points the measure reads from in the first place. Each
    # frame at its own size and not the run's, because a visitor walks up the
    # path: their face is four times as wide at the door as at the gate, and
    # measured against one size for the whole run the near frames would stir
    # four times as far as the far ones for doing the same thing -- which
    # read as landmarks too wild to be grain, and refused an ordinary caller.
    size = np.sqrt((np.abs(centred) ** 2).mean(axis=1))
    if not (size > 0).all():
        return Signal(
            None, f"these landmarks have no size to measure {against} against"
        )
    return _Run(points, clock, said, span, centred, size)


def _wild(jumped: np.ndarray) -> bool:
    """Whether these jumps are too wild for a second moment to mean anything.

    Each jump against what the jumps nearby are worth, in a few blocks over
    the run rather than over the whole of it: a face carried nearer stirs
    further in pixels at the end than at the start without anything being
    wrong, and measured against one middling jump for the whole run that
    ordinary approach reads as wildness and refuses an ordinary caller.
    """
    blocks = np.array_split(jumped, min(_WILD_BLOCKS, len(jumped)))
    middling = np.array([np.median(block) for block in blocks])
    # An empty block has no middling jump, and a median of nothing is not a
    # number, which compares false against every bar: nothing is judged here
    # rather than waved through in silence.
    if not (middling > 0).all():
        return False
    against = np.concatenate(
        [block / middle for block, middle in zip(blocks, middling)]
    )
    return float((against > _WILD_TIMES).mean()) > _WILD_SHARE


def _off_plane(flat: np.ndarray) -> np.ndarray:
    """What no projective view of one plane could account for, per frame.

    The run's own mean shape is taken as the plane and carried to each frame
    by the homography that fits it best; what is left over is returned, one
    row a frame, the five points' two coordinates laid out along it.

    A homography is what a camera does to a plane, whatever the plane's tilt
    and whatever the distance -- which is the whole reason the model is this
    one and not an affine map. A plane at the range a print is held at does
    **not** project affinely: the half nearer the lens grows and the far half
    shrinks, and an affine fit reads what is left over as depth. Measured on
    a print of a face at a door viewer's own focal length: a tilted print
    leaves an affine fit a fifth of a real head's residual at six hundred
    millimetres, a third at two hundred, and two thirds at a hundred. That is
    a false "live" and it is the dangerous direction.

    Five points of a plane carry two numbers that no projective map changes,
    so a plane leaves nothing here at any distance, through any lens that is
    projective, at any tilt. The price is that eight of the ten numbers a
    frame carries are spent on the fit, and the two that are left are all
    there is to read; and that a lens which bends straight lines is not
    projective, so the corner of a strongly distorted field leaves a little.

    Normalised before the fit and unnormalised after, as Hartley's, because a
    homography fitted to raw pixel coordinates is a badly conditioned thing.
    Its own caller has already centred these landmarks and divided them by
    the face's own size, so there is little left here to do -- taking the
    normalisation out changes no answer in the test file -- and it is kept
    for whoever calls this with pixels one day.
    """
    frames, points, _ = flat.shape
    middle = flat.mean(axis=0)
    size = np.sqrt(2) / np.sqrt(
        ((middle - middle.mean(axis=0)) ** 2).sum(axis=1).mean()
    )
    source = (middle - middle.mean(axis=0)) * size
    centre = flat.mean(axis=1, keepdims=True)
    scale = np.sqrt(2) / np.sqrt(
        ((flat - centre) ** 2).sum(axis=2).mean(axis=1)
    )
    target = (flat - centre) * scale[:, None, None]
    rows = np.zeros((frames, 2 * points, 9))
    x, y = source[:, 0], source[:, 1]
    across, down = target[:, :, 0], target[:, :, 1]
    rows[:, 0::2, 0], rows[:, 0::2, 1], rows[:, 0::2, 2] = -x, -y, -1
    rows[:, 0::2, 6] = across * x
    rows[:, 0::2, 7] = across * y
    rows[:, 0::2, 8] = across
    rows[:, 1::2, 3], rows[:, 1::2, 4], rows[:, 1::2, 5] = -x, -y, -1
    rows[:, 1::2, 6] = down * x
    rows[:, 1::2, 7] = down * y
    rows[:, 1::2, 8] = down
    carried = np.linalg.svd(rows)[2][:, -1].reshape(frames, 3, 3)
    homogeneous = np.concatenate([source, np.ones((points, 1))], axis=1)
    got = homogeneous @ carried.transpose(0, 2, 1)
    got = got[:, :, :2] / got[:, :, 2:3]
    got = got / scale[:, None, None] + centre
    return (got - flat).reshape(frames, 2 * points)


def _facing(
    flat: np.ndarray, clock: np.ndarray
) -> tuple[np.ndarray, float]:
    """How squarely the face meets the camera in each frame, and its noise.

    A face turned away narrows by the cosine of the angle along the axis it
    turned about and keeps its other dimension, so the share of the
    landmarks' spread that lies along that axis falls as the face turns and
    is largest when it is square to the camera. It is the one thing in the
    picture that says a turn happened rather than a stir, it is the same for
    a plane and for a head -- which is why it can be asked of both -- and it
    is read here rather than assumed.

    The axis is the face's own: the line between the two eyes, which the
    detector names, averaged over the run. A turn narrows the face along it
    and a nod narrows the face across it, and since the two shares add up to
    one, the caller reads a nod by asking for the other share. Two earlier
    tries at this axis both failed and are worth recording: comparing the
    larger stretch with the smaller breaks on a nod, because a face is nearly
    as tall as it is wide and which of the two is larger changes hands partway
    through; and taking the direction the run's own shape moves along breaks
    on a small turn, because at fifteen degrees the nose's own travel moves
    the shape as much as the foreshortening does and the axis comes back
    pointing at the nose. The eye line is the face's and moves with nothing.

    Smoothed over a stretch of time and not over a count of frames, so that a
    stall does not widen it; and the scatter left over by that smoothing is
    returned beside it, because a motionless face read raw says it turned --
    four degrees at a quarter of a pixel of grain and twenty at ten pixels --
    and without that number there would be no telling the one from the other.
    """
    moment = np.einsum("fpi,fpj->fij", flat, flat) / flat.shape[1]
    eyes = (flat[:, 1] - flat[:, 0]).mean(axis=0)
    length = float(np.hypot(*eyes))
    axis = eyes / length if length > 0 else np.array([1.0, 0.0])
    share = np.einsum("i,fij,j->f", axis, moment, axis)
    # By where each window begins and ends, and not by comparing every frame
    # with every other: the clock runs forwards by the time this is reached,
    # so each window is a stretch of it. Written as a square of frames
    # against frames -- which is what it was -- a run of nine thousand
    # frames, five minutes of a stream that nobody stopped, asked for 1.3
    # gigabytes and would have taken the box down with it; this way it is a
    # megabyte, the answer is the same to the last digit, and the cost rises
    # with the length of the run rather than with its square.
    first = np.searchsorted(clock, clock - _SMOOTHING / 2, side="left")
    last = np.searchsorted(clock, clock + _SMOOTHING / 2, side="right")
    running = np.concatenate([[0.0], np.cumsum(share)])
    held = (last - first).astype(np.float64)
    smooth = (running[last] - running[first]) / held
    shaky = float(np.std(share - smooth)) / np.sqrt(held.mean())
    return smooth, shaky


def _conspiring(spread: np.ndarray, clock: np.ndarray) -> float:
    """How much of the run can lean the answer one way at once.

    The grain is taken to be free to be whatever it likes inside a block of
    time and to have forgotten itself between blocks, so the weights of a
    block are added up before they are squared and the blocks after. A block
    is a stretch of seconds and not a count of frames: a camera's own
    denoising lasts as long as it lasts whether the stream is running at
    thirty frames a second or has stalled to five.

    Which block each frame falls in is what is worked out, and not where each
    block's edge falls. Counting the edges of a run that holds one enormous
    gap -- this integration's ffmpeg regenerates timestamps across a
    reconnect -- would ask for a boundary every fifth of a second from one
    side of that gap to the other, which for a clock that jumps by a day is
    four hundred thousand numbers and for one carrying a wall clock among
    stream times is nine thousand million. This way it is one number a frame
    whatever the gap. **Nothing reaches it with such a clock today**: a run
    spanning a day is one smoothing window per frame, so the turn cannot
    stand clear of the detector's own unsteadiness and the run is refused
    above. That was measured, not assumed, and it is why no test here can
    tell the two ways of counting apart.
    """
    which = np.floor((clock - clock[0]) / _BLOCK)
    blocks = np.split(spread, np.flatnonzero(np.diff(which)) + 1)
    return float(np.sqrt(sum(float(block.sum()) ** 2 for block in blocks)))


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


def _landmarks(
    faces: Sequence[Face], least: int = _FEWEST_POINTS
) -> np.ndarray:
    """The landmarks of the run, a row of complex points per frame.

    A point of the frame as one complex number, because a similarity -- a
    turn, a size and a place, which is every way a rigid face can differ from
    one frame to the next -- is one complex multiplication and one complex
    addition, and the fit below is then a single division.
    """
    first = np.asarray(faces[0].landmarks)
    if first.ndim != 2 or first.shape[1] != 2 or len(first) < least:
        raise ValueError(
            f"a face's landmarks must be {least} points of two or "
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
