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

So the face is not read alone. The same reading is taken from what lies
**outside** the detector's box -- the wall, the doorframe, a shoulder -- and
set against it. Light falls on both; a hand carries both; blood reaches only
the face.

Outside and not inside, which cost this measure four rounds to learn. A
detector's box is tight to the face, so the ring inside it is forehead,
temples, jaw and chin, which carry the very blood being looked for: a tenth
as much blood in that ring took a living face from 0.84 to 0.07, and an
ordinary head filling seven tenths of its own box read 0.03. Not a refusal
but a confident "no pulse" on a living visitor, which is the worst answer
this can give, and a door viewer sees such visitors all day. Where there is
no outside -- a face that fills the frame -- the run is refused rather than
read from the visitor's own cheek.

A surround only witnesses while there is something on it to witness with.
Blown out by the sky behind a visitor, crushed to black, blank, or of one
material under an uneven light, it has nothing but grain in it, the
comparison takes off nothing, and the measure quietly goes back to reading
the face alone, which is where a screen scores 0.99. So it is asked first
whether it can see: *neighbouring* pixels must stand further apart **in
colour** than one pixel stands from itself a frame later, and they must not
have stopped at an end of the scale. In colour, because grey concrete or a
beige wall has shade in abundance and no colour at all, and slid under the
camera it moves all three channels by the same share, which the projection
cancels exactly -- measured in brightness such a wall passed for a witness
while reporting nothing. Neighbouring, because two flat tones are spread
from here to there and show nothing. And asked of each side separately, so
one colourful side cannot answer for three blank ones. A surround that
cannot see is not a low score, it is no reading at all.

What comes back is the weaker of two readings, from 0.0 to 1.0: how much
further the face's trace leans into the band a heart beats in than its
surroundings' does, and how much more of that band it carries than they do.
The first alone let a panel through whose surroundings flickered out of the
band besides -- the flicker watered down their lean and left their power
where it was -- and the second alone let a print through under a light that
fell off across it, where the surroundings saw the same thing faintly rather
than not at all. Noise alone has no rate and so favours no band: it scores
around zero, and so does a face whose colour swings at a rate no heart beats
at.

One thing more is asked of what is inside the box, now that the reference no
longer comes from there. The corners of a box drawn round a head are the
doorway showing past it: they carry no blood and nothing else either. When
they carry what the middle carries while the band outside the box carries
nothing, then whatever is in front of the camera ends exactly where the
detector drew its line -- a print cut square and waved, a panel whose bezel
falls on that edge -- and the run is refused. So is a living head that
overfills its own box, which produces the same picture and used to come back
as 0.05, a number that reads as a face with no pulse in it. And where the
corners themselves cannot be read -- pinned at an end of the scale by a
corridor lit hard from one end -- that is said rather than passed over: a
guard that quietly stops guarding hands back a number that looks measured,
which is how a square sheet held in that backlight scored 0.98.

What none of this can catch is a face cut to the shape of a head and waved
on its own: it fills the box as a head does, leaves the corners to the
doorway as a head does, and swings in colour at a heart's rate. Its numbers
are a living face's numbers and nothing read from colour will part them --
micro-motion and parallax are what the design has for it. Nor can a print
slid against a wall with too little colour in it to show the slide be
caught, which is why the surround is asked how much colour it has before it
is believed at all.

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

# How far the reference's colour must stand above the grain of the sensor
# for it to be worth anything. A surround with no colour on it measures
# exactly one -- neighbouring pixels differ in colour by what one pixel
# differs from itself a frame later, which is grain either way -- and there
# the comparison below takes off nothing at all.
#
# Colour and not brightness, which is the whole of the point: one material
# under an uneven light -- grey concrete, a beige wall, a wooden door, a
# hand -- has brightness detail in abundance and no colour detail, and slid
# under the camera it moves all three channels by the same share, which the
# projection cancels exactly. Measured in brightness such a surround passed
# for a witness at six to eight times the grain while reporting nothing, and
# a colour print wobbling in front of it scored up to 0.98.
#
# Where the bar goes was measured by thinning the colour of the surround a
# print is laid against while that surround slides with the print, over four
# slides, three sheets and three lights: with the surround's colour at the
# print's own strength -- five times the grain and more -- the worst of them
# scored 0.16; at half of it, where this reads three to four, they reach
# 0.97. Five is where the protection begins.
#
# **The cost is heavy and whoever calibrates must weigh it.** Five times the
# grain in *colour* is a doorway of brick, paint and coats, not one of grey
# render under a porch light, and a surround that cannot show colour is
# refused rather than guessed at. If a real door mostly sits below this,
# then the pulse mostly will not vote there, and the design's own words
# apply: that comes back to the owner as a question, not as a silent
# downgrade.
_LEAST_WITNESS = 5.0

# How near an end of its scale a pixel may come and still be read. A sensor
# answers less and less as it nears either end, and at the end itself not at
# all: the light may change and the pixel will not move. Five counts of
# either end, which is a reviewer's suggestion rather than a measurement of
# this sensor; what is measured is what it is for, just below.
_DEAD = 5

# How much of each patch has to stay off both ends of the scale, in every
# frame of the run, for the run to be read at all. It is a floor on how much
# of the face is really being read and not a line where safety turns:
# measured under a light that burns a face out by degrees, the reading
# survived on an eighth of the middle, and the worst a wobbling print managed
# anywhere in that sweep -- 0.49 -- it managed with three quarters of its
# pixels answering. Half is where a patch stops being the face and starts
# being a corner of it.
_LEAST_STABLE = 0.5

# How far the face must stand ahead of the corners of its own box before
# what is in front of the camera counts as a face rather than an object that
# ends where the box does -- and, the same number read the other way, how
# far it must stand ahead of the band outside the box before the question
# arises at all.
#
# Measured as the two are set against each other: an ordinary living face
# stands 0.93 ahead of its corners, a head in a hood 0.93 still and 0.81
# swaying a fifth of a pixel, every head from four tenths of its box to all
# of it 0.94 or better -- while a rectangle of a face flickering to the
# box's edge stands at -0.02, a panel whose bezel falls on that edge at
# 0.00, and a living head overfilling its own box at 0.12. Half sits between
# the two groups with room on both sides.
_SAME_OBJECT = 0.5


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

    skin, corner, around, witness, steady, corners_read = _patches(
        frames, faces
    )
    # The face is set against what lies outside its box, and some faces leave
    # nothing outside: one that fills the frame, one pressed against the edge
    # of it, one whose box is most of the picture. Reaching back inside the
    # box for a reference is what this measure used to do, and the ring in
    # there is forehead and jaw, which carry the very blood being looked for.
    if not len(skin):
        return Signal(
            None,
            "the face's box leaves too little of the frame beside it to "
            "read a reference from",
        )
    # Too much of the face, or of its rim, is sitting at an end of the scale
    # to be read: burnt out by the sky behind a visitor, or lost in the dark
    # of a doorway. What holds is read with the pixels that held, and below
    # this much of them there is too little left to read.
    if steady < _LEAST_STABLE:
        return Signal(
            None,
            f"{steady:.0%} of the face and its rim stayed off the ends of "
            "the scale: too little to read",
        )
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
    # Neither level can be nothing: every pixel either of them was read from
    # stands clear of both ends of the scale, which is what the refusal above
    # is for. A face lost in the dark is refused there, not divided by here.
    levels, rim_levels = skin.mean(axis=0), around.mean(axis=0)

    trace, weight = _project(skin / levels, clock)
    spectrum = _periodogram(trace, clock, rates)
    face = _band_share(spectrum, inside)
    # The same reading taken from the rim of the box, which is hair, ears and
    # whatever stands behind the head. Light reaches both; blood reaches only
    # the face. Anything shared -- a panel's refresh folded down into the
    # band by the frame rate, a printed sheet wobbling under the camera --
    # moves both readings together and is taken off here, where no bar has to
    # be invented for it.
    #
    # Read with the face's own weight and not one tuned to itself: the weight
    # cancels whatever dominates the trace it is tuned on, so a rim left to
    # tune its own would sometimes cancel the very disturbance it is there to
    # report. A print wobbling by a pixel under a light that fell off across
    # it scored 0.74 that way and scores 0.00 read with the face's weight,
    # which is what a reference is for: the same instrument, pointed aside.
    rim_trace, _ = _project(around / rim_levels, clock, weight)
    beside = _periodogram(rim_trace, clock, rates)
    rim = _band_share(beside, inside)
    # Two questions, and the answer is the weaker of them. Does the face lean
    # into the band further than its surroundings do, and does it carry more
    # of the band than they do? The first alone let a panel through whose
    # surroundings carried the same rhythm and a flicker besides: the flicker
    # fell outside the band and watered down the surroundings' lean while
    # leaving their power where it was, and the panel scored 0.52. The second
    # alone let a print through under a light that fell off across it, where
    # the surroundings saw the same thing faintly rather than not at all.
    # Neither can be dropped, so the lower of them is taken.
    power = spectrum[inside].mean()
    rim_power = beside[inside].mean()
    together = power + rim_power
    ahead = (power - rim_power) / together if together > 0 else 0.0

    # The corners of the box, which on a face are the doorway showing past a
    # head and on an object are the object. When they carry what the middle
    # carries and the band outside the box carries nothing, what is in front
    # of the camera ends exactly where the detector drew its line, which a
    # head does not do: a rectangle of a face flickering to the box's edge, a
    # panel whose bezel falls on it, or -- just as honestly -- a living head
    # that overfills its own box, which cannot be told from either. There is
    # no reading to be had there, and a low score would be read as a face
    # with no pulse in it.
    # Only where the face claims something. Where it leans into no band at
    # all -- a flicker too fast to see, a swell too slow, plain grain -- the
    # answer is already nothing found, and the corners of the box would then
    # be a nothing set against a nothing.
    if face > 0 and ahead >= _SAME_OBJECT:
        # And only where the corners can be read at all. Pinned at an end of
        # the scale -- a corridor lit hard from one end, a sheet held in that
        # backlight -- they answer nothing, and a guard that quietly stops
        # guarding hands back a number that looks measured. It says so
        # instead, in the same words and against the same bar as the face
        # and its surroundings are held to.
        if corners_read < _LEAST_STABLE:
            return Signal(
                None,
                f"{corners_read:.0%} of the corners of the face's box stayed "
                "off the ends of the scale: too little to tell a face from "
                "a thing that ends where the box does",
            )
        edged, _ = _project(corner / corner.mean(axis=0), clock, weight)
        at_the_edge = _periodogram(edged, clock, rates)[inside].mean()
        both = power + at_the_edge
        over_the_edge = (power - at_the_edge) / both if both > 0 else 0.0
        # Set against each other the same way everything else here is, so
        # that a face carrying nothing at all -- a flicker too fast to see, a
        # swell too slow, plain grain -- does not divide a nothing by a
        # nothing. The outside's own silence is the second half: where it
        # hears what the face hears there is no question to answer, and the
        # comparison above answers it.
        if over_the_edge < _SAME_OBJECT:
            return Signal(
                None,
                "what moves on this face stops at the edge of its box, so "
                "it is an object's edge or a head larger than the box",
            )
    return Signal(
        max(0.0, min(face - rim, ahead)),
        f"read from {len(frames)} frames over {span:.1f} s",
    )


def _patches(
    frames: Sequence[np.ndarray], faces: Sequence[Face]
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, float, float, float
]:
    """A sample per frame from the face's middle, from the corners of its
    box and from outside the box, how much of a witness that outside is, and
    how much of either patch could be read.

    Whole patches averaged into three numbers each, because the colour a beat
    moves is smaller than the noise of a single pixel. The rim is the rest of
    the box around that middle, and it is read for the same things so that
    what is in both can be told from what is only in the face.

    **One set of pixels is used for the whole run.** A pixel near either end
    of the scale has stopped answering -- the light may change and it will
    hardly move -- and those are left out; but chosen frame by frame, which
    pixels those are moves with the brightness, and a patch whose membership
    follows the light is not a measure of the light, it is a lever on it. A
    still print whose face swung by half a percent read 0.09 that way, and at
    one and a half times the brightness, where the swing moved pixels in and
    out of the set, 0.59. The frames are therefore cropped to one shape about
    each face's box, the pixels that stay off both ends in every one of them
    are found once, and that same set is averaged throughout.

    The witness is the rim's local detail against the sensor's grain: how far
    neighbouring pixels stand from each other, against how far one pixel
    stands from itself a frame later. Both are differences of two readings,
    so a rim with nothing on it gives exactly one, and anything drawn on it
    gives more. Local on purpose: a mount of two flat tones stands enormously
    far apart taken as a whole and cannot show a thing, having one edge in it
    and nothing else -- a screen read 0.92 against such a rim. It is asked of
    each side of the face separately and the third best is taken, so that one
    detailed side cannot vouch for three blank ones, while a doorway with one
    plain wall in it is still read.
    """
    places = []
    for frame, face in zip(frames, faces):
        check_frame(frame)
        places.append(_bounds(frame, face.box))
    rows = min(wide[1] - wide[0] for wide, _, _ in places)
    cols = min(wide[3] - wide[2] for wide, _, _ in places)
    is_face = _rect(places, 2, rows, cols)
    in_box = _rect(places, 1, rows, cols)
    outside = ~in_box
    corners = in_box & ~_oval(in_box)
    # The reference must be at least as big as the face it answers for.
    # Where there is not that much outside the box -- a face that fills the
    # frame, or one pressed against the edge of it -- there is no reading to
    # be had, and reaching back inside the box for one is what this measure
    # used to do wrong.
    if outside.sum() < is_face.sum():
        return (
            np.zeros((0, 3)),
            np.zeros((0, 3)),
            np.zeros((0, 3)),
            0.0,
            0.0,
            0.0,
        )
    # Pixels off both ends of the scale in every frame of the run, and only
    # those: the set itself must not move while the light does.
    stable = np.ones((rows, cols), dtype=bool)
    for frame, (wide, _, _) in zip(frames, places):
        crop = frame[wide[0] : wide[0] + rows, wide[2] : wide[2] + cols]
        stable &= ((crop > _DEAD) & (crop < 255 - _DEAD)).all(axis=2)
    held, beside = stable & is_face, stable & outside
    edges = stable & corners
    steady = min(held.sum() / is_face.sum(), beside.sum() / outside.sum())
    corners_read = edges.sum() / corners.sum() if corners.any() else 0.0
    if not (held.any() and beside.any()):
        return (
            np.zeros((len(frames), 3)),
            np.zeros((0, 3)),
            np.zeros((len(frames), 3)),
            0.0,
            0.0,
            0.0,
        )

    skin = np.empty((len(frames), 3), dtype=np.float64)
    corner = np.empty((len(frames), 3), dtype=np.float64) if edges.any() \
        else np.zeros((0, 3))
    around = np.empty((len(frames), 3), dtype=np.float64)
    sides = np.empty((len(frames), 4), dtype=np.float64)
    grain: list[float] = []
    before: np.ndarray | None = None
    for at, (frame, (wide, _, _)) in enumerate(zip(frames, places)):
        crop = frame[wide[0] : wide[0] + rows, wide[2] : wide[2] + cols]
        skin[at] = crop[held].mean(axis=0)
        if len(corner):
            corner[at] = crop[edges].mean(axis=0)
        around[at] = crop[beside].mean(axis=0)
        sides[at] = _sides(crop, beside, is_face, around[at])
        # Each frame set against its own level before anything is compared,
        # so that a light flickering on the whole of the reference -- which
        # moves every pixel of it by its own share of the light -- is not
        # counted as grain, and so that what is left is colour rather than
        # brightness.
        now = crop[beside] / around[at]
        if before is not None:
            grain.append(_colourful(now - before))
        before = now
    return (
        skin,
        corner,
        around,
        _witness(sides, grain),
        float(steady),
        float(corners_read),
    )


def _oval(in_box: np.ndarray) -> np.ndarray:
    """The oval drawn inside a box, which is about where a head sits in one.

    What the box holds and the oval does not is its corners: on a head those
    are the doorway showing past it, and on anything with corners of its own
    they are that thing.
    """
    rows = np.flatnonzero(in_box.any(axis=1))
    cols = np.flatnonzero(in_box.any(axis=0))
    down, across = np.indices(in_box.shape)
    middle_row = (rows[0] + rows[-1]) / 2
    middle_col = (cols[0] + cols[-1]) / 2
    half_row = (rows[-1] - rows[0] + 1) / 2
    half_col = (cols[-1] - cols[0] + 1) / 2
    return (
        ((down - middle_row) / half_row) ** 2
        + ((across - middle_col) / half_col) ** 2
    ) <= 1.0


def _rect(
    places: Sequence[tuple[tuple[int, ...], ...]],
    which: int,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Which of a ``rows`` by ``cols`` crop holds one of the rectangles.

    One rectangle for the whole run, from the middle of the ones the detector
    drew: they shift by a pixel or two from frame to frame, and a patch that
    shifted with them would read that shift as a change of colour.
    """
    marked = np.zeros((rows, cols), dtype=bool)
    edges = [
        int(np.median([
            place[which][side] - place[0][2 * (side // 2)]
            for place in places
        ]))
        for side in range(4)
    ]
    top, bottom = min(max(edges[0], 0), rows), min(max(edges[1], 0), rows)
    left, right = min(max(edges[2], 0), cols), min(max(edges[3], 0), cols)
    marked[top:bottom, left:right] = True
    return marked


def _sides(
    crop: np.ndarray,
    beside: np.ndarray,
    is_face: np.ndarray,
    level: np.ndarray,
) -> np.ndarray:
    """The colour the reference carries on each side of the face."""
    rows = np.flatnonzero(is_face.any(axis=1))
    cols = np.flatnonzero(is_face.any(axis=0))
    bands = (
        (slice(0, rows[0]), slice(None)),
        (slice(rows[-1] + 1, None), slice(None)),
        (slice(None), slice(0, cols[0])),
        (slice(None), slice(cols[-1] + 1, None)),
    )
    return np.array(
        [_detail(crop[band], beside[band], level) for band in bands]
    )


def _detail(
    patch: np.ndarray, usable: np.ndarray, level: np.ndarray
) -> float:
    """How far neighbouring usable pixels of ``patch`` stand apart in colour.

    In colour and not in brightness, because colour is the whole of what the
    measure reads: one material under an uneven light -- grey concrete, a
    beige wall, a wooden door, a hand -- has as much brightness detail as you
    like and no colour detail at all, and slid under the camera it moves all
    three channels by the same share, which the projection cancels exactly.
    Measured in brightness, such a surround passed for a witness at six to
    eight times the grain while reporting nothing, and a colour print
    wobbling in front of it scored up to 0.98.

    A difference of two readings, as the grain it is set against is, so that
    a patch with no colour on it gives the same number as its own grain.
    """
    apart = []
    for axis in (0, 1):
        both = np.logical_and(
            np.take(usable, range(1, usable.shape[axis]), axis=axis),
            np.take(usable, range(usable.shape[axis] - 1), axis=axis),
        )
        if both.any():
            steps = np.diff(patch.astype(np.float64) / level, axis=axis)
            apart.append(steps[both])
    if not apart:
        return 0.0
    return _colourful(np.concatenate(apart))


def _colourful(apart: np.ndarray) -> float:
    """The middling colour of a stack of differences, in parts of a level.

    How far a difference's three channels stand from their own mean: nothing
    at all when a difference is the same share of every channel, which is
    what a change of light on one material is, and something whenever the
    three moved apart, which is what the measure lives on.
    """
    if not len(apart):
        return 0.0
    away = np.abs(apart - apart.mean(axis=-1, keepdims=True)).mean(axis=-1)
    return float(np.median(away))


def _witness(sides: np.ndarray, grain: list[float]) -> float:
    """How far the reference's colour stands above the grain of the sensor.

    One for a reference with no colour on it, since then neighbouring pixels
    differ in colour by what one pixel differs from itself a moment later,
    which is grain either way. More for a reference with any colour in it.
    The third best of the four sides, so that one colourful side cannot
    answer for the rest.
    """
    standing = np.median(sides, axis=0)
    standing = np.sort(standing[standing > 0])[::-1]
    if len(standing) < 3 or not grain:
        return 0.0
    shaking = float(np.median(grain))
    # A rim that does not change by so much as a count from frame to frame is
    # no witness either, whatever is drawn on it: its pixels have stopped at
    # an end of the scale, or the picture has no grain in it at all, which no
    # sensor sends. Both are a refusal rather than a division by nothing.
    return float(standing[2] / shaking) if shaking > 0 else 0.0


def _bounds(
    frame: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Three rectangles about ``box``, each cut down to ``frame``.

    The widest, the box itself, and the face's own middle, each as ``(first
    row, last row, first column, last column)``, the last of each pair one
    past the end, as a slice takes them.

    The middle is the middle half of the box in each direction, a quarter of
    its area: cheeks and nose, the part surest to be skin and not hair. The
    widest is the box grown by a quarter of itself on every side, and what
    lies between it and the box is what the face is set against -- the wall,
    the doorframe, the shoulders.

    **Outside the box and not inside it.** A detector's box is tight to the
    face, so the ring inside it is forehead, temples, jaw and chin, which
    carry the very blood this measure is looking for: a reference taken there
    subtracted the pulse from itself. A tenth as much blood in that ring took
    a living face from 0.84 to 0.07, and an ordinary head filling seven
    tenths of its own box read 0.03 -- not a refusal but a confident "no
    pulse" on a living visitor, which is the worst answer this can give.

    Every edge is held inside the frame, the far ones as well as the near:
    an edge still negative when it is used as a slice counts back from the
    other side of the frame, and a box wholly off to the left would be read
    as the whole room instead of refused.
    """
    x, y, width, height = box
    if not (width > 0 and height > 0):
        raise ValueError(f"the face's box must have a size, not be {box}")
    rows, cols = frame.shape[:2]
    out_x, out_y = max(1, width // 4), max(1, height // 4)
    widest = (
        *_within(y - out_y, y + height + out_y, rows),
        *_within(x - out_x, x + width + out_x, cols),
    )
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
    return widest, whole, middle


def _within(first: int, last: int, end: int) -> tuple[int, int]:
    """``first`` and ``last`` brought inside ``0`` to ``end``, in order."""
    return min(max(first, 0), end), min(max(last, 0), end)


def _project(
    normalised: np.ndarray, clock: np.ndarray, weight: float | None = None
) -> tuple[np.ndarray, float]:
    """One trace from a run of normalised blue, green, red samples, and the
    weight it was made with.

    The POS projection, on the channels in the order the stream sends them.
    A ``weight`` given is used instead of the one this run would tune for
    itself, which is how the rim is read with the face's.
    """
    blue, green, red = (
        _detrend(normalised[:, channel], clock) for channel in range(3)
    )
    # The two directions POS projects on. Light falling on skin moves the
    # three channels together, and neither of these two carries that: what
    # survives them is the part of the colour that moved apart.
    apart = green - blue
    across = green + blue - 2 * red
    if weight is None:
        spread = float(across.std())
        # The weight POS tunes so that what the two still share cancels
        # between them. With nothing to weigh there is nothing to cancel.
        weight = float(apart.std()) / spread if spread > 0 else 0.0
    return apart + weight * across, weight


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
