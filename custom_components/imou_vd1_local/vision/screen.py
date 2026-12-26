"""The moire a panel leaves in a face, and nothing else does.

A screen is a grid of lit cells. Photographed by another grid -- the sensor's
-- the two beat against each other, and the picture carries a regular ripple
at the difference between their pitches. Skin has nothing like it. Stubble,
pores, the edge of an eyelash and the weave of a collar are all fine detail
and none of them is *regular*: they spread their energy smoothly across the
spectrum and put a peak nowhere in particular. A panel puts one peak
somewhere particular, and that peak is what is read here.

**It is evidence of a screen when it is found and no evidence of a face when
it is not,** and the asymmetry is the whole of how this measure should be
weighed. The beat depends on the panel's pitch against the sensor's, so it
moves with the distance and the angle the phone is held at, and at some
geometries there is no beat at all: a pitch too fine for the lens to resolve
leaves nothing, and one that falls on a whole number of sensor cells leaves
nothing. A screen can therefore be missed. It is never invented.

**Whether any of this survives the trip was measured and not assumed.** The
frames reach this layer having been through the camera's own encoder and
whatever the integration does to them after, and both of those destroy
exactly the high frequencies a moire lives in. The measurement was made on
one of the owner's own full-size frames, 2880x1620, with a beat laid over the
corridor's wall and the whole frame put through the real ffmpeg: libx264 at
CRF 23, which is what this integration's own pipelines transcode with, and
libx265 at CRF 28, and the MJPEG still a snapshot grab produces.

* A beat at seven percent of the picture's level -- an ordinary one between a
  phone's pixels and a sensor's -- came back at 1500 to 160000 times the
  middling power of its own band, on crops of 224 and 144 pixels, through
  every one of those three and at every beat from 0.18 to 0.44 cycles a
  pixel. It scores 0.93 to 1.00 against 0.12 to 0.15 for the same wall with
  no panel in front of it. **It survives comfortably.**
* A beat at two and a half percent survives the video encoders -- 0.55 to
  0.97 -- and **does not survive the MJPEG still**, where it reads 0.12 to
  0.31, which is what a bare wall reads. If the frames this layer is fed ever
  come from a still grab rather than from the video, a faint panel is lost.
* A beat at one percent survives nothing: 0.12 to 0.37 through all three.

A crop under 128 pixels is refused before any of this, which is a face about
180 across, so a visitor at the end of the path holding up a phone is not
caught by this at all. That is a stated limit rather than a hidden one.

**The encoder leaves a grid of its own, and it had to be told from a panel's.**
H.264, H.265 and JPEG all cut the picture into blocks of eight and quantise
each block's cosine coefficients, and the harder they are pressed the more
the block edges show -- a regular pattern, at every eighth and sixteenth of a
cycle per pixel, exactly where a moire would be. Those lines of the spectrum
are left out of the reading. A panel whose beat happens to fall on one of
them, squarely along one of the two axes, cannot be told from blocking, and
that is the price.

**And this camera's own still encoder is harsher than any of that.** Its
quantisation tables, read out of the owner's own snapshots rather than
guessed, average 33 and reach 83 in the corner where the finest detail
lives. Put a plate of two counts of sensor grain through them and the
difference between neighbouring pixels falls from 2.85 counts to 0.25: the
grain is gone outright, which is why a crop that carries nothing but grain
has to be refused rather than read. A panel's beat laid on the owner's own
wall and put back through those same tables survives at seven percent --
0.96 to 0.98, against 0.12 for the wall with nothing in front of it -- and
**does not survive at two and a half percent**, where it reads 0.13 to 0.32.
The same faint beat through libx264 at CRF 23, which is what this
integration's own pipelines transcode with, reads 0.68 to 0.97. So where
these frames are taken from decides what this measure can catch: from the
video, a faint panel; from a snapshot, only an ordinary one.

**The reading is taken inside the face.** A television in the hall behind the
visitor is not the visitor, and read over the whole frame it scores as high
as a phone held up to the lens, which would make a spoof of every living
person standing in front of a television.

**And the measure reports whether it could have measured at all**, which it
does twice over, because there are two ways a crop can fail to carry the
reading and one of them was only found on real frames. A face out of focus,
or one a starved encoder has smoothed into porridge, carries nothing at the
frequencies a panel would show in: that is caught by the *share* of the
crop's power that lies in the band. A crop of a dark corridor carries plenty
at those frequencies and all of it is the sensor's: that is caught by how
much there is of it *in counts*. A measured face says both, in the same words
as the score.

**The second of those came from the owner's own camera and contradicts what
the fixtures said.** Read without it, ninety-one crops of this device's own
night frame -- a dark corridor, nothing in front of the lens -- come back as
a panel at 0.65 in the middle and 0.79 at worst. What they carry is this
sensor's row pattern, a ripple every two and a third pixels a few lines off
the axis, and at a third of a count of scene texture there is nothing to
drown it. The share-of-power guard reads **1.0** on such a crop, which is the
most confident "I can see" it has, because grain has the whitest spectrum
there is. Only the reading in counts tells the two apart: 0.29 to 0.63 counts
at night, 0.82 at the tenth percentile under the corridor's own light.

**Any regular thing reads as a panel, not only a panel.** On the owner's lit
frame the tiled floor reads 0.94 and the date the camera burns into its own
corner reads 0.73. Both are real patterns and the measure is right about
them; what keeps them from making a spoof of every visitor is that the
reading is taken inside the face and nowhere else. A visitor in a finely
checked scarf, or a face box sitting half on a radiator grille, is the shape
of the mistake that remains.

Nothing here is calibration. Where the bar between a face and a panel lies is
a number for a real door to settle, and it lives with the other bars.

----

**The same panel also beats in time, and that is the second measure here.
It is measured, it is tested, and it is deliberately wired into nothing.**

A panel refreshes at 60 or 120 Hz. Sampled at the eight or nine distinct
pictures a second this camera really sends -- it delivers 12.6 and 37 per
cent of them are the one before, repeated -- whatever the refresh and the
sampling fold down to is left as a slow swing of brightness, a few per cent
of the level, at some rate under half the frame rate. **And it is on the
face only**, because the wall behind the visitor is not lit by the panel. So
the face is set against the corridor around it, exactly as ``pulse`` sets it
against its rim, and the rates are read with ``pulse``'s own Lomb-Scargle
periodogram at the instants the frames were really taken. Two measures that
disagreed about how a rate is read would be worse than one.

**And that is also why it cannot accuse anybody. A heart does the same
thing.** Blood swings the colour of the skin, a count or two, at a rate
between 0.7 and 4 Hz, on the face and not on the wall behind it -- which is,
word for word, what this measure looks for. Measured on the ``verdict``
module's own living-face run, where ``pulse`` reads 0.743: **this reads
0.999.** Taking the heart's band out of the rates searched does not rescue
it -- the same run then reads **0.976**, at 0.20 Hz, because a line that
loud leaks past the band's edge on an uneven clock. And on the owner's own
still corridor a face-only swing of half a per cent, which is the size of a
real pulse in brightness, reads 0.338 to 0.65 -- over any bar that would
catch a panel. **The rim comparison cannot part them, because what it
separates is "on the face" from "on the room", and a heart and a panel are
both on the face.**

So ``beat`` is not in ``verdict.MEASURES``, there is no bar for it in
``const.PROVISIONAL_FACE_BARS``, and nothing calls it. It is kept, with its
tests, because the measurements below are worth more written down than
discarded, and because the test that pins the collision is what should stop
the next person wiring it in.

**What it does separate, measured on the owner's own frames.** The bench is
125 two-second windows of a real still corridor -- ninety-two distinct
pictures at about nine and a half a second, the camera's own encoder and the
sensor's own grain, nothing moving -- at five box positions. **Every panel
number is a simulation**, a sinusoid laid on the real frames afterwards: no
screen has ever been held up to this door while it recorded. Every corridor
number is this camera's own.

* **Nothing in front of the lens: 0.246 at worst**, 0.077 in the middle,
  with 79 of the 125 windows readable and the rest refused.
* **The same frames darkened to this camera's measured night level** -- 22.6
  of 255, which is what the corridor reads with its light off -- and given
  up to five times the grain: **0.257 at worst.** Night does not fire this
  one. The sensor's row pattern that makes ``moire`` read 0.65 on such a
  frame is a regularity in space; grain is not a regularity in time, so it
  favours no rate and leaves no beat. There is therefore no daylight gate
  here, which is just as well: ``conditions.light_of`` calls this camera's
  unlit corridor *daylight*, so such a gate would not have held anyway.
  (The darkening is a simulation; the level it was darkened to, and the fact
  that the light reads as daylight, are measurements of four real frames --
  the only dark ones in this project's material, 0.3 s of them, which is far
  too short to read a beat from.)
* **A lamp swinging the whole corridor, at 1, 5 and 10 per cent: 0.192 at
  worst**, 0.000 in the middle. The rim comparison does what it is for, and
  a PWM-dimmed corridor lamp is not accused.
* **A real arrival at this door** -- a living visitor walking up, 18
  readable windows of the owner's own recording -- **0.173 at worst.**
* **A simulated panel swinging the face alone, 0.5 to 10 per cent deep, at
  3.1 Hz: 0.564 at the tenth percentile**, 0.657 in the middle.

So against an empty corridor, against the night and against a flickering
lamp it separates, by about two and a half times. Against a heart it does
not separate at all.

**Four more limits, written down so nobody has to find them twice.**

* **It needs two seconds, and the reason is the number of rates.** A run
  carries about half as many rates as frames and this takes the loudest of
  them. At six rates a simulated panel's tenth percentile is 0.351 against
  an empty corridor's worst 0.225; at eight, 0.208 against 0.224 -- not
  separable at all; at twelve, 0.564 against 0.246. Twelve rates is nineteen
  frames, about two seconds here. Shorter runs are refused.
* **The corridor is read from a whole box-width out, not a quarter.** A panel
  showing a face is bigger than the face: at the pulse's quarter-box rim a
  simulated panel one and a half times the face's box covers the rim
  entirely, swings it with the face, and reads 0.000. Out at a whole
  box-width the same panel reads 0.657 and one twice the box 0.443. Past
  about twice the box it is missed, and that is the safe direction -- what
  is lost is a screen, never a face.
* **Where the panel's beat lands decides what it is worth.** The rates are
  whole multiples of one over the run, and a beat between two of them is
  half lost: the same five per cent panel reads 0.889 in the middle at
  4.7 Hz, 0.343 at 4.3 Hz and 0.133 at 5.5 Hz. A real panel's fold-down rate
  is whatever it happens to be.
* **It needs a subject that is still, and a visitor walking up is not.** On
  that real arrival, 19 of 37 windows were refused outright -- her face
  blows out under the corridor's timed light, or her rim is too unsettled to
  witness -- and on the rest a simulated five per cent panel swing laid on
  her face is *invisible*: her own brightness swings 2.7 to 48 per cent of
  its level over two seconds as she walks through that light.

**What would have to change for this to be usable.** Something that tells a
grey swing from a coloured one. A panel dims all three channels by the same
share; blood takes green more than red, which is the premise ``pulse``'s
projection is built on, read the other way round. That is not done here and
it is not measured here, so it is a suggestion and not a result.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .detect import Face
from .pulse import (
    _DEAD,
    _LEAST_STABLE,
    _detrend,
    _periodogram,
    _rect,
    _within,
)
from .signal import Signal
from .wrapper import check_frame

# The band that is read, in cycles per pixel: from a ripple every seven
# pixels to one every two, which is as fine as a sampled picture can carry.
# Below the band a beat is as slow as the shading of a face and cannot be
# told from it; above it there is nothing, since the lens and the encoder
# between them have taken everything that fast away. Both measured on the
# fixtures and through the real encoder: a beat at 0.12 cycles a pixel reads
# as a face, one at 0.44 reads as a panel.
_SLOWEST, _FASTEST = 0.15, 0.47

# How much of the face's box is read: the middle of it, squared off. The box
# is drawn round the face and its corners are whatever was behind the head,
# so a crop of the whole box would be part wall -- and the wall is where a
# television in the hall is.
_INSET = 0.70

# The fewest pixels a side the crop may be, which is about a face a hundred
# and eighty pixels across. Measured through the real encoder, not guessed:
# on a crop of 160 a face with no panel in front of it reads 0.19 and a
# panel reads 0.89 to 0.997, while on a crop of 80 the same face reads 0.44
# and the same panel 0.31 to 0.99 -- the two are not separable there at all.
# A visitor far enough down the path is therefore not read for moire, and
# the measure says so instead of answering.
_SMALLEST = 128

# The blocks every one of these codecs cuts a picture into, how near a line
# of the spectrum has to be to one of their harmonics to be left out of the
# reading, and the fewest lines of the crop's own spectrum that tolerance is
# allowed to cover. A crop sixty pixels across has its lines a sixtieth of a
# cycle apart, so a fixed tolerance in cycles would fall between two of them
# and exclude neither.
_BLOCKS = (8, 16)
_NEARBY = 0.012
_LINES_OVER = 1.5
# And how far from the two axes of the picture a line has to be before it can
# be a panel's at all. A panel held exactly square to the sensor beats along
# one of those axes, which is where the encoder's own block edges put all of
# their energy, and the two cannot be told apart: such a panel is missed. It
# takes about five degrees of tilt in the hand to clear this, which is less
# than anyone holds a phone to within.
_AXIS = 0.025

# How many rings the band is divided into when each line is weighed against
# its own neighbourhood. A face's spectrum falls away steeply with
# frequency, so a line near the inside of the band is worth more than one
# near the outside for reasons that have nothing to do with a panel; compared
# with the middling power at its own distance from the middle, that falling
# away cancels. Twelve rings over a band a third of a cycle wide.
_RINGS = 12

# How much of the crop's power has to lie in the band before an absence of a
# panel there means anything, as a share of the crop's power over the whole
# spectrum. Measured through the real encoder: a face with ordinary skin
# texture carries 0.15 of its power in the band and a panel 0.38 to 0.44,
# while a face out of focus carries 0.004 to 0.006 and one with almost no
# texture of its own 0.07. The last of those is why the bar is where it is
# rather than ten times lower: a face that smooth leaves the band to the
# encoder's own leavings, and read anyway it scored 0.63 to 0.75 -- which is
# what a panel scores. It is refused instead.
_FAINTEST_DETAIL = 0.10

# And how much there has to be of it in counts, which is a different question
# and was learnt from the owner's own camera rather than from a fixture.
#
# The share above asks what shape the crop's spectrum has. A crop holding
# nothing but sensor grain has the whitest spectrum there is and answers that
# question with 1.0 -- the most confident "I can see" this measure has -- on
# a crop with no scene in it whatever. Read anyway, the owner's night frames
# come back as a panel: 0.65 on the middling crop of ninety-one and 0.79 at
# worst, with nothing in front of the lens but a dark corridor. What is being
# read there is this sensor's own row pattern, a ripple every two and a third
# pixels a few lines off the axis, which is where a panel's beat lives.
#
# So the crop must also carry enough detail in the band to drown that
# pattern, counted in counts of a 0-255 picture. Measured over ninety-one
# crops of each of the owner's two full-size frames: at night, with no scene
# in them, 0.29 to 0.63 counts; under the corridor's own light, 0.82 at the
# tenth percentile and 1.73 in the middle. Three quarters of a count sits
# between the two populations. Above it the only night crop left is the date
# the camera burns into its own corner. It is as provisional as any bar here,
# and it is an absolute one, so a camera with more gain than this one would
# want it measured again.
_FAINTEST_BAND = 0.75

# Where the scale bends: how far a line has to stand out of its own
# neighbourhood for the score to read a half. Measured both ways. A face with
# no panel in front of it reads 16 to 33 through the real encoder, whatever
# its texture and however hard it is coded; a seven percent beat reads 118 at
# the very worst and usually thousands. A hundred and twenty is between them,
# nearer the face than the panel because the direction that matters is not
# calling a face a screen. Provisional, and it belongs to calibration with
# the other bars.
_ORDINARY_GRID = 120.0

# How many of the frames have to have carried a crop worth reading before the
# run is read at all.
_FEWEST_FRAMES = 3


def moire(
    frames: Sequence[np.ndarray], faces: Sequence[Face]
) -> Signal:
    """How much of a screen's regular grid is in these faces, 0.0 to 1.0.

    ``frames`` are ``(height, width, 3)`` ``uint8`` pictures and ``faces``
    the one face found in each of them.

    The score is how far the strongest line of the face crop's spectrum
    stands out of the middling power at its own frequency, over the band a
    panel beats in. A face reads low and a panel reads high; a low score is
    **not** evidence of a living face, since a panel at the wrong distance
    leaves no beat at all.

    It is ``None`` when nothing could be read here: no frames, a crop too
    small to hold the band, or a crop carrying so little detail of its own
    that the absence of a grid in it says nothing. That is an answer, not a
    failure.

    Raises ``ValueError`` on a run that does not hold together: lists of
    different lengths, or a frame that is not a frame.
    """
    if len(frames) != len(faces):
        raise ValueError(
            f"{len(frames)} frames and {len(faces)} faces are not one run"
        )
    peaks: list[float] = []
    details: list[float] = []
    counted: list[float] = []
    sides: list[int] = []
    for frame, face in zip(frames, faces):
        check_frame(frame)
        crop = _crop(frame, face)
        if crop is None:
            continue
        read = _read(crop)
        if read is None:
            continue
        peak, detail, counts = read
        peaks.append(peak)
        details.append(detail)
        counted.append(counts)
        sides.append(len(crop))
    said = f"{len(frames)} frames"
    if not frames:
        return Signal(None, "there are no frames to look for a screen in")
    if len(peaks) < min(_FEWEST_FRAMES, len(frames)):
        return Signal(
            None,
            f"{said}: the face is too small, or too far off the edge of the "
            f"picture, to hold the band a screen beats in",
        )
    # The middling frame and not the loudest: a flash on a pair of glasses or
    # a car's headlamp through the glass makes one frame peaky, and a panel
    # does not go away between frames.
    peak = float(np.median(peaks))
    detail = float(np.median(details))
    counts = float(np.median(counted))
    side = int(np.median(sides))
    if detail < _FAINTEST_DETAIL:
        return Signal(
            None,
            f"{said}: this face carries {detail:.3f} of its detail in the "
            f"band a screen beats in, too little for the absence of one to "
            f"mean anything",
        )
    # Separately, and after it: the share above says what shape the crop's
    # spectrum has, and a crop of nothing but sensor grain answers it with
    # the whitest shape there is. What is asked here is how much there is of
    # it, which is the question that tells a dark corridor from a face.
    if counts < _FAINTEST_BAND:
        return Signal(
            None,
            f"{said}: this face carries {counts:.2f} counts of detail in the "
            f"band a screen beats in, no more than this camera's own grain, "
            f"so nothing in it could be told from a panel",
        )
    return Signal(
        peak / (peak + _ORDINARY_GRID),
        f"read from {said}, {side} pixels across, carrying {detail:.2f} of "
        f"its detail and {counts:.1f} counts in the band; the strongest line "
        f"of it stands {peak:.0f} times its own neighbourhood",
    )


def _crop(frame: np.ndarray, face: Face) -> np.ndarray | None:
    """The middle of the face, squared off, or ``None`` if there is too little.

    The box is the detector's and may run off the frame, so what is taken is
    the part of the middle of it that is really there. A crop padded out with
    anything -- zeros, the edge pixel repeated -- would carry a hard edge of
    its own, and a hard edge is energy at every frequency in the band.
    """
    left, top, wide, tall = (int(part) for part in face.box)
    side = int(min(wide, tall) * _INSET)
    if side < _SMALLEST:
        return None
    middle_x, middle_y = left + wide // 2, top + tall // 2
    # Laid on the encoder's own grid, and a whole number of its blocks
    # across. The block pattern is then in the same place in every tile of
    # the crop and can be averaged out below; started anywhere else it is
    # not, and nothing can be done with it afterwards.
    tile = max(_BLOCKS)
    start_x = max(0, middle_x - side // 2) // tile * tile
    start_y = max(0, middle_y - side // 2) // tile * tile
    stop_x = min(frame.shape[1], start_x + side)
    stop_y = min(frame.shape[0], start_y + side)
    # Square again on whatever is left, since a rectangle's two axes would
    # carry different frequencies for the same ring of the spectrum.
    side = min(stop_x - start_x, stop_y - start_y) // tile * tile
    if side < _SMALLEST:
        return None
    return frame[start_y:start_y + side, start_x:start_x + side]


def _read(crop: np.ndarray) -> tuple[float, float, float] | None:
    """How far the strongest line stands out, and twice how much there is.

    The detail comes back twice over because the two answer different
    questions: as a share of the crop's whole power, which says what shape
    its spectrum has and catches a face the lens or the encoder has smoothed
    away; and in counts of a 0-255 picture, which says how much there is of
    it and catches a crop whose every count is this camera's own grain.
    """
    value = _unblock(_luma(crop))
    side = len(value)
    # A crop is a window on a larger picture, and a window with square edges
    # carries a cross of leaked energy through the middle of its spectrum
    # that has nothing to do with what is in the picture. Tapered to nothing
    # at the edges, it does not. Blackman's taper and not the gentler
    # Hann's, because of what the taper has to hold back here: the block
    # grid's own lines are enormous -- a hundred thousand times the floor on
    # a hard-coded picture -- and under Hann their skirts were still above
    # the floor several lines away from the line they belong to, which read
    # as a panel. Blackman's skirts fall a thousandfold further.
    taper = np.blackman(side)
    value = (value - value.mean()) * taper[:, None] * taper[None, :]
    power = np.abs(np.fft.fftshift(np.fft.fft2(value))) ** 2
    rate = np.fft.fftshift(np.fft.fftfreq(side))
    down, across = np.meshgrid(rate, rate, indexing="ij")
    radius = np.sqrt(down ** 2 + across ** 2)
    band = (radius >= _SLOWEST) & (radius <= _FASTEST)
    if band.sum() == 0 or power[band].sum() <= 0:
        return None
    read = band & ~_blocking(down, across)
    # Each line against the middling power at its own distance from the
    # middle: a face's spectrum falls away steeply with frequency, and
    # without this the inside of the band would outshine the outside of it
    # for reasons that have nothing to do with a panel.
    rings = np.clip(
        ((radius - _SLOWEST) / (_FASTEST - _SLOWEST) * _RINGS).astype(int),
        0, _RINGS - 1,
    )
    stands = 0.0
    seen = False
    for ring in range(_RINGS):
        here = read & (rings == ring)
        # A ring with too few lines in it has no middling power worth the
        # name -- the innermost ring of a small crop holds a handful -- and
        # a peak measured against a median of four numbers is a peak
        # measured against nothing.
        if here.sum() < 24:
            continue
        middling = float(np.median(power[here]))
        if middling <= 0:
            continue
        seen = True
        stands = max(stands, float(power[here].max() / middling))
    if not seen:
        return None
    # The band's own power back in counts of the picture, by Parseval and
    # undoing what the taper took out of it: the sum of the lines over the
    # samples squared is the mean square of the tapered crop, and the taper
    # itself costs the square of its own mean square.
    held = power[band].sum() / side ** 4 / float((taper ** 2).mean()) ** 2
    return stands, float(power[band].mean() / power.mean()), float(np.sqrt(held))


def _unblock(value: np.ndarray) -> np.ndarray:
    """``value`` with the encoder's own block pattern averaged out of it.

    The crop is laid on the encoder's grid and is a whole number of blocks
    across, so the artefact of the quantiser is in the same place in every
    tile of it while the face is not. The average tile is therefore nearly
    all artefact, and subtracting it from every tile takes the block grid out
    of the picture before anything is read.

    **It was measured to be worth nothing, and that is written here rather
    than quietly believed.** Taken out altogether, the strongest line of the
    crop moves by at most a tenth of a percent over ninety-six crops of the
    owner's own frames, lit and dark, raw and through a real libx264, and by
    nothing at all over every fixture in the test file: a face at six
    quantiser steps from 6 to 90, a panel on the lattice at five beats and a
    panel just off it at four. Nothing it removes is read anyway, because
    ``_blocking`` leaves those lines out of the reading a few lines later.

    It is kept as the belt behind that brace, and the claim it was written
    for -- that a one-line notch gives back the beats near a sixteenth of a
    cycle that a wide notch swallows -- is **not** supported by any
    measurement here. Whoever narrows ``_blocking`` should measure this again
    before leaning on it, and whoever wants this file shorter should take
    this and the block alignment in ``_crop`` out together.
    """
    side = len(value)
    tile = max(_BLOCKS)
    tiles = value.reshape(side // tile, tile, side // tile, tile)
    pattern = tiles.mean(axis=(0, 2))
    return value - np.tile(pattern, (side // tile, side // tile))


def _blocking(down: np.ndarray, across: np.ndarray) -> np.ndarray:
    """The lines a codec's own block grid leaves, which are not a screen's.

    The blocks are a square lattice aligned with the picture, so what they
    leave is a square lattice too: every point whose two coordinates are both
    multiples of an eighth or of a sixteenth of a cycle per pixel, and not
    merely the two axes. Leaving out only the axes was tried first and was
    not enough by half -- a quantised face still read 0.94, which is what a
    panel reads -- because the corners of the blocks put peaks right across
    the plane and not only along it.

    It costs about a seventh of the band, so a panel whose beat happens to
    land on one of those points is missed. That is the price, and it is paid
    in the safe direction: what is lost is a screen, never a face.
    """
    # Wide enough to cover a line however coarse the crop's own spectrum is:
    # a crop sixty pixels across has lines a sixtieth of a cycle apart, and a
    # tolerance finer than that would fall between two of them and exclude
    # neither.
    near = max(_NEARBY, _LINES_OVER / len(down))
    # The two axes themselves, over their whole length. What a block edge
    # leaves is a line and not a point -- the edges are long and straight,
    # and the quantiser does not treat every block alike, so the energy
    # smears along the axis and a little way off it. Measured through the
    # real encoder on a face with no panel in front of it: the strongest
    # lines sat at three eighths and seven sixteenths of a cycle down the
    # picture and a hundredth of a cycle across it, which is off the lattice
    # point by a hair and was read as a panel standing three hundred times
    # out of its neighbourhood.
    hidden = (np.abs(across) < _AXIS) | (np.abs(down) < _AXIS)
    for size in _BLOCKS:
        away = np.abs(across * size - np.round(across * size)) / size
        below = np.abs(down * size - np.round(down * size)) / size
        hidden |= (away < near) & (below < near)
    return hidden


def _luma(crop: np.ndarray) -> np.ndarray:
    """The brightness of each pixel, in the channel order this layer counts in.

    Blue, green, red, as the detector's own docstring requires of whoever
    takes the frames. A moire shows in colour as well -- a panel's cells are
    red, green and blue in turn -- but brightness is where it is strongest
    and where the encoder keeps the most of it: the colour planes of H.264
    and H.265 are carried at half the width and half the height, so half of
    the band this measure reads does not exist in them at all.
    """
    value = crop.astype(np.float64)
    return 0.114 * value[:, :, 0] + 0.587 * value[:, :, 1] + 0.299 * value[:, :, 2]


# -- the beat the same panel leaves in time ---------------------------------

# How far out the corridor beside the face is read, in box-widths on every
# side. **Not the quarter of a box the pulse uses**, and the difference was
# measured rather than preferred: a simulated panel one and a half times the
# face's own box covers a quarter-box rim entirely, swings it with the face,
# and reads 0.000 -- while out at a whole box-width the same panel reads
# 0.657 and one twice the box 0.443. A panel showing a face is bigger than
# the face, so a rim that sits on the panel is no witness at all.
_AROUND = 1.0

# The fewest rates a run must carry before the loudest of them means
# anything. A run holds about half as many rates as it has frames, and this
# measure takes the largest; the largest of a handful of ragged numbers is
# not a measurement. Measured over 125 windows of the owner's own still
# corridor at five box positions: with six rates a simulated panel's tenth
# percentile is 0.351 against an empty corridor's worst 0.225, with eight it
# is 0.208 against 0.224 -- not separable at all -- and with twelve it is
# 0.564 against 0.246. Twelve rates is nineteen frames, which at the eight
# or nine distinct pictures a second this camera sends is about two seconds.
_FEWEST_RATES = 12

# Where the scale bends: how far the loudest rate has to stand out of the
# middling power of the face's own spectrum for the score to read a half.
# Measured on the same bench, as the number that puts the most daylight
# between the populations it does separate: at 60 an empty corridor reads
# 0.246 at worst, a dimmed lamp 0.192, a real arrival 0.173, and a simulated
# panel 0.564 at its tenth percentile. A living face reads 0.999, which is
# why no bar is written anywhere for this and nothing reads it.
_ORDINARY_SWING = 60.0

# How far the face's own swing must stand over what the rim swings by itself
# before the two are worth comparing. This is the guard that closes the one
# hole that matters: where the corridor is wandering about on its own -- a
# visitor walking up, a door opening behind -- a lamp's flicker does not
# stand out of that wandering, the rim reports nothing, and a measure that
# read on anyway would call the lamp a screen. Measured on the owner's own
# arrival, a walking visitor's rim swings 0.7 to 4.6 per cent of its own
# level, which is as deep as the beat being looked for. Twice is where the
# comparison starts to mean something; it refuses 46 of 125 windows of a
# still corridor and most of a walking one, and that is the price.
_LEAST_WITNESS = 2.0


def beat(
    frames: Sequence[np.ndarray],
    faces: Sequence[Face],
    times: Sequence[float],
) -> Signal:
    """How much of a panel's refresh is swinging this face, 0.0 to 1.0.

    ``frames`` are ``(height, width, 3)`` ``uint8`` pictures, ``faces`` the
    one face found in each and ``times`` the instant each was taken, in
    seconds.

    **Nothing weighs this.** It is not one of ``verdict.MEASURES`` and there
    is no bar for it, because it accuses a living face: a beating heart
    swings the face's own brightness at a rate in the band with the wall
    behind it still, which is what this looks for, and the ``verdict``
    module's own living-face run reads 0.999 here. The module's prose above
    carries that measurement and the four other limits found with it.

    The score is how loudly the face's brightness swings at one rate **and
    how little the corridor around it swings at the same rate**. A panel
    reads high -- and so does a heart. An empty corridor, a dark corridor
    and a corridor lamp dimmed by chopping its supply all read low. A low
    score is **not** evidence of a living face: a panel whose refresh folds
    down to a rate this run cannot carry, or one large enough to light the
    corridor it is set against, leaves nothing here.

    It is ``None`` when nothing could be read: no frames, a clock that
    repeats, a run too short to carry twelve rates, a face with no corridor
    beside it, patches pinned at an end of the scale, or a rim too unsettled
    to tell a panel from a lamp. That is an answer, not a failure.

    Raises ``ValueError`` on a run that does not hold together: lists of
    different lengths, a frame that is not a frame, or a face whose box has
    no size.
    """
    if not len(frames) == len(faces) == len(times):
        raise ValueError(
            f"{len(frames)} frames, {len(faces)} faces and {len(times)} "
            "timestamps are not one run"
        )
    if not len(frames):
        return Signal(
            None, "there are no frames to look for a screen's beat in"
        )
    clock = np.asarray(times, dtype=np.float64)
    # Before the span and the rate, both of which a repeated or backwards
    # timestamp turns into a number that means nothing in particular. This
    # stream sends 37 per cent of its pictures twice and the verdict layer
    # drops the repeats, so what arrives here is an uneven clock by design.
    if len(clock) < 2 or not (
        np.isfinite(clock).all() and (np.diff(clock) > 0).all()
    ):
        return Signal(None, "the clock of these frames repeats or goes back")
    span = float(clock[-1] - clock[0])
    # The median, not the mean: a stream that stalls once leaves one enormous
    # gap, and the mean would call the whole run slow for it.
    step = float(np.median(np.diff(clock)))
    if span <= 0 or step <= 0:
        return Signal(None, "the clock of these frames repeats or goes back")
    # One rate per one over the run, as a spectrum of it would have, and one
    # rate short of half the frame rate: above that a rate is the mirror of
    # one below it and says nothing the frames have not already said.
    count = int(np.ceil(span / (2 * step))) - 1
    if count < _FEWEST_RATES:
        return Signal(
            None,
            f"{count} rates from {len(frames)} frames over {span:.1f} s: too "
            f"few for the loudest of them to be told from the grain",
        )

    read = _traces(frames, faces)
    if isinstance(read, str):
        return Signal(None, read)
    on_the_face, beside_it = read

    rates = np.arange(1, count + 1) / span
    # Each trace against its own level before anything is compared, so that
    # what is read is the share of itself a patch swings by and not how much
    # light happens to fall on it; and with the straight line through time
    # taken out, since a level walking across a run is not a rate at all.
    swinging = _periodogram(
        _detrend(on_the_face / on_the_face.mean(), clock), clock, rates
    )
    around = _periodogram(
        _detrend(beside_it / beside_it.mean(), clock), clock, rates
    )
    middling, quiet = float(np.median(swinging)), float(np.median(around))
    if middling <= 0 or quiet <= 0:
        return Signal(
            None,
            "nothing in this face or its rim changed from frame to frame, "
            "which no sensor sends",
        )
    loudest = int(np.argmax(swinging))
    stands = float(swinging[loudest] / middling)
    # The same three numbers again as swings rather than as powers, in shares
    # of each patch's own level, because that is the form the comparison has
    # to be made in: a lamp moves the face and the rim by the same *share* of
    # themselves, whatever either one's noise happens to be.
    swing = _swing(swinging[loudest], len(clock))
    heard = _swing(around[loudest], len(clock))
    floor = _swing(quiet, len(clock))
    if swing < _LEAST_WITNESS * floor:
        return Signal(
            None,
            f"the rim of this face swings {floor:.2%} of its own level by "
            f"itself, so a beat of {swing:.2%} on the face could not be told "
            f"from one on the whole corridor",
        )
    # Two questions, and the answer is the weaker of them, as the pulse's is.
    # Is there a line on this face at all, loud against the rest of its own
    # spectrum? And is the corridor beside it silent at that same rate? The
    # first alone would read a wandering face as a panel; the second alone
    # would read every quiet rim as an accusation.
    found = stands / (stands + _ORDINARY_SWING)
    together = swing + heard
    alone = (swing - heard) / together if together > 0 else 0.0
    return Signal(
        max(0.0, min(found, alone)),
        f"read from {len(frames)} frames over {span:.1f} s: this face swings "
        f"{swing:.2%} of its own level at {rates[loudest]:.2f} Hz, standing "
        f"{stands:.0f} times its own spectrum, while its rim swings "
        f"{heard:.2%} at that rate",
    )


def _traces(
    frames: Sequence[np.ndarray], faces: Sequence[Face]
) -> tuple[np.ndarray, np.ndarray] | str:
    """The brightness of the face and of the corridor beside it, frame by
    frame, or the reason there is no reading to be had.

    Whole patches averaged into one number each, because what is looked for
    is a few counts of swing and a single pixel's grain is more than that.

    **One set of pixels is used for the whole run**, as the pulse does it and
    for the pulse's own reason: a pixel near either end of the scale has
    stopped answering, and those are left out -- but chosen frame by frame,
    which pixels those are would move with the brightness, and a patch whose
    membership follows the light is not a measure of the light, it is a lever
    on it.
    """
    places = []
    for frame, face in zip(frames, faces):
        check_frame(frame)
        places.append(_places(frame, face.box))
    rows = min(wide[1] - wide[0] for wide, _, _ in places)
    cols = min(wide[3] - wide[2] for wide, _, _ in places)
    if rows < 2 or cols < 2:
        return (
            "the face's box leaves too little of the frame beside it to tell "
            "a panel from a lamp"
        )
    is_face = _rect(places, 2, rows, cols)
    in_box = _rect(places, 1, rows, cols)
    outside = ~in_box
    # The reference must be at least as big as the face it answers for, and
    # where there is not that much outside the box there is no reading: a
    # face that fills the frame, or one pressed against the edge of it.
    # Reaching back inside the box would set the panel against itself.
    if not is_face.any() or outside.sum() < is_face.sum():
        return (
            "the face's box leaves too little of the frame beside it to tell "
            "a panel from a lamp"
        )
    stable = np.ones((rows, cols), dtype=bool)
    for frame, (wide, _, _) in zip(frames, places):
        crop = frame[wide[0]:wide[0] + rows, wide[2]:wide[2] + cols]
        stable &= ((crop > _DEAD) & (crop < 255 - _DEAD)).all(axis=2)
    held, beside = stable & is_face, stable & outside
    steady = min(held.sum() / is_face.sum(), beside.sum() / outside.sum())
    if steady < _LEAST_STABLE or not (held.any() and beside.any()):
        return (
            f"{steady:.0%} of the face and its rim stayed off the ends of "
            "the scale: too little to read a swing from"
        )
    on_the_face = np.empty(len(frames), dtype=np.float64)
    beside_it = np.empty(len(frames), dtype=np.float64)
    for at, (frame, (wide, _, _)) in enumerate(zip(frames, places)):
        bright = _luma(frame[wide[0]:wide[0] + rows, wide[2]:wide[2] + cols])
        on_the_face[at] = bright[held].mean()
        beside_it[at] = bright[beside].mean()
    if on_the_face.mean() <= 0 or beside_it.mean() <= 0:
        return "there is no light on this face or on the corridor beside it"
    return on_the_face, beside_it


def _places(
    frame: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Three rectangles about ``box``, each cut down to ``frame``.

    The widest, the box itself, and the face's own middle, as ``_rect`` takes
    them. The middle is the middle half of the box each way, which is cheeks
    and nose; the widest is the box grown by ``_AROUND`` of itself on every
    side, and what lies between it and the box is the corridor the face is
    set against.

    This is the pulse's own ``_bounds`` with one number changed, and the
    number is the point: a panel showing a face is bigger than the face, so
    the corridor has to be read from further out than a pulse needs. At the
    pulse's quarter-box a simulated panel one and a half times the box reads
    0.000 and at a whole box-width it reads 0.657.
    """
    x, y, width, height = (int(part) for part in box)
    if not (width > 0 and height > 0):
        raise ValueError(f"the face's box must have a size, not be {box}")
    rows, cols = frame.shape[:2]
    out_x, out_y = max(1, int(width * _AROUND)), max(1, int(height * _AROUND))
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
    return widest, whole, middle


def _swing(power: float, frames: int) -> float:
    """A line of the periodogram back as the swing that made it.

    A sine of amplitude ``a`` sampled ``n`` times leaves ``n a**2 / 4`` at its
    own rate, so this undoes that. The traces were divided by their own level
    first, so what comes back is a share of that level and the face's and the
    rim's are directly comparable -- which is what the comparison needs, a
    lamp moving both by the same share of themselves.
    """
    return float(np.sqrt(4 * float(power) / frames))
