"""What the light was when the frames were taken.

Some peepholes light the doorstep with infrared at night. The sensor then has
one picture and copies it into three channels, so the frame has no colour of
its own left in it, and nothing read from colour -- the pulse in a face first
of all -- can be measured then. Looked for anyway, it would be found in the
grain of the sensor. Whoever reads colour asks here first.

The owner's own VD1 has no illuminator at all: every frame it will ever send
is a colour frame, and the answer at that door should always be ``DAYLIGHT``.
The infrared side is for the other models of the range, which do have one.
What must never happen is a colour frame being sent down it, because the
pulse refuses outright on infrared: a camera whose frames are all called
infrared is a camera whose liveness never votes, with nothing in the log to
say why.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .wrapper import check_frame

# Plain strings: they go as they are into the verdict Home Assistant is given.
DAYLIGHT = "daylight"
INFRARED = "infrared"

# The most the three channels of a uint8 pixel can deviate from their mean, on
# average: one or two of them at 255 and the rest at nothing.
_WIDEST = 255 * 4 / 9

# At most this many pixels are read. The camera sends 2880 by 1620 and a
# verdict about the light is no better for all 4.7 million of them; this
# keeps a full-size frame at about 20 ms.
_SAMPLE = 500_000
# What is read is averaged into about this many tiles, whatever size the frame
# arrived at. The averaging is what tells a scene's colour from a sensor's
# grain: each channel's grain is its own and falls away over the few hundred
# pixels of a tile, while the colour of a thing in front of the camera does
# not. It is also what makes the answer the same at any resolution.
_TILES = 1024
# However small the frame, a tile averages at least this many pixels, so that
# the falling away above actually happens. Sixteen counts of grain over four
# pixels is thirteen counts of colour that is not there, which is twice what
# the scenes behind this measure carry; over 256 pixels it is under two.
_PIXELS = 256
# A channel at or above this is stopped at the top of the scale. Such a pixel
# has equal channels because it is clipped, not because the scene is grey, so
# it is left out of both the common level and the reading.
_BLOWN = 254
# More than this share of a tile must be unclipped for the tile to count.
_ENOUGH = 0.5
# A verdict wants a real part of the picture behind it, and enough tiles for a
# percentile of them to mean anything. Below either, the tiles that are left
# set the common level themselves, whatever colour they have divides out of
# them, and the answer is only their own echo.
_FEWEST = 16
_READABLE = 0.125
# A channel whose level is under this many counts out of 255 cannot be divided
# by, and a frame with one such channel is refused rather than balanced: at
# that depth a level is grain and rounding, and scaling the channel up to meet
# the others multiplies that grain into colour the scene never had. Dividing
# by the floor instead of refusing was tried and is worse than useless: it
# leaves the cast half-corrected, and a deep red night frame then read 0.163
# where the bar is near 0.025, which is the one mistake this file exists to
# stop. Eight is the owner's own margin: the dimmest channel of his darkest
# real frame stands at 10.6.
_FAINT = 8.0
# The tenth of the frame that carries the most colour. A whole-frame average
# would be dragged to nothing by the white walls that fill most of a corridor;
# a higher percentile would be the handful of tiles where an encoder's
# artefacts ring hardest, which is noise and not scene.
_MOST_COLOURED = 90.0


def chroma(frame: np.ndarray) -> float:
    """How far the three channels of ``frame`` stand apart, from 0.0 to 1.0.

    The mean absolute deviation of each pixel's channels from their own mean,
    averaged over the frame, over the largest a ``uint8`` pixel could have:
    0.0 is grey and 1.0 a pure primary at full strength.

    Against that fixed scale, and not the frame's own brightness, on purpose:
    the sensor's noise is a few counts whatever the light, and set against the
    little light of a dark night those few counts outweighed the faint colour
    of a dull day. The price is that a colour measures less the dimmer it is.

    This answers "is this scene colourful", which is not "is this sensor in
    night mode", and it must not be asked the second question. Measured on the
    owner's own door, it answers it backwards: the corridor under its light,
    white walls and a readable face, averages 0.031, while the same corridor
    at night, 24.5 counts of brightness out of 255 and one blue keypad in the
    corner, averages 0.111. ``own_colour`` is the one that tells the light.
    """
    check_frame(frame)
    values = frame.astype(np.float32)
    mean = values.mean(axis=2, keepdims=True)
    apart = np.abs(values - mean).mean(axis=2)
    return float(apart.mean(dtype=np.float64) / _WIDEST)


def own_colour(frame: np.ndarray) -> float:
    """How much colour the scene itself carries, from 0.0 to 1.0.

    Each channel is scaled to a common level before anything is measured,
    which divides out whatever cast the camera laid over the frame -- and one
    cast over a copied picture is all an illuminator leaves, whether the
    camera renders it grey, red or blue. What is left is how far a tile's
    three channels stand apart, read at the tenth of the frame that carries
    the most of it, over the 255 counts a channel spans.

    Measured on the owner's door: his five frames carry 0.047 to 0.132, a crop
    of that corridor that is nothing but painted wall carries 0.022, and
    thirty-six made infrared frames -- the same scenes in luma, tinted six
    ways, with sensor grain on each channel and out through an encoder like
    the camera's -- carry at most 0.013. There is no real infrared frame
    behind that last number and there cannot be: this peephole has no
    illuminator, so none could be taken.

    Two things it cannot do, both of which say infrared and so stop the pulse.
    A scene that is genuinely without colour -- a grey wall filling the frame,
    fog, snow -- reads low, like the painted wall above. A frame it cannot
    read at all returns 0.0, which is under any bar: too blown, too small, or
    with any one channel too dark to divide by, which on the owner's night
    frame happens once it is dimmed by half. The measure says it has nothing
    rather than guessing, and nothing is the answer nobody acts on.

    One thing it does badly, named because it is the dangerous way round: a
    cast that drifts across the frame instead of being the same everywhere
    only divides out in part, and past about a tenth of drift between the
    middle of the frame and its corners an infrared frame would be called
    daylight. Nothing here can see that happen.
    """
    check_frame(frame)
    height, width = frame.shape[:2]
    # Read a fixed number of pixels rather than all of them, spread over the
    # whole picture so no corner of it decides anything.
    step = max(1, int(round(math.sqrt(height * width / _SAMPLE))))
    seen = frame[::step, ::step]

    tall, wide = seen.shape[:2]
    # Wide enough to average grain away, and no larger than the frame, so that
    # a strip of pixels still makes a tile rather than none.
    side = max(
        int(round(math.sqrt(tall * wide / _TILES))), round(math.sqrt(_PIXELS))
    )
    side = min(side, tall, wide)
    down, across = tall // side, wide // side
    kept = seen[: down * side, : across * side]
    values = kept.astype(np.float32)
    unclipped = (kept.max(axis=2) < _BLOWN).astype(np.float32)

    counted = unclipped.reshape(down, side, across, side).sum(axis=(1, 3))
    summed = (values * unclipped[:, :, None]).reshape(
        down, side, across, side, 3
    ).sum(axis=(1, 3))
    readable = counted > _ENOUGH * side * side
    if int(readable.sum()) < max(_FEWEST, round(_READABLE * down * across)):
        return 0.0

    tiles = summed[readable] / counted[readable][:, None]
    level = tiles.mean(axis=0)
    if level.min() < _FAINT:
        return 0.0
    balanced = tiles * (level.mean() / level)
    apart = balanced.max(axis=1) - balanced.min(axis=1)
    return float(np.percentile(apart, _MOST_COLOURED) / 255.0)


def light_of(frames: Sequence[np.ndarray], bar: float) -> str:
    """``DAYLIGHT`` if the frames' median colour of their own is above ``bar``.

    The median, so that one bright thing going by, the lamps of a car or a
    phone's screen, does not re-light the whole run. A run just at the bar is
    ``INFRARED``, the answer that makes nobody trust its colours.

    ``bar`` is the caller's and stays the caller's: what separates the two at
    a given door is a thing to calibrate on that door, and the measured gap it
    has to sit in -- 0.013 to 0.047 on the owner's frames -- is wide but it is
    his.
    """
    if len(frames) == 0:
        raise ValueError("there are no frames to tell the light from")
    typical = np.median([own_colour(frame) for frame in frames])
    return DAYLIGHT if typical > bar else INFRARED
