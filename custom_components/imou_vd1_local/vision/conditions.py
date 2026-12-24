"""What the light was when the frames were taken.

At night the peephole lights the doorstep with infrared and the picture has no
colour left, so nothing that is read from colour, the pulse in a face first of
all, can be measured then. Looked for anyway, it would be found in the noise
of the sensor. Whoever reads colour asks here first.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .wrapper import check_frame

# Plain strings: they go as they are into the verdict Home Assistant is given.
DAYLIGHT = "daylight"
INFRARED = "infrared"

# The most the three channels of a uint8 pixel can deviate from their mean, on
# average: one or two of them at 255 and the rest at nothing.
_WIDEST = 255 * 4 / 9


def chroma(frame: np.ndarray) -> float:
    """How far the three channels of ``frame`` stand apart, from 0.0 to 1.0.

    The mean absolute deviation of each pixel's channels from their own mean,
    averaged over the frame, over the largest a ``uint8`` pixel could have:
    0.0 is grey and 1.0 a pure primary at full strength.

    Against that fixed scale, and not the frame's own brightness, on purpose:
    the sensor's noise is a few counts whatever the light, and set against the
    little light of a dark night those few counts outweighed the faint colour
    of a dull day. The price is that a colour measures less the dimmer it is.
    """
    check_frame(frame)
    values = frame.astype(np.float32)
    mean = values.mean(axis=2, keepdims=True)
    apart = np.abs(values - mean).mean(axis=2)
    return float(apart.mean(dtype=np.float64) / _WIDEST)


def light_of(frames: Sequence[np.ndarray], bar: float) -> str:
    """``DAYLIGHT`` if the frames' median chroma is above ``bar``.

    The median, so that one bright thing going by, the lamps of a car or a
    phone's screen, does not re-light the whole run. A run just at the bar is
    ``INFRARED``, the answer that makes nobody trust its colours.
    """
    if len(frames) == 0:
        raise ValueError("there are no frames to tell the light from")
    typical = np.median([chroma(frame) for frame in frames])
    return DAYLIGHT if typical > bar else INFRARED
