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


def chroma(frame: np.ndarray) -> float:
    """How far the three channels of ``frame`` stand apart, from 0.0 to 1.0.

    The mean absolute deviation of each pixel's channels from their own mean,
    over the largest it could be at that brightness, which is one channel
    holding everything: 0.0 is grey and 1.0 a pure primary. Being a ratio, it
    does not move with the exposure.
    """
    check_frame(frame)
    values = frame.astype(np.float32)
    mean = values.mean(axis=2, keepdims=True)
    apart = np.abs(values - mean).mean(axis=2).sum(dtype=np.float64)
    # Four thirds of a pixel's mean. Both sides are summed over the frame
    # before dividing, so that a nearly black pixel, where a single count of
    # noise is a whole hue, weighs only as little as the light it holds.
    widest = mean.sum(dtype=np.float64) * 4 / 3
    return float(apart / widest) if widest else 0.0


def light_of(frames: Sequence[np.ndarray], bar: float) -> str:
    """``DAYLIGHT`` if the frames' median chroma is above ``bar``.

    The median, so that one bright thing going by, the lamps of a car or a
    phone's screen, does not re-light the whole run. A run just at the bar is
    ``INFRARED``, the answer that makes nobody trust its colours.
    """
    if not frames:
        raise ValueError("there are no frames to tell the light from")
    typical = np.median([chroma(frame) for frame in frames])
    return DAYLIGHT if typical > bar else INFRARED
