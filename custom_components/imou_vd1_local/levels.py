"""The exposure layer's decision, written as an ffmpeg filter.

A corridor on a timer does not merely flash: between the moment the light
fires and the moment the camera's exposure catches up, and for as long as the
light stays on, scattered light inside the peephole's optics lays a *veil*
over every pixel. On the owner's own frames the whole lower half of the scale
goes unused -- nothing is darker than 113 counts in the worst of them -- while
only fifteen percent of the picture is truly lost to white at the far door.
The detail of the other eighty-five percent is still there, squashed into the
top of the scale, and a level stretch brings it back.

``vision.exposure`` measures that and decides what to do about it. This turns
that decision into the one thing ffmpeg understands, and the pipelines that
already transcode open with it.

What this does **not** do, and why:

* It does not recover a clipped pixel. Once the sensor has written 255 the
  detail is gone and no filter restores it; keeping the camera's exposure off
  that limit is a camera-side setting, pursued separately. What this buys is
  that the mid-tones stay readable.
* It does not smooth the step itself. ffmpeg's ``deflicker`` does that
  beautifully and costs exactly its window in delay -- measured at 1.006 s for
  a fifteen-frame window at fifteen frames a second, 0.50 s at thirty -- because
  it cannot scale a frame until it has seen the frames after it. On a door
  viewer that is a second between the bell and the face, so it is not here.
* It does not re-level every frame from the frames themselves. ffmpeg's
  ``normalize`` would, and reasons from the darkest and brightest pixel rather
  than from a percentile: on a flat infrared frame it stretched the sensor's
  grain from 6.0 counts of spread to 27.9, which is the one outcome the owner
  ruled out, and with a short window the whole corridor brightened by 23 counts
  whenever something dark crossed the frame. The decision is taken from a
  measurement instead, by a layer that uses percentiles and knows night from
  day.

``lutrgb`` rather than ``colorlevels``, which does the same arithmetic: both
were measured on the assistant pipeline at 1280x720, four hundred and fifty
frames, one thread. Against 12.5 s of user time for the encoder alone,
``colorlevels`` cost 17.4 s and ``lutrgb`` 15.8 s -- 40% against 26% -- because
``lutrgb`` builds the table once and the other does the arithmetic per pixel.
That table is also exactly what ``vision.exposure.curve`` builds, so the two
engines can be compared entry for entry, and a test does.
"""

from __future__ import annotations

import logging
import math
from typing import Any

_LOGGER = logging.getLogger(__name__)

# ffmpeg names its channels red first; frames here are blue first, as the
# vision layer and OpenCV keep them. The index is the one conversion, done
# once, in one place.
_CHANNELS = (("r", 2), ("g", 1), ("b", 0))


def levels_filter(stretch: Any | None) -> str | None:
    """``stretch`` as a filter fragment, or None when there is nothing to do.

    None and not an identity filter: a filter that changes nothing still
    costs the encoder the colour conversion it needs in order to change
    nothing, which on these measurements is a sixth of the encoder's own
    time. A frame that needs no help should cost no more than it did before
    this existed.
    """
    floor = getattr(stretch, "floor", None)
    ceiling = getattr(stretch, "ceiling", None)
    if floor is None or ceiling is None or getattr(stretch, "strength", 0.0) == 0.0:
        return None
    if len(floor) != 3 or len(ceiling) != 3:
        return None
    if not all(math.isfinite(value) for value in (*floor, *ceiling)):
        # A measurement that came back as a nan would otherwise reach ffmpeg
        # as the literal "nan", which it parses as a variable it does not
        # have and refuses the whole filter graph -- taking the live view
        # with it.
        return None

    # The curve is half of the decision and the live view needs both halves.
    # Taking a veil off is subtraction, so the stretch on its own leaves the
    # picture darker than it found it: on the owner's own frames the shadows
    # fell from 96 counts to 32, which is what he saw and called wrong. The
    # curve puts them back without moving either end of the scale. Carrying
    # the stretch here and leaving the curve behind would hand the live view
    # exactly the picture that was rejected while the stills got the mended
    # one -- and the filter string would look perfectly reasonable.
    gamma = float(getattr(stretch, "gamma", 1.0) or 1.0)
    if not math.isfinite(gamma) or gamma <= 0.0:
        return None

    parts = []
    for name, index in _CHANNELS:
        low, top = float(floor[index]), float(ceiling[index])
        if top <= low:
            # No room left to stretch into. The vision layer's own table
            # passes this channel through untouched; so does this.
            parts.append(f"{name}='val'")
            continue
        if gamma == 1.0:
            # Kept as its own form rather than the general one with a power
            # of one in it: this is the common case, and a `pow` ffmpeg has
            # to evaluate for every one of 256 entries buys nothing here.
            gain = 255.0 / (top - low)
            parts.append(f"{name}='clip((val-{low:.3f})*{gain:.6f},0,255)'")
            continue
        unit = 1.0 / (top - low)
        parts.append(
            f"{name}='clip(pow(clip((val-{low:.3f})*{unit:.9f},0,1),"
            f"{gamma:.6f})*255,0,255)'"
        )
    return "lutrgb=" + ":".join(parts)


def track(frame: Any, held: Any | None, at: float) -> tuple[Any, str | None] | None:
    """Read one still, carry the estimate forward, and say what to open with.

    Returns the estimate to keep and the filter the *next* encoder should be
    opened with, or None when the frame could not be read at all -- in which
    case the caller changes nothing, since a still that failed to decode is
    not evidence that the corridor stopped being veiled.

    The correction reaches a running pipeline only by being there when it
    starts. Every parameter of ``lutrgb`` can be changed on a live filter
    graph, but the only channel ffmpeg offers for that is the ``zmq`` filter,
    which needs a ZMTP client -- pyzmq -- that this integration does not
    depend on and should not, and a build of ffmpeg that was compiled with it,
    which Home Assistant OS does not promise. So the levels are fixed when a
    pipeline opens and a scene that changes in the middle of a viewing is
    corrected from the next one. A session is short and the corridor does not
    move; only its light does.
    """
    try:
        from .vision.exposure import follow, look

        moved, stretch = follow(held, look(frame), at)
    except Exception as exc:  # noqa: BLE001 - a still is never worth the view
        _LOGGER.debug("VD1: could not read the exposure of a still: %s", exc)
        return None
    return moved, levels_filter(stretch)
