"""A box on a frame nobody ran the detector on, or no box at all.

The cost of this pipeline is detection. YuNet at 320 costs **0.106 s** a
frame on one core of this machine (``2026-12-26-yunet-at-320.md``), the
liveness ensemble costs 0.030 s, and a ninety-six frame take therefore
spends ten seconds finding a face that has moved a few pixels. But the
temporal measures do not want a *detection* on every frame: ``pulse`` reads
the colour of the skin inside the box against the rim outside it, ``moire``
reads the middle of the box, and the liveness ensemble crops to the box.
What they want is **a box on every frame**.

So the detector runs every Nth frame and this carries its box across the
gap, by correlating the anchor frame's own face patch against the next
frame. Measured over 1187 carries on the owner's own arrival at **8.4 ms a
carry**, 9.8 ms at the ninth decile, including the backward check below --
**a thirteenth of a detection**, on the same core.

**What it will not do is guess.** A box that has slid off the face is worse
than no box: ``pulse`` would read a wall as skin and the liveness models
would be shown a doorframe. Every carry is therefore put to three tests,
and a carry that fails any of them is not a worse box, it is **no box**.

## What "lost" means, in numbers, and where they came from

All of them were measured on the owner's own arrival at his own door --
2880x1620, 12.6 frames a second, decoded to the tap's 640 and detected on
every one of 380 frames at 320 and a threshold of 0.5, which found the face
on 117 of them. The carry was then started from each of those 117 and run
forward frame by frame. The clip is in ``scratch/`` and stays there.

* ``HOLDS = 0.75``. How well the carried patch still correlates with the
  anchor's, zero-mean and normalised, so that it reads the detail of the
  face and not the light on it. Over the 388 carries within the reach that
  landed on a frame the detector had also found the face in, the match is
  **0.893 at the median, 0.680 at the first decile and 0.398 at its very
  worst**. Against frames of the same corridor holding **no readable face
  at all** -- the far end, where the figure is too distant for YuNet at
  either size and either threshold -- it is -0.218 at the median but
  **0.682 at the ninth decile and 0.801 at its best**. The tails overlap,
  which is the honest finding: a correlation score alone cannot tell a held
  track from a lost one.

  | bar | honest carries kept | of those, slid off | face-less refused |
  |---|---|---|---|
  | 0.65 | 0.878 | 0.011 | 0.815 |
  | 0.70 | 0.811 | 0.009 | 0.943 |
  | **0.75** | **0.771** | **0.006** | **0.990** |
  | 0.80 | 0.682 | 0.007 | 0.998 |

  "Slid off" is a kept box sharing less than a fifth of its area with the
  detector's own on that frame. 0.75 costs six points of kept frames over
  0.70 and takes the face-less carries that are *not* refused from one in
  eighteen to one in a hundred. At a door that is the trade to take.
* ``RETURNS = 0.30``, in face sides. The carried patch is tracked **back**
  into the anchor's own frame, and must land within 0.30 of a face of where
  the anchor was. It is the smallest of the three and it is kept because it
  is the one that reads the *geometry* rather than the appearance: at
  ``HOLDS = 0.75`` it costs one point of kept frames (0.781 to 0.771) and
  removes two of every five lies that got past the appearance bar (0.010 to
  0.006).
* ``REACH = 4`` frames since the anchor, and ``SINCE = 0.40`` s. The reach
  is where fewer than one carried box in twenty has slid off. Beside it,
  the only fair yardstick there is -- **the detector against itself**,
  since two detections of the same face do not agree either:

  | frames apart | carried box: IoU, slid off | two detections: IoU, slid off |
  |---|---|---|
  | 1 | 0.836, 1.0 % | 0.807, 1.0 % |
  | 2 | 0.771, 0.0 % | 0.662, 6.9 % |
  | 3 | 0.733, 3.1 % | 0.594, 13.1 % |
  | **4** | **0.683, 4.3 %** | 0.547, 21.9 % |
  | 5 | 0.650, 6.6 % | 0.427, 29.0 % |
  | 6 | 0.606, 10.2 % | 0.363, 31.9 % |
  | 8 | 0.472, 14.3 % | 0.289, 43.7 % |

  At every gap the carry holds the face far better than simply keeping the
  last box would, which is the alternative it is really competing with. The
  limit is at four because that is where its own lie rate is still under a
  twentieth, and because that is as far as the sweep goes before it doubles.
  The limit is in *frames* because frames are what was swept; ``SINCE`` is
  the same limit on the clock, 0.32 s at this camera's 12.6 a second with a
  little margin, so that a slower camera reaches it first. Nothing was
  measured beyond 0.40 s and nothing is carried beyond it.
* The peak must not sit **at the wall of the search**. It is looked for
  within half a face either way of where the box was, which covers the
  0.313 of a face the owner's own arrival moved at its very worst between
  two frames. A peak against the wall says the real one may lie outside,
  and a box placed at the wall is a guess about a face nobody saw.

## What it does not carry: the landmarks

``micro_motion`` and ``parallax`` read the five landmarks, and a carried
face has none: what it has is the anchor's five, moved and scaled by where
the box went. Handed those directly over the owner's own arrival,
``parallax`` went from 0.355 to 0.614 -- it read depth in a run that has
none, out of the box's own rounding to whole pixels -- and
``micro_motion`` either agreed by luck or refused the landmarks as "too
wild to be grain". Neither is a measurement. So a carried face is a
``Carried``, which is a ``Face`` that says what it is, ``Take.detected``
hands back only the frames the detector itself read, and the two landmark
measures must be given that. The box measures take the whole take.

The cost of that is real and is not hidden: at this camera's 12.6 frames a
second, detecting every third frame leaves the detections 0.237 s apart and
every fifth leaves them 0.397 s apart, where ``micro_motion`` refuses a
median step over a fifth of a second. **At 12.6 a second, anything rarer
than every second frame trades micro-motion away** -- and micro-motion was
the only measure that spoke for a living person on that arrival. At the 30
a second the camera can be asked for, every fifth frame is 0.167 s apart
and micro-motion still reads.

Pure numpy, like the rest of this layer, and nothing here imports Home
Assistant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detect import Face
from .wrapper import check_frame

#: The face, as the correlator sees it: 24 pixels across, sampled at twice
#: that so one whole-pixel shift of the match is a 48th of a face. Measured
#: at 16, 24 and 32 on the owner's arrival, which agreed to within a point
#: of IoU; 24 is the cheapest of the three that did.
PATCH = 24
OVERSAMPLE = 2

#: How far either side of the box the face is looked for, in the box's own
#: longer side. Half a face covers the 0.313 the owner's own arrival moved
#: at its worst between two consecutive frames.
MARGIN = 0.5

#: The sizes tried, as a share of the **anchor's** box rather than of the
#: last carried one, so that an error in the size cannot accumulate across
#: a gap the way an error in the position can.
SCALES = (0.90, 1.0, 1.11)

#: The three refusals. Every number is measured; the module docstring says
#: on what and against what.
HOLDS = 0.75
RETURNS = 0.30
REACH = 4
SINCE = 0.40

#: The most lopsided a box may be and still be carried. A face is roughly
#: square; four to one is far past anything a detector returns for one.
#: Past it the search window -- a share of the box -- grows to the size
#: of the picture: measured, 209 ms and 50 MB at 640x360 and 1.5 s and
#: 240 MB at full size, against the 106 ms of the detection this exists
#: to save. Refused rather than carried slowly.
WIDEST_SHAPE = 4.0


@dataclass(frozen=True, eq=False)
class Carried(Face):
    """A box carried from a detection, and never a detection itself.

    ``held`` is how well it still correlated with the anchor's patch and
    ``since`` how many frames back that anchor was. ``score`` is the
    anchor's own, passed through, because nothing here re-asks the detector
    how sure it is.

    Its ``landmarks`` are the anchor's, moved and scaled by where the box
    went. They are there so that a crop or an alignment has something to
    work from, and they are **not** a measurement of where those five
    points now are: whatever reads the landmarks for how a face moved has
    to be given ``Take.detected`` instead.
    """

    held: float
    since: int


class Track:
    """One face, carried from the frame it was detected in to the next few.

    Started on a frame and the face the detector found in it; ``carry``
    then answers for each later frame with a ``Carried`` or with ``None``,
    and ``None`` means the measures must be told this frame has no face.

    A track holds the anchor frame's brightness plane, which is one
    ``float32`` picture -- 0.9 MB at the tap's 640x360 -- for as long as
    the gap lasts.

    Built directly where a face that cannot be followed is a caller's
    mistake, and through ``on`` where it is a fact of the doorstep.
    """

    @classmethod
    def on(cls, frame: np.ndarray, face: Face, when: float) -> Track | None:
        """A track for ``face``, or ``None`` where it cannot be followed.

        The detector's box "may run off the frame", in ``Face``'s own words,
        and a decoded size rounds to whole pixels, so a real doorstep
        produces boxes with their middle outside the picture and boxes of no
        width at all. Neither is a mistake to raise about: there is simply
        nothing there to carry, and the frame keeps its own detection.

        A frame that is not a frame still raises. That one is a mistake,
        and swallowing it here would turn a run of the wrong arrays into a
        run that quietly follows nothing.
        """
        check_frame(frame)
        try:
            return cls(frame, face, when)
        except (ValueError, TypeError, IndexError):
            # A box of fewer than four numbers is of the same kind as a
            # box of no width: nothing to carry, and the frame keeps its
            # own detection.
            return None

    def __init__(self, frame: np.ndarray, face: Face, when: float) -> None:
        check_frame(frame)
        box = tuple(float(part) for part in face.box)
        if box[2] <= 0 or box[3] <= 0:
            raise ValueError(f"a face of no size cannot be followed: {box}")
        # A sliver is not a face, and following one costs more than
        # detecting it. See `WIDEST_SHAPE`.
        if max(box[2], box[3]) / min(box[2], box[3]) > WIDEST_SHAPE:
            raise ValueError(f"a face of that shape is not one: {box}")
        height, width = frame.shape[:2]
        middle = (box[0] + box[2] / 2, box[1] + box[3] / 2)
        if not (0 <= middle[0] < width and 0 <= middle[1] < height):
            raise ValueError(
                f"the face at {middle} is not in a {width}x{height} frame"
            )
        self._shape = frame.shape
        self._window = PATCH * OVERSAMPLE
        self._anchor = box
        self._anchor_marks = np.asarray(face.landmarks, dtype=np.float64)
        self._score = float(face.score)
        self._when = float(when)
        self._plane = _luma(frame)
        self._template = _sample(self._plane, box, self._window)
        self._box = box
        self._since = 0

    def carry(self, frame: np.ndarray, when: float) -> Carried | None:
        """Where the anchor's face is in ``frame``, or ``None`` for lost.

        ``None`` is the whole point of this class and is not an error: it
        says that nothing here knows where the face is in this frame, and
        a caller that treats it as "no face in this frame" is right.

        Raises ``ValueError`` on a frame of another shape, which is two
        runs spliced together rather than one run.
        """
        check_frame(frame)
        if frame.shape != self._shape:
            raise ValueError(
                f"a frame of {frame.shape} is not the {self._shape} this "
                "track was started on"
            )
        self._since += 1
        # Both limits before any work: a stale anchor is refused however
        # well it would have matched, which is the case nothing else
        # catches -- a still face matches perfectly for ever.
        if self._since > REACH:
            return None
        if not self._when <= float(when) <= self._when + SINCE:
            return None

        plane = _luma(frame)
        sizes = [(self._anchor[2] * s, self._anchor[3] * s) for s in SCALES]
        found = _best(plane, self._template, self._box, sizes, self._window)
        if found is None or found.held < HOLDS or found.at_the_wall:
            return None

        # The way back. A patch that matches well in the wrong place matches
        # the wrong place just as well on the way home, and lands somewhere
        # other than the face the anchor really held.
        here = _sample(plane, found.box, self._window)
        back = _best(
            self._plane,
            here,
            found.box,
            [(found.box[2] * s, found.box[3] * s) for s in SCALES],
            self._window,
        )
        if back is None:
            return None
        side = max(self._anchor[2], self._anchor[3])
        returned = float(
            np.hypot(
                back.box[0] + back.box[2] / 2
                - (self._anchor[0] + self._anchor[2] / 2),
                back.box[1] + back.box[3] / 2
                - (self._anchor[1] + self._anchor[3] / 2),
            )
            / side
        )
        if returned > RETURNS:
            return None

        self._box = found.box
        return Carried(
            box=(
                int(round(found.box[0])),
                int(round(found.box[1])),
                int(round(found.box[2])),
                int(round(found.box[3])),
            ),
            score=self._score,
            landmarks=self._moved(found.box),
            held=found.held,
            since=self._since,
        )

    def _moved(self, box: tuple[float, float, float, float]) -> np.ndarray:
        """The anchor's landmarks, taken where its box went."""
        marks = self._anchor_marks.copy()
        marks[:, 0] = box[0] + (marks[:, 0] - self._anchor[0]) * (
            box[2] / self._anchor[2]
        )
        marks[:, 1] = box[1] + (marks[:, 1] - self._anchor[1]) * (
            box[3] / self._anchor[3]
        )
        return marks.astype(np.float32)


@dataclass(frozen=True)
class _Found:
    """Where a patch sat best, how well, and whether at the search's wall."""

    box: tuple[float, float, float, float]
    held: float
    at_the_wall: bool


def _best(
    plane: np.ndarray,
    template: np.ndarray,
    near: tuple[float, float, float, float],
    sizes: list[tuple[float, float]],
    window: int,
) -> _Found | None:
    """Where ``template`` sits best within ``MARGIN`` of ``near``.

    ``None`` where there is nowhere to look: a box bigger than the picture,
    or a patch with no detail in it to match.
    """
    reach = MARGIN * max(near[2], near[3])
    middle = (near[0] + near[2] / 2, near[1] + near[3] / 2)
    best: _Found | None = None
    for wide, tall in sizes:
        # Every pixel any candidate of this size could read, clipped to the
        # picture. Clipped rather than padded: padding invents an edge, and
        # an edge is detail the correlator would happily match against.
        left = max(0.0, middle[0] - wide / 2 - reach)
        top = max(0.0, middle[1] - tall / 2 - reach)
        right = min(float(plane.shape[1]), middle[0] + wide / 2 + reach)
        bottom = min(float(plane.shape[0]), middle[1] + tall / 2 + reach)
        if right - left < wide or bottom - top < tall:
            continue
        # Whole pixels, and the same whole pixels the answer is read back
        # through: a region cropped at one place and mapped back from
        # another puts every carried box up to a pixel out, in the same
        # direction, for the whole of a gap.
        first_col, first_row = int(np.floor(left)), int(np.floor(top))
        last_col, last_row = int(np.ceil(right)), int(np.ceil(bottom))
        across, down = window / wide, window / tall
        cols = int(round((last_col - first_col) * across))
        rows = int(round((last_row - first_row) * down))
        if cols < window or rows < window:
            continue
        region = _resize(
            plane[first_row:last_row, first_col:last_col], cols, rows
        )
        scores = _match(region, template)
        if scores is None:
            continue
        row, col = np.unravel_index(int(np.argmax(scores)), scores.shape)
        held = float(scores[row, col])
        if best is not None and held <= best.held:
            continue
        best = _Found(
            box=(
                first_col + col / across,
                first_row + row / down,
                wide,
                tall,
            ),
            held=held,
            at_the_wall=(
                row in (0, scores.shape[0] - 1)
                or col in (0, scores.shape[1] - 1)
            ),
        )
    return best


def _match(region: np.ndarray, template: np.ndarray) -> np.ndarray | None:
    """The correlation of ``template`` at every whole-pixel shift over ``region``.

    Zero-mean and normalised on both sides, so that it reads the detail of
    a face and not how much light is on it -- which at this door changes by
    the width of the scale within a second of the corridor lamp switching
    on.

    Done by Fourier transform rather than by sliding the patch: a 96x96
    search and a 48x48 patch is 2401 placements of 2304 pixels each, which
    is 5.5 million multiplies a scale done directly and three transforms of
    96x96 done this way. The wrap a circular transform would bring in never
    reaches the placements that are read: a placement at ``j`` is aliased
    by ``j + rows``, and the ones that are read run from ``patch - 1`` to
    ``rows - 1``, whose aliases all lie past the end of the full answer.
    """
    tall, wide = template.shape
    rows, cols = region.shape
    down, across = rows - tall + 1, cols - wide + 1
    if down < 1 or across < 1:
        return None
    centred = template - template.mean()
    size = float(np.sqrt((centred * centred).sum()))
    if size <= 0:
        # A patch of one tone sits equally well everywhere, which is to say
        # nowhere. A face blown white by the corridor light is exactly that.
        return None
    region = region.astype(np.float64)
    together = np.fft.irfft2(
        np.fft.rfft2(region)
        * np.fft.rfft2(centred[::-1, ::-1].astype(np.float64), s=region.shape),
        s=region.shape,
    )
    overlap = together[tall - 1 : tall - 1 + down, wide - 1 : wide - 1 + across]
    ones = np.pad(np.cumsum(np.cumsum(region, 0), 1), ((1, 0), (1, 0)))
    twos = np.pad(np.cumsum(np.cumsum(region**2, 0), 1), ((1, 0), (1, 0)))

    def summed(table: np.ndarray) -> np.ndarray:
        return (
            table[tall : tall + down, wide : wide + across]
            - table[0:down, wide : wide + across]
            - table[tall : tall + down, 0:across]
            + table[0:down, 0:across]
        )

    spread = summed(twos) - summed(ones) ** 2 / (tall * wide)
    answer = np.full((down, across), -1.0)
    # A patch of the picture with no detail in it correlates with nothing,
    # and dividing by its spread would turn grain into certainty.
    worth = spread > 1e-9
    answer[worth] = overlap[worth] / (size * np.sqrt(spread[worth]))
    return answer


def _luma(frame: np.ndarray) -> np.ndarray:
    """How bright each pixel is, as the correlator reads the picture.

    The mean of the three channels rather than a weighted luma: what is
    being matched is the pattern of light and shade on a face, the match is
    normalised anyway, and this costs one pass instead of three multiplies.
    """
    return frame.astype(np.float32).mean(axis=2)


def _sample(
    plane: np.ndarray, box: tuple[float, float, float, float], side: int
) -> np.ndarray:
    """The ``box`` of ``plane``, bilinear, as a ``side`` by ``side`` patch.

    Bilinear and not nearest: a 60-pixel face taken down to 48 by picking
    pixels aliases, and the alias moves with the box, so the same face
    sampled a pixel to the left would stop looking like itself.
    """
    across = box[0] + (np.arange(side, dtype=np.float64) + 0.5) * box[2] / side
    down = box[1] + (np.arange(side, dtype=np.float64) + 0.5) * box[3] / side
    return _at(plane, across - 0.5, down - 0.5)


def _at(plane: np.ndarray, across: np.ndarray, down: np.ndarray) -> np.ndarray:
    """``plane`` read at every crossing of ``across`` and ``down``.

    Outside the picture it reads the edge pixel, which is what a face half
    out of shot leaves; the appearance bar is what decides whether that is
    still a face.
    """
    across = np.clip(across, 0, plane.shape[1] - 1)
    down = np.clip(down, 0, plane.shape[0] - 1)
    left = across.astype(int)
    top = down.astype(int)
    right = np.minimum(left + 1, plane.shape[1] - 1)
    bottom = np.minimum(top + 1, plane.shape[0] - 1)
    share_x = (across - left)[None, :]
    share_y = (down - top)[:, None]
    upper = plane[top[:, None], left[None, :]] * (1 - share_x) + plane[
        top[:, None], right[None, :]
    ] * share_x
    lower = plane[bottom[:, None], left[None, :]] * (1 - share_x) + plane[
        bottom[:, None], right[None, :]
    ] * share_x
    return upper * (1 - share_y) + lower * share_y


def _resize(plane: np.ndarray, width: int, height: int) -> np.ndarray:
    """``plane`` at another size, bilinear, like ``wrapper.resize``.

    Its own rather than that one's because that one takes a three-channel
    frame and this layer works on one plane, and because reshaping a
    brightness plane into a frame to borrow it would cost a copy a scale.
    """
    across = (np.arange(width, dtype=np.float64) + 0.5) * (
        plane.shape[1] / width
    ) - 0.5
    down = (np.arange(height, dtype=np.float64) + 0.5) * (
        plane.shape[0] / height
    ) - 0.5
    return _at(plane, across, down)
