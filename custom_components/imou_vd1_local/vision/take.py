"""What a run of frames holds, said once so that nobody downstream guesses.

Four measures read the same few seconds of video -- a heartbeat in the colour
of skin, the stirring of a face that is never quite still, the parallax of a
head turning, the moire a screen leaves -- and every one of them has a floor
under it. Each is wrong, and some of them dangerously wrong, on a run that
does not meet its floor. A take is a run with its own description attached:
how many frames carried a face, how long they really spanned, how fast they
really came, where the holes are, and what the light was doing while they
were taken.

**What the floors are**, since a caller has to be able to check them:

* The pulse refuses a span of one beat of the slowest heart or less (1.43 s)
  and a median step of an eighth of a second or more (8 frames a second, and
  8.0 exactly is refused, not admitted). Past those two it refuses any run
  whose answer would wander too far on grain alone, which is a floor on the
  length that rises steeply as the camera slows. Asked of the function
  itself, frame count by frame count, with a beat in the pictures: **3.27 s
  at 30 frames a second, 3.75 at 20, 4.53 at 15, 5.67 at 12, 7.70 at 10,
  9.67 at 9.** At nine it is not even monotone -- 9.78 s and 10.00 s refuse
  again and only from 10.11 does every longer run pass -- because the gate
  counts whole rates on either side of the band and a span that adds one to
  the inside without adding one to the outside is worse off than the span
  before it. ``seconds``, ``step`` and ``count`` are the only three numbers
  that gate reads, so a caller holding a take can see the refusal coming;
  the arithmetic is not repeated here, where it would be a second copy of
  somebody else's bound.
* Micro-motion needs 2.0 s of span and a median step of a fifth of a second
  or less (5 frames a second), and ten pairs of frames a fifth of a second
  apart -- which, at every rate this camera runs at, the first two give.
  Dropping frames hardly touches it and it reads straight through a hole;
  what it will not have is kept frames further apart than the lag it reads.
* So a run of 2 s at 5 frames a second or better can be stirred in -- five
  exactly is admitted there, where the pulse refuses eight exactly -- and
  only a run of 3.27 s at 30 frames a second, or longer still as the camera
  slows, can be read for a pulse.

**What those floors are and are not.** They are floors on the *clock*. The
gate that sets them is arithmetic over the span, the step and the frame
count and reads nothing of the picture, so the figures above are exact for
any content whatever. What they do not say is whether a real face's beat is
loud enough to score once the gate is passed: the fixtures they were taken
on carry five counts of green where a living face gives a fraction of one,
and nobody here has measured a real doorstep. A real face may well need
longer than these, by an amount this project has not measured. Calibration
at the owner's door is what settles it, and until then "the clock is long
enough" must not be read as "a pulse can be read".

**The corridor, which is why the light is watched here.** This peephole looks
down a corridor whose light switches itself on when it sees somebody. So the
light comes on *with the visitor*: the camera blows out for a second or two
while its exposure catches up -- the owner's own frames of that moment have
13% and 20% of their channel values pinned at white, and the far end of the
corridor is clipped, not dark, which no filter restores -- and only then is
there a picture a face can be read from. The device has no exposure control
to prevent it: its whole image capability is wide dynamic range, already on,
and a read-only PAL/NTSC setting. The transition is a fact of the
installation.

So ``settled`` is this class's most valuable number. It says the instant from
which the overall level holds, and ``after(settled)`` hands back the part of
the run worth measuring.

The budget it leaves is counted **from the instant the light comes on**,
which is the instant the visitor arrives, and not from whenever the camera
happened to start. It is one of the floors above plus however long the
catch-up takes, which measures 1.4 s on arrivals built from the owner's own
frames; a slower catch-up moves every figure here with it. Micro-motion
wants **3.4 s** of recording from the light switching on, at any rate of 5
frames a second and up. A pulse wants **4.6 s at 30 frames a second, 5.9 at
15, 9.1 at 10 and 11.0 at 9** -- 11.5 at 9 to be clear of the last of that
gate's refusals. Whoever keeps the camera awake holds those lengths; the
first is an ordinary pause at a door and the last is not. **At the nine
frames a second this camera sends when it is busy, eleven seconds is longer
than anyone stands at a door, so there is no pulse to be had there** -- a
limit to be stated, not papered over. The way out is frames and not
patience: at 30 frames a second a five-second visit clears the same gate
with room to spare.

**The frames handed on are the ones that came in, untouched.** ``exposure.py``
could put a blown frame back on scale, and for the picture a person looks at
and for the patch a face is recognised from, it should. It must never run in
front of this layer: the pulse measures a count or two of colour across a
face and micro-motion fractions of a pixel, and a per-channel lift fabricates
exactly the colour separation a pulse is, while a gain that moves between
frames scales a stirring that was not there. A take *measures* the light. It
does not correct a single pixel, and ``of`` hands on the very arrays it was
given.

What it costs: the detector is the whole of the expense. Reading the level is
about a millisecond a frame on top of it -- a hundred and fifty frames of a
five-second visit cost a sixth of a second of measuring against several
seconds of detecting -- and it allocates nothing that outlives the call.

Which is why ``of`` takes ``every``. Past one, the detector is asked about
one frame in ``every`` and ``follow.py`` carries its box over the rest at
8.4 ms a frame instead of 106 -- and hands back no box at all wherever it
has lost the face, so that a shorter run is what a reader sees rather than
a wrong one. It is **one** by default and nothing in this integration
passes anything else: ``follow.py``'s docstring says what a gap costs the
two measures that read landmarks, and that is a choice to make with the
camera's frame rate in hand.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .detect import Face
from .exposure import STEP, Exposure, look
from .follow import Carried, Track


class Finder(Protocol):
    """Whatever finds the faces in a frame; ``detect.Detector`` is the one.

    Named as a shape rather than taken as the class so that nothing here has
    to hold a model, a session or a bundle to describe a run of frames.
    """

    def faces(self, frame: np.ndarray) -> Sequence[Face]: ...


@dataclass(frozen=True, eq=False)
class Take:
    """The frames of one run that carry a face, and what kind of run it was.

    ``frames``, ``faces`` and ``times`` are the frames kept, one face and one
    clock reading each, in the order they arrived. ``missed`` is every frame
    that was dropped: when it was taken, and how many faces were found in it,
    which is nought for a doorstep with nobody on it and two or more for a
    landing with a neighbour on it as well.

    ``settled`` is the instant from which the overall level of the picture
    holds, or ``None`` where nobody measured it. ``None`` is not "the light
    held": a take built by hand has no reading, and ``steady`` says so by
    answering no.

    Compared by identity, like ``Face``: two takes hold frames, and numpy
    arrays do not answer whether they are equal with a yes or a no.
    """

    frames: tuple[np.ndarray, ...]
    faces: tuple[Face, ...]
    times: tuple[float, ...]
    missed: tuple[tuple[float, int], ...] = ()
    settled: float | None = None

    def __post_init__(self) -> None:
        if not len(self.frames) == len(self.faces) == len(self.times):
            raise ValueError(
                f"{len(self.frames)} frames, {len(self.faces)} faces and "
                f"{len(self.times)} times: a take holds one of each"
            )
        for when, found in self.missed:
            # The one thing a take keeps is a frame with a single face in it,
            # so a frame both dropped and holding one is a take that was
            # built wrong, and every count taken from it would be wrong too.
            if found == 1:
                raise ValueError(
                    f"the frame at {when} was dropped with one face in it: "
                    "a frame with one face is what a take keeps"
                )
        object.__setattr__(self, "frames", tuple(self.frames))
        object.__setattr__(self, "faces", tuple(self.faces))
        object.__setattr__(
            self, "times", tuple(float(at) for at in self.times)
        )
        object.__setattr__(
            self,
            "missed",
            tuple((float(when), int(found)) for when, found in self.missed),
        )

    @classmethod
    def of(
        cls,
        frames: Sequence[np.ndarray],
        times: Sequence[float],
        detector: Finder,
        *,
        every: int = 1,
    ) -> Take:
        """Run ``detector`` over ``frames`` and keep those carrying one face.

        A frame with nobody in it has no face to measure. A frame with two
        has no *one* face to measure: whose pulse would it be, and whose
        stirring? Both are dropped and both are counted, so that a run
        shortened by a face coming and going is visibly shortened rather than
        quietly short.

        ``every`` is how often the detector is really asked. At its default
        of one it is asked about every frame, which is what this layer has
        always done. Past that, the detector runs on every ``every``-th
        frame and ``follow.Track`` carries its box across the gap, which
        costs 8.4 ms a frame against the detector's 106 and is the whole of
        the reason this parameter exists. **A carried box that no longer
        holds the face is not handed on at all**: that frame is counted
        among the missed, with no face found, because that is what this
        layer then knows about it.

        What a gap costs is the *landmarks*: a carried face carries the
        anchor's, moved along, and ``micro_motion`` and ``parallax`` read
        exactly the difference between those and where the points really
        went. Give them ``detected`` and not the whole take -- and read
        ``follow.py`` on what a gap does to micro-motion's own floor before
        choosing an ``every``.
        """
        if len(frames) != len(times):
            raise ValueError(
                f"{len(frames)} frames and {len(times)} times: a take needs "
                "one time for each frame"
            )
        if every < 1:
            raise ValueError(
                f"every {every} frames is no frame at all: the detector has "
                "to run on at least one in each"
            )
        kept_frames: list[np.ndarray] = []
        kept_faces: list[Face] = []
        kept_times: list[float] = []
        missed: list[tuple[float, int]] = []
        levels: list[Exposure] = []
        track: Track | None = None
        for at, (frame, when) in enumerate(zip(frames, times)):
            # The level is read from every frame, kept or dropped alike --
            # and whether the detector was asked about it or not. The
            # corridor light blowing the picture out and the detector losing
            # the face are the same instant, so a level read only from the
            # frames that were kept would miss the whole of the transition it
            # is here to find.
            #
            # Read and not corrected, here least of all. ``exposure.py`` is
            # one call away and the frames it would mend are the frames this
            # line has just measured, which is exactly the temptation: a
            # correction in front of the pulse fabricates the colour it
            # reads, and one that moves between frames invents the stirring
            # micro-motion reads. Correct the picture a person looks at and
            # the patch a face is recognised from, downstream of here.
            levels.append(look(frame))
            face: Face | None
            if at % every == 0:
                found = detector.faces(frame)
                face = found[0] if len(found) == 1 else None
                # A detection that found no single face ends the track as
                # well as dropping its own frame. There is nothing to carry
                # from a frame nobody found a face in, and carrying from an
                # older anchor across it would be reaching past the evidence.
                #
                # Not started at all where no frame will ever ask it
                # anything: at ``every == 1`` reading the frame's brightness
                # for a template costs about a millisecond a frame for
                # nothing, and -- which matters more -- this layer would
                # start reading a face's ``score`` on a
                # path where it never has, which is a behaviour change
                # dressed up as an optimisation.
                #
                # ``on`` and not the constructor: a box whose middle is
                # outside the picture is something a real detector hands
                # back at a peephole, and it is nothing to carry rather
                # than something to crash a doorbell over.
                track = (
                    Track.on(frame, face, float(when))
                    if face is not None and every > 1
                    else None
                )
                if face is None:
                    missed.append((float(when), len(found)))
            elif track is None:
                face = None
                missed.append((float(when), 0))
            else:
                face = track.carry(frame, float(when))
                if face is None:
                    # Refused, not guessed. The track itself lives on: one
                    # blurred frame is one frame, and its anchor is as good
                    # for the next frame as it was for this one.
                    missed.append((float(when), 0))
            if face is not None:
                kept_frames.append(frame)
                kept_faces.append(face)
                kept_times.append(float(when))
        return cls(
            frames=tuple(kept_frames),
            faces=tuple(kept_faces),
            times=tuple(kept_times),
            missed=tuple(missed),
            settled=_settled(levels, times),
        )

    @property
    def detected(self) -> Take:
        """The part of this run the detector itself read, landmarks and all.

        The same take wherever the detector was asked about every frame.
        Where it was not, this is the subset whose five landmarks are a
        measurement rather than the anchor's moved along -- which is what
        ``micro_motion`` and ``parallax`` have to be given, and only those
        two: ``pulse``, ``moire`` and the liveness ensemble read inside the
        box and should have the whole take.

        What was dropped is kept whole rather than filtered with the
        frames. A frame the detector never saw was not dropped out of
        *this* stretch, and counting it as dropped would make a run that
        was followed look broken.
        """
        keep = [
            index
            for index, face in enumerate(self.faces)
            if not isinstance(face, Carried)
        ]
        if len(keep) == len(self.faces):
            return self
        return Take(
            frames=tuple(self.frames[index] for index in keep),
            faces=tuple(self.faces[index] for index in keep),
            times=tuple(self.times[index] for index in keep),
            missed=self.missed,
            settled=self.settled,
        )

    def after(self, when: float | None) -> Take:
        """The same run from ``when`` on, with everything earlier left behind.

        For the frames worth measuring after the exposure has caught up:
        ``take.after(take.settled)``. What was dropped before ``when`` is left
        behind with it, since it was not dropped out of *this* stretch.

        ``settled`` is the instant this is written for and it is ``None``
        wherever nobody read the light, so ``None`` is taken here and refused
        by name rather than compared against and silently misread.
        """
        if when is None:
            raise ValueError(
                "there is no instant to read from: the light was never "
                "measured for this take"
            )
        keep = [index for index, at in enumerate(self.times) if at >= when]
        return Take(
            frames=tuple(self.frames[index] for index in keep),
            faces=tuple(self.faces[index] for index in keep),
            times=tuple(self.times[index] for index in keep),
            missed=tuple(one for one in self.missed if one[0] >= when),
            # The level holds within a band from ``settled`` onwards, so it
            # holds from any later instant too, and a stretch that begins
            # after the settle has settled from its own first frame.
            settled=(
                None
                if self.settled is None
                else max(self.settled, float(when))
            ),
        )

    @property
    def settled_part(self) -> Take:
        """The run from where its light held: what a verdict is read from.

        The take itself where the light held throughout, or where nobody
        measured it.
        """
        if self.settled is None or self.steady:
            return self
        return self.after(self.settled)

    @property
    def count(self) -> int:
        """How many frames carried a face and were kept."""
        return len(self.frames)

    @property
    def dropped(self) -> int:
        """How many frames of the run carried no single face."""
        return len(self.missed)

    @property
    def crowded(self) -> int:
        """How many of the dropped frames held more than one face."""
        return sum(1 for _, found in self.missed if found > 1)

    @property
    def empty(self) -> bool:
        """Whether nothing at all was kept."""
        return not self.frames

    @property
    def seconds(self) -> float:
        """The span of the frames that were kept, first to last.

        Of the kept frames and not of the run: a face that leaves halfway
        through must not claim the seconds it was absent for, since every
        floor downstream is a floor on the frames that were actually read.
        """
        if len(self.times) < 2:
            return 0.0
        return float(self.times[-1] - self.times[0])

    @property
    def ordered(self) -> bool:
        """Whether the kept frames' clock only ever goes forward.

        It does not always: all three of this integration's ffmpeg pipelines
        run with ``-fflags +genpts``, which manufactures timestamps across a
        reconnect, and they can repeat or go back.
        """
        clock = self._clock
        return bool(np.isfinite(clock).all() and (np.diff(clock) > 0).all())

    @property
    def step(self) -> float | None:
        """The median interval between kept frames, or ``None`` for no answer.

        The median and not the mean: a stream that stalls once leaves one
        enormous gap, and the mean would call the whole run slow for it.

        ``None`` rather than a number wherever the clock repeats or goes
        back. A median taken off such a clock can come out at nought or less,
        and a caller asking "is the step under a fifth of a second?" would be
        told yes by a run that has no rate at all.
        """
        if len(self.times) < 2 or not self.ordered:
            return None
        return float(np.median(np.diff(self._clock)))

    @property
    def gap(self) -> float | None:
        """The longest interval between two kept frames, or ``None``.

        Beside ``step`` this is the shape of the run: a gap of a few steps is
        a face lost for a moment or a stream that stalled, and a gap of many
        is two runs with a hole between them. The pulse reads the instants
        the frames were really taken at and lives with a hole; micro-motion
        reads through one as well. Both refuse when the *kept* frames are
        further apart than their own measure needs, which is ``step``.
        """
        if len(self.times) < 2 or not self.ordered:
            return None
        return float(np.diff(self._clock).max())

    @property
    def unbroken(self) -> bool:
        """Whether nothing was dropped between the first kept frame and last.

        About what this layer did, and not about what the camera sent: a
        stream that stalled for a second sent nothing to drop, and the run is
        unbroken while ``gap`` says plainly that it is not continuous.
        """
        if self.empty or not self.ordered:
            return False
        first, last = self.times[0], self.times[-1]
        return not any(first < when < last for when, _ in self.missed)

    @property
    def steady(self) -> bool:
        """Whether the light held still over every frame that was kept.

        Answered positively or not at all: a take nobody measured the light
        for answers no, so that a caller cannot read silence as calm.
        """
        return (
            self.settled is not None
            and not self.empty
            and self.times[0] >= self.settled
        )

    @property
    def why(self) -> str:
        """What this run holds, in words a person can read."""
        if self.empty:
            if not self.missed:
                return "no frames at all"
            return f"not one of {self.dropped} frames carried a single face"
        said = f"{self.count} frames over {self.seconds:.2f} s"
        if self.step is not None:
            said += f" at {1 / self.step:.1f} a second"
        else:
            said += " on a clock that repeats or goes back"
        if self.dropped:
            said += f", {self.dropped} of {self.count + self.dropped} dropped"
            if self.crowded:
                said += f" ({self.crowded} with more than one face)"
        if self.settled is None:
            said += "; nobody measured the light"
        elif self.steady:
            said += "; the light held throughout"
        else:
            said += (
                f"; the light was still settling until "
                f"{self.settled:.2f} s"
            )
        return said

    @property
    def _clock(self) -> np.ndarray:
        return np.asarray(self.times, dtype=np.float64)


def _settled(
    levels: Sequence[Exposure], times: Sequence[float]
) -> float | None:
    """The instant from which the level holds, or ``None`` for no frames.

    Walked back from the end of the run: the level has held since the
    earliest frame whose six anchors, together with every later frame's, fit
    inside a band of ``STEP`` counts. A band and not a frame-to-frame
    difference, because an exposure catching up moves by a count or two at a
    time while the picture is still wrong -- the whole of a recovery is a
    drift by that measure -- and because a band is what survives being asked
    again of a shorter stretch: any instant after the settle has settled too,
    which is what lets ``after`` say so without measuring again.

    ``STEP`` is exposure.py's own, measured there from both sides and
    confirmed here. A still scene through this camera's own gain control --
    swept over 20 to 90 frames, grain from a half count to eight, and
    exposure wobble up to the one per cent that module measured as this
    camera's most -- moves its anchors by 7 counts at the very worst. The
    corridor light moves them by 46 and 96 counts between the owner's own
    three frames. Twelve sits between, nearly twice the one and a quarter of
    the other. The margin is honest but not large: at one and a half per
    cent of wobble the same sweep reaches 11 counts, and at two per cent 14,
    where this would report a run that never settles. Two per cent is also
    where exposure.py stops calling it wobble and says the exposure really
    has changed, so the two agree about where the premise ends.

    Day and night are a step whatever the anchors do: under infrared the
    three channels carry the same light, and nothing read from colour means
    the same thing on either side of that switch. Where a scene sits exactly
    on that bar the light may flicker between the two from frame to frame and
    this will report a run that never settles, which is the safe direction
    and a dusk worth knowing about.

    A level that drifts gently past twelve counts over the run -- the sun
    coming round, a cloud -- is reported as still settling as surely as a
    switch is. That is deliberate: the pulse reads a count or two of colour,
    and a background that moved twelve is not a background it can be read
    against.
    """
    if len(levels) == 0:
        return None
    light = levels[-1].light
    low = high = _anchors(levels[-1])
    at = len(levels) - 1
    for index in range(len(levels) - 2, -1, -1):
        if levels[index].light != light:
            break
        here = _anchors(levels[index])
        wider_low = np.minimum(low, here)
        wider_high = np.maximum(high, here)
        if float((wider_high - wider_low).max()) > STEP:
            break
        low, high = wider_low, wider_high
        at = index
    return float(times[at])


def _anchors(level: Exposure) -> np.ndarray:
    """The six levels a correction would be hung on, in counts.

    Both ends of all three channels, because a light switching on moves them
    differently: the owner's blown frames have their ceilings pinned at white
    already and it is the floor that climbs 30, 78, 113.
    """
    return np.array(level.floor + level.ceiling, dtype=np.float64)
