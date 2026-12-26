"""One of three words about a few seconds of video, and why.

Four measures read the same run -- the pulse in the skin, the stirring of a
face that is never quite still, the parallax of a head turning, the moire a
panel leaves -- and a fifth answer comes from a model that judges a single
picture. This is where they are weighed, and the weighing is the whole of
the safety of this feature: **a false ``live`` is what opens a door, and a
false ``spoof`` is a person left outside.** The two are not the same size of
mistake, and the rules below are not symmetric because of it.

**The three words.** ``live`` says a living person stood there. ``spoof``
says something was held up. ``undetermined`` says neither could be shown,
and it is the honest answer far more often than either: at night, over a
short run, on a visitor standing too close for the pulse to have anything to
set a face against, whenever the measures disagree. Home Assistant is given
all three and the owner's per-person sensors turn on for the first only.

**The order, which is the design's.** Refuse for want of evidence first;
then let the single-frame model veto; then require whatever could be
measured to agree.

**The rules, and what each is for.**

1. *No measure moves a verdict toward ``live`` on its own.* Every one of
   these signals has been seen, in this project's own ledger, to reach a
   living face's score with no living face in front of it: micro-motion at
   0.87, 0.85, 0.91 and 0.95, the pulse at 0.98, each of them a confident
   measurement at the time and each a hole that had to be closed. So
   ``live`` needs the pulse **and** a second measure, and the model besides.
2. *An absent reading is not a nought.* ``Signal(score=None)`` means the
   measure could not be taken here; a score of nought means it was taken and
   found nothing. Reading the first as the second would accuse a visitor who
   never turned their head of being a photograph, which is the mistake this
   whole layer is built around. Both travel in the verdict, told apart.
3. *A low reading is never evidence against a living face* -- except from
   the parallax, which is the one measure that refuses rather than answering
   when it could not have seen a nose, so a nought from it really does mean
   "looked, and the thing is flat". A quiet pulse means a close visitor, a
   rough stream or a dozen other things, and the gap between a living face
   and a fake is 0.34 to 0.44 on the hardest clocks with fixtures whose
   blood is five to thirty times louder than a doorstep gives.
4. *The light and the clock condition what a reading is worth.* Under
   infrared the stream has no colour, the pulse abstains by design, and the
   stirring that is left reaches a living face's own score on correlated
   sensor noise. **An infrared run therefore never reaches ``live``**, and
   the stirring is not allowed to excuse a grid found in the face either.
   Off a slow clock the stirring's pairs fall closer together than the fifth
   of a second its grain subtraction needs, so below ``stir_step`` it may
   not speak for life at all.
5. *Every bar is data.* Nothing in this file decides where a reading becomes
   loud enough to mean something: ``Thresholds`` carries every one of them,
   no bar has a default here, and the module that supplies a provisional set
   is the one that also says it is provisional.

**What ``live`` costs, said plainly.** Requiring the pulse means a visitor
whose pulse could not be read is never ``live``, and the pulse refuses in
ordinary situations: a face close enough to fill its own box leaves nothing
outside it to be set against, a rim with nothing drawn on it cannot witness,
a camera sending nine frames a second needs eleven seconds of standing
still. Those visits come back ``undetermined``, and the design accepts that
-- the alternative is reaching ``live`` without the one measure a video
replayed on a screen cannot fake, which is the attack the whole feature
exists for.

**What ``spoof`` costs.** It needs an accuser: the model's veto, a panel's
grid inside the face, or a face measured flat while turning. A tiled wall
behind a head, a finely checked scarf, a face box half on a radiator grille
-- the moire's own stated mistakes -- can leave a real visitor outside. That
is the lesser harm, and it is why an accuser contradicted by a measure
speaking for life is ``undetermined`` rather than either answer.

**And what a thin run costs.** Below the floors nothing is said at all, not
even ``spoof``, and the model's veto is not heard. A photograph held up for
half a second is reported ``undetermined`` rather than ``spoof``. Nothing is
opened either way, and the alternative -- letting one model name an answer
where no temporal measure could be taken -- is the shape of the mistake rule
1 exists to stop.

**What can still reach ``live`` with nobody there.** A video of a real face,
recorded with its own blood in it, replayed on a panel fine enough to leave
no beat against this sensor, at a distance that leaves a rim to measure
against, with the single-frame model fooled: every reading is then a
recording of a living person and this layer is reading a recording
faithfully. The pulse's rim control subtracts what reaches face and
surroundings alike, and a recorded pulse reaches only the recorded face, so
it survives. That is the design's stated hard case and it is not closed
here. Nor is a bar set too low: the separations above come from fixtures
with far louder blood than a face gives, so a ``pulse_live`` calibrated
optimistically would admit the artefacts the pulse's own ledger measures at
0.19. Calibration at a real door is what settles it.

**The panel held out of the moire's reach, measured rather than argued.**
The worry is a good one and it was put as a geometry: far enough away and
the face crop falls under the 128 pixels a beat needs, so the moire stops
looking; the head subtends little angle, so the depth refuses for want of a
turn; and the corroboration this layer asks for is then left to a hand's
shake. Measured over a replay at a face 120 pixels across -- where the moire
is indeed blind -- carrying the recorded face's own blood, which the pulse
reads at 0.88:

* a hand's shake corroborates **nothing**. It moves a flat thing rigidly and
  a rigid motion is fitted out: the stirring reads 0.000 at shakes of half a
  pixel, four and fifteen. Past two pixels the pulse refuses as well,
  because a reference that is sliding cannot witness what the light does.
* the depth does **not** go blind with distance the way the moire does. It
  reads five landmarks and not pixels, and what it wants is a turn -- which
  the very stirring that would corroborate supplies. Swept, the stirring
  reaches 0.581 while the depth is still silent and 0.618 once it has
  answered, and a flat thing's answer is 0.00, which accuses.

So the verdict at every point measured is ``undetermined``, held by one of
two mechanisms with no gap between them. **But the gap is two hundredths
wide and it is a bar**: a ``stir_live`` calibrated under about 0.59 opens a
band where a replay is ``live`` with neither screen-specific measure having
spoken. Requiring the moire would be the wrong answer -- this camera's own
night frames read as a panel at 0.65 -- so what is written instead is the
constraint, beside the bar it constrains.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .conditions import DAYLIGHT, INFRARED, light_of
from .motion import micro_motion, parallax
from .pulse import pulse
from .screen import moire
from .signal import Signal
from .take import Take

LIVE = "live"
SPOOF = "spoof"
UNDETERMINED = "undetermined"

# The four measures of a run, in the order a person reads them. The
# single-frame model is not one of them: it judges one picture, it is always
# there, and it is the only one this layer is handed rather than taking.
#
# **``screen.beat`` is deliberately not among them.** It was written for this
# layer and measured against it, and it accuses a living face: a heart beats
# by swinging the colour of the skin, which is a swing of the face's own
# brightness at a rate in the band with the wall behind it still -- which is
# exactly what that measure looks for. On this file's own living-face run it
# reads 0.999, and 0.976 with the heart's band taken out of the search, since
# a line that loud leaks past the band's edge. Its own prose carries the rest
# of the numbers, and so does
# docs/superpowers/records/2026-12-26-the-beat-a-screen-leaves-in-time.md.
#
# **The depth of an approach is not among them either**, and it was not
# written: measured, a head closing along the lens's own axis deforms not at
# all in five landmarks, since the only one out of the plane is the nose and
# the nose sits at the lateral centre of a face. What the reading follows is
# the face's bearing. On the owner's own arrival it does separate her from
# flat prints carried up her path -- 2.58 of a face against a deepest 1.14 --
# but 2.58 is three times the depth a head can show at this door with nothing
# accounting for it, a panel replaying that arrival leaves 1.0 to 1.6, and
# `micro_motion` separates the same material further: 0.961 against a median
# of 0.000. A second witness that speaks only where the first already speaks,
# and falls to the same replay, is one witness counted twice. See
# docs/superpowers/records/2026-12-27-depth-from-the-approach.md.
MEASURES = ("pulse", "micro_motion", "parallax", "moire")

# How many frames of a run the light is read from when it has to be read
# again here. A median over this many says the same thing as a median over
# hundreds, and the reading costs about twenty milliseconds a frame at this
# camera's full size. Not a bar on anything measured: it is how much work to
# do, and it is the one number in this file that is not calibration's.
_ENOUGH_TO_TELL_THE_LIGHT = 15


@dataclass(frozen=True)
class Thresholds:
    """Every bar this layer uses, as data, because none of them is measured.

    **No field has a default.** A bar nobody has measured at a real door
    must not be able to arrive by accident, and a caller holding one of
    these has had to say every number in it. Where the provisional set lives,
    and how a verdict says it was judged by a provisional set, belongs with
    whatever loads them.

    The floors, on the run rather than on any reading:

    ``fewest_frames``
        How many frames carrying a face a run must hold before anything at
        all is said. The weakest of the three floors and it is kept anyway:
        frames divided by pairs is 1.02 to 1.15 on every clock this camera
        runs at, so the count says almost nothing about the clock -- but a
        burst of frames with two stragglers after it passes a median step
        and a span while holding no evidence, and every measure's statistics
        are counted over frames.
    ``shortest_run``
        The span, in seconds, from the first kept frame to the last.
    ``widest_step``
        The slowest median interval between kept frames, in seconds.
    ``widest_gap``
        The longest hole, in seconds. Past it the frames are two visits with
        a wait between them rather than one run, and every measure here
        reads straight across the hole without being able to see it.
    ``stir_step``
        The slowest clock at which the stirring may speak for a living face,
        **read off the frames the detector itself saw and not off the run**:
        where a box was carried between detections the run's step is a
        fraction of the one the measure really read, and a gate on the run's
        would let the stirring vouch off a clock this bar excludes.
        Its one guard is a comparison of frames a fifth of a second apart,
        and the pairs a slow clock offers fall closer together than that --
        0.200 s at thirty frames a second against 0.143 s at seven, which is
        a loss of more than a quarter of the only reach it has. It must not
        be wider than ``widest_step``, which would be a bar that can never
        bite written down as though it could.

    What makes a reading speak for a living face -- ``pulse_live``,
    ``stir_live``, ``parallax_live``, ``single_frame_live``.

    ``stir_live`` carries a constraint the others do not, and calibration
    has to honour it. Where the moire cannot look -- a face under about 180
    pixels, which is an ordinary distance -- the stirring is the only
    corroboration a replayed recording needs, and the one thing standing
    behind it is that a flat thing loud enough to stir is also turning
    enough for the depth to answer. Measured, the stirring reaches 0.581
    while the depth is still silent. **A ``stir_live`` under that leaves a
    band where a replay reaches ``live`` with nothing screen-specific having
    spoken at all.** Set from recordings at the door, it must be checked
    against that number again, since both sides of it are fixtures' numbers
    today.

    What makes a reading speak against a living face: ``parallax_flat`` (a
    face measured flatter than this, while turning enough for a nose to have
    shown, is a flat thing), ``moire_spoof`` (a panel's grid inside the face)
    and ``single_frame_spoof`` (the model's veto).

    ``daylight`` is the bar ``conditions.light_of`` is asked with. It is the
    caller's by that module's own ruling and is carried here so that the one
    place every bar lives really does hold every bar.

    A reading exactly at a bar counts as having reached it, and a run exactly
    at a floor counts as meeting it.
    """

    daylight: float
    fewest_frames: int
    shortest_run: float
    widest_step: float
    widest_gap: float
    stir_step: float
    pulse_live: float
    stir_live: float
    parallax_live: float
    parallax_flat: float
    moire_spoof: float
    single_frame_live: float
    single_frame_spoof: float
    #: Whether these came from a file somebody measured at a real door.
    #:
    #: The one field carrying a default, and the default is the honest one:
    #: writing thirteen numbers out by hand does not make them a
    #: calibration, so a set built anywhere but :meth:`load` says so. It
    #: travels in every verdict's conditions, because a panel reporting a
    #: verdict judged by this repository's fixtures has to be able to say
    #: "provisional" without guessing. No *bar* has a default; this is not
    #: a bar.
    measured: bool = False

    def __post_init__(self) -> None:
        for named in (
            "daylight",
            "pulse_live",
            "stir_live",
            "parallax_live",
            "parallax_flat",
            "moire_spoof",
            "single_frame_live",
            "single_frame_spoof",
        ):
            value = getattr(self, named)
            if not (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(
                    f"{named} is a bar on a score from 0 to 1, not {value!r}"
                )
        for named in ("shortest_run", "widest_step", "widest_gap",
                      "stir_step"):
            value = getattr(self, named)
            if not (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and float(value) > 0.0
            ):
                raise ValueError(
                    f"{named} is a length of time in seconds, not {value!r}"
                )
        if not (type(self.fewest_frames) is int and self.fewest_frames >= 2):
            raise ValueError(
                "fewest_frames is how many frames a run must hold and a run "
                f"of one frame has no span at all, not {self.fewest_frames!r}"
            )
        # A reading cannot be allowed to mean both things at once: a file
        # written with these crossed would call every face live and spoof
        # together, and the first rule to read it would win silently.
        if self.single_frame_spoof >= self.single_frame_live:
            raise ValueError(
                f"single_frame_spoof {self.single_frame_spoof} is not under "
                f"single_frame_live {self.single_frame_live}: one score "
                "cannot be both the model's doubt and its confidence"
            )
        if self.parallax_flat >= self.parallax_live:
            raise ValueError(
                f"parallax_flat {self.parallax_flat} is not under "
                f"parallax_live {self.parallax_live}: one depth cannot be "
                "both a flat thing and a head"
            )
        if self.stir_step > self.widest_step:
            raise ValueError(
                f"stir_step {self.stir_step} is wider than widest_step "
                f"{self.widest_step}, so no run that got this far could ever "
                "fail it: a bar that cannot bite"
            )
        if type(self.measured) is not bool:
            raise ValueError(
                "measured says whether a person recorded these at a door, "
                f"which is yes or no, not {self.measured!r}"
            )

    @classmethod
    def load(cls, path: Path | None) -> Thresholds:
        """The set written at ``path``, or the provisional one where none is.

        ``path`` is where a calibration recorded at this door would live.
        **A path with nothing at it is not an error**: until somebody
        measures this door there is no such file, and that is this feature's
        ordinary state. Both that case and ``None`` give the provisional set
        from ``const.PROVISIONAL_FACE_BARS``, marked ``measured=False``.

        A file that *is* there is held to more, not less. It must name every
        one of the thirteen bars and no others, and the bars it names go
        through the same ``__post_init__`` as any set built in code:

        * **A missing bar is refused, by name.** Half a calibration is worse
          than none -- the bars left out would quietly stay at this
          repository's fixture numbers while the rest did not, and the
          verdict would still call itself measured. The error names every
          bar that was left out, so that fixing it takes one pass.
        * **A bar nobody knows is refused, by name.** A misspelt key is a
          bar nobody set; accepting it silently would leave that bar
          provisional with nothing to say so.
        * **A file is not a way around the checks.** Bars crossed in a file
          raise exactly what bars crossed in code raise.

        Raises ``ValueError`` for anything unreadable, anything that is not
        a table of bars, and all of the above.
        """
        from ..const import PROVISIONAL_FACE_BARS

        if path is None or not path.is_file():
            return cls(**PROVISIONAL_FACE_BARS, measured=False)
        try:
            written = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
            raise ValueError(f"{path} could not be read as bars: {err}") from err
        if not isinstance(written, dict):
            raise ValueError(
                f"{path} holds {type(written).__name__}, not a table of the "
                "thirteen bars this layer judges by"
            )
        wanted = set(PROVISIONAL_FACE_BARS)
        missing = sorted(wanted - set(written))
        if missing:
            raise ValueError(
                f"{path} leaves {', '.join(missing)} unset. A calibration "
                "has to say every bar: the ones left out would stay at this "
                "repository's fixture numbers while the rest did not, and "
                "nothing would say which was which"
            )
        unknown = sorted(set(written) - wanted)
        if unknown:
            raise ValueError(
                f"{path} names {', '.join(unknown)}, which this layer does "
                "not judge by. A misspelt bar is a bar nobody set"
            )
        return cls(**{name: written[name] for name in wanted}, measured=True)


@dataclass(frozen=True)
class Verdict:
    """What was decided about one run, and everything it was decided from.

    ``name`` is ``live``, ``spoof`` or ``undetermined``, and ``why`` says in
    one sentence which rule named it.

    ``score`` is how well the case for a living person was made, from 0.0 to
    1.0 -- **not** a probability that the person is alive. It is the weakest
    of the links that case needs: the single-frame model, the two loudest
    measures that spoke for life, and the absence of a panel's grid. A
    measure that could not be taken counts as nothing toward the case, which
    is why a run with an honest reason for every refusal can carry a low
    score and still be ``undetermined`` rather than ``spoof``: the score says
    how much was shown, and the name says what to do about it.

    ``signals`` is a score per measure and ``None`` where it could not be
    taken; ``words`` is what each of them said, in words a person can read,
    and it is there for exactly the readings that are ``None``. The
    single-frame model appears in both.

    ``conditions`` is the light, the clock and what the run lost on the way.
    ``frames`` and ``seconds`` are of the stretch that was really judged,
    which is not always the stretch that arrived.
    """

    name: str
    score: float
    why: str
    signals: Mapping[str, float | None]
    words: Mapping[str, str]
    conditions: Mapping[str, object]
    frames: int
    seconds: float


def read(take: Take, light: str) -> dict[str, Signal]:
    """What the four measures make of ``take``, each on its own.

    Separated from the weighing below so that a run can be measured once and
    weighed again at other bars, which is what calibrating them means.

    Raises ``ValueError`` on a light nobody knows, and lets through whatever
    the measures raise about a run that does not hold together -- landmarks
    that change in number, a face whose box its frame does not hold. Those
    are a caller's mistake. Everything about the scene is a ``Signal``.
    """
    _check_light(light)
    # **The two measures that read landmarks get the detections only.**
    # Where a box was carried between detections its five landmarks are
    # the anchor's moved along, not a measurement -- and fed to
    # `parallax` they invent depth: measured, a flat recording went from
    # 0.355 to 0.614 against a live bar of 0.40, which is a photograph
    # reading as a person. `pulse`, `moire` and the liveness ensemble
    # read inside the box and are entitled to the whole run.
    #
    # Identical today, because nothing asks for a carried box yet. It is
    # written here so that the day something does, this is already true
    # rather than a paragraph somebody has to remember.
    spot = take.detected
    return {
        "pulse": pulse(take.frames, take.faces, take.times, light),
        "micro_motion": micro_motion(spot.faces, spot.times),
        "parallax": parallax(spot.faces, spot.times),
        "moire": moire(take.frames, take.faces),
    }


def weigh(
    take: Take,
    single_frame: float,
    light: str,
    bars: Thresholds,
    signals: Mapping[str, Signal],
    *,
    given: str | None = None,
    repeats: int = 0,
) -> Verdict:
    """Weigh readings already taken into one of three words.

    ``single_frame`` is the single-frame model's score for the face, from 0
    to 1, and ``signals`` holds one ``Signal`` under each name in
    ``MEASURES``.

    ``given`` is the light the caller had read of the whole run where that
    differs from ``light``, which is the light of the frames here, and
    ``repeats`` how many pictures delivered twice were set aside before this
    run was measured. Both are reported rather than used: a verdict that was
    reached on a relabelled or shortened run should say so, since a stream
    repeating its frames is a stream whose rate is not what it claimed.

    Raises ``ValueError`` for a caller's mistake -- an unknown light, a model
    score off the scale, a measure missing or named wrongly. Nothing about
    the scene raises.
    """
    _check_light(light)
    if given is not None:
        _check_light(given)
    single_frame = _check_single_frame(single_frame)
    _check_signals(signals)

    scores: dict[str, float | None] = {
        name: signals[name].score for name in MEASURES
    }
    scores["single_frame"] = single_frame
    words = {name: signals[name].why for name in MEASURES}
    words["single_frame"] = f"the single-frame model gives {single_frame:.2f}"
    said = {
        "signals": scores,
        "words": words,
        "conditions": _conditions(take, light, given, repeats, bars.measured),
        "frames": take.count,
        "seconds": take.seconds,
        "score": _score(scores),
    }

    thin = _thin(take, bars)
    if thin is not None:
        # Before the veto on purpose. A run that cannot carry a measurement
        # cannot carry a verdict either, and one model naming an answer where
        # no measure could be taken is the shape of mistake this layer is
        # built to refuse -- in both directions, since the thin run that
        # looks like a photograph and the thin run that looks like a face
        # are the same run.
        return Verdict(name=UNDETERMINED, why=thin, **said)

    if single_frame <= bars.single_frame_spoof:
        return Verdict(
            name=SPOOF,
            why=(
                f"the single-frame model gives {single_frame:.2f}, at or "
                f"under {bars.single_frame_spoof}: it is looking at a "
                "picture of a face rather than a face"
            ),
            **said,
        )

    against = _against(scores, bars)
    speaking = _speaking(scores, bars, light, take)
    if against and not speaking:
        return Verdict(
            name=SPOOF,
            why=f"{_list(against)}, and nothing here speaks for a living one",
            **said,
        )
    if against:
        # Both at once is not an average, it is a question nobody here can
        # answer: a living face in front of a tiled wall and a recording
        # held up in front of the lens look like this from the outside.
        return Verdict(
            name=UNDETERMINED,
            why=(
                f"the measures disagree: {_list(against)}, while "
                f"{_list(list(speaking.values()))}"
            ),
            **said,
        )

    missing = _missing(scores, words, speaking, bars, light, take)
    if missing:
        return Verdict(
            name=UNDETERMINED,
            why=f"nothing accuses this face, but {_list(missing)}",
            **said,
        )
    return Verdict(
        name=LIVE,
        why=f"{_list(list(speaking.values()))}, with nothing speaking against",
        **said,
    )


def judge(
    take: Take, single_frame: float, light: str, bars: Thresholds
) -> Verdict:
    """Measure ``take`` and weigh what comes back.

    ``single_frame`` is ``alive.Liveness.score`` for the face, ``light`` what
    ``conditions.light_of`` said of the run, and ``bars`` every number this
    layer judges by.

    Three things happen to the run before anything is measured, and all
    three are the same rule: **what is judged, what the clock says and what
    the light is called must be the same frames.**

    *The stretch.* What is judged is the part from the instant the light
    settled, where the run holds one: this corridor's timed light comes on
    with the visitor and the camera blows out for a second or two catching
    up, and every measure here reads small changes of colour or position
    that an exposure walking back through the picture fabricates wholesale.

    *The clock.* A picture delivered twice is one picture, and the stream
    sends them: all three of this integration's ffmpeg pipelines run with
    ``-fflags +genpts+igndts``, which lays an even clock over whatever
    content arrives, so a device sending every frame twice reads as a camera
    running twice as fast as it is. Measured on a run whose content comes at
    seven frames a second: the take says fourteen, and the stirring, which
    drops the repeats itself, reads its pairs 0.143 s apart. A gate on the
    take's rate therefore passed a run the measure could not safely read.
    The repeats are set aside here, once, so that the count, the span, the
    rate, every floor and every measure describe one clock.

    *The light.* The caller's label was read over the whole run, and the
    stretch kept above is exactly the part whose light was different -- that
    is what made the trim necessary. So where a run was trimmed the light is
    read again, with ``bars.daylight``, on the frames that will be judged,
    and that is the label used. Not the stricter of the two: the commonest
    arrival at this door is a dark corridor whose light snaps on with the
    visitor, where the whole run's median is the dark part and the judged
    part is lit, and taking the stricter would refuse every such visit. Both
    labels travel in the verdict's conditions.

    What that mislabelling would cost, since the pulse is not the only thing
    it touches: the rule that an infrared run never reaches ``live``, and the
    rule that the stirring may not excuse a grid at night, are both written
    on the label. Measured as it stood, a daylight-labelled infrared tail was
    still refused by the pulse's own witness -- an infrared frame has no
    colour for the rim to witness with, per-channel cast or not -- so the
    hole was latent rather than open. It is not left resting on another
    module's guard.

    Nothing is measured over a run too thin to carry a measurement, so a
    refused run comes back with every signal absent and the refusal as its
    reason -- which is the order this layer promises and not merely a saving.
    """
    _check_light(light)
    single_frame = _check_single_frame(single_frame)
    given = light
    stretch = take.settled_part
    trimmed = stretch is not take
    stretch, repeats = _distinct(stretch)
    if trimmed and not stretch.empty:
        light = light_of(_sampled(stretch.frames), bars.daylight)
    thin = _thin(stretch, bars)
    signals = (
        {name: Signal(None, thin) for name in MEASURES}
        if thin is not None
        else read(stretch, light)
    )
    return weigh(
        stretch,
        single_frame,
        light,
        bars,
        signals,
        given=given,
        repeats=repeats,
    )


def _distinct(take: Take) -> tuple[Take, int]:
    """The run with each picture delivered twice counted once, and how many.

    A frame identical to the one before it is the same frame, whatever the
    clock says, and this stream's clock is manufactured over whatever content
    arrives. Set aside here rather than inside each measure, because the
    floors, the rate reported in the conditions and the measures must all
    describe the same pictures: the stirring already drops them and reads its
    own clock, which is how the two came to disagree.

    Compared on a sparse sample of the pixels first, which costs a
    sixty-fourth of the comparison and settles all but the identical ones;
    only those are then compared in full, since "nearly the same" is an
    ordinary still scene and must be kept.
    """
    keep = [0] + [
        at
        for at in range(1, take.count)
        if not _same_picture(take.frames[at - 1], take.frames[at])
    ]
    if take.empty or len(keep) == take.count:
        return take, 0
    return (
        Take(
            frames=tuple(take.frames[at] for at in keep),
            faces=tuple(take.faces[at] for at in keep),
            times=tuple(take.times[at] for at in keep),
            missed=take.missed,
            settled=take.settled,
        ),
        take.count - len(keep),
    )


def _same_picture(before: np.ndarray, now: np.ndarray) -> bool:
    """Whether these two frames are the same picture, pixel for pixel."""
    if before.shape != now.shape:
        return False
    rough = np.array_equal(before[::8, ::8], now[::8, ::8])
    return bool(rough and np.array_equal(before, now))


def _sampled(frames: tuple[np.ndarray, ...]) -> list[np.ndarray]:
    """A handful of frames spread over the run, for reading the light from.

    The light is a median over frames and a median does not need all of them;
    reading every frame of a long run costs about twenty milliseconds each at
    this camera's full size, which is seconds of work to answer a question
    that a dozen frames answer.
    """
    step = max(1, len(frames) // _ENOUGH_TO_TELL_THE_LIGHT)
    return list(frames[::step])


def _thin(take: Take, bars: Thresholds) -> str | None:
    """Why there is too little here to say anything, or ``None``.

    Read in the quantities the measures' own floors are written in, and in
    the order a run falls apart: with no frames there is no clock, with a
    clock that goes backwards there is no span or rate worth reading, and
    with neither of those there is nothing to count.
    """
    if take.empty:
        return f"nothing was kept of this run: {take.why}"
    if not take.ordered or take.step is None or take.gap is None:
        return (
            "the clock of these frames repeats or goes back, so none of the "
            "span, the rate or the holes in this run can be read"
        )
    if take.count < bars.fewest_frames:
        return (
            f"{take.count} frames carried a face, where {bars.fewest_frames} "
            "is the fewest anything can be read from"
        )
    if take.seconds < bars.shortest_run:
        return (
            f"{take.seconds:.2f} s is a shorter span than the "
            f"{bars.shortest_run:.2f} s a measure of this run needs"
        )
    if take.step > bars.widest_step:
        return (
            f"{1 / take.step:.1f} frames a second is slower than the one "
            f"every {bars.widest_step:.2f} s a measure of this run needs"
        )
    if take.gap > bars.widest_gap:
        return (
            f"there is a gap of {take.gap:.2f} s in this run, longer than "
            f"the {bars.widest_gap:.2f} s that is still one visit"
        )
    return None


def _against(
    scores: Mapping[str, float | None], bars: Thresholds
) -> list[str]:
    """What actively accuses this face, each in words.

    Only a reading that was really taken, and only the two measures whose low
    end means something. The stirring's does not -- a person can stand still
    -- and neither does the pulse's, which falls away on a close visitor, a
    blank wall behind a head and a dozen other honest things.
    """
    said = []
    grid = scores["moire"]
    if grid is not None and grid >= bars.moire_spoof:
        said.append(
            f"a screen's own grid is in this face at {grid:.2f}"
        )
    depth = scores["parallax"]
    if depth is not None and depth <= bars.parallax_flat:
        said.append(
            f"this face turned and stayed flat, at {depth:.2f}: the depth "
            "would have shown a nose and found none"
        )
    return said


def _speaking(
    scores: Mapping[str, float | None],
    bars: Thresholds,
    light: str,
    take: Take,
) -> dict[str, str]:
    """Which measures speak for a living face, and in what words.

    By name rather than as a list of sentences, so that every rule below asks
    this one function whether a measure spoke: the bar between a reading that
    carries the verdict and one that does not is written here and nowhere
    else. Written twice it would drift, and a mutation moving one of the two
    copies by a hair showed exactly that before this was a dictionary.

    The stirring is conditioned on the light and on the clock, which is where
    rule 4 bites: under infrared it reaches a living face's own score on
    correlated sensor noise, and off a slow clock the pairs it compares fall
    closer together than the grain it subtracts needs to have been forgotten
    in. Neither is a reason to call it absent -- it was measured, and the
    number is reported -- but it is a reason not to let it vouch for anybody.
    """
    said = {}
    blood = scores["pulse"]
    if blood is not None and blood >= bars.pulse_live:
        said["pulse"] = f"the pulse reads {blood:.2f}"
    depth = scores["parallax"]
    if depth is not None and depth >= bars.parallax_live:
        said["parallax"] = f"a nose stands out of the plane at {depth:.2f}"
    stir = scores["micro_motion"]
    # The detections' clock and not the run's. The stirring is handed
    # ``take.detected``, and where a box was carried between detections the
    # run's step is a fraction of the one the measure really read -- half of
    # it at ``every=2``. A gate written on the run's would let the stirring
    # vouch for a living person off a clock this bar says is too slow for
    # the only guard it has.
    spot = take.detected
    if (
        stir is not None
        and stir >= bars.stir_live
        and light == DAYLIGHT
        and spot.step is not None
        and spot.step <= bars.stir_step
    ):
        said["micro_motion"] = f"the face stirs at {stir:.2f}"
    return said


def _missing(
    scores: Mapping[str, float | None],
    words: Mapping[str, str],
    speaking: Mapping[str, str],
    bars: Thresholds,
    light: str,
    take: Take,
) -> list[str]:
    """Everything ``live`` needs that this run has not got.

    All of them rather than the first, because a verdict that named one
    missing link would send its reader to fix that one and find the next.
    A measure that refused is quoted in its own words, since "could not be
    read" is only useful beside the reason the measure itself gave.
    """
    said = []
    if light != DAYLIGHT:
        said.append(
            "the stream is infrared, where there is no colour for a pulse "
            "and the stirring is worth no more than the sensor's own noise"
        )
    if not take.steady:
        said.append(
            "the light over these frames never settled, or nobody measured "
            "it, and a level walking through a run fabricates the very "
            "changes every measure here reads"
        )
    single_frame = _toward_the_case(scores["single_frame"])
    if single_frame < bars.single_frame_live:
        said.append(
            f"the single-frame model gives only {single_frame:.2f}, under "
            f"{bars.single_frame_live}"
        )
    if "pulse" not in speaking:
        blood = scores["pulse"]
        said.append(
            f"the pulse could not be read here ({words['pulse']})"
            if blood is None
            else (
                f"the pulse reads {blood:.2f}, under {bars.pulse_live}, "
                "which is not evidence against a living face but is not "
                "evidence for one"
            )
        )
    # The pulse is the one measure a recording of a living face cannot be
    # stripped of, and it is still not allowed to carry a verdict alone.
    if not set(speaking) - {"pulse"}:
        said.append(
            "nothing corroborates it: no measure of how this face moves "
            "spoke for a living one"
        )
    return said


def _score(scores: Mapping[str, float | None]) -> float:
    """How much of the case for a living person was actually made.

    The weakest of the links that case rests on: the model, the two loudest
    measures that could speak for life, and the absence of a panel's grid. The
    two loudest and not the loudest, so that one loud reading cannot carry a
    score any more than it can carry a verdict -- a photograph scoring 0.95
    on the stirring with nothing beside it is worth nought here.

    A measure that could not be taken counts as nothing **toward the case**,
    which is not the same as being read as a nought: it names no accuser and
    it moves no verdict. A moire that could not be taken is likewise no grid
    found, so it takes nothing off.
    """
    witnesses = sorted(
        _toward_the_case(scores[name])
        for name in ("pulse", "micro_motion", "parallax")
    )
    single_frame = _toward_the_case(scores["single_frame"])
    grid = _toward_the_case(scores["moire"])
    return max(
        0.0,
        min(single_frame, witnesses[-1], witnesses[-2], 1.0 - grid),
    )


def _toward_the_case(score: float | None) -> float:
    """What a reading is worth to the score, nought where there is none.

    Only ever called on the score, where "nothing was shown" is the honest
    reading of a measure that could not be taken. No rule about the name
    passes through here: there, the two are kept apart by name.
    """
    return 0.0 if score is None else float(score)


def _conditions(
    take: Take, light: str, given: str | None, repeats: int, measured: bool
) -> dict[str, object]:
    """The light, the clock and the bars this verdict was reached under.

    They travel with it because a verdict without them claims a certainty
    this system has not got: the same three words mean different things at
    nine frames a second in the dark and at thirty in a lit corridor.

    ``light_given`` and ``repeats`` are how the run here differs from the run
    the caller handed over, and they are reported for the same reason: an
    owner reading this afterwards can see that the light was read again and
    what it was called before, and that the stream was sending each picture
    more than once.

    ``measured`` is whether the bars this was judged by came from a file
    somebody recorded at this door. It is false until one exists, and it is
    reported rather than used: a verdict reached on this repository's
    fixture numbers is still a verdict, but a panel showing it must be able
    to call it provisional without guessing.
    """
    return {
        "light": light,
        "light_given": light if given is None else given,
        "repeats": repeats,
        "measured": measured,
        "steady": take.steady,
        "settled": take.settled,
        "rate": None if take.step is None else 1 / take.step,
        "gap": take.gap,
        "dropped": take.dropped,
        "crowded": take.crowded,
        "run": take.why,
    }


def _list(said: list[str]) -> str:
    """Several reasons as one readable clause."""
    if not said:
        return "nothing"
    if len(said) == 1:
        return said[0]
    return ", ".join(said[:-1]) + " and " + said[-1]


def _check_light(light: str) -> None:
    if light not in (DAYLIGHT, INFRARED):
        raise ValueError(
            f"the light must be {DAYLIGHT!r} or {INFRARED!r}, not {light!r}"
        )


def _check_single_frame(single_frame: float) -> float:
    if (
        isinstance(single_frame, bool)
        or not isinstance(single_frame, (int, float))
        or not math.isfinite(single_frame)
        or not 0.0 <= float(single_frame) <= 1.0
    ):
        raise ValueError(
            "the single-frame model's score is a number from 0 to 1, not "
            f"{single_frame!r}"
        )
    return float(single_frame)


def _check_signals(signals: Mapping[str, Signal]) -> None:
    given = set(signals)
    wanted = set(MEASURES)
    if given != wanted:
        missing = ", ".join(sorted(wanted - given))
        extra = ", ".join(sorted(given - wanted))
        raise ValueError(
            "a verdict is weighed from every measure at once: "
            + (f"nothing was given for {missing}. " if missing else "")
            + (f"nobody here measures {extra}." if extra else "")
        )
    for name in MEASURES:
        one = signals[name]
        if not isinstance(one, Signal):
            raise ValueError(f"{name} is not a Signal but {one!r}")
        # A reading off the shared scale is a broken measure, not a scene,
        # and it has to be stopped here rather than weighed. A number that
        # is not a number loses every comparison it is put in, so it would
        # be quietly neither a witness nor an accuser, and it would travel
        # on into the verdict's own score and out to Home Assistant, where
        # it is not something that can be written down at all.
        if one.score is not None and not (
            isinstance(one.score, (int, float))
            and not isinstance(one.score, bool)
            and math.isfinite(one.score)
            and 0.0 <= float(one.score) <= 1.0
        ):
            raise ValueError(
                f"{name} answered {one.score!r}: a measure answers with a "
                "score from 0 to 1, or None where it could not be taken"
            )
