"""Weighing four measures and a model into one of three words.

Two kinds of test live here, and they ask different questions.

**The weighing**, asked of ``weigh`` with signals made by hand. What is
under test there is the rule itself -- which combinations of readings may
reach ``live``, which may reach ``spoof``, and which are honestly neither --
and making the readings by hand is what lets every combination be swept
rather than one lucky point asserted. This project has shipped four holes
that slipped past false-case tests which existed and passed, each probing a
single value, so the false cases here are swept across the parameter.

**The wiring**, asked of ``judge`` over runs of made-up frames that the real
``pulse``, ``micro_motion``, ``parallax`` and ``moire`` really read. Those
runs are slow and few, and they are here because a rule that weighs the
wrong measure's answer would pass every test above.

**Every number asserted of a made-up run was measured with these fixtures
and is quoted where it is used.** The fixtures' blood is far louder than a
real face gives -- the pulse's own ledger puts it at five to thirty times --
so the separations here are an upper bound on a doorstep and never a
calibration. The bars below are this file's own, chosen to sit between what
these fixtures give for a living face and what they give for a flat thing.
Where the real ones go is for a real door to say, and they are data for
exactly that reason.
"""

from __future__ import annotations

import dataclasses

import itertools
import json
from dataclasses import replace

import numpy as np
import pytest

from custom_components.imou_vd1_local.const import PROVISIONAL_FACE_BARS
from custom_components.imou_vd1_local.vision.conditions import (
    DAYLIGHT,
    INFRARED,
    light_of,
)
from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.signal import Signal
from custom_components.imou_vd1_local.vision.take import Take
from custom_components.imou_vd1_local.vision import verdict as verdict_module
from custom_components.imou_vd1_local.vision.verdict import (
    LIVE,
    MEASURES,
    SPOOF,
    UNDETERMINED,
    Thresholds,
    Verdict,
    judge,
    read,
    weigh,
)

# -- the bars ---------------------------------------------------------------

# This file's own, not a calibration. ``fewest_frames`` is set above what the
# span and the step between them imply (a run of 2.0 s at 5 frames a second
# holds eleven) so that the floor on the evidence can be told from the floors
# on the clock at all: with the three set to agree, a test of one of them
# would really be testing another.
BARS = Thresholds(
    daylight=0.02,
    fewest_frames=20,
    shortest_run=2.0,
    widest_step=0.2,
    widest_gap=0.5,
    stir_step=0.1,
    pulse_live=0.5,
    stir_live=0.6,
    parallax_live=0.4,
    parallax_flat=0.1,
    moire_spoof=0.5,
    single_frame_live=0.7,
    single_frame_spoof=0.3,
)

# A reading well clear of each bar, so that a test moving one signal is not
# quietly moved by another.
LOUD = {"pulse": 0.9, "micro_motion": 0.9, "parallax": 0.8, "moire": 0.0}
QUIET = {"pulse": 0.05, "micro_motion": 0.02, "parallax": 0.0, "moire": 0.05}


def signals(**given: float | None) -> dict[str, Signal]:
    """The four measures, absent unless a score is given for them.

    ``None`` means the measure could not be taken here, which is what the
    four really answer when they refuse, and never the same thing as a score
    of nought.
    """
    unknown = set(given) - set(MEASURES)
    assert not unknown, f"no such measure: {unknown}"
    return {
        name: (
            Signal(given[name], f"{name} read {given[name]}")
            if name in given and given[name] is not None
            else Signal(None, f"{name} could not be measured here")
        )
        for name in MEASURES
    }


def living() -> dict[str, Signal]:
    """Every measure speaking for a living face."""
    return signals(**LOUD)


# -- runs made by hand, for the rules that read only the clock --------------


def frames_of(count: int) -> list[np.ndarray]:
    """Pictures of nothing, large enough to hold a face's box."""
    return [np.full((24, 24, 3), 120, np.uint8) for _ in range(count)]


def faces_of(count: int) -> list[Face]:
    """One face a frame, never moving: the clock is what these runs test."""
    marks = np.array(
        [[9.0, 9.0], [15.0, 9.0], [12.0, 12.0], [10.0, 15.0], [14.0, 15.0]]
    )
    return [Face(box=(6, 6, 12, 12), score=0.9, landmarks=marks)
            for _ in range(count)]


def run(
    count: int = 60,
    step: float = 1 / 30,
    start: float = 0.0,
    settled: float | None = 0.0,
    times: list[float] | None = None,
    missed: tuple[tuple[float, int], ...] = (),
) -> Take:
    """A take of ``count`` frames, with no picture worth measuring in it."""
    when = times if times is not None else [
        start + at * step for at in range(count)
    ]
    return Take(
        frames=tuple(frames_of(len(when))),
        faces=tuple(faces_of(len(when))),
        times=tuple(when),
        missed=missed,
        settled=settled,
    )


# A run with room to spare over every floor below, so that a test moving one
# thing is not quietly refused for another: 70 frames over 2.3 s at thirty a
# second, no holes, the light settled before the first of them.
LONG = run(count=70)


# -- runs of made-up pictures, which the real measures really read ----------

HEAD = np.array(
    [[-30.0, 30.0, 0.0],
     [30.0, 30.0, 0.0],
     [0.0, 0.0, 28.0],
     [-25.0, -35.0, 0.0],
     [25.0, -35.0, 0.0]]
)
# The same five points with the nose put back in the plane of the others:
# a print of that face, which is what a flat thing is.
PRINT = HEAD.copy()
PRINT[2, 2] = 0.0


def _project(
    model: np.ndarray,
    turn: float,
    centre: tuple[float, float],
    away: float,
    focal: float = 800.0,
) -> np.ndarray:
    """The five points as a pinhole at ``away`` millimetres really draws them.

    Through the divide by depth, so that a nose really does swing further
    than an ear and a flat thing really does not.
    """
    angle = np.radians(turn)
    spun = np.column_stack([
        model[:, 0] * np.cos(angle) + model[:, 2] * np.sin(angle),
        model[:, 1],
        -model[:, 0] * np.sin(angle) + model[:, 2] * np.cos(angle),
    ])
    depth = away - spun[:, 2]
    return np.column_stack([
        centre[0] + focal * spun[:, 0] / depth,
        centre[1] - focal * spun[:, 1] / depth,
    ])


def visit(
    shape: tuple[int, int] = (210, 240),
    box: tuple[int, int, int, int] = (60, 45, 120, 120),
    count: int = 150,
    fps: float = 30.0,
    beat: float = 1.2,
    stir: float = 0.012,
    turn: float = 25.0,
    model: np.ndarray = HEAD,
    away: float = 600.0,
    grid: float = 0.0,
    shake: float = 0.0,
    seed: int = 7,
) -> Take:
    """A run of made-up frames with a face in the middle of each.

    The picture carries the colour the pulse reads: an oval of skin whose
    green and red lean with ``beat``, on a wall with colour of its own, which
    is what the pulse needs outside the box to tell light from blood. The
    landmarks carry the geometry: five points of a head turned ``turn``
    degrees and back, drawn through a real pinhole, with a slow stirring of
    ``stir`` of a face on top and a fifth of a pixel of detector grain under
    it. The two are drawn independently because nothing here renders a head.

    ``grid`` lays a regular ripple over the face, which is what a panel
    photographed by a sensor leaves. ``shake`` slides the whole thing --
    picture, box and landmarks together -- which is all a hand holding a flat
    thing can do to it.
    """
    scatter = np.random.default_rng(seed)
    times = [at / fps for at in range(count)]
    rows, cols = np.indices(shape)
    x, y, width, height = box
    wall = np.zeros((*shape, 3), np.float64)
    wall[:, :, 0], wall[:, :, 1], wall[:, :, 2] = 70, 95, 130
    wall += scatter.normal(0, 18, (*shape, 3))
    ripple = grid * 128 * np.sin(2 * np.pi * 0.31 * (rows + cols))
    swing = turn * np.sin(np.pi * np.arange(count) / max(count - 1, 1))
    clock = np.array(times)
    held = (
        shake * np.stack(
            [np.sin(2 * np.pi * 0.7 * clock),
             np.sin(2 * np.pi * 0.5 * clock + 1.0)], axis=1
        ) + scatter.normal(0, shake / 3, (count, 2))
        if shake
        else np.zeros((count, 2))
    )
    wander = scatter.uniform(0.35, 0.9, (5, 2))
    phase = scatter.uniform(0, 2 * np.pi, (5, 2))
    skin_tone = np.array((120.0, 135.0, 165.0))
    grain = scatter.normal(0, 6, (*shape, 3))
    pictures, faces = [], []
    for at, when in enumerate(times):
        across, down = held[at]
        left, top = x + across, y + down
        face = (
            ((rows - (top + height / 2)) / (height / 2)) ** 2
            + ((cols - (left + width / 2)) / (width / 2)) ** 2
        ) <= 1.0
        picture = wall.copy()
        picture[face] = skin_tone + grain[face] + np.array(
            [0.0, 2.5, 1.0]
        ) * np.sin(2 * np.pi * beat * when)
        if grid:
            picture[face] += ripple[face][:, None]
        picture += scatter.normal(0, 1.0, picture.shape)
        pictures.append(np.clip(picture, 0, 255).astype(np.uint8))
        centre = (left + width / 2, top + height / 2)
        marks = _project(model, swing[at], centre, away)
        size = float(np.abs(marks - marks.mean(axis=0)).max())
        marks = marks + stir * size * np.sin(
            2 * np.pi * wander * when + phase
        ) + scatter.normal(0, 0.02, (5, 2))
        faces.append(
            Face(
                box=(int(round(left)), int(round(top)), width, height),
                score=0.9,
                landmarks=marks,
            )
        )
    return Take(
        frames=tuple(pictures),
        faces=tuple(faces),
        times=tuple(times),
        settled=0.0,
    )


# Built once: a hundred and fifty frames read four ways is the slowest thing
# in this file by a long way.
LIVING = visit()
FLAT = visit(beat=0.0, stir=0.0, model=PRINT, seed=11)
PANEL = visit(
    shape=(380, 420),
    box=(90, 70, 240, 240),
    count=30,
    fps=10.0,
    beat=0.0,
    stir=0.0,
    turn=0.0,
    model=PRINT,
    grid=0.07,
    seed=3,
)


# -- what a run must hold before anything is said --------------------------


def test_a_run_with_too_few_frames_is_undetermined_whatever_the_signals():
    """The headline rule: thin evidence is never ``live``, nor ``spoof``.

    Swept over every combination of the four measures rather than asserted
    with one set: the rule is about the run and must not be reachable round
    by any reading at all.
    """
    thin = run(count=BARS.fewest_frames - 1, step=0.12)
    assert thin.seconds >= BARS.shortest_run
    assert thin.step is not None and thin.step <= BARS.widest_step
    for pulse_at, stir_at, depth_at, grid_at in itertools.product(
        (None, 0.0, 0.95), (None, 0.0, 0.95),
        (None, 0.0, 0.9), (None, 0.0, 0.95),
    ):
        for single in (0.0, 0.5, 1.0):
            got = weigh(
                thin,
                single,
                DAYLIGHT,
                BARS,
                signals(
                    pulse=pulse_at,
                    micro_motion=stir_at,
                    parallax=depth_at,
                    moire=grid_at,
                ),
            )
            assert got.name == UNDETERMINED, (
                f"{pulse_at} {stir_at} {depth_at} {grid_at} {single}: "
                f"{got.name} -- {got.why}"
            )
            assert "frames" in got.why


def test_each_floor_refuses_on_its_own_side_and_lets_the_other_side_through():
    """One either side of every floor, with every signal saying life.

    Each floor is swept alone: the run that fails it meets the other three,
    so that a floor quietly doing nothing would show as a run reaching
    ``live`` where its own bar says it should not.
    """
    cases = (
        ("frames", run(count=BARS.fewest_frames - 1, step=0.12),
         run(count=BARS.fewest_frames, step=0.12)),
        ("span", run(count=60, step=0.01), run(count=60, step=0.04)),
        ("second", run(count=60, step=0.25), run(count=60, step=0.1)),
        ("gap", run(times=[at * 0.05 for at in range(40)] + [2.6]),
         run(times=[at * 0.05 for at in range(40)] + [2.3])),
    )
    for named, refused, admitted in cases:
        short = weigh(refused, 0.95, DAYLIGHT, BARS, living())
        assert short.name == UNDETERMINED, f"{named}: {short.why}"
        assert named in short.why, f"{named}: {short.why}"
        past = weigh(admitted, 0.95, DAYLIGHT, BARS, living())
        assert past.name == LIVE, f"{named}: {past.why}"


def test_a_run_exactly_at_a_floor_is_admitted_rather_than_refused():
    """The convention, pinned where a clock can hold the number exactly.

    Sixteenths of a second are exact in binary and fifths are not, so these
    are the spans and steps that can be asked of a bar at all. A run at the
    bar meets it; the refusals above are of runs the other side of it.
    """
    span = run(times=[at * 0.0625 for at in range(33)])
    assert span.seconds == BARS.shortest_run
    assert weigh(span, 0.95, DAYLIGHT, BARS, living()).name == LIVE
    exact = replace(BARS, widest_step=0.0625, stir_step=0.0625)
    assert span.step == exact.widest_step
    assert weigh(span, 0.95, DAYLIGHT, exact, living()).name == LIVE
    assert run(count=BARS.fewest_frames, step=0.12).count == BARS.fewest_frames


def test_a_clock_that_repeats_or_goes_back_is_refused():
    back = run(
        times=[0.0, 0.1, 0.2, 0.15]
        + [0.3 + at * 0.05 for at in range(40)]
    )
    got = weigh(back, 0.95, DAYLIGHT, BARS, living())
    assert got.name == UNDETERMINED
    assert "clock" in got.why


def test_a_run_that_kept_nothing_is_undetermined_and_says_so():
    """And says it in the run's own words, not in the next guard's.

    An empty run has a clock that neither repeats nor goes forward, so every
    later guard will refuse it too, each for a reason that is true of an
    empty list and not of this run. What the owner is told is why nothing
    was kept.
    """
    empty = Take(frames=(), faces=(), times=(), missed=((0.0, 0), (0.1, 2)))
    got = weigh(empty, 0.95, DAYLIGHT, BARS, living())
    assert got.name == UNDETERMINED
    assert got.frames == 0
    assert empty.why in got.why
    assert "carried a single face" in got.why


# -- the single-frame model -------------------------------------------------


def test_the_single_frame_model_calling_it_a_photograph_outweighs_the_rest():
    """One model saying "screen" is a reason to stop, not a vote to average.

    Swept over every other reading, including the loudest pulse this layer
    can see: a mean of five numbers would reach ``live`` over most of this
    sweep, which is the mutation it exists to kill.
    """
    for pulse_at, stir_at, depth_at in itertools.product(
        (None, 0.99), (None, 0.99), (None, 0.99)
    ):
        got = weigh(
            LONG,
            BARS.single_frame_spoof,
            DAYLIGHT,
            BARS,
            signals(pulse=pulse_at, micro_motion=stir_at, parallax=depth_at),
        )
        assert got.name == SPOOF, f"{pulse_at} {stir_at} {depth_at}: {got.why}"
        assert "model" in got.why


def test_the_single_frame_model_is_swept_across_its_own_scale():
    """Where the veto bites and where it does not, across the whole scale."""
    for single in np.linspace(0.0, 1.0, 41):
        got = weigh(LONG, float(single), DAYLIGHT, BARS, living())
        if single <= BARS.single_frame_spoof:
            assert got.name == SPOOF, f"{single}: {got.why}"
        elif single >= BARS.single_frame_live:
            assert got.name == LIVE, f"{single}: {got.why}"
        else:
            assert got.name == UNDETERMINED, f"{single}: {got.why}"


def test_a_confident_model_is_not_a_living_person_by_itself():
    """The model is necessary for ``live`` and nowhere near sufficient."""
    got = weigh(LONG, 1.0, DAYLIGHT, BARS, signals())
    assert got.name == UNDETERMINED
    assert got.score == 0.0


# -- absent is not nought ---------------------------------------------------


def test_a_signal_that_could_not_be_measured_is_absent_not_zero():
    """The brief's own: an infrared run has no pulse to read, and says so."""
    got = judge(LIVING, 0.9, INFRARED, BARS)
    assert got.signals["pulse"] is None and got.name != SPOOF
    assert "infrared" in got.words["pulse"]


def test_a_face_that_never_turned_is_not_a_flat_one():
    """A refused depth and a measured nought must not share an answer.

    This is where reading an absent signal as nought would show: a visitor
    who never turns their head would be accused of being a photograph.
    """
    never = weigh(LONG, 0.95, DAYLIGHT, BARS, signals(parallax=None))
    flat = weigh(LONG, 0.95, DAYLIGHT, BARS, signals(parallax=0.0))
    assert never.name == UNDETERMINED, never.why
    assert flat.name == SPOOF, flat.why
    assert never.signals["parallax"] is None
    assert flat.signals["parallax"] == 0.0


def test_an_absent_reading_is_told_from_a_nought_at_any_bar_at_all():
    """The distinction cannot rest on where a bar happens to sit.

    With an accusing bar at nought -- the strictest a file could be written
    with, where any grid at all is a screen -- a measure that found no grid
    is still a measure that found one, and a measure that could not look is
    still no evidence of anything.
    """
    strict = replace(BARS, moire_spoof=0.0)
    looked = weigh(LONG, 0.95, DAYLIGHT, strict, signals(moire=0.0))
    could_not = weigh(LONG, 0.95, DAYLIGHT, strict, signals(moire=None))
    assert looked.name == SPOOF, looked.why
    assert could_not.name == UNDETERMINED, could_not.why
    assert could_not.signals["moire"] is None


def test_a_measure_that_refused_leaves_its_reason_in_the_verdict():
    got = weigh(
        LONG,
        0.95,
        DAYLIGHT,
        BARS,
        {
            **signals(micro_motion=0.9),
            "pulse": Signal(None, "the rim of the face's box is too blank"),
        },
    )
    assert got.signals["pulse"] is None
    assert "too blank" in got.words["pulse"]
    assert "too blank" in got.why


# -- the night --------------------------------------------------------------


def test_an_infrared_run_cannot_reach_live_on_the_remaining_signals_alone():
    """Swept over every combination the three remaining measures can give.

    At night the pulse abstains by design, and the stirring that is left is
    at its weakest exactly where it is most load-bearing: the ledger has
    correlated detector noise reaching 0.95 there, which is a living face's
    own score. So no combination of what remains may reach ``live``.
    """
    for stir_at, depth_at, grid_at, single in itertools.product(
        (None, 0.0, 0.6, 0.99),
        (None, 0.0, 0.4, 0.99),
        (None, 0.0, 0.49, 0.99),
        (0.4, 0.7, 0.95, 1.0),
    ):
        got = weigh(
            LONG,
            single,
            INFRARED,
            BARS,
            signals(
                micro_motion=stir_at, parallax=depth_at, moire=grid_at
            ),
        )
        assert got.name != LIVE, (
            f"{stir_at} {depth_at} {grid_at} {single}: {got.why}"
        )


def test_an_infrared_run_may_still_be_called_a_spoof():
    """Refusing ``live`` at night does not mean refusing to look."""
    got = weigh(LONG, 0.95, INFRARED, BARS, signals(moire=0.95))
    assert got.name == SPOOF
    veto = weigh(LONG, 0.1, INFRARED, BARS, signals())
    assert veto.name == SPOOF


def test_the_night_says_why_it_could_not_reach_live():
    got = weigh(
        LONG, 0.95, INFRARED, BARS, signals(micro_motion=0.99, parallax=0.99)
    )
    assert got.name == UNDETERMINED
    assert "infrared" in got.why


# -- stillness, and low readings in general ---------------------------------


def test_stillness_alone_does_not_make_a_photograph():
    """A quiet scene, a close visitor and a refusal look alike from outside.

    Swept across the whole of the stirring scale with nothing else measured:
    neither end of it may name a verdict on its own.
    """
    for stir_at in np.linspace(0.0, 1.0, 21):
        got = weigh(
            LONG, 0.95, DAYLIGHT, BARS, signals(micro_motion=float(stir_at))
        )
        assert got.name == UNDETERMINED, f"{stir_at}: {got.why}"


def test_a_low_reading_is_never_read_as_evidence_against_a_living_face():
    """Every measure but the depth, swept low, with nothing to corroborate.

    The depth is the one measure that refuses rather than answering when it
    could not have seen a nose, so a nought from it really is "looked, and
    the thing is flat". The others have no such guard and their low end
    means a hundred harmless things.
    """
    for name in ("pulse", "micro_motion", "moire"):
        for low in np.linspace(0.0, 0.3, 7):
            got = weigh(
                LONG, 0.95, DAYLIGHT, BARS, signals(**{name: float(low)})
            )
            assert got.name == UNDETERMINED, f"{name} {low}: {got.why}"


def test_a_pulse_nobody_could_read_does_not_convict_the_face_it_came_from():
    got = weigh(
        LONG,
        0.95,
        DAYLIGHT,
        BARS,
        signals(pulse=None, micro_motion=0.95, parallax=0.9),
    )
    assert got.name == UNDETERMINED
    assert got.name != SPOOF


# -- what may reach live ----------------------------------------------------


def test_every_signal_agreeing_on_a_living_face_says_live():
    got = weigh(LONG, 0.95, DAYLIGHT, BARS, living())
    assert got.name == LIVE
    assert got.score > 0.0
    assert got.frames == LONG.count
    for name in MEASURES:
        assert got.signals[name] == LOUD[name]


def test_no_single_signal_reaching_its_bar_can_make_a_verdict_live():
    """The whole lattice of readings, against the rules written down for it.

    Every combination of absent, under the bar and over it for the four
    measures, against three readings of the model, in both lights. The
    assertions are the rules themselves rather than a list of expected
    answers, so a rule that changes shows here and nowhere else:

    * ``live`` needs daylight, a settled light, the model, a pulse that was
      really read, and a second measure that was really read;
    * ``spoof`` needs the model's veto or a measure actively accusing;
    * nothing with an accuser in it is ever ``live``.
    """
    seen = {LIVE: 0, SPOOF: 0, UNDETERMINED: 0}
    for pulse_at, stir_at, depth_at, grid_at, single, light in (
        itertools.product(
            (None, 0.1, 0.9),
            (None, 0.1, 0.9),
            (None, 0.05, 0.6),
            (None, 0.1, 0.9),
            (0.1, 0.5, 0.95),
            (DAYLIGHT, INFRARED),
        )
    ):
        got = weigh(
            LONG,
            single,
            light,
            BARS,
            signals(
                pulse=pulse_at,
                micro_motion=stir_at,
                parallax=depth_at,
                moire=grid_at,
            ),
        )
        seen[got.name] += 1
        said = f"{pulse_at} {stir_at} {depth_at} {grid_at} {single} {light}"
        accused = (
            (grid_at is not None and grid_at >= BARS.moire_spoof)
            or (depth_at is not None and depth_at <= BARS.parallax_flat)
        )
        witnessed = (
            (pulse_at is not None and pulse_at >= BARS.pulse_live)
            or (depth_at is not None and depth_at >= BARS.parallax_live)
            or (
                light == DAYLIGHT
                and stir_at is not None
                and stir_at >= BARS.stir_live
            )
        )
        if got.name == LIVE:
            assert light == DAYLIGHT, said
            assert single >= BARS.single_frame_live, said
            assert pulse_at is not None and pulse_at >= BARS.pulse_live, said
            assert not accused, said
            corroborated = (
                (stir_at is not None and stir_at >= BARS.stir_live)
                or (depth_at is not None and depth_at >= BARS.parallax_live)
            )
            assert corroborated, said
        if got.name == SPOOF:
            assert single <= BARS.single_frame_spoof or (
                accused and not witnessed
            ), said
    assert all(seen[name] for name in seen), seen


def test_a_pulse_with_nothing_to_corroborate_it_is_not_enough():
    """No measure moves a verdict toward ``live`` on its own, this one last.

    The pulse is the signal a replayed video cannot fake, and it is still
    not allowed to carry a verdict by itself: its own ledger puts the gap
    between a living face and a fake at 0.34 to 0.44 on the hardest clocks,
    measured with blood far louder than a doorstep gives.
    """
    for pulse_at in np.linspace(0.5, 1.0, 11):
        got = weigh(
            LONG, 0.99, DAYLIGHT, BARS, signals(pulse=float(pulse_at))
        )
        assert got.name == UNDETERMINED, f"{pulse_at}: {got.why}"
        assert "corroborate" in got.why


def test_either_corroborating_measure_is_enough_beside_the_pulse():
    stirred = weigh(
        LONG, 0.95, DAYLIGHT, BARS, signals(pulse=0.9, micro_motion=0.7)
    )
    turned = weigh(
        LONG, 0.95, DAYLIGHT, BARS, signals(pulse=0.9, parallax=0.5)
    )
    assert stirred.name == LIVE and turned.name == LIVE


def test_stirring_read_off_too_slow_a_clock_cannot_corroborate_anything():
    """A slower camera is a shorter reach for the one guard stirring has.

    The pairs it compares are a fifth of a second apart at thirty frames a
    second and a seventh at seven, so the grain it takes off has had less
    time to forget itself exactly where the stirring is most needed.
    """
    slow = run(count=30, step=0.15)
    assert slow.step is not None and slow.step > BARS.stir_step
    assert slow.step <= BARS.widest_step
    got = weigh(
        slow, 0.95, DAYLIGHT, BARS, signals(pulse=0.9, micro_motion=0.95)
    )
    assert got.name == UNDETERMINED, got.why
    quick = weigh(
        run(count=120, step=1 / 30),
        0.95,
        DAYLIGHT,
        BARS,
        signals(pulse=0.9, micro_motion=0.95),
    )
    assert quick.name == LIVE


def test_the_stirring_is_gated_on_the_clock_it_was_actually_read_from():
    """It reads the detections, so it is held to their interval.

    A carried box's landmarks are the anchor's moved along; the measure
    never saw the frames between, and must not be credited for them. Where
    the box is carried every second frame, the whole run's step is half the
    detections' -- 0.079 s against 0.159 s here -- and a gate written on the
    run's would let the stirring vouch for a living person off a clock the
    bar says is too slow for it.
    """
    from custom_components.imou_vd1_local.vision.follow import Carried

    made = run(count=40, step=1 / 12.6)
    faces = tuple(
        one
        if at % 2 == 0
        else Carried(
            box=one.box, score=one.score, landmarks=one.landmarks,
            held=0.9, since=1,
        )
        for at, one in enumerate(made.faces)
    )
    carried = dataclasses.replace(made, faces=faces)
    assert carried.step is not None and carried.step <= BARS.stir_step
    spot = carried.detected
    assert spot.step is not None and spot.step > BARS.stir_step
    assert spot.step <= BARS.widest_step

    got = weigh(
        carried, 0.95, DAYLIGHT, BARS, signals(pulse=0.9, micro_motion=0.95)
    )
    assert got.name == UNDETERMINED, got.why
    assert "nothing corroborates it" in got.why
    # And the same run with every box the detector's own, where the clock
    # the measure read really is the run's, still reaches `live`.
    whole = weigh(
        made, 0.95, DAYLIGHT, BARS, signals(pulse=0.9, micro_motion=0.95)
    )
    assert whole.name == LIVE, whole.why


def test_a_reading_exactly_at_its_bar_counts_as_having_reached_it():
    """The convention, pinned on every bar a reading is held to.

    One side of each of these is a rule and the other is the same rule with
    a hair's breadth taken off it; the hair is where a calibrated file's
    numbers will land, so it is said once here and nowhere left to chance.
    """
    at_the_bar = weigh(
        LONG,
        BARS.single_frame_live,
        DAYLIGHT,
        BARS,
        signals(pulse=BARS.pulse_live, micro_motion=BARS.stir_live),
    )
    assert at_the_bar.name == LIVE, at_the_bar.why
    turned = weigh(
        LONG,
        BARS.single_frame_live,
        DAYLIGHT,
        BARS,
        signals(pulse=BARS.pulse_live, parallax=BARS.parallax_live),
    )
    assert turned.name == LIVE, turned.why
    accused = weigh(
        LONG, 0.95, DAYLIGHT, BARS, signals(moire=BARS.moire_spoof)
    )
    assert accused.name == SPOOF, accused.why
    flat = weigh(
        LONG, 0.95, DAYLIGHT, BARS, signals(parallax=BARS.parallax_flat)
    )
    assert flat.name == SPOOF, flat.why
    vetoed = weigh(LONG, BARS.single_frame_spoof, DAYLIGHT, BARS, living())
    assert vetoed.name == SPOOF, vetoed.why


def test_a_light_that_never_settled_cannot_reach_live():
    """A step in the light moves every measure at once; prefer refusing."""
    moving = Take(
        frames=tuple(frames_of(70)),
        faces=tuple(faces_of(70)),
        times=tuple(at / 30 for at in range(70)),
        settled=1.5,
    )
    assert not moving.steady
    got = weigh(moving, 0.95, DAYLIGHT, BARS, living())
    assert got.name == UNDETERMINED
    assert "light" in got.why


def test_a_run_nobody_read_the_light_for_cannot_reach_live():
    """Silence is not calm: a take with no reading says so by answering no."""
    unmeasured = Take(
        frames=tuple(frames_of(70)),
        faces=tuple(faces_of(70)),
        times=tuple(at / 30 for at in range(70)),
        settled=None,
    )
    got = weigh(unmeasured, 0.95, DAYLIGHT, BARS, living())
    assert got.name == UNDETERMINED
    assert "light" in got.why


# -- what may reach spoof ---------------------------------------------------


def test_a_screen_in_the_face_with_nothing_speaking_for_life_is_a_spoof():
    for grid_at in np.linspace(BARS.moire_spoof, 1.0, 6):
        got = weigh(
            LONG, 0.95, DAYLIGHT, BARS, signals(moire=float(grid_at))
        )
        assert got.name == SPOOF, f"{grid_at}: {got.why}"
        assert "screen" in got.why


def test_a_screen_contradicted_by_a_pulse_is_neither_answer():
    """Disagreement is ``undetermined``: a face in front of a tiled wall."""
    got = weigh(
        LONG, 0.95, DAYLIGHT, BARS, signals(moire=0.95, pulse=0.9)
    )
    assert got.name == UNDETERMINED
    assert "disagree" in got.why


def test_a_screen_at_night_is_not_excused_by_stirring():
    """What stirring is worth at night is exactly what cannot excuse a grid."""
    got = weigh(
        LONG, 0.95, INFRARED, BARS, signals(moire=0.95, micro_motion=0.99)
    )
    assert got.name == SPOOF, got.why


def test_a_flat_face_measured_as_flat_is_a_spoof():
    for depth_at in np.linspace(0.0, BARS.parallax_flat, 5):
        got = weigh(
            LONG, 0.95, DAYLIGHT, BARS, signals(parallax=float(depth_at))
        )
        assert got.name == SPOOF, f"{depth_at}: {got.why}"
        assert "flat" in got.why


def test_the_band_between_flat_and_deep_names_neither_answer():
    for depth_at in np.linspace(0.15, 0.35, 5):
        got = weigh(
            LONG, 0.95, DAYLIGHT, BARS, signals(parallax=float(depth_at))
        )
        assert got.name == UNDETERMINED, f"{depth_at}: {got.why}"


# -- the score --------------------------------------------------------------


def test_one_loud_signal_cannot_raise_the_score():
    """The case needs two measures, so the score is read from two."""
    alone = weigh(LONG, 0.99, DAYLIGHT, BARS, signals(micro_motion=1.0))
    assert alone.score == 0.0
    paired = weigh(
        LONG, 0.99, DAYLIGHT, BARS, signals(micro_motion=1.0, pulse=0.8)
    )
    assert paired.score == pytest.approx(0.8)


def test_the_score_is_no_higher_than_the_model_that_judged_the_picture():
    got = weigh(LONG, 0.42, DAYLIGHT, BARS, living())
    assert got.score == pytest.approx(0.42)


def test_a_grid_found_in_the_face_pulls_the_score_down():
    clear = weigh(LONG, 0.95, DAYLIGHT, BARS, signals(pulse=0.9, parallax=0.8))
    screened = weigh(
        LONG,
        0.95,
        DAYLIGHT,
        BARS,
        signals(pulse=0.9, parallax=0.8, moire=0.95),
    )
    assert screened.score < clear.score
    assert screened.score == pytest.approx(0.05)


def test_a_moire_nobody_could_read_does_not_pull_the_score_down():
    """Absent is not nought here either: no grid found is not "no grid"."""
    got = weigh(LONG, 0.95, DAYLIGHT, BARS, signals(pulse=0.9, parallax=0.8))
    assert got.signals["moire"] is None
    assert got.score == pytest.approx(0.8)


# -- what the verdict carries ----------------------------------------------


def test_the_verdict_says_how_many_frames_and_seconds_it_used():
    short = run(count=45, step=0.05, missed=((0.4, 0), (0.5, 2)))
    got = weigh(short, 0.95, DAYLIGHT, BARS, living())
    assert got.frames == 45
    assert got.seconds == pytest.approx(2.2)
    assert got.conditions["dropped"] == 2
    assert got.conditions["crowded"] == 1


def test_the_conditions_travel_with_the_verdict():
    got = weigh(LONG, 0.95, INFRARED, BARS, living())
    assert got.conditions["light"] == INFRARED
    assert got.conditions["steady"] is True
    assert got.conditions["rate"] == pytest.approx(30.0)
    assert got.conditions["gap"] == pytest.approx(1 / 30)
    assert got.conditions["settled"] == 0.0


def test_the_verdict_names_every_measure_including_the_absent_ones():
    got = weigh(LONG, 0.95, DAYLIGHT, BARS, signals(pulse=0.9))
    assert set(got.signals) == {*MEASURES, "single_frame"}
    assert set(got.words) == {*MEASURES, "single_frame"}
    assert got.signals["single_frame"] == pytest.approx(0.95)
    for name in MEASURES:
        assert got.words[name]
    assert got.signals["micro_motion"] is None


def test_a_verdict_is_one_of_three_words_and_never_another():
    for pulse_at, grid_at, single in itertools.product(
        (None, 0.0, 0.9), (None, 0.0, 0.9), (0.0, 0.5, 1.0)
    ):
        got = weigh(
            LONG,
            single,
            DAYLIGHT,
            BARS,
            signals(pulse=pulse_at, moire=grid_at),
        )
        assert got.name in (LIVE, SPOOF, UNDETERMINED)
        assert 0.0 <= got.score <= 1.0


# -- a caller's mistakes ----------------------------------------------------


def test_a_light_nobody_knows_is_a_callers_mistake():
    with pytest.raises(ValueError, match="dusk"):
        weigh(LONG, 0.9, "dusk", BARS, signals())
    with pytest.raises(ValueError, match="dusk"):
        judge(LONG, 0.9, "dusk", BARS)


def test_a_model_score_off_the_scale_is_a_callers_mistake():
    for wrong in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="single-frame"):
            weigh(LONG, wrong, DAYLIGHT, BARS, signals())


def test_a_measure_nobody_handed_over_is_refused_by_name():
    short = signals()
    del short["moire"]
    with pytest.raises(ValueError, match="moire"):
        weigh(LONG, 0.9, DAYLIGHT, BARS, short)
    with pytest.raises(ValueError, match="hairstyle"):
        weigh(
            LONG,
            0.9,
            DAYLIGHT,
            BARS,
            {**signals(), "hairstyle": Signal(1.0, "")},
        )


def test_a_measure_answering_off_the_scale_is_refused_rather_than_weighed():
    """A reading that is not a score is a broken measure, not a scene.

    A number that is not a number loses every comparison, so it would be
    quietly neither a witness nor an accuser while riding into the verdict's
    own score -- and out to Home Assistant, which cannot write one down.
    """
    for wrong in (float("nan"), float("inf"), -0.5, 1.5, "0.9", True):
        with pytest.raises(ValueError, match="pulse"):
            weigh(
                LONG,
                0.9,
                DAYLIGHT,
                BARS,
                {**signals(), "pulse": Signal(wrong, "read somehow")},
            )


def test_a_bar_that_is_not_a_score_is_refused_by_name():
    with pytest.raises(ValueError, match="pulse_live"):
        Thresholds(**{**vars(BARS), "pulse_live": 1.4})
    with pytest.raises(ValueError, match="shortest_run"):
        Thresholds(**{**vars(BARS), "shortest_run": 0.0})
    with pytest.raises(ValueError, match="fewest_frames"):
        Thresholds(**{**vars(BARS), "fewest_frames": 1})


def test_a_bar_that_would_make_one_reading_mean_both_things_is_refused():
    with pytest.raises(ValueError, match="single_frame_spoof"):
        Thresholds(**{**vars(BARS), "single_frame_spoof": 0.8})
    with pytest.raises(ValueError, match="parallax_flat"):
        Thresholds(**{**vars(BARS), "parallax_flat": 0.5})


def test_a_bar_the_floor_would_never_let_bite_is_refused():
    """A stirring clock wider than the floor on the clock is a file lying."""
    with pytest.raises(ValueError, match="stir_step"):
        Thresholds(**{**vars(BARS), "stir_step": 0.3})


# -- the wiring, over runs the real measures really read -------------------


def test_a_run_of_a_living_face_is_read_by_every_measure_and_reaches_live():
    """Measured on this fixture: pulse 0.74, stirring 0.82.

    The depth refuses here and says why -- the stirring this face carries
    would hide a nose of its own -- and the moire refuses because the face
    is 120 pixels across where a panel's beat needs 128. Both refusals are
    honest answers, and neither is read as a flat face or a screen.
    """
    got = judge(LIVING, 0.95, DAYLIGHT, BARS)
    assert got.name == LIVE, got.why
    assert got.signals["pulse"] is not None and got.signals["pulse"] > 0.7
    assert got.signals["micro_motion"] is not None
    assert got.signals["micro_motion"] > 0.7
    assert got.signals["parallax"] is None
    assert got.signals["moire"] is None
    assert got.frames == 150
    assert got.conditions["light"] == DAYLIGHT


def test_the_same_run_at_night_reaches_nothing_at_all():
    got = judge(LIVING, 0.95, INFRARED, BARS)
    assert got.name == UNDETERMINED, got.why
    assert got.signals["pulse"] is None
    assert got.signals["micro_motion"] is not None
    assert got.signals["micro_motion"] > 0.7


def test_a_print_of_a_face_turning_is_read_as_flat_and_called_a_spoof():
    """Measured: the depth reads 0.000 and the pulse refuses outright.

    The pulse refuses because what moves on this face stops at the edge of
    its own box, which is an object's edge; the stirring reads 0.32, which
    is the projective part of a flat thing turning this near a lens, and is
    under the bar a stir has to clear to speak for anything.
    """
    got = judge(FLAT, 0.95, DAYLIGHT, BARS)
    assert got.name == SPOOF, got.why
    assert got.signals["parallax"] == 0.0
    assert got.signals["pulse"] is None


def test_a_panel_leaving_its_grid_in_the_face_is_called_a_spoof():
    """Measured: 0.79 with the ripple, 0.09 on the same face without it."""
    got = judge(PANEL, 0.95, DAYLIGHT, BARS)
    assert got.name == SPOOF, got.why
    assert got.signals["moire"] is not None
    assert got.signals["moire"] > BARS.moire_spoof


def test_a_panel_too_far_for_the_moire_to_look_is_still_never_live():
    """The attack the moire's own blind spot invites, swept and measured.

    Hold the panel far enough away and the face crop falls under the 128
    pixels a beat needs, so the moire stops looking -- and the same distance
    was supposed to silence the depth too, leaving a hand's shake to
    corroborate a replayed pulse on its own. Measured at a face 120 pixels
    across, where the moire is already blind, over a replay carrying the
    recorded face's blood -- which the pulse reads at 0.88, since a recording
    of a living face carries its blood as faithfully as everything else --
    and its stirring swept from nothing to 0.06 of a face:

    =======  =========  ========  =========
    stirred  the stir   the depth  verdict
    =======  =========  ========  =========
    0.000    0.000      silent    undetermined
    0.012    0.357      silent    undetermined
    0.030    0.581      silent    undetermined
    0.035    0.618      0.00      undetermined
    0.060    0.735      0.00      undetermined
    =======  =========  ========  =========

    **The depth does not go blind with distance the way the moire does**: it
    reads five landmarks and not pixels, so being far away costs it nothing.
    What it needs is a turn, and the very stirring that would corroborate is
    what gives it one -- so by the time the stirring is loud enough to speak,
    the depth has woken up and a flat thing answers 0.00, which accuses.

    **The margin is thin and it is a bar, so it is written down.** The
    loudest stirring measured while the depth was still silent is 0.581,
    against a ``stir_live`` of 0.6: two hundredths. A calibrated
    ``stir_live`` under that would open a band where a replay is ``live``
    with neither screen-specific measure having spoken. That is a constraint
    on calibration, not a reassurance, and it is repeated in
    ``Thresholds.stir_live``.
    """
    close = judge(PANEL, 0.95, DAYLIGHT, BARS)
    assert close.signals["moire"] is not None  # a 240 px box: it can look
    for stir in (0.0, 0.012, 0.03, 0.035, 0.06):
        replay = visit(
            count=110, beat=1.2, stir=stir, turn=0.0, model=PRINT, seed=11
        )
        got = judge(replay, 0.95, DAYLIGHT, BARS)
        assert got.signals["moire"] is None, stir
        assert "too small" in got.words["moire"]
        assert got.signals["pulse"] is not None and got.signals["pulse"] > 0.8
        assert got.name != LIVE, f"{stir}: {got.why}"
        stirred = got.signals["micro_motion"]
        assert stirred is not None
        # The band this rests on, asserted as a band and not as five points:
        # wherever the stirring is loud enough to corroborate, the depth has
        # already answered, and what it answered of a flat thing is nought.
        if stirred >= BARS.stir_live:
            assert got.signals["parallax"] == 0.0, stir


def test_a_hand_shaking_a_panel_corroborates_nothing():
    """A hand moves a flat thing rigidly, and rigid motion is fitted out.

    Measured over shakes of half a pixel to fifteen between frames: the
    stirring reads 0.00 at every one of them, and past two pixels the pulse
    refuses outright, because a reference that is sliding cannot witness what
    the light is doing.
    """
    for shake in (0.5, 4.0, 15.0):
        shaken = visit(
            count=110,
            beat=1.2,
            stir=0.0,
            turn=0.0,
            model=PRINT,
            shake=shake,
            seed=11,
        )
        got = judge(shaken, 0.95, DAYLIGHT, BARS)
        assert got.signals["micro_motion"] == 0.0, f"{shake}: {got.why}"
        assert got.name != LIVE, f"{shake}: {got.why}"


def test_a_print_held_nearer_the_lens_stirs_more_and_never_reaches_live():
    """The sweep that matters for a flat thing: how near it is held.

    A plane at close range projects projectively and not affinely, so the
    nearer it is the more of it the stirring's affine fit cannot account
    for. Measured here at 600, 450 and 380 millimetres: 0.32, 0.38, 0.42,
    climbing toward the bar a living face has to clear. It is swept rather
    than asserted at one, because the one number a lucky distance gives
    says nothing -- and what holds the verdict is not the bar but the rule
    that no stirring, at any distance, reaches ``live`` by itself.
    """
    stirs = []
    for away in (600.0, 450.0, 380.0):
        flat = visit(beat=0.0, stir=0.0, model=PRINT, away=away, seed=11)
        got = judge(flat, 0.95, DAYLIGHT, BARS)
        assert got.name != LIVE, f"{away}: {got.why}"
        stirs.append(got.signals["micro_motion"])
    assert stirs[0] is not None and stirs[-1] is not None
    assert stirs[-1] > stirs[0]


def test_a_thin_run_is_refused_before_a_single_measure_is_taken():
    """The order is the design's, and it is visible in the answer.

    Nothing is measured over a run that cannot carry a measurement, so every
    signal comes back absent with the run's own refusal as its reason.
    """
    thin = Take(
        frames=LIVING.frames[:10],
        faces=LIVING.faces[:10],
        times=LIVING.times[:10],
        settled=0.0,
    )
    got = judge(thin, 0.95, DAYLIGHT, BARS)
    assert got.name == UNDETERMINED
    for name in MEASURES:
        assert got.signals[name] is None
        assert "frames" in got.words[name]


def test_the_judge_reads_the_part_of_the_run_after_the_light_settled():
    """The corridor light comes on with the visitor and blows the picture out.

    What is judged is the stretch from the instant the level held, and the
    verdict says how many frames that was rather than how many arrived.
    """
    late = Take(
        frames=LIVING.frames,
        faces=LIVING.faces,
        times=LIVING.times,
        settled=1.0,
    )
    got = judge(late, 0.95, DAYLIGHT, BARS)
    assert got.frames < late.count
    assert got.frames == sum(1 for at in late.times if at >= 1.0)
    assert got.conditions["steady"] is True
    assert got.seconds == pytest.approx(late.times[-1] - 1.0, abs=0.05)


SMALL = {"shape": (120, 140), "box": (35, 25, 70, 70)}


def grey(count: int, seed: int = 5) -> list[np.ndarray]:
    """Infrared: one picture copied into three channels, with its own grain.

    What a camera with an illuminator sends at night, and what this one's
    corridor looks like once its timed light has gone out again.
    """
    scatter = np.random.default_rng(seed)
    rows, cols = np.indices(SMALL["shape"])
    texture = 90.0 + 25 * np.sin(cols / 7.0) * np.cos(rows / 9.0)
    return [
        np.clip(
            np.repeat(
                (texture + scatter.normal(0, 2.0, SMALL["shape"]))[:, :, None],
                3,
                axis=2,
            ),
            0,
            255,
        ).astype(np.uint8)
        for _ in range(count)
    ]


def switching(first: Take, then: list[np.ndarray]) -> Take:
    """``first``, and then frames of another light, settled at the change."""
    step = first.times[1] - first.times[0]
    times = list(first.times) + [
        first.times[-1] + (at + 1) * step for at in range(len(then))
    ]
    return Take(
        frames=(*first.frames, *then),
        faces=(*first.faces, *first.faces[-1:] * len(then)),
        times=tuple(times),
        settled=times[first.count],
    )


def test_a_run_delivered_twice_is_judged_on_the_clock_its_pictures_make():
    """The stream's clock is manufactured over whatever content arrives.

    Every frame sent twice makes a run of seven frames a second look like
    fourteen, and the stirring -- which drops the repeats itself and reads
    its pairs 0.143 s apart -- was then gated on a rate no measure used.
    Measured: the take says 14.0 a second, the stirring says 0.143 s pairs.
    """
    plain = visit(**SMALL, count=60, fps=7.0, beat=1.2, stir=0.03, turn=25.0)
    twice = Take(
        frames=tuple(
            frame for frame in plain.frames for _ in range(2)
        ),
        faces=tuple(face for face in plain.faces for _ in range(2)),
        times=tuple(
            when + half / 7.0
            for when in plain.times
            for half in (0.0, 0.5)
        ),
        settled=0.0,
    )
    assert twice.step == pytest.approx(1 / 14, abs=1e-3)  # what it claims
    got = judge(twice, 0.95, DAYLIGHT, BARS)
    assert got.frames == plain.count
    assert got.conditions["repeats"] == plain.count
    assert got.conditions["rate"] == pytest.approx(7.0, abs=0.05)
    same = judge(plain, 0.95, DAYLIGHT, BARS)
    assert got.name == same.name
    assert got.signals == same.signals
    # And the gate it was fooling: at seven frames a second the stirring may
    # not speak for a living face, whatever the clock claimed.
    assert "corroborate" in got.why or got.name == SPOOF


def test_the_light_is_read_again_on_the_part_of_the_run_that_is_judged():
    """A run labelled over the whole of it, judged on part of it.

    The corridor's light goes out again with the visitor still there. The
    median colour of the whole run is the lit part, which is most of it; the
    part judged is the dark tail, where there is no colour for a pulse and
    the stirring is worth no more than the sensor's noise. Both rules are
    written on the label, so the label is re-read on the frames judged.
    """
    lit = visit(**SMALL, count=70, fps=30.0, beat=1.2, stir=0.03, turn=0.0)
    went_out = switching(lit, grey(70))
    assert light_of(went_out.frames, BARS.daylight) == DAYLIGHT
    got = judge(went_out, 0.95, DAYLIGHT, BARS)
    assert got.conditions["light"] == INFRARED
    assert got.conditions["light_given"] == DAYLIGHT
    assert got.name != LIVE
    assert "infrared" in got.why
    assert got.frames == 70


def test_the_light_coming_on_with_the_visitor_is_not_read_as_the_dark():
    """The commonest arrival here, and why the stricter label is not taken.

    This corridor is dark until it sees somebody. Over the whole run the
    median is the dark half; the part judged is the lit one. Taking the
    stricter of the two labels would call every such visit infrared, which
    is to refuse the one arrival this door was built for.
    """
    # More of the run is dark than lit, which is what a doorstep that waits
    # for somebody looks like, and what makes the whole run's median dark.
    dark = Take(
        frames=tuple(grey(110)),
        faces=tuple(visit(**SMALL, count=110, fps=30.0).faces),
        times=tuple(at / 30 for at in range(110)),
    )
    came_on = switching(
        dark,
        list(
            visit(**SMALL, count=70, fps=30.0, beat=1.2, stir=0.03).frames
        ),
    )
    assert light_of(came_on.frames, BARS.daylight) == INFRARED
    got = judge(came_on, 0.95, INFRARED, BARS)
    assert got.conditions["light"] == DAYLIGHT
    assert got.conditions["light_given"] == INFRARED
    assert "infrared" not in got.why


def test_an_untrimmed_run_keeps_the_light_the_caller_read_it_by():
    """Nothing is re-read where the caller's label is of these very frames."""
    got = judge(LIVING, 0.95, DAYLIGHT, BARS)
    assert got.conditions["light"] == DAYLIGHT
    assert got.conditions["light_given"] == DAYLIGHT
    assert got.conditions["repeats"] == 0
    night = judge(LIVING, 0.95, INFRARED, BARS)
    assert night.conditions["light"] == INFRARED


def test_the_measures_are_each_handed_the_run_they_read():
    """What ``read`` returns, over a run every one of them can answer on.

    Each measure is asked, in its own words, what it read -- how many frames,
    over how many seconds, with its pairs how far apart -- because a measure
    handed somebody else's clock still answers, plausibly, and only the run
    it names gives it away.
    """
    got = read(LIVING, DAYLIGHT)
    assert set(got) == set(MEASURES)
    assert got["pulse"].score is not None and got["pulse"].score > 0.7
    assert "150 frames over 5.0 s" in got["pulse"].why
    assert got["micro_motion"].score is not None
    assert "150 frames over 5.0 s" in got["micro_motion"].why
    assert "0.200 s apart" in got["micro_motion"].why
    assert got["parallax"].score is None
    assert got["moire"].score is None
    assert "150 frames" in got["moire"].why
    # The depth refuses on the living run above and says only what it could
    # not do, so it is asked of the print, where it answers with a number and
    # names the run it read to get there.
    flat = read(FLAT, DAYLIGHT)
    assert flat["parallax"].score == 0.0
    assert "150 frames over 5.0 s" in flat["parallax"].why
    verdict = judge(LIVING, 0.95, DAYLIGHT, BARS)
    for name in MEASURES:
        assert verdict.words[name] == got[name].why


def test_a_verdict_says_which_measures_spoke_and_which_could_not():
    """An owner reading one afterwards must not need the code beside it."""
    live = judge(LIVING, 0.95, DAYLIGHT, BARS)
    assert isinstance(live, Verdict)
    assert "pulse" in live.why and "stirs" in live.why
    night = judge(LIVING, 0.95, INFRARED, BARS)
    assert "infrared" in night.why
    assert "colour" in night.words["pulse"]


# -- the bars as data, and as provisional ------------------------------------
#
# Where the bars come from is as much of the safety as how they are weighed:
# a set nobody measured must be able to say so, and a half-written file must
# not be able to leave one bar provisional and the rest not.


def test_a_set_built_by_hand_is_provisional_until_something_says_otherwise():
    """Nothing in this file was measured at a door, and it must not claim to.

    ``measured`` is the one field with a default, and the default is the
    honest one: writing the thirteen numbers out does not make them a
    calibration.
    """
    assert BARS.measured is False


def test_without_a_calibration_file_the_defaults_are_used_and_marked_unmeasured():
    bars = Thresholds.load(None)
    assert bars.measured is False
    for name, value in PROVISIONAL_FACE_BARS.items():
        assert getattr(bars, name) == value


def test_a_path_that_is_not_there_says_the_same_as_no_path_at_all(tmp_path):
    """The integration passes the place a calibration would live, every time.

    Before anybody has measured one there is no file there, and that is the
    ordinary state of this feature rather than an error.
    """
    bars = Thresholds.load(tmp_path / "nobody-has-measured-this-door.json")
    assert bars.measured is False
    assert bars == Thresholds.load(None)


def test_a_calibration_file_replaces_them_and_says_so(tmp_path):
    written = dict(PROVISIONAL_FACE_BARS)
    written["pulse_live"] = 0.42
    written["moire_spoof"] = 0.81
    path = tmp_path / "face_bars.json"
    path.write_text(json.dumps(written), encoding="utf-8")
    bars = Thresholds.load(path)
    assert bars.measured is True
    assert bars.pulse_live == 0.42
    assert bars.moire_spoof == 0.81
    assert bars.daylight == PROVISIONAL_FACE_BARS["daylight"]


def test_a_calibration_file_missing_a_bar_is_refused_by_name(tmp_path):
    """Half a calibration is worse than none: the bars left out would stay
    provisional while the rest were not, and nothing would say so."""
    written = dict(PROVISIONAL_FACE_BARS)
    del written["stir_live"]
    del written["widest_gap"]
    path = tmp_path / "face_bars.json"
    path.write_text(json.dumps(written), encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        Thresholds.load(path)
    assert "stir_live" in str(refused.value)
    assert "widest_gap" in str(refused.value)


def test_a_calibration_file_naming_a_bar_nobody_knows_is_refused_by_name(tmp_path):
    """A misspelt bar is a bar nobody set, and it would pass unnoticed."""
    written = dict(PROVISIONAL_FACE_BARS)
    written["puls_live"] = 0.4
    path = tmp_path / "face_bars.json"
    path.write_text(json.dumps(written), encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        Thresholds.load(path)
    assert "puls_live" in str(refused.value)


def test_a_calibration_file_that_is_not_a_table_of_bars_is_refused(tmp_path):
    for content in ("[]", "0.5", "not json at all", '"pulse_live"'):
        path = tmp_path / "face_bars.json"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            Thresholds.load(path)


def test_a_calibration_file_is_held_to_every_rule_the_code_is(tmp_path):
    """A file is not a way around the checks: crossed bars are crossed bars."""
    written = dict(PROVISIONAL_FACE_BARS)
    written["single_frame_spoof"] = written["single_frame_live"] + 0.1
    path = tmp_path / "face_bars.json"
    path.write_text(json.dumps(written), encoding="utf-8")
    with pytest.raises(ValueError, match="single_frame_spoof"):
        Thresholds.load(path)


def test_a_verdict_carries_whether_its_bars_were_measured():
    """So the panel can say "provisional" without guessing."""
    provisional = judge(LIVING, 0.95, DAYLIGHT, BARS)
    assert provisional.conditions["measured"] is False
    calibrated = judge(LIVING, 0.95, DAYLIGHT, replace(BARS, measured=True))
    assert calibrated.conditions["measured"] is True
    assert calibrated.name == provisional.name


def test_the_provisional_set_is_one_this_layer_will_accept():
    """It goes through the same ``__post_init__`` as any other, and the
    defaults shipped broken would be found only at a real door."""
    assert isinstance(Thresholds.load(None), Thresholds)


def test_the_provisional_stirring_bar_closes_the_band_the_module_measured():
    """Swept over a replay the module reads the stirring at 0.581 while the
    depth is still silent. A ``stir_live`` under about 0.59 opens a band
    where a recording reaches ``live`` with no screen-specific measure
    having spoken at all -- the one hole the module's own preamble names."""
    assert PROVISIONAL_FACE_BARS["stir_live"] >= 0.59


def test_the_provisional_moire_bar_is_above_this_camera_s_own_night_frames():
    """They read as a panel at 0.65. A bar at or under that would call every
    infrared visit a screen."""
    assert PROVISIONAL_FACE_BARS["moire_spoof"] > 0.65


def test_the_provisional_light_bar_sits_in_the_gap_that_was_measured():
    """0.013 to 0.047 on the owner's own frames, per ``conditions``."""
    assert 0.013 < PROVISIONAL_FACE_BARS["daylight"] < 0.047


def test_the_provisional_stirring_clock_is_tighter_than_this_camera_s_slowest():
    """The stirring compares frames a fifth of a second apart; at seven
    frames a second its pairs fall 0.143 s apart, a quarter of its reach
    gone. The bar has to exclude that clock rather than sit on it."""
    assert PROVISIONAL_FACE_BARS["stir_step"] < 0.143


def test_the_landmark_measures_are_given_only_the_frames_detected(monkeypatch):
    """The one rule a carried box comes with, enforced where it is read.

    A carried box's five landmarks are the anchor's moved along, not a
    measurement of where those points now are. Fed to ``parallax`` they
    invent depth -- measured, a flat recording went from 0.355 to 0.614
    against a live bar of 0.40, which is a photograph reading as a
    person. ``pulse`` and ``moire`` read inside the box and are entitled
    to the whole run.
    """
    from custom_components.imou_vd1_local.vision.follow import Carried

    made = run(count=6)
    # Every second face carried rather than detected, as `every=2` leaves.
    faces = tuple(
        one
        if at % 2 == 0
        else Carried(
            box=one.box, score=one.score, landmarks=one.landmarks,
            held=0.9, since=1,
        )
        for at, one in enumerate(made.faces)
    )
    made = dataclasses.replace(made, faces=faces)

    given: dict[str, tuple] = {}
    for name in ("micro_motion", "parallax"):
        monkeypatch.setattr(
            verdict_module, name,
            lambda faces_, times_, _name=name: given.setdefault(
                _name, tuple(faces_)
            ) and None,
        )
    for name in ("pulse", "moire"):
        monkeypatch.setattr(
            verdict_module, name,
            lambda *args, _name=name: given.setdefault(_name, tuple(args[1]))
            and None,
        )

    verdict_module.read(made, "daylight")

    detected = tuple(made.detected.faces)
    assert given["micro_motion"] == detected
    assert given["parallax"] == detected
    assert len(detected) == 3
    # And the two that read inside the box still see every frame.
    assert given["pulse"] == faces and given["moire"] == faces
