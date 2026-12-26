"""A run of frames, and what is honestly in it.

Every measure in this layer has a floor under it -- so many seconds, so many
frames a second, a clock that does not wander -- and every one of them is
wrong, some of them dangerously, on a run that does not meet it. A take is
where a run says what it is, so that nothing downstream has to guess.

The corridor is the reason the light is watched here at all, and it is not an
edge case: the owner's corridor lights itself when it sees somebody, so the
light comes on with the visitor, the camera blows out for a second or two
while its exposure catches up, and the frames a face could be read from begin
only after that. Three frames of exactly that moment are on the bench
``tests/vision/frames.py`` resolves, and the arrivals below are built from
them.

The frames are otherwise made up, and every number asserted about a made-up
one was measured with this file's own fixtures. Where a made-up case stands
for a real one it is swept across the parameter that matters rather than
asked at one value, because this project has shipped more than one test that
passed on a lucky point.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.conditions import DAYLIGHT
from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.exposure import STEP, look
from custom_components.imou_vd1_local.vision.follow import REACH as FOLLOW_REACH
from custom_components.imou_vd1_local.vision.follow import Carried
from custom_components.imou_vd1_local.vision.pulse import pulse
from custom_components.imou_vd1_local.vision.take import Take
from tests.vision import frames

# motion.py's floors, by the names it gives them: ``_SHORTEST_RUN`` is 2.0 s
# and ``_WIDEST_STEP`` is ``_GRAIN_LAG``, a fifth of a second. They are
# private to that module, so they are written out here; what is under test is
# that a take answers in the very quantities those floors are written in.
STIR_SPAN = 2.0
STIR_STEP = 0.2


# -- the frames ------------------------------------------------------------


# The three, in the order the exposure walked back through them: just after
# the light came on (black point 113 on the owner's own, 15% of the picture
# already pinned at white), catching up, and settled.
BLOWN = frames.load("heavy-veil")
CATCHING_UP = frames.load("veiled-with-figure")
GOOD = frames.load("dark-walls-blown-end")
# Before any of it: the live snapshot of that corridor unlit measures 24.5 of
# 255 mean, which is the settled picture taken down to that level.
UNLIT = (
    GOOD.astype(np.float64)
    * (frames.MEASURED["night-blue-light"]["mean"] / GOOD.mean())
).astype(np.uint8)

# The runs below are built from the same four at half the sampling, since a
# take reads a hundred and fifty frames at a time and the whole file would
# otherwise spend a minute drawing them. ``look`` reads the same six anchors,
# the same blown share and the same light off either, to the count.
HALF_BLOWN = np.ascontiguousarray(BLOWN[::2, ::2])
HALF_CATCHING_UP = np.ascontiguousarray(CATCHING_UP[::2, ::2])
HALF_GOOD = np.ascontiguousarray(GOOD[::2, ::2])
HALF_UNLIT = np.ascontiguousarray(UNLIT[::2, ::2])

SIZE = (24, 32)


def _flat(level: int, size: tuple[int, int] = SIZE) -> np.ndarray:
    """A frame with nothing in it, for when only the clock is under test."""
    return np.full((*size, 3), level, np.uint8)


def _grainy(
    frame: np.ndarray, grain: float, rng: np.random.Generator
) -> np.ndarray:
    """``frame`` as the sensor sends it twice: the same scene, new noise."""
    return np.clip(
        frame.astype(np.float64) + rng.normal(0, grain, frame.shape), 0, 255
    ).astype(np.uint8)


def _wobbling(
    frame: np.ndarray, wobble: float, grain: float, count: int, seed: int = 31
) -> list[np.ndarray]:
    """One unchanging scene, as a camera with its own gain control sends it.

    ``wobble`` is in per cent of the level, which is how exposure.py measured
    this camera: one per cent is the most its own gain control shows.
    """
    rng = np.random.default_rng(seed)
    base = frame.astype(np.float64)
    return [
        np.clip(
            base * (1 + rng.normal(0, wobble / 100))
            + rng.normal(0, grain, base.shape),
            0,
            255,
        ).astype(np.uint8)
        for _ in range(count)
    ]


def _blend(first: np.ndarray, second: np.ndarray, share: float) -> np.ndarray:
    return np.clip(
        first.astype(np.float64) * (1 - share)
        + second.astype(np.float64) * share,
        0,
        255,
    ).astype(np.uint8)


def _arrival(
    rate: float = 30.0,
    dark: float = 0.5,
    recovery: float = 1.5,
    after: float = 3.0,
    grain: float = 1.0,
    seed: int = 0,
) -> tuple[list[np.ndarray], list[float]]:
    """A visit: the corridor unlit, the light coming on, the catch-up.

    The exposure walks back through the owner's own three frames, which is
    where ``recovery`` ends; from there the picture is the settled one. The
    light comes on at ``dark`` and the whole thing lasts
    ``dark + recovery + after`` seconds.
    """
    rng = np.random.default_rng(seed)
    frames: list[np.ndarray] = []
    times: list[float] = []
    at = 0.0
    while at < dark:
        frames.append(_grainy(HALF_UNLIT, grain, rng))
        times.append(at)
        at += 1 / rate
    lit = at
    while at < lit + recovery:
        share = (at - lit) / recovery
        catching = (
            _blend(HALF_BLOWN, HALF_CATCHING_UP, share * 2)
            if share < 0.5
            else _blend(HALF_CATCHING_UP, HALF_GOOD, (share - 0.5) * 2)
        )
        frames.append(_grainy(catching, grain, rng))
        times.append(at)
        at += 1 / rate
    settled = at
    while at < settled + after:
        frames.append(_grainy(HALF_GOOD, grain, rng))
        times.append(at)
        at += 1 / rate
    return frames, times


# -- the faces and the detector --------------------------------------------


def _face(x: int = 8) -> Face:
    return Face(
        box=(x, 8, 12, 12), score=0.9, landmarks=np.zeros((5, 2), np.float32)
    )


class _Detector:
    """A detector answering from a script, which remembers what it was shown.

    ``found`` says how many faces each frame holds in turn, so that a run
    where the face comes and goes is written as the sequence it is.
    """

    def __init__(self, found: list[int]) -> None:
        self._found = list(found)
        self.shown: list[np.ndarray] = []

    def faces(self, frame: np.ndarray) -> list[Face]:
        self.shown.append(frame)
        count = self._found[len(self.shown) - 1]
        # Largest first, as the real one answers, so that a take keeping the
        # largest instead of dropping the frame is visible in what it keeps.
        return [_face(x=4 * (index + 1)) for index in range(count)]


def _blind_to_blown(frames: list[np.ndarray], bar: float = 0.10) -> _Detector:
    """A detector that finds nobody in a frame burnt past ``bar`` of white.

    What a real one does at the step: the owner's blown frames have 13% and
    20% of their channel values pinned at the top, and there is no face left
    in them to find.
    """
    return _Detector([0 if look(frame).blown > bar else 1 for frame in frames])


def _even(count: int, rate: float = 30.0, start: float = 0.0) -> list[float]:
    return [start + index / rate for index in range(count)]


def _take(
    count: int,
    rate: float = 30.0,
    found: list[int] | None = None,
    level: int = 90,
) -> Take:
    """A take of flat frames, for the tests that are only about the clock."""
    frames = [_flat(level) for _ in range(count)]
    return Take.of(frames, _even(count, rate), _Detector(found or [1] * count))


# ===========================================================================
# What a take keeps
# ===========================================================================


def test_frames_without_a_face_are_dropped_and_counted():
    take = _take(5, found=[1, 0, 1, 0, 1])

    assert take.count == 3
    assert take.dropped == 2


@pytest.mark.parametrize("crowd", [2, 3, 5])
def test_a_frame_with_two_faces_is_dropped_rather_than_guessed(crowd):
    # Whose pulse would it be? Swept past two, since a rule that drops only
    # the pair would let a doorstep full of people through.
    take = _take(4, found=[1, crowd, crowd, 1])

    assert take.count == 2
    assert take.dropped == 2


def test_every_kept_frame_keeps_the_face_that_was_found_in_it():
    # The second frame holds two faces and is dropped, so a take that kept
    # the faces in the order they were found rather than beside their own
    # frame would hand the third frame the second frame's face.
    frames = [_flat(90) for _ in range(3)]
    detector = _Detector([1, 2, 1])

    take = Take.of(frames, _even(3), detector)

    assert [face.box for face in take.faces] == [_face(x=4).box] * 2
    assert take.count == 2


def test_the_detector_is_asked_about_every_frame_of_the_run():
    frames = [_flat(90) for _ in range(6)]

    take = Take.of(frames, _even(6), detector := _Detector([1, 0, 2, 1, 0, 1]))

    assert len(detector.shown) == 6
    assert take.count + take.dropped == 6


def test_two_people_at_the_door_are_counted_apart_from_a_face_that_left():
    take = _take(6, found=[1, 2, 2, 0, 0, 0])

    assert take.dropped == 5
    assert take.crowded == 2


def test_a_take_that_kept_nothing_is_empty_and_says_so():
    take = _take(4, found=[0, 2, 0, 0])

    assert take.empty
    assert take.count == 0
    assert take.dropped == 4
    assert take.seconds == 0.0
    assert take.step is None
    assert "face" in take.why


def test_a_take_that_kept_something_is_not_empty_and_says_what_it_holds():
    take = _take(30, rate=10.0)

    assert not take.empty
    assert "30 frames" in take.why
    assert "2.90 s" in take.why


def test_a_run_of_no_frames_at_all_is_an_empty_take_rather_than_a_refusal():
    take = Take.of([], [], _Detector([]))

    assert take.empty and take.count == 0 and take.dropped == 0
    assert take.settled is None


# ===========================================================================
# The clock the kept frames really ran on
# ===========================================================================


def test_the_span_is_measured_from_the_frames_that_were_kept():
    # A face that leaves halfway must not claim the whole run's seconds.
    take = _take(60, rate=30.0, found=[1] * 30 + [0] * 30)

    assert take.seconds == pytest.approx(29 / 30, abs=0.01)


def test_the_span_is_measured_from_the_first_frame_that_was_kept():
    # The mirror, without which the span could be taken from the run's start
    # and still pass the test above.
    take = _take(60, rate=30.0, found=[0] * 30 + [1] * 30)

    assert take.seconds == pytest.approx(29 / 30, abs=0.01)


def test_a_run_that_kept_everything_spans_the_whole_of_itself():
    take = _take(60, rate=30.0)

    assert take.seconds == pytest.approx(59 / 30, abs=0.01)


@pytest.mark.parametrize("rate", [30.0, 15.0, 9.0, 8.0, 5.0])
def test_the_step_is_the_rate_the_kept_frames_really_ran_at(rate):
    take = _take(40, rate=rate)

    assert take.step == pytest.approx(1 / rate, abs=1e-9)


def test_dropping_every_other_frame_halves_the_rate_the_take_reports():
    take = _take(40, rate=30.0, found=[1, 0] * 20)

    assert take.step == pytest.approx(2 / 30, abs=1e-9)


def test_a_stall_shows_in_the_gap_and_not_in_the_step():
    # Two seconds at thirty a second, twelve seconds of nothing while the
    # stream comes back, two seconds more. The median must not call the whole
    # run slow for one enormous interval, and the hole must still be visible.
    times = _even(60, 30.0) + _even(60, 30.0, start=14.0)
    frames = [_flat(90) for _ in times]

    take = Take.of(frames, times, _Detector([1] * len(times)))

    assert take.step == pytest.approx(1 / 30, abs=1e-9)
    assert take.gap == pytest.approx(12 + 1 / 30, abs=0.01)
    assert take.seconds == pytest.approx(14 + 59 / 30, abs=0.01)


@pytest.mark.parametrize(
    "times",
    [
        [0.0, 0.1, 0.1, 0.2, 0.3],
        [0.0, 0.1, 0.05, 0.2, 0.3],
        [0.3, 0.2, 0.1, 0.05, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.1, float("nan"), 0.3, 0.4],
        [0.0, 0.1, float("inf"), 0.3, 0.4],
        # The two that go forward the whole way and are still no clock: every
        # interval is positive, so only asking whether the readings are
        # finite catches them, and the median of the rest reads as a perfectly
        # ordinary ten frames a second over a run of infinite length.
        [0.0, 0.1, 0.2, float("inf")],
        [float("-inf"), 0.1, 0.2, 0.3],
    ],
    ids=[
        "repeats",
        "goes back",
        "backwards",
        "stopped",
        "nan",
        "infinite",
        "ends at infinity",
        "begins at infinity",
    ],
)
def test_a_clock_that_repeats_or_goes_backwards_has_no_step_to_read(times):
    # The stream regenerates its timestamps across a reconnect. A median step
    # read off such a clock can land anywhere, nought or less included, and a
    # caller asking "is the step under a fifth of a second?" would be told
    # yes. There is no number here, and that is what must be said.
    frames = [_flat(90) for _ in times]

    take = Take.of(frames, times, _Detector([1] * len(times)))

    assert not take.ordered
    assert take.step is None
    assert take.gap is None


def test_a_clock_that_only_goes_forward_is_read_as_one():
    take = _take(5, rate=12.0)

    assert take.ordered
    assert take.step is not None and take.gap is not None


def test_a_single_frame_has_no_step_and_no_span():
    take = _take(3, found=[0, 1, 0])

    assert take.count == 1
    assert take.seconds == 0.0
    assert take.step is None
    assert take.gap is None


def test_a_face_lost_in_the_middle_breaks_the_run():
    take = _take(9, found=[1, 1, 1, 0, 0, 1, 1, 1, 1])

    assert not take.unbroken
    assert take.count == 7


def test_frames_dropped_at_either_end_leave_the_run_unbroken():
    # The mirror: what was lost before the face arrived and after it left is
    # not a hole in what was kept.
    take = _take(9, found=[0, 0, 1, 1, 1, 1, 1, 0, 0])

    assert take.unbroken
    assert take.dropped == 4


def test_a_run_with_nothing_dropped_at_all_is_unbroken():
    assert _take(9).unbroken


# ===========================================================================
# The floors the measures downstream put under a run
# ===========================================================================


@pytest.mark.parametrize("rate", [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 15.0, 30.0])
def test_the_step_a_take_reports_is_the_one_the_pulse_calls_too_slow(rate):
    # The pulse refuses a run whose median step reaches half a cycle of the
    # fastest heart, an eighth of a second. The take's own step is what that
    # refusal is written in, so a caller can see it coming instead of calling
    # and hoping. Swept across the bar rather than asked at one rate.
    take = _take(int(4 * rate) + 1, rate=rate)
    said = pulse(take.frames, take.faces, take.times, DAYLIGHT)

    assert (take.step >= 0.125) == ("too slow" in said.why)


@pytest.mark.parametrize("span", [0.5, 1.0, 1.4, 1.43, 1.5, 2.0, 3.0])
def test_the_span_a_take_reports_is_the_one_the_pulse_calls_too_short(span):
    # A run no longer than one beat of the slowest heart cannot show it.
    rate = 30.0
    take = _take(int(span * rate) + 1, rate=rate)
    said = pulse(take.frames, take.faces, take.times, DAYLIGHT)

    assert (take.seconds <= 1 / 0.7) == ("too short" in said.why)


@pytest.mark.parametrize("rate", [5.0, 8.0, 9.0, 15.0, 30.0])
def test_two_seconds_at_five_frames_a_second_meets_the_stirring_floors(rate):
    take = _take(int(2.5 * rate), rate=rate)

    assert take.seconds >= STIR_SPAN
    assert take.step <= STIR_STEP


@pytest.mark.parametrize(
    ("rate", "seconds"), [(4.0, 3.0), (30.0, 1.9), (4.5, 2.5), (3.0, 10.0)]
)
def test_a_run_that_falls_short_of_the_stirring_floors_says_which_one(
    rate, seconds
):
    # The twin of the case above: too slow, too short, or both, and the take
    # says which rather than reporting a number that clears the floor anyway.
    take = _take(int(seconds * rate) + 1, rate=rate)

    assert take.seconds < STIR_SPAN or take.step > STIR_STEP


# ===========================================================================
# The corridor light, which comes on by itself when somebody arrives
# ===========================================================================


@pytest.mark.parametrize("rate", [30.0, 15.0, 9.0])
@pytest.mark.parametrize("recovery", [0.5, 1.0, 1.5, 2.0])
def test_the_level_settles_once_the_exposure_has_caught_up(rate, recovery):
    # The light comes on half a second in and the exposure walks back through
    # the owner's own three frames over ``recovery`` seconds. The take must
    # put the settle at the end of that walk, not at the switch.
    frames, times = _arrival(rate=rate, recovery=recovery)

    take = Take.of(frames, times, _Detector([1] * len(frames)))

    assert take.settled == pytest.approx(0.5 + recovery, abs=2 / rate + 0.15)
    assert not take.steady


def test_the_corridor_light_coming_on_moves_the_level_far_past_a_wobble():
    # Where the bar comes from. Between the owner's own frames the level
    # moves 46 and 96 counts; one scene through this camera's own gain
    # control moves it by 7 at the very most. The bar is exposure.py's STEP,
    # twelve counts, measured there from both sides.
    assert _apart(look(GOOD), look(CATCHING_UP)) > 3 * STEP
    assert _apart(look(CATCHING_UP), look(BLOWN)) > 3 * STEP


@pytest.mark.parametrize("wobble", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("grain", [0.5, 2.0, 8.0])
def test_one_scene_through_the_cameras_own_wobble_never_reads_as_a_step(
    wobble, grain
):
    # The false case, swept: a take that called this a step would refuse
    # every verdict at a door where nothing is happening at all. Measured
    # over runs of 20 to 90 frames at up to one per cent of exposure wobble,
    # which exposure.py measured as the most this camera's gain control
    # shows: the six anchors span 7 counts at the very worst, against the 12
    # of the bar.
    frames = _wobbling(HALF_GOOD, wobble, grain, 40)

    take = Take.of(frames, _even(40, 30.0), _Detector([1] * 40))

    assert take.settled == pytest.approx(0.0)
    assert take.steady


def test_the_light_going_off_again_settles_only_after_the_second_step():
    # It switches itself off as surely as it switches on, and the level it
    # comes back to is the one the run began at -- so a rule that compared
    # each frame with the run's first would call the whole thing steady.
    frames, times = _arrival(rate=30.0, recovery=1.0, after=2.0)
    rng = np.random.default_rng(7)
    dark = [_grainy(HALF_UNLIT, 1.0, rng) for _ in range(30)]
    times = times + [times[-1] + (index + 1) / 30.0 for index in range(30)]

    take = Take.of(frames + dark, times, _Detector([1] * len(times)))

    assert take.settled == pytest.approx(3.53, abs=0.1)


def test_the_light_is_watched_over_the_frames_that_were_dropped_too():
    # The blow-out is exactly when the detector loses the face, so a take
    # that read the level only from the frames it kept would miss the whole
    # transition it is there to find.
    frames, times = _arrival(rate=30.0, recovery=1.5)
    detector = _blind_to_blown(frames)

    take = Take.of(frames, times, detector)

    assert take.dropped > 10, "the fixture must really blow the detector out"
    assert take.settled == pytest.approx(2.0, abs=0.25)
    assert not take.steady


def _gradient(low: float, high: float, tint=(0, 0, 0)) -> np.ndarray:
    """A made-up scene running from ``low`` to ``high`` counts downwards."""
    down = np.linspace(low, high, 48)[:, None, None]
    return np.clip(
        np.zeros((48, 64, 3)) + down + np.array(tint)[None, None, :], 0, 255
    ).astype(np.uint8)


def _painted(low: float, high: float) -> np.ndarray:
    """The same scene with differently coloured things standing in it.

    Not a tint over a gradient: a tint is a cast, the same everywhere, and
    the light test divides exactly that out before it looks -- which is the
    whole reason it can tell an infrared illuminator from a white wall. A
    scene is called coloured by what its *objects* are, so the objects have
    to differ from one another or the frame is honestly colourless.
    """
    frame = _gradient(low, high).astype(np.float64)
    bands = (
        (0, 16, (70, -20, -30)),
        (16, 32, (-30, 60, -25)),
        (32, 48, (-25, -30, 80)),
    )
    for start, stop, colour in bands:
        frame[:, start:stop] += np.array(colour)[None, None, :]
    return np.clip(frame, 0, 255).astype(np.uint8)


def test_an_illuminator_going_off_is_a_step_though_the_floor_cannot_fall():
    # Made up, and for a case the corridor's own frames cannot show: at night
    # the picture already sits on the bottom of the scale, so when the lamp
    # goes off it is the top that collapses -- 201 counts to 61 here -- and
    # nothing moves at the floor at all. A reading that watched only the
    # black point would call this run steady throughout.
    frames = [_gradient(0, 200)] * 15 + [_gradient(0, 60)] * 15
    times = _even(30, 15.0)

    take = Take.of(frames, times, _Detector([1] * 30))

    assert take.settled == pytest.approx(1.0, abs=0.07)
    assert not take.steady


def test_a_colour_dropping_away_at_dusk_is_a_step_however_still_the_level():
    # The other switch this camera makes: the infrared cut filter swings out
    # and the picture loses its colour while the gain control holds the level
    # where it was. Here the six anchors move by 7 counts, well inside the
    # bar, and the light goes from daylight to infrared. Nothing read from
    # colour means the same thing on either side of it, so it is a step.
    #
    # The lit half is painted rather than tinted: a tint is a cast and the
    # light test divides a cast out, so a tinted gradient is colourless and
    # both halves of this run would be night. The fixture has to carry the
    # thing it is named for, or the test passes on the wrong reason.
    lit = [_painted(40, 180)] * 15
    grey = [_gradient(40, 180)] * 15
    times = _even(30, 15.0)

    take = Take.of(lit + grey, times, _Detector([1] * 30))

    assert take.settled == pytest.approx(1.0, abs=0.07)
    assert not take.steady


def test_a_take_nobody_measured_the_light_for_does_not_claim_a_steady_one():
    # Built by hand, as a test downstream will: there is no reading here, and
    # "no reading" must never pass for "the light held".
    take = Take(
        frames=tuple(_flat(90) for _ in range(4)),
        faces=tuple(_face() for _ in range(4)),
        times=(0.0, 0.1, 0.2, 0.3),
    )

    assert take.settled is None
    assert not take.steady
    assert "light" in take.why


# ===========================================================================
# Reading only what came after the settle
# ===========================================================================


def test_the_frames_after_the_settle_are_the_ones_a_verdict_may_read():
    frames, times = _arrival(rate=30.0, recovery=1.5, after=3.0)
    take = Take.of(frames, times, _Detector([1] * len(frames)))

    good = take.after(take.settled)

    assert good.steady
    assert good.count < take.count
    assert min(good.times) >= take.settled
    assert good.seconds == pytest.approx(
        take.times[-1] - take.settled, abs=0.02
    )


def test_what_was_dropped_before_the_settle_is_left_behind_with_it():
    frames, times = _arrival(rate=30.0, recovery=1.5)
    take = Take.of(frames, times, _blind_to_blown(frames))

    good = take.after(take.settled)

    assert take.dropped > 10
    assert good.dropped == 0
    assert good.unbroken


def test_a_slice_that_still_straddles_the_step_is_not_steady():
    # The twin: asking for the frames from before the settle leaves the
    # transition inside the take, and it must still say so.
    frames, times = _arrival(rate=30.0, recovery=1.5)
    take = Take.of(frames, times, _Detector([1] * len(frames)))

    early = take.after(0.75)

    assert not early.steady
    assert early.settled == pytest.approx(take.settled)


def test_a_slice_taken_after_the_settle_has_settled_from_its_own_first_frame():
    # The level holds within a band from the settle onwards, so it holds from
    # anywhere later as well. A slice says the later instant rather than the
    # one it inherited, so that a caller slicing twice is not told the second
    # stretch began settling before it began.
    frames, times = _arrival(rate=30.0, recovery=1.5)
    take = Take.of(frames, times, _Detector([1] * len(frames)))

    later = take.after(take.settled + 0.5)

    assert later.settled == pytest.approx(take.settled + 0.5)
    assert later.steady


def test_the_frames_a_slice_hands_on_are_the_very_same_arrays():
    take = _take(6)

    later = take.after(take.times[3])

    assert len(later.frames) == 3
    assert all(
        frame is take.frames[index + 3]
        for index, frame in enumerate(later.frames)
    )


def _after_the_light(rate: float, seconds: float) -> Take:
    """What is left once the exposure has caught up.

    ``seconds`` is counted from the light switching itself on, which is the
    instant the visitor arrives and the only instant the budget can honestly
    be counted from: the half second of unlit corridor before it belongs to
    nobody. The catch-up takes a second and a half here and measures 1.4.
    """
    frames, times = _arrival(
        rate=rate, dark=0.5, recovery=1.5, after=seconds - 1.5
    )
    whole = Take.of(frames, times, _Detector([1] * len(frames)))
    return whole.after(whole.settled)


@pytest.mark.parametrize("rate", [9.0, 15.0, 30.0])
def test_three_seconds_and_a_half_from_the_light_is_enough_to_stir_in(rate):
    # The budget, measured rather than left implied: the catch-up costs 1.4 s
    # and micro-motion wants 2.0 s after it, at every rate this camera runs
    # at. An ordinary pause at a door covers it.
    left = _after_the_light(rate, 3.4)

    assert left.seconds >= STIR_SPAN
    assert left.step <= STIR_STEP


@pytest.mark.parametrize("rate", [9.0, 15.0, 30.0])
def test_three_seconds_from_the_light_is_not_enough_to_stir_in(rate):
    # The twin. Without it the test above would pass on any take at all that
    # happened to be long, and would say nothing about where the line is.
    left = _after_the_light(rate, 3.0)

    assert left.seconds < STIR_SPAN


@pytest.mark.parametrize(
    ("rate", "seconds", "enough"),
    [
        (30.0, 4.5, False),
        (30.0, 4.6, True),
        (15.0, 5.7, False),
        (15.0, 5.9, True),
        (9.0, 10.5, False),
        (9.0, 11.0, True),
    ],
)
def test_how_long_from_the_light_before_the_pulse_will_look_at_a_run(
    rate, seconds, enough
):
    # Both sides of the boundary at each rate, since a budget asserted from
    # one side says nothing about where it lies. The pulse's own length gate,
    # asked of the function frame count by frame count, opens at 3.27 s at
    # thirty frames a second, 4.53 at fifteen and 9.67 at nine; the catch-up
    # adds 1.4 s in front of each.
    #
    # What this pins is the gate and not the pulse. The gate reads the span,
    # the step and the frame count and nothing of the picture, so it is the
    # same for these corridor frames as for a face. Whether a living face's
    # beat -- a fraction of a count, where the pulse's own fixtures use five
    # -- scores anything once the gate is open is a question for calibration
    # at a real door, and a longer run than this may well be wanted for it.
    left = _after_the_light(rate, seconds)

    said = pulse(left.frames, left.faces, left.times, DAYLIGHT)

    assert ("cannot tell a pulse from the grain" not in said.why) == enough


# ===========================================================================
# The pixels handed on are the ones that came in
# ===========================================================================


def test_the_frames_handed_on_are_the_arrays_that_came_in():
    # The liveness measures read a count or two of colour and fractions of a
    # pixel; an exposure correction in front of them fabricates or destroys
    # exactly what they read. The take may measure the light. It may not
    # touch the picture.
    frames = [_flat(90 + index) for index in range(5)]

    take = Take.of(frames, _even(5), _Detector([1, 1, 0, 1, 1]))

    assert take.count == 4
    assert all(
        kept is frames[index]
        for index, kept in zip([0, 1, 3, 4], take.frames)
    )


def test_measuring_the_light_leaves_every_frame_exactly_as_it_was():
    frames, times = _arrival(rate=30.0, recovery=1.0, after=0.5)
    before = [frame.copy() for frame in frames]

    Take.of(frames, times, _blind_to_blown(frames))

    assert all(
        np.array_equal(frame, kept) for frame, kept in zip(frames, before)
    )


# ===========================================================================
# A box on every frame, without a detection on every frame
# ===========================================================================
#
# The frames here carry a made-up face on a made-up wall, because what the
# carry has to do is geometric. Whether its refusals are set at the right
# numbers was measured on the owner's own arrival at his own door and is
# written down in ``docs/superpowers/records/2026-12-26-carrying-the-box.md``
# and in ``vision/follow.py``'s own docstring; none of it can be committed.


def _wall(rng: np.random.Generator, height: int, width: int, block: int = 10):
    small = rng.integers(
        40, 216, (height // block + 2, width // block + 2, 3), dtype=np.int64
    )
    big = np.kron(small, np.ones((block, block, 1), dtype=np.int64))
    return big[:height, :width].astype(np.uint8)


FACE_SIDE = 60


def _corridor(at: tuple[float, float], face: bool = True) -> np.ndarray:
    """The same wall every time, with a face pasted at ``at``, or without."""
    frame = _wall(np.random.default_rng(7), 240, 320)
    if face:
        frame[
            int(at[1]) : int(at[1]) + FACE_SIDE,
            int(at[0]) : int(at[0]) + FACE_SIDE,
        ] = _wall(np.random.default_rng(107), FACE_SIDE, FACE_SIDE, block=5)
    return frame


def _approach(count: int, step: float = 3.0, gone: tuple[int, ...] = ()):
    """A face walking across the wall, absent from the frames in ``gone``."""
    places = [(60.0 + step * at, 70.0) for at in range(count)]
    frames = [
        _corridor(where, face=at not in gone)
        for at, where in enumerate(places)
    ]
    return frames, places


class _Spotter:
    """A detector that knows each frame by sight, and counts what it saw.

    It answers from the frame it is handed rather than from how many times
    it has been called, because the whole point of this section is that it
    is **not** called for every frame.
    """

    def __init__(self, frames, places, blind: tuple[int, ...] = (),
                 crowded: tuple[int, ...] = ()) -> None:
        self._said = {}
        for at, (frame, where) in enumerate(zip(frames, places)):
            if at in blind:
                self._said[id(frame)] = []
            elif at in crowded:
                self._said[id(frame)] = [_box(where), _box((10.0, 10.0))]
            else:
                self._said[id(frame)] = [_box(where)]
        self.shown: list[np.ndarray] = []

    def faces(self, frame: np.ndarray) -> list[Face]:
        self.shown.append(frame)
        return self._said[id(frame)]


def _box(at: tuple[float, float]) -> Face:
    x, y = at
    return Face(
        box=(int(x), int(y), FACE_SIDE, FACE_SIDE),
        score=0.8,
        landmarks=np.array(
            [[x + 18, y + 21], [x + 42, y + 21], [x + 30, y + 33],
             [x + 21, y + 45], [x + 39, y + 45]],
            dtype=np.float32,
        ),
    )


def test_a_box_arrives_on_every_frame_though_the_detector_saw_one_in_five():
    frames, places = _approach(10)
    spotter = _Spotter(frames, places)

    take = Take.of(frames, _even(10, 12.6), spotter, every=5)

    assert len(spotter.shown) == 2
    assert take.count == 10
    assert take.dropped == 0


def test_a_carried_box_lands_where_the_face_really_went():
    frames, places = _approach(5)

    take = Take.of(frames, _even(5, 12.6), _Spotter(frames, places), every=5)

    for face, where in zip(take.faces, places):
        assert abs(face.box[0] - where[0]) <= 2
        assert abs(face.box[1] - where[1]) <= 2


def test_only_the_frames_the_detector_itself_read_are_handed_to_the_landmarks():
    # ``micro_motion`` and ``parallax`` read the five landmarks, and a
    # carried face's are the anchor's moved along: a face that stirred by
    # exactly nothing, which is what a photograph looks like.
    frames, places = _approach(10)

    take = Take.of(frames, _even(10, 12.6), _Spotter(frames, places), every=5)

    assert take.count == 10
    assert take.detected.count == 2
    assert take.detected.times == (0.0, 5 / 12.6)
    assert not any(isinstance(face, Carried) for face in take.detected.faces)
    assert sum(isinstance(face, Carried) for face in take.faces) == 8


def test_a_frame_whose_track_was_lost_is_dropped_rather_than_guessed_at():
    # The face steps out of the picture for two frames in the middle of a
    # gap. A take that carried a box over those frames would hand the pulse
    # a stretch of wall to read a heartbeat in.
    frames, places = _approach(5, gone=(2, 3))

    take = Take.of(frames, _even(5, 12.6), _Spotter(frames, places), every=5)

    assert take.count == 3
    assert take.dropped == 2
    assert [found for _, found in take.missed] == [0, 0]


def test_a_track_recovers_from_one_frame_it_could_not_hold():
    # One frame lost is one frame lost: the anchor is still good and the
    # face is still where it was.
    frames, places = _approach(5, gone=(2,))

    take = Take.of(frames, _even(5, 12.6), _Spotter(frames, places), every=5)

    assert take.count == 4
    assert take.dropped == 1


def test_a_detection_that_found_nobody_leaves_nothing_to_carry():
    frames, places = _approach(5)

    take = Take.of(
        frames, _even(5, 12.6), _Spotter(frames, places, blind=(0,)), every=5
    )

    assert take.empty
    assert take.dropped == 5


def test_a_crowded_detection_leaves_nothing_to_carry_either():
    # Whose face would be followed?
    frames, places = _approach(5)

    take = Take.of(
        frames, _even(5, 12.6), _Spotter(frames, places, crowded=(0,)), every=5
    )

    assert take.empty
    assert take.crowded == 1
    assert take.dropped == 5


def test_a_detection_nothing_can_be_carried_from_keeps_its_own_frame():
    # The detector's box "may run off the frame", in its own words. A box
    # whose middle is outside the picture is an ordinary afternoon at a
    # peephole, and it must cost the gap rather than the doorbell.
    frames, places = _approach(5)
    spotter = _Spotter(frames, places)
    spotter._said[id(frames[0])] = [
        Face(box=(400, 400, 60, 60), score=0.8,
             landmarks=np.zeros((5, 2), np.float32))
    ]

    take = Take.of(frames, _even(5, 12.6), spotter, every=5)

    assert take.count == 1
    assert take.dropped == 4
    assert take.faces[0].box == (400, 400, 60, 60)


def test_nothing_is_carried_further_than_the_carry_was_measured():
    frames, places = _approach(FOLLOW_REACH + 3, step=0.0)

    take = Take.of(
        frames,
        _even(FOLLOW_REACH + 3, 30.0),
        _Spotter(frames, places),
        every=FOLLOW_REACH + 3,
    )

    assert take.count == FOLLOW_REACH + 1
    assert take.dropped == 2


def test_the_light_is_read_from_the_frames_the_detector_never_saw():
    # The corridor light blowing the picture out and the detector losing
    # the face are the same instant, and detecting one frame in five must
    # not make the exposure's own transition one fifth as visible.
    frames, times = _arrival(rate=12.6)
    detector = _blind_to_blown(frames)

    take = Take.of(frames, times, detector, every=5)

    assert take.settled is not None
    assert len(detector.shown) < len(frames)


def test_detecting_every_frame_asks_a_face_for_nothing_but_its_own_box():
    """The old path reads no more of a face than it ever did.

    ``face/worker.py``'s own tests hand this layer a stand-in face with a
    box and five landmarks and nothing else, which is all a take has ever
    needed of one. Starting a track on it would read its ``score`` -- a
    behaviour change dressed up as an optimisation, and one that would have
    gone unnoticed until a caller's own stand-in broke.
    """
    bare = SimpleNamespace(box=(0, 0, 4, 4), landmarks=[(0.0, 0.0)] * 5)

    class Bare:
        def faces(self, frame):
            return [bare]

    take = Take.of([_flat(90)] * 3, _even(3), Bare())

    assert take.count == 3
    assert take.faces[0] is bare


def test_detecting_every_frame_is_the_path_that_was_always_there():
    frames, places = _approach(6)

    take = Take.of(frames, _even(6, 12.6), spotter := _Spotter(frames, places))

    assert len(spotter.shown) == 6
    assert not any(isinstance(face, Carried) for face in take.faces)
    assert take.detected.count == take.count


#: A head walking across a doorway with a heart behind it, built the way
#: ``tests/vision/test_pulse.py`` builds one -- the same colours, the same
#: five counts of green, the same grain -- and then moved, so that a carried
#: box has something to get wrong. It is the one measure that reads *inside*
#: the box frame by frame, which is what a drifting box would poison, and the
#: only way to ask it here is to give it a run it can actually read: four
#: seconds at thirty frames a second clears its own gate with room to spare.
_BEAT = np.array([2.0, 5.0, 1.0])
_SKIN = np.array([120.0, 140.0, 175.0])
_HAIR = np.array([40.0, 45.0, 55.0])
_DOORWAY = np.array([60.0, 70.0, 80.0])
_HEAD = 24


def _beating(count: int = 120, rate: float = 30.0, beat: float = 1.2,
             step: float = 0.35, grow: float = 10.0, seed: int = 11):
    """``count`` frames of one head, beating, moving and nearing the lens.

    It **grows** across the run, which is what a visitor walking up to a door
    really does and is the one thing the carry handles in three discrete
    steps rather than continuously. A head that only slid would be followed
    exactly and the comparison below would be asking nothing.
    """
    rng = np.random.default_rng(seed)
    doorway = rng.uniform(0.6, 1.4, (72, 96, 3))
    frames, times, faces = [], [], []
    for at in range(count):
        when = at / rate
        left = int(round(12 + step * at))
        side = int(round(_HEAD + grow * at / max(count - 1, 1)))
        # The head's own pattern, in the head's own coordinates, so that it
        # is the same hair at every size rather than a new one each frame.
        across = np.linspace(0, 1, side)[None, :, None]
        down = np.linspace(0, 1, side)[:, None, None]
        hair = 0.7 + 0.6 * (np.sin(9 * across) * np.cos(7 * down) > 0)
        frame = _DOORWAY * doorway
        frame[24 : 24 + side, left : left + side] = _HAIR * hair
        skin = _SKIN + _BEAT * np.cos(2 * np.pi * beat * when)
        # Well inside the box rather than exactly half of it: the measure
        # refuses a thing that moves right up to the edge of its box, and a
        # fixture built on that edge would be testing the fixture.
        inset, wide = int(side * 0.3), int(side * 0.4)
        frame[
            24 + inset : 24 + inset + wide,
            left + inset : left + inset + wide,
        ] = skin
        frames.append(
            np.clip(
                frame + rng.normal(0, 1.5, frame.shape), 0, 255
            ).astype(np.uint8)
        )
        times.append(when)
        faces.append(
            Face(
                box=(left, 24, side, side),
                score=0.9,
                landmarks=np.zeros((5, 2), np.float32),
            )
        )
    return frames, times, faces


class _Seen:
    """A detector that answers with the face really in the frame it is shown."""

    def __init__(self, frames, faces) -> None:
        self._said = {id(frame): [face] for frame, face in zip(frames, faces)}
        self.shown: list[np.ndarray] = []

    def faces(self, frame: np.ndarray) -> list[Face]:
        self.shown.append(frame)
        return self._said[id(frame)]


@pytest.mark.parametrize("every", [2, 3])
def test_the_pulse_reads_the_same_through_a_carried_box(every):
    # The measure that would be poisoned first, asked the same question
    # twice over the same run. On the owner's own arrival the pulse refuses
    # on both paths alike -- 12.6 frames a second is too slow for it -- so
    # the only place it can be asked at all is a run made for it.
    frames, times, faces = _beating()

    whole = Take.of(frames, times, _Seen(frames, faces))
    followed = Take.of(frames, times, _Seen(frames, faces), every=every)

    first = pulse(whole.frames, whole.faces, whole.times, DAYLIGHT)
    second = pulse(followed.frames, followed.faces, followed.times, DAYLIGHT)
    assert first.score is not None, first.why
    assert second.score is not None, second.why
    # A twentieth, where over a gap this short the carried box here is the
    # detector's own box to the pixel and the difference is 0.0000. The bar
    # is not tighter than that because the evidence behind it is not: over
    # the owner's own arrival the single-frame liveness model moved by
    # 0.0025 and micro-motion by 0.0026 between the two paths, and a
    # tolerance stated tighter than its evidence is a trap for whoever next
    # runs this on another machine's rounding.
    assert abs(first.score - second.score) < 0.05


@pytest.mark.parametrize("every", [4, 5])
def test_a_wider_gap_makes_the_pulse_refuse_rather_than_answer_differently(
    every,
):
    """The honest shape of what a carried box costs the pulse.

    Four frames and more from its anchor the carry picks the size off a
    ladder of three -- 0.90, 1.00 and 1.11 of the anchor's box -- and on a
    head that is growing steadily, that box steps rather than glides. It
    lands within two pixels of the detector's own either way, and the
    measure's own check on what the corners of the box are doing stops
    trusting it. **It refuses; it does not answer differently**, which is
    the only property worth promising here.

    The track itself is in no trouble: every frame of the run is still kept.
    """
    frames, times, faces = _beating()

    whole = Take.of(frames, times, _Seen(frames, faces))
    followed = Take.of(frames, times, _Seen(frames, faces), every=every)

    assert followed.count == len(frames)
    assert pulse(whole.frames, whole.faces, whole.times, DAYLIGHT).score
    refused = pulse(
        followed.frames, followed.faces, followed.times, DAYLIGHT
    )
    assert refused.score is None
    assert "box" in refused.why


def test_the_frames_handed_on_by_a_followed_run_are_the_arrays_that_came_in():
    frames, places = _approach(5)

    take = Take.of(frames, _even(5, 12.6), _Spotter(frames, places), every=5)

    for kept in take.frames:
        assert any(kept is given for given in frames)


# ===========================================================================
# A caller's own mistakes
# ===========================================================================


@pytest.mark.parametrize("every", [0, -1])
def test_a_run_that_detects_on_no_frame_at_all_is_refused(every):
    with pytest.raises(ValueError, match="every"):
        Take.of([_flat(90)], [0.0], _Detector([1]), every=every)


def test_a_time_for_every_frame_is_required():
    with pytest.raises(ValueError, match="3 frames"):
        Take.of([_flat(90)] * 3, [0.0, 0.1], _Detector([1, 1, 1]))


def test_a_take_whose_faces_do_not_match_its_frames_is_refused():
    with pytest.raises(ValueError, match="2 frames"):
        Take(
            frames=(_flat(90), _flat(90)),
            faces=(_face(),),
            times=(0.0, 0.1),
        )


def test_asking_for_the_frames_after_an_instant_nobody_measured_is_refused():
    # ``take.after(take.settled)`` is the whole idiom, and ``settled`` is
    # None wherever the light was never read. Refused by name rather than
    # compared against nothing.
    take = Take(frames=(_flat(90),), faces=(_face(),), times=(0.0,))

    with pytest.raises(ValueError, match="never"):
        take.after(take.settled)


def test_a_frame_that_was_dropped_cannot_claim_it_held_one_face():
    with pytest.raises(ValueError, match="dropped"):
        Take(frames=(), faces=(), times=(), missed=((0.0, 1),))


@pytest.mark.parametrize(
    "frame",
    [np.zeros((6, 8), np.uint8), np.zeros((6, 8, 3), np.float32)],
    ids=["one channel", "not uint8"],
)
def test_what_is_not_a_frame_is_refused(frame):
    with pytest.raises(ValueError, match="frame"):
        Take.of([frame], [0.0], _Detector([1]))


def _apart(first, second) -> float:
    """The furthest any one anchor of two readings stands from the other."""
    return float(
        np.abs(
            np.array(first.floor + first.ceiling)
            - np.array(second.floor + second.ceiling)
        ).max()
    )
