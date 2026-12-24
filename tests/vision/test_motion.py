"""The stirring of a face, over runs of landmarks made up for the purpose.

A face here is the five points the detector gives -- the two eyes, the nose
and the two corners of the mouth -- carried through a run of frames with
whatever was asked moving them: nothing at all, the slow wander of a face
held still, a print slid or turned or tilted past the door, and the grain of
the detector's own answers over all of it.

Every run that says a living face scores high is paired with the run of the
fake it has to be told from, on the same clock and at the same amplitude,
because a measure of liveness that only ever sees living faces cannot fail.
The clocks are the four a battery peephole really sends beside an even one:
a stream that stalls, a hole while it reconnects, a clock that never settles,
and a run that has lost a quarter of its frames to the frames where the
detector found no single face.

The amplitudes and the scores quoted in the comments were measured with this
file's own fixtures. They are not calibration: no number here comes from a
real doorstep, and what a visitor's face really gives is for a real door to
say.
"""

from __future__ import annotations

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.motion import micro_motion
from custom_components.imou_vd1_local.vision.signal import Signal

# The five landmarks of a face, in widths of that face, about its centre:
# right eye, left eye, nose, right mouth corner, left mouth corner, right and
# left being the person's own.
SHAPE = np.array(
    [
        [-0.21, -0.17],
        [0.21, -0.17],
        [0.00, 0.06],
        [-0.16, 0.26],
        [0.16, 0.26],
    ]
)

# A face at the door, half as far again, and one at the end of the path, in
# pixels of the working frame.
WIDE = 200.0
HALF = 100.0
DISTANT = 20.0

CENTRE = np.array([320.0, 240.0])

# Four seconds at thirty frames a second.
STEADY = np.arange(120) / 30.0
# Two seconds of those, then a stream that stalls to five frames a second for
# six seconds more -- a reconnect, or a device busy elsewhere.
STALLING = np.concatenate([np.arange(60) / 30.0, 2.0 + np.arange(1, 31) / 5.0])
# A second of frames, six seconds of nothing while the stream comes back, and
# a second more.
HOLED = np.concatenate([np.arange(30) / 30.0, 7.0 + np.arange(30) / 30.0])
# A clock that never settles: every interval drawn between 5 and 120 ms.
_SPREAD = np.random.default_rng(7).uniform(0.005, 0.12, 120)
JITTER = np.cumsum(_SPREAD) - _SPREAD[0]
# Thirty frames a second with a quarter of the frames gone, which is what a
# take looks like once the frames without exactly one face are dropped.
_SENT = np.arange(160) / 30.0
_KEPT = _SENT[np.random.default_rng(3).random(160) > 0.25]
DROPPED = _KEPT - _KEPT[0]

UNEVEN = {
    "a stream that stalls": STALLING,
    "a hole while it reconnects": HOLED,
    "a clock that never settles": JITTER,
    "a quarter of the frames dropped": DROPPED,
}

# How far a living face's landmarks wander, in widths of the face. Made up
# for these fixtures and generous on purpose: what is under test is the
# measure -- what it reads, what it refuses, and what it refuses to be fooled
# by -- and never how faint a real face's stirring is, which only frames from
# a real door can say.
STIR = 0.05
# The detector's own jitter on a face this wide, in pixels. A landmark is
# never put in quite the same place twice, and that unsteadiness is the thing
# a photograph has that a measure of movement could mistake for life.
GRAIN = 0.5


def _wander(at: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A smooth wander of its own for each landmark, of unit size.

    Two sines a coordinate, between a fifth of a hertz and one, with phases
    of their own: slow enough that a face has really moved between two
    frames, and apart enough from landmark to landmark that no single
    movement of the whole face can account for them.
    """
    rates = rng.uniform(0.2, 1.0, (5, 2, 2))
    phases = rng.uniform(0, 2 * np.pi, (5, 2, 2))
    return np.sin(2 * np.pi * rates * at[:, None, None, None] + phases).sum(
        axis=3
    )


def _track(
    times: np.ndarray,
    *,
    width: float = WIDE,
    centre: np.ndarray = CENTRE,
    stir: float = 0.0,
    grain: float = 0.0,
    seed: int = 0,
    slide: float = 0.0,
    turn: float = 0.0,
    approach: float = 0.0,
    shake: float = 0.0,
    tremor: float = 0.0,
    rock: float = 0.0,
    rate: float = 1.0,
    tilt: float = 0.0,
) -> np.ndarray:
    """Where the five landmarks fall in each frame, in pixels.

    ``stir`` is the wander of a living face and ``tilt`` the turning of a
    flat thing about its own vertical axis, in degrees; neither is a movement
    of the face as one rigid body. The rest is: ``slide`` carries the face so
    many pixels across the frame, ``turn`` rotates it by so many degrees over
    the run, ``approach`` grows it by that fraction as it comes nearer,
    ``shake`` is the drift of the hand holding a print as a random walk of so
    many pixels a frame, and ``tremor`` and ``rock`` swing that hand to and
    fro at ``rate`` hertz, by so many pixels and so many degrees. ``grain``
    is the detector's own jitter, added to every landmark on its own.
    """
    rng = np.random.default_rng(seed)
    at = np.asarray(times, dtype=np.float64)
    part = (at - at[0]) / ((at[-1] - at[0]) or 1.0)
    points = np.broadcast_to(SHAPE, (len(at), 5, 2)).copy()
    if stir:
        points = points + stir * _wander(at, rng)
    if tilt:
        # A plane turning about its vertical axis and seen head on: its width
        # closes as the cosine of the angle, and nothing else about it moves.
        angle = np.deg2rad(tilt) * np.sin(2 * np.pi * 0.3 * at)
        points = points * np.stack(
            [np.cos(angle), np.ones(len(at))], axis=1
        )[:, None, :]
    angle = np.deg2rad(turn) * part + np.deg2rad(rock) * np.sin(
        2 * np.pi * rate * at
    )
    turned = np.stack(
        [
            np.stack([np.cos(angle), -np.sin(angle)], axis=1),
            np.stack([np.sin(angle), np.cos(angle)], axis=1),
        ],
        axis=1,
    )
    size = width * (1 + approach * part)
    points = size[:, None, None] * np.einsum(
        "nij,nkj->nki", turned, points
    )
    where = centre + np.outer(slide * part, [1.0, 0.0])
    if shake:
        where = where + np.cumsum(rng.normal(0, shake, (len(at), 2)), axis=0)
    if tremor:
        swing = 2 * np.pi * rate * at
        where = where + tremor * np.stack([np.sin(swing), np.cos(swing)], 1)
    points = points + where[:, None, :]
    if grain:
        points = points + rng.normal(0, grain, points.shape)
    # Float32, as the detector gives its landmarks.
    return points.astype(np.float32)


def _faces(
    track: np.ndarray, box: tuple[int, int, int, int] | None = None
) -> list[Face]:
    """One face per frame, its box drawn round its landmarks."""
    faces = []
    for points in track:
        if box is None:
            low, high = points.min(axis=0), points.max(axis=0)
            drawn = (
                int(low[0]),
                int(low[1]),
                max(1, int(high[0] - low[0])),
                max(1, int(high[1] - low[1])),
            )
        else:
            drawn = box
        faces.append(
            Face(box=drawn, score=0.9, landmarks=np.asarray(points))
        )
    return faces


def _score(track: np.ndarray, times: np.ndarray) -> float | None:
    return micro_motion(_faces(track), times).score


# Every way a photograph can move in front of a door, none of which is a
# face stirring: standing on something, held in poor light where the detector
# can barely hold a landmark, held in a hand, carried up the path, and walked
# past. They are used together wherever the claim is about photographs as a
# class rather than about one of them.
FAKES = {
    "on a tripod": dict(grain=GRAIN),
    "in poor light": dict(grain=5.0),
    "in a shaking hand": dict(shake=1.5, grain=GRAIN),
    "carried up the path": dict(
        slide=250.0, turn=90.0, approach=3.0, grain=1.0
    ),
    "slid past the door": dict(slide=300.0, grain=GRAIN),
}

# The two bars these tests share. They are measured: over twenty seeds of a
# print on each of the five clocks -- still, shaken, slid, turned, carried
# nearer, and with the detector's grain from half a pixel to ten -- not one
# of them scored anything at all, while a living face scored from 0.94 up on
# the same clocks and 0.86 on the shortest run this measure will read. The
# bars sit in the gap between the two, and the point of the paired tests
# below is that there is a gap for them to sit in at all. Before the grain's
# own margin was taken off, a print whose landmarks jittered by five pixels
# scored 0.72 and there was no such gap.
FAKE = 0.2
LIVE = 0.6


def test_a_face_that_never_moves_at_all_scores_low():
    # Not a photograph but the impossible thing: a face whose landmarks fall
    # on exactly the same pixels in all 120 frames. What comes back is a
    # thousandth of a billionth of nothing, which is the arithmetic's own
    # dust and not a movement.
    still = _track(STEADY)

    assert _score(still, STEADY) == pytest.approx(0.0, abs=1e-9)


def test_a_face_held_perfectly_still_is_measured_and_found_still():
    # A zero and a refusal are not the same answer and the verdict weighs
    # them differently: this one was measured, and there was nothing in it.
    # That a face held still is not thereby a photograph is the verdict's to
    # know; this layer only says how much the face stirred.
    signal = micro_motion(_faces(_track(STEADY)), STEADY)

    assert signal.score is not None
    assert signal.score < FAKE


def test_the_ordinary_stirring_of_a_real_face_scores_high():
    # The face stays where it is and its landmarks wander against each other,
    # which is what a face held still in front of a door does. 0.95 here.
    living = _track(STEADY, stir=STIR, grain=GRAIN)

    assert _score(living, STEADY) > LIVE


@pytest.mark.parametrize("seed", range(5))
def test_the_grain_of_the_detector_alone_is_not_a_stir(seed):
    # The twin of the test above, at the same width and on the same clock: a
    # print on a tripod, the landmarks of which the detector never puts twice
    # in the same place. The grain is independent from frame to frame and a
    # stir is not, which is the whole of what tells them apart. Over sixty
    # seeds this scored nothing at all.
    print_on_a_tripod = _track(STEADY, grain=GRAIN, seed=seed)

    assert _score(print_on_a_tripod, STEADY) < FAKE


@pytest.mark.parametrize("clock", dict(even=STEADY, **UNEVEN).values(),
                         ids=dict(even=STEADY, **UNEVEN))
@pytest.mark.parametrize("seed", range(3))
def test_a_stirring_ten_times_fainter_is_still_told_from_the_grain(
    clock, seed
):
    # Where the measure stops reading matters as much as where it starts: a
    # bar set from the generous fixture above would say nothing about a face
    # that barely moves. A tenth of that wander is one pixel on a face two
    # hundred wide, twice the detector's own jitter and no more, and it still
    # comes back between 0.61 and 0.70 on every clock -- because what
    # separates a stir from the grain is not how large either of them is.
    faint = _track(clock, stir=STIR / 10, grain=GRAIN, seed=seed)

    assert _score(faint, clock) > FAKE


@pytest.mark.parametrize("grain", [2.0, 5.0])
@pytest.mark.parametrize("seed", range(5))
def test_a_detector_jittering_far_worse_still_is_not_a_stir(grain, seed):
    # Five pixels on a face two hundred wide is a detector that has nearly
    # lost the face: poor light, or a face at the edge of what it can find.
    # The measure's own uncertainty is a share of the grain, so this is where
    # it leans upward if it leans at all -- over twenty seeds it reached 0.72
    # before the grain's margin was taken off, which is a living face's
    # score. Named here with seeds because the first seed alone happened to
    # score nothing, and a single seed would have hidden all of it.
    assert _score(_track(STEADY, grain=grain, seed=seed), STEADY) < FAKE


@pytest.mark.parametrize("width", [150.0, HALF, 60.0, 30.0, DISTANT, 10.0])
def test_the_same_stirring_on_a_face_half_as_wide_scores_the_same(width):
    # The same face at the end of the path: every pixel of it, the stirring
    # and the grain alike, in the same proportion. A face is not stiller for
    # standing further off, and a measure read in pixels would say it was.
    # Scaled about the corner of the frame so that float32 holds both runs to
    # the same relative precision, which is what lets the bar be this tight.
    near = _track(STEADY, stir=STIR, grain=GRAIN)
    far = _track(
        STEADY,
        width=width,
        centre=CENTRE * width / WIDE,
        stir=STIR,
        grain=GRAIN * width / WIDE,
    )

    assert _score(far, STEADY) == pytest.approx(
        _score(near, STEADY), abs=1e-5
    )


def test_a_whole_face_sliding_across_the_frame_is_not_micro_motion():
    # A photograph walked past the door: three hundred pixels across the
    # frame, half the width of the face every second, and not one of its
    # landmarks moving against the others.
    carried = _track(STEADY, slide=300.0)

    assert _score(carried, STEADY) == 0.0


def test_a_photograph_turned_as_it_is_carried_past_is_not_stirring():
    # The hand carrying it turns it through thirty degrees and brings it a
    # quarter nearer as it goes. Taking out where the face is but not how it
    # is turned or how big it is would read all of that as movement.
    turned = _track(STEADY, slide=200.0, turn=30.0, approach=0.25)

    assert _score(turned, STEADY) == 0.0


@pytest.mark.parametrize("seed", range(5))
def test_a_photograph_carried_up_the_path_to_the_door_is_not_stirring(seed):
    # Everything about the print changes at once as its carrier walks up: it
    # grows fourfold, turns through a quarter circle and crosses the frame.
    # The shape the run is fitted with has to come from the whole run for
    # that: taken from the first frame alone, with that frame's grain in it,
    # the grain grows and turns with the face and is read as movement -- 0.84
    # measured that way, which is a living face's score, and nothing when the
    # shape is averaged over the frames.
    carried = _track(
        STEADY, slide=250.0, turn=90.0, approach=3.0, grain=1.0, seed=seed
    )

    assert _score(carried, STEADY) < FAKE


@pytest.mark.parametrize("seed", range(5))
def test_a_photograph_in_a_shaking_hand_is_not_stirring(seed):
    # A hand cannot hold anything still: the print wanders a pixel and a half
    # a frame, which over four seconds carries it further than any face
    # stirs. It wanders as one piece, and that is the difference. Nothing at
    # all, over forty seeds.
    shaken = _track(STEADY, shake=1.5, grain=GRAIN, seed=seed)

    assert _score(shaken, STEADY) < FAKE


@pytest.mark.parametrize("grain", [GRAIN, 5.0])
def test_a_photograph_scores_nothing_over_two_thousand_short_runs(grain):
    # Two thousand seeds and not a handful, over the shortest run this will
    # read, because what can put a score on a photograph is the far tail of
    # the measure's own scatter rather than its middle: rare and large, not
    # common and small. Measured -- with one standard error less taken off
    # the grain, seed 988 of this very fixture scores 0.65, a living face's
    # score, while the other 1999 score nothing at all. Fifty seeds walk
    # straight past that, and a photograph that reads as a face once in two
    # thousand tries is a door that opens to patience.
    short = np.arange(8) / 12.0

    for seed in range(2000):
        assert _score(_track(short, grain=grain, seed=seed), short) == 0.0


@pytest.mark.parametrize(
    "rate",
    [0.1, 1.0, 4.0, 8.0, 12.0, 14.9, 15.0, 15.1, 20.0, 29.0, 30.0, 60.0],
)
def test_a_photograph_waved_at_any_rate_at_all_is_not_stirring(rate):
    # Swept rather than asked at one rate, which is the mistake that let a
    # screen's flicker through the pulse: tried there at exactly sixty hertz,
    # the one rate that happened to be safe, where fifty-nine and sixty-one
    # both scored 0.96. Fifteen hertz is where this clock stops being able to
    # see anything at all, so the sweep crosses it, and the frame rate
    # itself, and goes past both -- where a swing folds back down and comes
    # out as a slow one that was never there. A print waved at any of them is
    # still a rigid thing, which is why none of this reaches the measure: it
    # scores nothing at two pixels and nothing at twenty.
    for pixels in (2.0, 20.0):
        for seed in range(2):
            waved = _track(
                STEADY, tremor=pixels, rate=rate, grain=GRAIN, seed=seed
            )
            assert _score(waved, STEADY) == 0.0


@pytest.mark.parametrize("rate", [0.3, 1.0, 4.0, 10.0, 14.9, 20.0, 29.0])
def test_a_photograph_rocked_in_the_hand_at_any_rate_is_not_stirring(rate):
    # The same sweep for a turning hand rather than a shaking one, since a
    # rotation reaches the landmarks differently from a shift: the points
    # swap places about the centre instead of travelling together.
    for degrees in (5.0, 30.0):
        for seed in range(2):
            rocked = _track(
                STEADY, rock=degrees, rate=rate, grain=GRAIN, seed=seed
            )
            assert _score(rocked, STEADY) == 0.0


@pytest.mark.parametrize("clock", dict(even=STEADY, **UNEVEN).values(),
                         ids=dict(even=STEADY, **UNEVEN))
def test_a_photograph_comes_back_at_nothing_and_not_at_a_small_number(clock):
    # Every way a print can be held, on every clock the device sends: on a
    # tripod, in poor light where the detector cannot hold a landmark to five
    # pixels, in a shaking hand, carried up the path, slid across the door.
    # None of them scores a thousandth. That is the margin taken off the
    # grain doing its work -- halve it and these begin to score -- and it is
    # what lets the verdict read a small number here as a real measurement
    # rather than as the measure clearing its throat.
    for fake in FAKES.values():
        for seed in range(5):
            assert _score(_track(clock, seed=seed, **fake), clock) == 0.0


@pytest.mark.parametrize("clock", UNEVEN.values(), ids=UNEVEN)
@pytest.mark.parametrize("seed", range(3))
def test_an_uneven_clock_does_not_put_a_stir_in_a_photograph(clock, seed):
    # The grain cancels because it is independent from one frame to the next,
    # and whether the next frame came a thirtieth of a second later or six
    # seconds later does not change that. A measure that leaned on an even
    # clock would have its own answer on every one of these.
    shaken = _track(clock, shake=1.5, grain=GRAIN, seed=seed)

    assert _score(shaken, clock) < FAKE


@pytest.mark.parametrize("clock", UNEVEN.values(), ids=UNEVEN)
def test_an_uneven_clock_does_not_lean_the_measure_upward(clock):
    # Not the worst of ten photographs but their average, which is where a
    # leaning shows and scatter does not. This is the shape of the failure
    # the pulse paid for: its first measure laid an even time base under the
    # frames and so read a stalling clock as a signal, and no bar could be
    # set between a photograph and a face afterwards. Nothing here is laid
    # under anything, and ten photographs average nothing on every clock.
    grains = [
        _score(_track(clock, grain=GRAIN, seed=seed), clock)
        for seed in range(10)
    ]

    assert np.mean(grains) < 0.15


@pytest.mark.parametrize("clock", UNEVEN.values(), ids=UNEVEN)
@pytest.mark.parametrize("seed", range(3))
def test_a_real_stir_stands_clear_of_the_grain_on_the_same_clocks(
    clock, seed
):
    # The other side of the bar, and the reason refusing every uneven clock
    # would be no answer: these clocks are what the device really sends. A
    # stall costs something -- a stir is told from the grain by two frames
    # being close enough together for it hardly to have moved between them,
    # and five frames a second is not that close -- and it does not cost the
    # answer.
    living = _track(clock, stir=STIR, grain=GRAIN, seed=seed)

    assert _score(living, clock) > LIVE


def test_one_frame_where_the_detector_lost_the_landmarks_is_not_a_stir():
    # The detector puts the five points somewhere else entirely for a single
    # frame, half a face away. One frame of nonsense among a hundred and
    # twenty is as independent of its neighbours as the grain is and goes the
    # same way: nothing at all.
    lost = _track(STEADY, grain=GRAIN)
    lost[60] += np.float32(100.0)

    assert _score(lost, STEADY) < FAKE


def test_a_run_of_just_enough_frames_still_reads_a_living_face():
    # Eight frames at twelve a second, which is the shortest and the thinnest
    # run this measure will read: the frame floor and the span floor are both
    # only just cleared. A living face scores 0.86 there and a print scores
    # nothing, so the floors are not set so high that what passes them is
    # unreadable -- which is the other half of choosing where to put them.
    short = np.arange(8) / 12.0
    living = _track(short, stir=STIR, grain=GRAIN)

    assert _score(living, short) > LIVE
    assert _score(_track(short, grain=GRAIN), short) < FAKE


def test_one_frame_where_the_detector_blew_the_face_up_does_not_set_its_size():
    # The detector puts the five points of the first frame ten times too far
    # apart, which it does when it has half a face or a face at the edge of
    # the frame. The size everything is measured against is the median over
    # the run and not that frame's, so the stirring reads as it did: taken
    # from the first frame it would read 0.66 where the face really scores
    # 0.95, and a living face would be a third of the way to a photograph for
    # one bad frame.
    living = _track(STEADY, stir=STIR, grain=GRAIN)
    blown = living.copy()
    middle = blown[0].mean(axis=0)
    blown[0] = (middle + (blown[0] - middle) * 10).astype(np.float32)

    assert _score(blown, STEADY) == pytest.approx(
        _score(living, STEADY), abs=0.05
    )


def test_the_size_is_taken_from_the_landmarks_not_from_the_box():
    # The box is whole pixels and the detector redraws it every frame; the
    # landmarks are where the measure already looks and are finer than it.
    # A box of one pixel is nonsense no caller would send, and it is here to
    # show that nothing is read from it.
    living = _track(STEADY, stir=STIR, grain=GRAIN)
    nonsense = micro_motion(_faces(living, box=(0, 0, 1, 1)), STEADY)

    assert nonsense.score == pytest.approx(_score(living, STEADY))


def test_too_few_frames_refuses_rather_than_scoring_zero():
    # Seven frames, spread over six tenths of a second at ten a second, so
    # that the run is long enough and fast enough and only their number can
    # be what stops it. Taken close together instead they would have been
    # refused for the span, and this test would have passed just the same
    # with the floor on the count of them gone.
    sparse = np.arange(7) / 10.0
    few = _track(sparse, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(few), sparse)

    assert signal.score is None and "short" in signal.why


def test_no_faces_at_all_refuse_rather_than_scoring_zero():
    signal = micro_motion([], [])

    assert signal.score is None and "short" in signal.why


def test_a_run_too_short_in_time_refuses_however_many_frames_it_holds():
    # A hundred and twenty frames taken in a tenth of a second. Nothing in
    # the clock repeats and no frame is missing; there has simply been no
    # time for a face to stir, and a face that has not stirred yet is not a
    # photograph.
    burst = np.arange(120) / 1200.0
    frames = _track(burst, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(frames), burst)

    assert signal.score is None and "short" in signal.why


@pytest.mark.parametrize("fps", [6.0, 4.0, 2.0, 1.0])
def test_frames_too_far_apart_to_tell_a_stir_from_the_grain_refuse(fps):
    # A face settling stirs about as fast as it is sampled at these rates, so
    # between two frames it has turned right round and is as unlike itself as
    # the grain is: it would be subtracted away with the grain and a living
    # face would read as a photograph. Measured, at six frames a second a
    # face whose landmarks wander between half a hertz and two scores exactly
    # nothing, and so does a print. Refusing says that in words, where a zero
    # would have been read as a measurement that found nothing.
    slow = np.arange(60) / fps
    frames = _track(slow, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(frames), slow)

    assert signal.score is None and "slow" in signal.why


def test_the_slowest_camera_this_will_read_still_reads_a_living_face():
    # The other side of that bar, which is the half nobody writes: refusing
    # everything would pass every test above and measure nothing ever. At
    # eight frames a second -- the slowest allowed, and slower than the
    # peephole sends when it is busy -- a living face still scores 0.94 and
    # a print still scores nothing.
    slow = np.arange(40) / 8.0
    living = _track(slow, stir=STIR, grain=GRAIN)

    assert _score(living, slow) > LIVE
    assert _score(_track(slow, grain=GRAIN), slow) == 0.0


@pytest.mark.parametrize(
    "clock",
    [
        [0.0, 0.1, 0.1, 0.2, 0.3],
        [0.0, 0.1, 0.05, 0.2, 0.3],
        [0.0, 0.1, np.nan, 0.2, 0.3],
    ],
    ids=["repeats", "goes backwards", "is not a number"],
)
def test_timestamps_that_repeat_or_go_backwards_refuse(clock):
    # The stream regenerates its timestamps across a reconnect. The run is
    # long enough and fast enough otherwise, so only the clock can be what
    # stops it.
    bad = np.concatenate([clock, STEADY[5:] + 1.0])
    living = _track(STEADY, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(living), bad)

    assert signal.score is None and "clock" in signal.why


def test_a_face_whose_landmarks_are_all_at_one_point_refuses():
    # Five landmarks on one pixel: there is no face there to measure a
    # movement against the size of, and a movement divided by no size at all
    # is every movement there could be.
    flat = np.broadcast_to(CENTRE, (len(STEADY), 5, 2)).astype(np.float32)

    signal = micro_motion(_faces(flat), STEADY)

    assert signal.score is None and "size" in signal.why


def test_what_was_measured_is_said_in_words_with_the_score():
    living = _track(STEADY, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(living), STEADY)

    assert isinstance(signal, Signal)
    assert "120 frames" in signal.why and "4.0 s" in signal.why


def test_one_gap_in_the_middle_does_not_make_the_whole_run_slow():
    # A second at thirty frames, half a minute of nothing while the stream
    # comes back, a second at thirty again. The steps average out to just
    # over half a second apart, which is slower than this will read; in fact
    # fifty-nine of the sixty frames are a thirtieth of a second apart and it
    # never ran slowly at all. The words carry both counts, so whoever weighs
    # this score can see how thin the run was without being told twice.
    long_hole = np.concatenate(
        [np.arange(30) / 30.0, 31.0 + np.arange(30) / 30.0]
    )
    living = _track(long_hole, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(living), long_hole)

    assert signal.score is not None and signal.score > LIVE
    assert "60 frames over 32.0 s" in signal.why


@pytest.mark.parametrize(
    "faces, times",
    [(12, 11), (11, 12)],
    ids=["a timestamp short", "a face short"],
)
def test_faces_and_times_of_different_lengths_are_refused(faces, times):
    track = _track(STEADY, stir=STIR)

    with pytest.raises(ValueError, match="one run"):
        micro_motion(_faces(track[:faces]), STEADY[:times])


@pytest.mark.parametrize(
    "landmarks",
    [
        np.zeros((5, 3), np.float32),
        np.zeros(10, np.float32),
        np.zeros((2, 2), np.float32),
    ],
    ids=["three columns", "flattened", "two points"],
)
def test_landmarks_that_are_not_five_points_of_two_are_refused(landmarks):
    # Fewer than three points a similarity fits exactly, so nothing would
    # ever be left over to read as a stir: this one fails open and is
    # refused rather than answered.
    faces = [
        Face(box=(0, 0, 10, 10), score=0.9, landmarks=landmarks)
        for _ in STEADY
    ]

    with pytest.raises(ValueError, match="landmark"):
        micro_motion(faces, STEADY)


def test_landmarks_that_are_not_a_number_are_refused():
    # A NaN spreads through every mean and comes back as a score of NaN,
    # which compares below every bar and so reads as a photograph.
    living = _track(STEADY, stir=STIR, grain=GRAIN)
    living[7, 2] = np.nan

    with pytest.raises(ValueError, match="landmark"):
        # The box is given rather than drawn round the landmarks, since a box
        # cannot be drawn round a point that is not a number either.
        micro_motion(_faces(living, box=(220, 150, 200, 200)), STEADY)


# What this measure cannot catch. Both of these score as a living face does,
# and both are pinned here so that nobody downstream reads a high score as
# more than it is. Telling them apart is Task 4's and the pulse's work, and
# the verdict must not reach "live" on this signal alone.


@pytest.mark.parametrize(
    "degrees, reads",
    [(2.0, 0.0), (5.0, 0.0), (10.0, 0.0), (20.0, 0.49), (30.0, 0.70),
     (45.0, 0.85), (60.0, 0.91)],
)
def test_a_print_tilted_in_a_hand_reads_as_stirring_that_parallax_must_catch(
    degrees, reads
):
    # A flat thing turned about its own vertical axis is not a rigid movement
    # of what the camera sees: the face narrows and the landmarks close on
    # each other, and no translation, rotation or scale can account for that.
    # The whole curve is written down rather than one point of it, because
    # this is the measure's largest hole and whoever closes it should be able
    # to see its shape: under ten degrees nothing comes through at all, and
    # past twenty it reads as a face. What tells a plane turning from a head
    # turning is the parallax, which is measured elsewhere.
    tilted = _track(STEADY, tilt=degrees, grain=GRAIN)

    assert _score(tilted, STEADY) == pytest.approx(reads, abs=0.02)


def test_a_face_replayed_on_a_screen_stirs_exactly_as_the_face_itself_did():
    # A phone held up to the door, playing a video of a real person. The
    # landmarks move because the face in the recording moved, and nothing
    # about their movement says it is a recording. What catches this is the
    # moiré of the panel and the pulse the panel cannot carry.
    replayed = _track(STEADY, stir=STIR, grain=GRAIN)

    assert _score(replayed, STEADY) > LIVE
