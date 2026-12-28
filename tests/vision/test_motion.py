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

import re
import tracemalloc

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.motion import micro_motion, parallax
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


def _grain(
    shape: tuple[int, ...],
    size: float,
    rng: np.random.Generator,
    *,
    remember: float = 0.0,
    smoothed: int = 0,
    heavy: float = 0.0,
    lopsided: float = 1.0,
) -> np.ndarray:
    """The detector's own error, of whatever shape was asked for.

    Plain grain is independent from one frame to the next, which is the one
    thing this whole measure leans on, so every way it is not has to be
    offered here. ``remember`` carries this much of each frame's error into
    the next, as a camera's own processing does; ``smoothed`` is the running
    mean of so many frames that temporal denoising leaves, which every camera
    turns on at night; ``heavy`` gives the error this many degrees of
    freedom, so that it strays wildly now and then instead of politely;
    ``lopsided`` makes one landmark this many times as unsteady as the rest.
    """
    if heavy:
        error = rng.standard_t(heavy, shape) * size
    else:
        error = rng.normal(0, size, shape)
    if remember:
        error = error * np.sqrt(1 - remember**2)
        for at in range(1, len(error)):
            error[at] += remember * error[at - 1]
    if smoothed:
        padded = np.concatenate([error] + [error[-1:]] * (smoothed - 1))
        error = np.sqrt(smoothed) * np.stack(
            [
                padded[at : at + smoothed].mean(axis=0)
                for at in range(len(error))
            ]
        )
    if lopsided != 1.0:
        error[:, 0] *= lopsided
    return error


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
    tilt_rate: float = 0.3,
    curl: float = 0.0,
    readout: float = 0.0,
    **grain_shape: float,
) -> np.ndarray:
    """Where the five landmarks fall in each frame, in pixels.

    ``stir`` is the wander of a living face and ``tilt`` the turning of a
    flat thing about its own vertical axis at ``tilt_rate`` hertz, in
    degrees; neither is a movement of the face as one rigid body. The rest
    is: ``slide`` carries the face so many pixels across the frame, ``turn``
    rotates it by so many degrees over the run, ``approach`` grows it by that
    fraction as it comes nearer, ``shake`` is the drift of the hand holding a
    print as a random walk of so many pixels a frame, and ``tremor`` and
    ``rock`` swing that hand to and fro at ``rate`` hertz, by so many pixels
    and so many degrees. ``grain`` is the detector's own error, of whatever
    shape ``grain_shape`` asks ``_grain`` for. ``curl`` bends the print
    instead of turning it, by the square of the height rather than by its
    first power, which is the one thing paper does that no affine map can
    account for. ``readout`` is how long a rolling shutter takes to read the
    frame from top to bottom, which skews whatever is moving while it
    reads.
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
        angle = np.deg2rad(tilt) * np.sin(2 * np.pi * tilt_rate * at)
        points = points * np.stack(
            [np.cos(angle), np.ones(len(at))], axis=1
        )[:, None, :]
    if curl:
        bend = curl * np.sin(2 * np.pi * tilt_rate * at)
        points[:, :, 0] += 4 * bend[:, None] * points[:, :, 1] ** 2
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
    if readout:
        # A rolling shutter reads the rows one after another, so a row near
        # the bottom of the face is read later than the one at the top, and
        # whatever is moving has moved on by then. The face is skewed by its
        # own speed, and as the speed changes so does the skew.
        speed = np.gradient(points[:, :, 0].mean(axis=1), at)
        down = points[:, :, 1] - points[:, :, 1].min(axis=1, keepdims=True)
        height = float(np.ptp(points[:, :, 1]))
        points[:, :, 0] += speed[:, None] * readout * down / max(height, 1e-9)
    if grain:
        points = points + _grain(points.shape, grain, rng, **grain_shape)
    # Float32, as the detector gives its landmarks.
    return points.astype(np.float32)


def _delivered_twice(
    track: np.ndarray, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The same run with every frame sent twice on an even, honest clock.

    What a stream does when the device falls behind its own container rate:
    this integration's ffmpeg regenerates timestamps over whatever content
    arrives, so the repeated content comes with a clock that says nothing is
    wrong. Nothing in the timestamps betrays it; only the landmarks do.
    """
    twice = np.repeat(track, 2, axis=0)
    step = float(np.median(np.diff(times))) / 2
    return twice, np.arange(len(twice)) * step


def _mislaid(
    track: np.ndarray, pixels: float, frames: int, times: int, seed: int = 0
) -> np.ndarray:
    """One landmark put wrong by ``pixels`` for ``frames`` at a time.

    A reflection on glass, a shadow, a crease in the print: the detector
    holds four points and puts the fifth somewhere else for a moment. It is
    an error that outlives a frame, which is the shape of thing this measure
    has to be careful of.
    """
    rng = np.random.default_rng(seed)
    out = track.astype(np.float64).copy()
    for start in np.linspace(0, len(out) - frames - 1, times).astype(int):
        out[start : start + frames, rng.integers(0, 5)] += pixels
    return out.astype(np.float32)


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
# of them scored anything at all, while a living face scored from 0.91 up on
# the same clocks and 0.86 on the shortest run this measure will read. The
# bars sit in the gap between the two, and the point of the paired tests
# below is that there is a gap for them to sit in at all. Before the grain's
# own margin was taken off, a print whose landmarks jittered by five pixels
# scored 0.72; before the two frames of a comparison were taken a fifth of a
# second apart rather than side by side, a print in poor light delivered
# twice a frame scored 0.87. Neither left a gap at all.
FAKE = 0.2
LIVE = 0.6


# -- which way one face is turned ---------------------------------------------
#
# A rigid face of five points, turned about its own vertical axis and
# flattened onto the picture the way a camera flattens it. The model is the
# one `turn_of` carries -- eyes a unit apart, the nose `NOSE_FORWARD` in
# front of their plane -- so an exact reading is the thing being checked,
# and the interesting answers are the ones about faces the model does not
# describe: tipped over, further away, a deeper nose than the average.


def _turned(
    yaw: float, roll: float = 0.0, apart: float = 60.0, nose: float | None = None
) -> np.ndarray:
    from custom_components.imou_vd1_local.vision.motion import NOSE_FORWARD

    points = np.array(
        [
            [-0.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.55, NOSE_FORWARD if nose is None else nose],
            [-0.3, 1.0, 0.1],
            [0.3, 1.0, 0.1],
        ]
    )
    about = np.radians(yaw)
    turn = np.array(
        [
            [np.cos(about), 0.0, np.sin(about)],
            [0.0, 1.0, 0.0],
            [-np.sin(about), 0.0, np.cos(about)],
        ]
    )
    flat = (points @ turn.T)[:, :2] * apart
    over = np.radians(roll)
    return flat @ np.array(
        [[np.cos(over), -np.sin(over)], [np.sin(over), np.cos(over)]]
    ).T


@pytest.mark.parametrize("yaw", [-70, -45, -30, -15, 0, 15, 30, 45, 70])
def test_a_turned_face_reads_the_angle_it_was_turned_by(yaw):
    """Degrees, signed, and positive towards the face's own left."""
    from custom_components.imou_vd1_local.vision.motion import turn_of

    assert turn_of(_turned(yaw)) == pytest.approx(yaw, abs=0.5)


def test_a_head_tipped_over_reads_the_same_as_one_held_level():
    """The eye line is the face's own axis and moves with nothing."""
    from custom_components.imou_vd1_local.vision.motion import turn_of

    assert turn_of(_turned(30, roll=40)) == pytest.approx(30, abs=0.5)
    assert turn_of(_turned(30, roll=-25)) == pytest.approx(30, abs=0.5)


def test_a_face_down_the_corridor_reads_the_same_as_one_at_the_door():
    from custom_components.imou_vd1_local.vision.motion import turn_of

    assert turn_of(_turned(30, apart=9.0)) == pytest.approx(30, abs=1.0)


def test_a_nose_the_model_does_not_describe_stays_in_its_bucket():
    """``NOSE_FORWARD`` is a model of a face, not a measurement of
    anybody's. A fifth deeper or shallower moves a three-quarter view by
    about five degrees, which is inside the bucket and not out of it.
    """
    from custom_components.imou_vd1_local.vision.motion import NOSE_FORWARD, turn_of

    assert turn_of(_turned(30, nose=NOSE_FORWARD * 1.2)) == pytest.approx(35, abs=1.0)
    assert turn_of(_turned(30, nose=NOSE_FORWARD * 0.8)) == pytest.approx(25, abs=1.0)


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((3, 2)),
        np.zeros((5, 2)),
        np.full((5, 2), np.nan),
        np.array([[np.inf, 0.0], [1.0, 0.0], [0.5, 1.0], [0.0, 2.0], [1.0, 2.0]]),
        np.zeros((5, 3)),
    ],
)
def test_points_that_are_not_five_points_read_nothing_at_all(points):
    """No reading, rather than a reading nobody can stand behind."""
    from custom_components.imou_vd1_local.vision.motion import turn_of

    assert turn_of(points) == 0.0


def test_a_face_that_never_moves_at_all_scores_low():
    # A face that does not move, as a camera really delivers one: the
    # landmarks fall in the same place every frame except for the pixel or so
    # the detector cannot hold them to. Nothing at all comes back.
    still = _track(STEADY, grain=GRAIN)

    assert _score(still, STEADY) == 0.0


def test_a_face_held_perfectly_still_is_measured_and_found_still():
    # A zero and a refusal are not the same answer and the verdict weighs
    # them differently: this one was measured, and there was nothing in it.
    # That a face held still is not thereby a photograph is the verdict's to
    # know; this layer only says how much the face stirred.
    signal = micro_motion(_faces(_track(STEADY, grain=GRAIN)), STEADY)

    assert signal.score is not None
    assert signal.score < FAKE


def test_landmarks_that_never_change_at_all_are_repeats_and_not_stillness():
    # The one case a camera cannot produce: the same five points to the last
    # bit, frame after frame. No detector is that steady on a real picture,
    # so what this really is is one frame delivered a hundred and twenty
    # times, and it is answered as such rather than as a face found still.
    frozen = _track(STEADY)

    signal = micro_motion(_faces(frozen), STEADY)

    assert signal.score is None
    assert "of them repeats" in signal.why and "too short" in signal.why


@pytest.mark.parametrize("fake", FAKES.values(), ids=FAKES)
def test_a_photograph_delivered_twice_a_frame_is_not_stirring(fake):
    # The sharpest of the four ways an error that outlives one frame reads as
    # life. The device falls behind its container rate and the stream sends
    # the same picture twice under a clean, even clock -- this integration's
    # ffmpeg regenerates timestamps over whatever arrives, so nothing in the
    # clock says anything is wrong. Compared frame to neighbouring frame, the
    # repeated picture has no grain between the pairs and all of it inside
    # them, and a print in poor light scored 0.872 against a living face's
    # 0.951. Compared a fifth of a second apart, every one of these is
    # nothing; and the repeats are dropped besides, so the clock goes back to
    # describing the content.
    twice, clock = _delivered_twice(_track(STEADY, **fake), STEADY)

    assert _score(twice, clock) == 0.0


@pytest.mark.parametrize("period", [2, 3, 4, 5, 6, 7, 8, 10, 12, 15])
@pytest.mark.parametrize("fresh", [0.0, 0.5, 1.0])
def test_a_few_seconds_of_video_looped_on_a_phone_is_not_stirring(
    period, fresh
):
    # The whole of the attack: a short clip playing round and round on a
    # phone held up to the door. Where the loop comes round in a time that
    # divides the gap between the two frames of a pair, both frames are the
    # same picture, the jump between them is nothing, and every bit of the
    # clip's own scatter was read as stirring -- 0.91 for a print in poor
    # light looped every six frames, against a living face's 0.94. Nothing
    # in the clock betrays it and nothing in the words said so.
    #
    # Swept across the period because only some periods align, which is the
    # tell, and across how much fresh grain the camera adds on top, because
    # fresh grain is what an attacker gets for free and it does not help:
    # the loop scored 0.89 with as much fresh grain again as the clip had.
    # The lag this measure trusts is a named constant in a public
    # repository, so the period is the attacker's to choose.
    looping = _track(STEADY, shake=1.5, grain=5.0)
    clip = looping[:period]
    looping = np.concatenate(
        [clip] * (len(STEADY) // period + 1)
    )[: len(STEADY)]
    if fresh:
        rng = np.random.default_rng(991)
        looping = looping + rng.normal(0, 5.0 * fresh, looping.shape)

    assert _score(looping.astype(np.float32), STEADY) == 0.0


@pytest.mark.parametrize("clock", dict(even=STEADY, **UNEVEN).values(),
                         ids=dict(even=STEADY, **UNEVEN))
def test_a_looped_clip_is_not_stirring_on_any_clock_the_device_sends(clock):
    # The same thing on every clock, and for three ways of holding the
    # phone. A stalling clock changes which periods align and so which loops
    # would have scored; none of them scores now.
    for kind in (dict(shake=1.5, grain=5.0), dict(grain=5.0),
                 dict(slide=300.0, grain=2.0)):
        base = _track(clock, **kind)
        for period in (2, 3, 6, 7, 12):
            clip = base[:period]
            looping = np.concatenate(
                [clip] * (len(clock) // period + 1)
            )[: len(clock)]

            signal = micro_motion(_faces(looping), clock)

            assert signal.score is None or signal.score == 0.0


@pytest.mark.parametrize("remember", [0.2, 0.5, 0.7])
@pytest.mark.parametrize("seed", range(3))
def test_a_detector_whose_error_drifts_is_not_stirring(remember, seed):
    # Grain that carries part of itself into the next frame, as a camera's
    # own processing leaves it. Read between neighbouring frames this scored
    # 0.745 at a half and 0.810 at nine tenths, because what is subtracted
    # there is only what forgets itself in exactly one frame. A fifth of a
    # second is long enough for all of these to have forgotten themselves.
    drifting = _track(STEADY, grain=2.0, remember=remember, seed=seed)

    assert _score(drifting, STEADY) < FAKE


@pytest.mark.parametrize("smoothed", [2, 3])
@pytest.mark.parametrize("grain", [0.5, 2.0, 5.0])
@pytest.mark.parametrize("clock", dict(even=STEADY, **UNEVEN).values(),
                         ids=dict(even=STEADY, **UNEVEN))
def test_the_denoising_of_a_night_camera_is_not_stirring_on_any_clock(
    smoothed, grain, clock
):
    # The same claim as the test below, but over every clock the device
    # sends and over the size of the grain as well as the length of the
    # averaging, because the size of the grain is the multiplier nobody had
    # written down: at ten frames a second a three-frame average reads 0.06
    # with half a pixel of grain and 0.26 with ten. On these clocks, which
    # all run at about thirty frames a second, three frames of averaging are
    # gone within the gap between a pair and nothing of it reads. Five
    # frames are not, on the clock that never settles -- it averages sixteen
    # frames a second, so five of them last a third of a second, longer than
    # a pair is apart -- and that case is in the limit test below with the
    # rest of its family rather than quietly left out of this sweep.
    denoised = _track(clock, grain=grain, smoothed=smoothed, seed=0)

    assert _score(denoised, clock) < FAKE


@pytest.mark.parametrize(
    "fps, smoothed, grain, worst, often",
    [(7.0, 2, 5.0, 0.85, 20), (10.0, 3, 5.0, 0.80, 2),
     (10.0, 5, 10.0, 0.93, 20), (30.0, 3, 5.0, 0.00, 0),
     (30.0, 5, 5.0, 0.00, 0)],
)
def test_a_slow_night_camera_reads_its_own_denoising_as_stirring(
    fps, smoothed, grain, worst, often
):
    # The limit stated at its true size, which is the size of a hole and not
    # of a wobble. Where the camera's own averaging outlasts the gap between
    # a pair -- which happens when the stream is slow, and a stream is slow
    # at night, and at night the grain is large and the denoising is on --
    # the grain stops being independent and is read as a face: a print on a
    # tripod reads as a living face on all twenty seeds at seven frames a
    # second with two frames of denoising, and on all twenty at ten frames a
    # second with five frames of it and ten pixels of grain -- 0.85 and 0.93
    # at worst, against a living face's 0.94. At thirty frames a second
    # neither reads anything at all, which is the other half of the claim
    # and the reason the limit is about seconds rather than frames. A slow
    # stream, a large grain, poor light and denoising switched on are four
    # names for one condition, and it is the condition in which the pulse
    # abstains and this signal carries the weight.
    #
    # Nothing purely temporal can separate grain that stays like itself for
    # as long as a face takes to stir. It is written down here, with the
    # numbers, rather than left as a sentence about correlation lengths.
    slow = np.arange(int(6 * fps) + 1) / fps
    scores = np.array([
        _score(_track(slow, grain=grain, smoothed=smoothed, seed=seed), slow)
        for seed in range(20)
    ])

    assert scores.max() == pytest.approx(worst, abs=0.08)
    assert int((scores > LIVE).sum()) >= often


@pytest.mark.parametrize("grain, reads", [(0.5, 0.19), (2.0, 0.48),
                                          (5.0, 0.70)])
def test_the_clock_that_never_settles_reads_five_frames_of_denoising(
    grain, reads
):
    # The one clock of the device's own five on which this limit bites. It
    # delivers sixteen frames a second on average, so five frames of
    # averaging last a third of a second -- longer than a pair is apart --
    # and the grain stops being independent across the comparison. It reads
    # 0.70 at a poor light's grain, where a living face reads 0.94.
    denoised = _track(JITTER, grain=grain, smoothed=5, seed=0)

    assert _score(denoised, JITTER) == pytest.approx(reads, abs=0.04)


@pytest.mark.parametrize("smoothed", [2, 3, 5])
@pytest.mark.parametrize("seed", range(3))
def test_the_temporal_denoising_of_a_night_camera_is_not_stirring(
    smoothed, seed
):
    # Every camera averages a few frames together when the light goes, and
    # the grain that survives is no longer independent. At thirty frames a
    # second even five frames of it are gone within a fifth of a second.
    # Where they are not -- a slow camera, where five frames last longer than
    # the pairs are apart -- this is read as stirring, which is written down
    # among the limits rather than claimed away.
    denoised = _track(STEADY, grain=2.0, smoothed=smoothed, seed=seed)

    assert _score(denoised, STEADY) < FAKE


@pytest.mark.parametrize(
    "pixels, frames", [(5.0, 1), (5.0, 3), (10.0, 6), (20.0, 3)]
)
def test_a_landmark_put_wrong_for_a_few_frames_is_not_stirring(
    pixels, frames
):
    # A reflection on the glass, a shadow, a crease in the print: four points
    # held and the fifth put somewhere else for a moment, four times over the
    # run. Read between neighbouring frames, six frames of it scored 0.802.
    # Here most of these runs are refused outright -- landmarks that jump
    # thirty times their middling jump are not grain and their scatter cannot
    # be read as if they were -- and the rest come back under the bar.
    signal = micro_motion(
        _faces(_mislaid(_track(STEADY, grain=GRAIN), pixels, frames, 4)),
        STEADY,
    )

    assert signal.score is None or signal.score < FAKE


@pytest.mark.parametrize(
    "clock", dict(even=STEADY, **UNEVEN).values(),
    ids=dict(even=STEADY, **UNEVEN),
)
@pytest.mark.parametrize("where", ["first", "second", "middle", "last but one",
                                   "last"])
def test_a_landmark_mislaid_in_one_frame_is_not_a_stir_wherever_it_falls(
    clock, where
):
    # Swept across where in the run the frame falls as well as how far the
    # landmark is put wrong, because the two together are what let this
    # through: the grain was averaged over the frames that found a partner a
    # fifth of a second away, while the spread it was taken from was averaged
    # over every frame. A frame with no partner -- the two at the ends of any
    # run, and any frame the far side of a gap -- then raised the spread
    # without raising anything that was taken off it. One landmark thirty
    # pixels wrong in a single such frame scored 0.62 on an even clock and
    # 0.65 on a stalling one, where the same thing in the middle of an even
    # run scored nothing: the asymmetry was the tell, and it is what this
    # test asserts away. Both halves are now averaged over the same frames,
    # each counted as often as it was paired.
    at = {"first": 0, "second": 1, "middle": len(clock) // 2,
          "last but one": len(clock) - 2, "last": len(clock) - 1}[where]

    for pixels in (15.0, 30.0, 60.0, 120.0):
        for seed in range(2):
            mislaid = _track(clock, grain=GRAIN, seed=seed).astype(np.float64)
            mislaid[at, 0] += pixels
            signal = micro_motion(
                _faces(mislaid.astype(np.float32)), clock
            )

            assert signal.score is None or signal.score == 0.0


@pytest.mark.parametrize("seed", range(5))
def test_landmarks_that_jump_wildly_are_refused_and_not_merely_scored_low(
    seed,
):
    # The twin of the tests around this one, and the half they do not say:
    # those accept a low score or a refusal, so a measure that had stopped
    # refusing altogether would pass every one of them. A landmark mislaid
    # for six frames is refused every time over these seeds, and that is
    # what is asserted. (Error with no finite variance is refused on most
    # runs and scores nothing on the rest; one landmark thirty times looser
    # than its neighbours is not refused at all any more and scores nothing,
    # which the affine fit and the conservative grain between them took care
    # of. Only the certainty is asserted here.)
    mislaid = _mislaid(_track(STEADY, grain=GRAIN, seed=seed), 10.0, 6, 4)

    signal = micro_motion(_faces(mislaid), STEADY)

    assert signal.score is None
    assert "wildly" in signal.why


def test_a_detector_with_no_finite_variance_is_refused_more_often_than_not():
    # How readily the refusal fires, and not merely that it can. Loosen the
    # bar from three jumps in a hundred to eight and this family goes from
    # eight runs in ten refused to one, while nothing else in this file
    # changes at all -- the bar could then be anywhere and no test would
    # mind. What those runs score when they are not refused is nothing,
    # which is why the count and not the score is what is asserted.
    refused = sum(
        micro_motion(
            _faces(_track(STEADY, grain=0.5, heavy=1.5, seed=seed)), STEADY
        ).score
        is None
        for seed in range(10)
    )

    assert refused >= 6


@pytest.mark.parametrize("heavy", [1.5, 2.0, 3.0])
@pytest.mark.parametrize("seed", range(4))
def test_a_detector_that_strays_wildly_now_and_then_is_refused_not_read(
    heavy, seed
):
    # Landmark error with no finite variance: mostly a pixel, now and then a
    # hundred. A comparison of two scatters cannot mean anything when a
    # handful of samples carries either side of it, and being robust to a
    # shape of error nobody has measured would be guesswork. It is refused
    # where it shows -- six runs in ten of this fixture -- and what gets
    # through comes back under the bar.
    wild = _track(STEADY, grain=0.5, heavy=heavy, seed=seed)

    signal = micro_motion(_faces(wild), STEADY)

    assert signal.score is None or signal.score < FAKE


@pytest.mark.parametrize("lopsided", [10.0, 30.0])
@pytest.mark.parametrize("seed", range(4))
def test_one_landmark_far_looser_than_the_rest_is_refused_or_read_low(
    lopsided, seed
):
    # One of the five points held thirty times as loosely as its neighbours,
    # which is what a detector does with a mouth corner in shadow. It
    # outweighs the other four in both halves of the comparison, so the
    # scatter of what is left is a quarter of what the margin was measured
    # for.
    uneven = _track(STEADY, grain=0.5, lopsided=lopsided, seed=seed)

    signal = micro_motion(_faces(uneven), STEADY)

    assert signal.score is None or signal.score < FAKE


def test_the_ordinary_stirring_of_a_real_face_scores_high():
    # The face stays where it is and its landmarks wander against each other,
    # which is what a face held still in front of a door does. 0.94 here.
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
    # comes back between 0.45 and 0.65 on every clock -- because what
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


@pytest.mark.parametrize("turn", [180.0, 360.0, 720.0])
def test_a_photograph_turned_right_round_as_it_is_carried_is_not_stirring(
    turn,
):
    # A print turned through a half, a whole and two whole circles while it
    # is carried. The shape the run is fitted with is a complex average over
    # the frames, and an average of turns that go right round cancels to
    # nothing unless each frame is turned back before it is added: a run of
    # three hundred and sixty degrees scores 0.89 when it is not, which is a
    # living face's score. Nothing short of a full turn shows it, which is
    # why the shorter turns elsewhere in this file could not.
    turned = _track(STEADY, turn=turn, slide=150.0, grain=GRAIN)

    assert _score(turned, STEADY) == 0.0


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
def test_a_photograph_scores_nothing_over_two_thousand_runs(grain):
    # Two thousand seeds and not a handful, over the shortest run this will
    # read, because what can put a score on a photograph is the far tail of
    # the measure's own scatter rather than its middle: rare and large, not
    # common and small. Measured -- with one standard error less taken off
    # the grain, seed 988 of this very fixture scores 0.65, a living face's
    # score, while the other 1999 score nothing at all. Fifty seeds walk
    # straight past that, and a photograph that reads as a face once in two
    # thousand tries is a door that opens to patience. The run is the
    # shortest this will read -- two seconds at five frames a second, ten
    # pairs -- which is where the margin has least to work with. A few of
    # these runs come back refused rather than scored, three in a hundred at
    # this length, because the grain of a short run can look wild by chance;
    # that is an answer and not a score, and it is counted here rather than
    # waved through, since a refusal that became the common answer would make
    # this test vacuous.
    short = np.arange(11) / 5.0

    refused = 0
    for seed in range(2000):
        score = _score(_track(short, grain=grain, seed=seed), short)
        refused += score is None
        assert score is None or score == 0.0
    assert refused < 100


@pytest.mark.parametrize("rate", [0.1, 4.0, 14.9, 29.0, 60.0])
def test_a_photograph_waved_or_rocked_at_any_rate_is_not_stirring(rate):
    # A few rates rather than a dozen: no rate can make a rigid movement
    # non-rigid, so these cases could never have failed on the rate alone,
    # and the sweep that matters is over the rate of something that deforms,
    # which is the test at the end of this file. What these do pin is that
    # the fit takes out a shift and a turn alike, at a hand's tremor and at
    # rates no hand reaches -- including past half the frame rate, where
    # anything undersampled folds back down.
    for pixels, degrees in ((2.0, 5.0), (20.0, 30.0)):
        for seed in range(2):
            waved = _track(
                STEADY, tremor=pixels, rate=rate, grain=GRAIN, seed=seed
            )
            rocked = _track(
                STEADY, rock=degrees, rate=rate, grain=GRAIN, seed=seed
            )

            assert _score(waved, STEADY) == 0.0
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


@pytest.mark.parametrize("seed", range(8))
def test_a_stall_does_not_widen_the_comparison_under_a_faint_stir(seed):
    # The two frames of a pair are chosen a fifth of a second apart by the
    # clock, not six frames apart by counting: where a stream drops to five
    # frames a second, six frames along is a second and a fifth, and a face
    # has stirred right past itself by then. The run below is half at thirty
    # frames a second and half at five, and the stir is twenty times fainter
    # than the generous fixture so that the score is nowhere near its ceiling
    # and the loss can show: counted in frames it reads 0.00, 0.19 and 0.19
    # on the first seeds here, against 0.26 and up when the clock is read.
    halting = np.concatenate(
        [np.arange(66) / 30.0, 2.2 + np.arange(1, 51) / 5.0]
    )

    for clock in (halting, STALLING):
        faint = _track(clock, stir=STIR / 10, grain=GRAIN, seed=seed)

        assert _score(faint, clock) > 0.4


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


def test_one_frame_where_the_detector_lost_the_face_is_not_a_stir():
    # The detector finds the face half a frame away for one frame out of a
    # hundred and twenty -- the wrong face, or a pattern in the wallpaper --
    # and all five points go with it. A whole constellation carried somewhere
    # else is a place and not a shape, so the fit accounts for it and what is
    # left is the grain. (A single landmark put wrong is a different thing
    # altogether, and is not accounted for by anything: that is the test
    # above, and it is refused rather than scored.)
    lost = _track(STEADY, grain=GRAIN)
    lost[60] += np.float32(100.0)

    assert _score(lost, STEADY) == 0.0


def test_a_run_of_just_enough_frames_still_reads_a_living_face():
    # Two seconds at five frames a second: eleven frames and ten pairs, which
    # is the shortest, slowest and thinnest run this measure will read, with
    # the span floor, the rate floor and the pair floor all only just
    # cleared. A living face scores 0.86 there and a print scores nothing, so
    # the floors are not set so high that what passes them is unreadable --
    # which is the other half of choosing where to put them.
    short = np.arange(11) / 5.0
    living = _track(short, stir=STIR, grain=GRAIN)

    assert _score(living, short) > LIVE
    assert _score(_track(short, grain=GRAIN), short) == 0.0


@pytest.mark.parametrize("seed", range(6))
def test_a_face_that_grows_across_the_run_reads_the_same_as_one_that_does_not(
    seed,
):
    # The same stirring, once from a face that holds its distance and once
    # from one that ends the run nine times the width it began it. Each frame
    # is measured against its own size, so the answer barely moves: at a
    # faint stir, where the score is nowhere near its ceiling and a drift
    # would show, the two differ by 0.030 at worst over these seeds. Measured
    # against one size for the whole run -- the median of them, or the mean
    # -- the same pair differs by 0.038 at best and 0.079 at worst, because
    # the near frames then stir further than the far ones for doing the same
    # thing. A visitor is not more alive at the door than at the gate.
    still = _track(STEADY, stir=STIR / 10, grain=GRAIN, seed=seed)
    walking = _track(
        STEADY, stir=STIR / 10, grain=GRAIN, approach=9.0, seed=seed
    )

    assert _score(walking, STEADY) == pytest.approx(
        _score(still, STEADY), abs=0.035
    )


@pytest.mark.parametrize("approach", [1.0, 3.0, 9.0])
@pytest.mark.parametrize("seed", range(3))
def test_a_visitor_walking_up_the_path_is_read_at_each_frame_s_own_size(
    approach, seed
):
    # The commonest thing that happens at a door: the visitor comes nearer,
    # and their face ends the run several times the width it began it. Every
    # frame is measured against its own size for that reason. Against one
    # size for the whole run the near frames stirred four times as far as the
    # far ones for doing the same thing, and the spread of the jumps that
    # left read as landmarks too wild to be grain: an ordinary caller walking
    # up to their own door was refused on two runs in five.
    walking = _track(
        STEADY, stir=STIR, grain=GRAIN, approach=approach, slide=200.0,
        seed=seed,
    )

    assert _score(walking, STEADY) > LIVE


@pytest.mark.parametrize("approach", [3.0, 9.0])
def test_a_photograph_carried_nearer_is_still_not_stirring(approach):
    # The twin: the same approach with a print instead of a face. Measuring
    # each frame at its own size must not have bought the living face its
    # score by making the grain look like a stir as the face grows.
    carried = _track(
        STEADY, grain=1.0, approach=approach, slide=200.0
    )

    assert _score(carried, STEADY) == 0.0


def test_the_size_is_taken_from_the_landmarks_not_from_the_box():
    # The box is whole pixels and the detector redraws it every frame; the
    # landmarks are where the measure already looks and are finer than it.
    # A box of one pixel is nonsense no caller would send, and it is here to
    # show that nothing is read from it.
    living = _track(STEADY, stir=STIR, grain=GRAIN)
    nonsense = micro_motion(_faces(living, box=(0, 0, 1, 1)), STEADY)

    assert nonsense.score == pytest.approx(_score(living, STEADY))


def test_too_few_frames_refuses_rather_than_scoring_zero():
    # Ten frames over two and a quarter seconds at four and a half a second,
    # which clears the span floor and leaves nine pairs: one short. Spread
    # thinner they would have been refused for the rate and packed closer for
    # the span, and this test would then have passed just the same with the
    # floor on their number gone.
    sparse = np.arange(10) / 4.5
    few = _track(sparse, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(few), sparse)

    assert signal.score is None and "short" in signal.why


def test_a_run_with_too_few_pairs_refuses_rather_than_scoring_zero():
    # Frames enough and seconds enough, but the stream delivers them in two
    # bursts a minute apart: inside a burst every frame has a partner a fifth
    # of a second later, across the gap none has, and what is left is fewer
    # pairs than the grain can be averaged away over. The count of frames
    # says nothing about this, which is why the floor is on the pairs.
    bursts = np.concatenate([np.arange(6) / 30.0, 60.0 + np.arange(6) / 30.0])
    frames = _track(bursts, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(frames), bursts)

    assert signal.score is None and "pairs" in signal.why


def test_no_faces_at_all_refuse_rather_than_scoring_zero():
    signal = micro_motion([], [])

    assert signal.score is None and "short" in signal.why


@pytest.mark.parametrize("span", [0.1, 1.0, 1.9])
def test_a_run_too_short_in_time_refuses_however_many_frames_it_holds(span):
    # Frames enough, at thirty a second, but not seconds enough. Nothing in
    # the clock repeats and no frame is missing; there has simply been no
    # time for a face to stir, and a face that has not stirred yet is not a
    # photograph. Pinned from just under the floor as well as far below it,
    # since a floor only tested at a tenth of a second is a floor that could
    # sit anywhere.
    burst = np.linspace(0, span, int(span * 30) + 1)
    frames = _track(burst, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(frames), burst)

    assert signal.score is None and "short" in signal.why


def test_a_run_of_just_over_two_seconds_is_read():
    # The other side of that floor. Without this the span could be raised to
    # anything and every test above would still pass.
    just_over = np.arange(64) / 30.0
    living = _track(just_over, stir=STIR, grain=GRAIN)

    assert _score(living, just_over) > LIVE


@pytest.mark.parametrize("fps", [4.5, 4.0, 3.0, 1.0])
def test_frames_too_far_apart_to_tell_a_stir_from_the_grain_refuse(fps):
    # The pairs are chosen by elapsed time, a fifth of a second apart, so the
    # camera's rate hardly matters -- until the frames are further apart than
    # that, when the camera is choosing the comparison instead of this
    # measure. At four frames a second every pair is a quarter of a second
    # apart rather than a fifth, and a face stirring once a second has turned
    # far enough in that time to be subtracted away with the grain: measured,
    # a living face scores nothing there on the slower seeds, exactly as a
    # print does. Refusing says that in words, where a zero would have been
    # read as a measurement that found nothing.
    slow = np.arange(60) / fps
    frames = _track(slow, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(frames), slow)

    assert signal.score is None and "slow" in signal.why


def test_the_slowest_camera_this_will_read_still_reads_a_living_face():
    # The other side of that bar, which is the half nobody writes: refusing
    # everything would pass every test above and measure nothing ever. At
    # five frames a second -- the slowest allowed, and slower than the
    # peephole sends when it is busy -- a living face still scores 0.92 over
    # four seconds, and a print still scores nothing.
    slow = np.arange(21) / 5.0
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
    # Five landmarks on one pixel, and that pixel wandering about the frame
    # so that no two frames are alike: there is no face there to measure a
    # movement against the size of, and a movement divided by no size at all
    # is every movement there could be.
    rng = np.random.default_rng(0)
    where = CENTRE + np.cumsum(rng.normal(0, 2.0, (len(STEADY), 2)), axis=0)
    flat = np.repeat(where[:, None, :], 5, axis=1).astype(np.float32)

    signal = micro_motion(_faces(flat), STEADY)

    assert signal.score is None and "size" in signal.why


def test_what_was_measured_is_said_in_words_with_the_score():
    living = _track(STEADY, stir=STIR, grain=GRAIN)

    signal = micro_motion(_faces(living), STEADY)

    assert isinstance(signal, Signal)
    assert "120 frames" in signal.why and "4.0 s" in signal.why
    # How many pairs and how far apart they really fell, as well as how
    # many frames. A run can hold plenty of frames and few pairs -- a stream
    # that stalls, or one with a hole -- and the pairs are what the answer
    # rests on. The gap is not always the fifth of a second it asks for
    # either: at seven frames a second the nearest frame to a fifth of a
    # second away is the next one, 0.143 s off, and what the measure can see
    # moves with it. The verdict weighs a thin or a close-paired run
    # differently, and can only do that if it is told both.
    assert "117 pairs 0.200 s apart" in signal.why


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
        np.zeros((3, 2), np.float32),
    ],
    ids=["three columns", "flattened", "two points", "three points"],
)
def test_landmarks_that_are_not_five_points_of_two_are_refused(landmarks):
    # The fit takes out every affine map, and an affine map has three of the
    # points a face carries in it: on three landmarks it fits exactly, so
    # nothing would ever be left over to read as a stir and every face would
    # pass for a flat thing moving. That is the fail-open direction, so the
    # count is refused rather than answered.
    faces = [
        Face(box=(0, 0, 10, 10), score=0.9, landmarks=landmarks)
        for _ in STEADY
    ]

    with pytest.raises(ValueError, match="points of two"):
        micro_motion(faces, STEADY)


def test_landmarks_that_are_not_a_number_are_refused():
    # A NaN spreads through every mean and comes back as a score of NaN,
    # which compares below every bar and so reads as a photograph.
    living = _track(STEADY, stir=STIR, grain=GRAIN)
    living[7, 2] = np.nan

    with pytest.raises(ValueError, match="not a number"):
        # The box is given rather than drawn round the landmarks, since a box
        # cannot be drawn round a point that is not a number either.
        micro_motion(_faces(living, box=(220, 150, 200, 200)), STEADY)


# Flat things moving, which used to be this measure's largest hole and are
# now accounted for, and what is left over after them. The fit takes out
# every affine map, which is every way a flat thing can be turned, dragged
# or skewed in front of a camera; a thing that is not flat, and a face shown
# on a screen, are what remain.


@pytest.mark.parametrize("degrees", [2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0])
def test_a_print_tilted_in_a_hand_is_not_stirring(degrees):
    # A flat thing turned about its own vertical axis narrows as the cosine
    # of the angle, and the landmarks close on each other: no turn, shift or
    # size can account for that, which is why this used to read as a face --
    # 0.37 at twenty degrees, 0.65 at thirty, 0.82 at forty-five and 0.89 at
    # sixty, where a living face reads 0.94. A stretch can account for it
    # exactly, and the fit takes out every stretch there is.
    tilted = _track(STEADY, tilt=degrees, grain=GRAIN)

    assert _score(tilted, STEADY) == 0.0


@pytest.mark.parametrize(
    "rate", [0.1, 0.3, 1.0, 3.0, 5.0, 7.0, 10.0, 14.9, 29.7, 60.3]
)
def test_a_print_flapping_at_any_rate_at_all_is_not_stirring(rate):
    # Swept over the rate of the deformation, which is the sweep that can
    # fail: five and ten times a second are the resonances, where the flap is
    # in the same place in both frames of every pair and nothing at all is
    # taken off -- they were the old measure's worst points, not its safest,
    # and a comment in this file used to say the opposite. Above half the
    # frame rate a flap folds back down and reads as a slow one. Every rate
    # of it is a flat thing moving, and every one of them now reads nothing.
    flapping = _track(STEADY, tilt=30.0, tilt_rate=rate, grain=GRAIN)

    assert _score(flapping, STEADY) == 0.0


@pytest.mark.parametrize(
    "pixels, rate", [(20.0, 0.3), (80.0, 0.3), (80.0, 1.0), (160.0, 0.5)]
)
def test_a_print_waved_before_a_rolling_shutter_is_not_stirring(
    pixels, rate
):
    # Every peephole sensor reads its rows one after another, so a print that
    # is moving is skewed by its own speed, and because the speed changes the
    # skew changes with it. That is not rigid in the image at all and used to
    # read as stirring -- 0.29 waved at a hundred and fifty pixels a second
    # and 0.53 at five hundred. A skew is an affine map like any other.
    waved = _track(
        STEADY, tremor=pixels, rate=rate, grain=GRAIN, readout=1 / 30
    )

    assert _score(waved, STEADY) == 0.0


@pytest.mark.parametrize(
    "amount, reads",
    [(0.02, 0.0), (0.05, 0.43), (0.1, 0.64), (0.2, 0.79)],
)
def test_a_print_that_curls_in_the_hand_still_reads_as_stirring(
    amount, reads
):
    # What is left when the flat things are accounted for: paper that bends.
    # A curl moves the landmarks by the square of their height rather than by
    # its first power, and no affine map has a square in it. This is the
    # honest residue of the paper attack and the curve is written out so that
    # whoever meets it can see its shape -- a barely perceptible curl reads
    # nothing, and a pronounced one reads as a face.
    #
    # It is handed to the parallax with a warning rather than a promise: a
    # curled print is not a plane either, so a planar fit will not call it
    # flat. The pulse and the moire are what have to catch this one.
    curled = _track(STEADY, curl=amount, grain=GRAIN)

    assert _score(curled, STEADY) == pytest.approx(reads, abs=0.04)


@pytest.mark.parametrize("slide", [100.0, 500.0, 2000.0])
def test_a_print_slid_at_a_steady_speed_is_not_sheared_into_a_stir(slide):
    # The other side of it, without which the test above would say only that
    # something happens when a print moves.
    slid = _track(STEADY, slide=slide, grain=GRAIN, readout=1 / 30)

    assert _score(slid, STEADY) == 0.0


def test_a_face_replayed_on_a_screen_stirs_as_the_face_itself_did():
    # A phone held up to the door, playing a video of a real person, and the
    # phone itself held in a hand: the recorded face's own stirring, carried
    # about and turned as the hand moves. Nothing in the landmarks says it is
    # a recording -- the assertion is that this scores as a living face, and
    # it is the same assertion the living test makes, which is the point. The
    # fixture is not the living one, though: the hand's movement is carried
    # on top, so what this pins is that a screen in a hand does not even cost
    # the spoof anything. What catches it is the moiré of the panel and the
    # pulse the panel cannot carry.
    in_a_hand = _track(
        STEADY, stir=STIR, grain=GRAIN, shake=1.0, slide=80.0, turn=15.0
    )

    assert _score(in_a_hand, STEADY) > LIVE


# ---------------------------------------------------------------------------
# Parallax: whether the landmarks moved as a flat thing can move, or as a head
# does. The fixtures below are not the ones above: these are five points in
# three dimensions, projected by a real pinhole with the divide by depth in it,
# because the whole question is what perspective does to a plane. A door
# viewer's lens is very wide and a print can be held very near it, and a plane
# at close range does not project affinely.


# The five points of a head, in millimetres, as a face really carries them:
# x to the person's left, y down, z away from the camera. The eyes and the two
# corners of the mouth lie within two millimetres of one plane and the nose
# stands twenty-six in front of it -- which is the whole of the depth five
# landmarks can show, and the reason this measure is the nose's story.
HEAD = np.array(
    [
        [-35.0, -32.7, 0.0],
        [35.0, -32.7, 0.0],
        [0.0, 0.0, -26.0],
        [-27.5, 28.9, -1.9],
        [27.5, 28.9, -1.9],
    ]
)
# The same face, printed: every point in one plane, and nothing else changed.
PRINT = HEAD * np.array([1.0, 1.0, 0.0])

# The focal length in pixels of a 2880-wide sensor behind a lens of this many
# degrees across. The device sends 2880x1620, so these are its own numbers: a
# hundred and twenty degrees is an ordinary door viewer and a hundred and fifty
# a wide one.
NARROW, WIDE_LENS, FISHEYE = 1440.0, 831.0, 386.0

# How far away things are, in millimetres. A visitor stands half a metre or so
# from the door; a print held up to the lens can be much nearer, and near is
# where perspective bites.
ARM = 500.0
CLOSE = 200.0

TURN = 30.0  # degrees of yaw, each way, over the run


def _seen(
    model: np.ndarray,
    times: np.ndarray,
    *,
    turn: float = TURN,
    rate: float = 0.25,
    distance: float = ARM,
    focal: float = WIDE_LENS,
    grain: float = 0.0,
    seed: int = 0,
    axis: str = "yaw",
    bend: float = 0.0,
    off: float = 0.0,
    lens: str = "pinhole",
    barrel: float = 0.0,
    approach: float = 0.0,
    roll: float = 0.0,
    **grain_shape: float,
) -> np.ndarray:
    """Where the five points land, frame by frame, through a real lens.

    ``turn`` is how far the thing rotates each way, in degrees, at ``rate``
    hertz, about its own vertical axis or, for ``axis="pitch"``, its
    horizontal one. ``bend`` curves a print into a cylinder of that sagitta in
    millimetres, which is the one thing a sheet of paper does that no plane
    does. ``off`` puts the whole thing that many degrees off the lens's axis,
    where a wide lens bends straight lines: ``lens="equidistant"`` is a true
    wide viewer and ``barrel`` a pinhole with that much polynomial distortion.
    """
    at = np.asarray(times, dtype=np.float64)
    angle = np.deg2rad(turn) * np.sin(2 * np.pi * rate * at)
    rolling = np.deg2rad(roll) * np.sin(2 * np.pi * rate * at)
    points = model.astype(np.float64).copy()
    if bend:
        points[:, 2] += bend * (1 - (points[:, 0] / 35.0) ** 2)
    part = (at - at[0]) / ((at[-1] - at[0]) or 1.0)
    away = distance * (1 - approach * part)
    seen = np.empty((len(at), len(points), 2))
    for n, (one, tilt) in enumerate(zip(angle, rolling)):
        yaw, pitch = (0.0, one) if axis == "pitch" else (one, 0.0)
        turned = _rotate(points, yaw, pitch, tilt)
        placed = turned + np.array([0.0, 0.0, away[n]])
        placed = _rotate(placed, np.deg2rad(off), 0.0, 0.0)
        seen[n] = _image(placed, focal, lens, barrel)
    if grain:
        seen = seen + _grain(seen.shape, grain, np.random.default_rng(seed),
                             **grain_shape)
    return seen.astype(np.float32)


def _rotate(points, yaw, pitch, roll):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    about_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    about_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    about_z = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return points @ (about_z @ about_x @ about_y).T


def _image(points, focal, lens, barrel):
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    if lens == "equidistant":
        # A very wide viewer: the angle off the axis, not its tangent, is what
        # is laid down on the sensor. Straight lines bend, and a plane no
        # longer maps to a plane by anything projective.
        flat = np.sqrt(x ** 2 + y ** 2)
        angle = np.arctan2(flat, z)
        scale = np.where(flat > 0, focal * angle / np.maximum(flat, 1e-12), focal)
        return CENTRE + np.stack([scale * x, scale * y], axis=1)
    u, v = x / z, y / z
    if barrel:
        squared = u ** 2 + v ** 2
        u, v = u * (1 + barrel * squared), v * (1 + barrel * squared)
    return CENTRE + focal * np.stack([u, v], axis=1)


def _depth(track: np.ndarray, times: np.ndarray) -> float | None:
    return parallax(_faces(track), times).score


# The two bars these tests share, measured against the fixtures here. A flat
# print scores nothing at all -- not a small number, nothing -- at every
# distance from a hundred millimetres to eight hundred, through every lens
# here, at every turn from ten degrees to forty-five, and on every clock. A
# head reads from 0.48 up. The gap is wide because a plane's projection keeps
# the five points' two projective invariants exactly, whatever the lens or the
# distance does to them, and a nose standing out of the plane of the eyes and
# the mouth does not.
FLAT = 0.05
DEEP = 0.45
# And what the worst grain measured here gets through at, which is neither of
# those: over twenty-four hundred runs of a flat print -- four distances, four
# turns each way, four grain sizes and five shapes of grain -- nothing passed
# 0.2, and the single worst was a night camera's five-frame denoising at 0.18.
# A bar between flat and deep therefore has somewhere to sit, and the tests
# that sweep the shape of the grain use this one rather than FLAT.
LEAK = 0.2


def test_a_flat_plane_turning_is_told_from_a_head_turning():
    # The whole of this measure in one pair: the same five points, the same
    # turn, the same lens, the same grain -- and in one of them the nose
    # stands twenty-six millimetres out of the plane of the other four.
    head = _seen(HEAD, STEADY, grain=GRAIN)
    flat = _seen(PRINT, STEADY, grain=GRAIN)

    assert _depth(head, STEADY) > DEEP
    assert _depth(flat, STEADY) < FLAT


@pytest.mark.parametrize("distance", [100.0, 150.0, CLOSE, 300.0, ARM, 800.0])
@pytest.mark.parametrize("focal", [NARROW, WIDE_LENS, FISHEYE])
def test_a_print_held_close_to_a_wide_lens_is_still_flat(distance, focal):
    # The trap this measure was written around. A plane at close range does
    # not project affinely: the half nearer the lens grows and the far half
    # shrinks, and an affine model reads what is left over as depth. Measured
    # on these fixtures, a print at two hundred millimetres leaves an affine
    # fit a third of a real head's residual and at a hundred millimetres two
    # thirds -- a false "live", and the dangerous direction.
    #
    # It reads nothing here because the model of "flat" is projective and not
    # affine: five points of a plane carry two numbers that no perspective
    # view of that plane can change, whatever the lens or the distance, and
    # it is those that are read. Swept over the distance because the whole
    # failure lives on it.
    flat = _seen(PRINT, STEADY, distance=distance, focal=focal, grain=GRAIN)

    assert _depth(flat, STEADY) < FLAT


@pytest.mark.parametrize("turn", [10.0, 15.0, 20.0, TURN, 45.0])
def test_a_print_turned_by_any_amount_at_all_is_flat(turn):
    # Swept over the turn as well as the distance, because the residual of a
    # plane under an affine model grows with both and a sweep over one alone
    # would have missed it. Ten degrees is refused rather than read -- below
    # fifteen this measure will not answer at all -- and the rest read
    # nothing.
    flat = _seen(PRINT, STEADY, turn=turn, distance=CLOSE, grain=GRAIN)

    depth = _depth(flat, STEADY)

    assert depth is None or depth < FLAT


@pytest.mark.parametrize("turn", [15.0, 20.0, TURN, 45.0])
@pytest.mark.parametrize("axis", ["yaw", "pitch"])
def test_a_head_turning_or_nodding_shows_its_nose(turn, axis):
    # A nod foreshortens the face the other way and moves the nose up and
    # down instead of side to side. Which of the two happened cannot be told
    # from five points -- a face narrowed by a turn and a face heightened by
    # a nod are the same five points unless you already know what that face
    # looks like square-on -- so both are tried and the better taken, and
    # this test is why the second look is paid for rather than argued away.
    head = _seen(HEAD, STEADY, turn=turn, axis=axis, grain=GRAIN)

    assert _depth(head, STEADY) > DEEP


@pytest.mark.parametrize("axis", ["yaw", "pitch"])
def test_a_print_nodded_or_turned_is_flat_either_way(axis):
    flat = _seen(PRINT, STEADY, axis=axis, distance=CLOSE, grain=GRAIN)

    assert _depth(flat, STEADY) < FLAT


def test_a_head_that_never_turns_refuses_rather_than_accusing():
    # A head held square to the door shows no parallax, because parallax is
    # what a turn makes. Nothing is there to be read, and a face that did not
    # turn is not thereby a photograph: the answer is that there was no
    # answer, not that the thing was flat.
    still = _seen(HEAD, STEADY, turn=0.0, grain=GRAIN)

    signal = parallax(_faces(still), STEADY)

    assert signal.score is None
    assert "turn" in signal.why


@pytest.mark.parametrize("grain", [0.25, GRAIN, 1.0, 2.0, 3.0, 5.0, 10.0])
def test_a_head_that_never_turns_refuses_however_unsteady_the_detector(grain):
    # The refusal has to hold at every grain, and this is where it was nearly
    # lost: the detector's own unsteadiness fakes a foreshortening, and read
    # raw it says a motionless face turned by four degrees at a quarter of a
    # pixel of grain and by twenty at ten pixels. What is compared is the
    # swing of the foreshortening against the swing the same grain would
    # make, so the two rise together and neither passes for the other.
    still = _seen(HEAD, STEADY, turn=0.0, grain=grain, seed=3)

    assert parallax(_faces(still), STEADY).score is None


@pytest.mark.parametrize("clock", dict(even=STEADY, **UNEVEN).values(),
                         ids=dict(even=STEADY, **UNEVEN))
def test_a_print_is_flat_on_every_clock_the_device_sends(clock):
    # The smoothing of the foreshortening and the blocks the margin is
    # counted over are both chosen by elapsed time, so a stall widens
    # neither, and no clock the device sends puts depth in a flat thing.
    flat = _seen(PRINT, clock, distance=CLOSE, grain=GRAIN)

    assert _depth(flat, clock) < FLAT


@pytest.mark.parametrize("clock", dict(even=STEADY, **UNEVEN).values(),
                         ids=dict(even=STEADY, **UNEVEN))
def test_a_head_is_read_or_refused_but_never_called_flat_on_those_clocks(
    clock
):
    # The other half of the claim, because a measure that only ever meets a
    # living face on an awkward clock cannot fail. On four of the five the
    # head is read at 0.61 and up. On the fifth -- a stream that stalls to
    # five frames a second for three quarters of the run -- it is refused,
    # and the words say why: the least depth that run could have shown is
    # 0.87, where a nose is worth about 0.5. That is the honest answer and
    # not a flat face, and the asymmetry is worth writing down, since on
    # that same clock a print IS read, and read as flat: a head leaves more
    # behind for the margin to allow for than a plane does, so the thin
    # evidence costs the living face and not the photograph.
    head = _seen(HEAD, clock, grain=GRAIN)

    signal = parallax(_faces(head), clock)

    assert signal.score is None or signal.score > DEEP
    if signal.score is None:
        assert "hide a nose" in signal.why


@pytest.mark.parametrize(
    "lens, barrel, off",
    [
        ("equidistant", 0.0, 0.0),
        ("equidistant", 0.0, 30.0),
        ("equidistant", 0.0, 60.0),
        ("pinhole", -0.25, 40.0),
        ("pinhole", -0.5, 40.0),
        ("pinhole", -0.5, 60.0),
    ],
    ids=["fisheye", "fisheye 30deg off", "fisheye 60deg off",
         "barrel 0.25", "barrel 0.5", "barrel 0.5 at 60deg"],
)
def test_a_print_through_a_lens_that_bends_straight_lines_is_still_flat(
    lens, barrel, off
):
    # What the projective model leans on is that a plane maps to a plane by a
    # homography, and a lens that bends straight lines breaks exactly that. A
    # door viewer's lens does bend them. Measured: through a true wide viewer
    # a print reads nothing anywhere in the field; under a polynomial barrel
    # of a quarter it reads 0.005 at forty degrees off the axis and 0.053 at
    # sixty, against a head's 0.4 near the middle. The corner of a strongly
    # distorted field is the one place this measure is worth less than it is
    # in the middle, and it is worth stating rather than hiding: what it
    # loses there is sensitivity, not safety.
    flat = _seen(PRINT, STEADY, lens=lens, barrel=barrel, off=off,
                 distance=300.0, grain=GRAIN)

    depth = _depth(flat, STEADY)

    assert depth is None or depth < FLAT


@pytest.mark.parametrize("grain", [GRAIN, 1.0, 2.0])
@pytest.mark.parametrize("seed", range(4))
def test_a_photograph_scores_nothing_over_every_way_of_holding_it(
    grain, seed
):
    # A print turned in a hand at four distances and two lenses, with the
    # detector's grain over all of it. The claim is not that it scores low:
    # it is that it scores nothing at all.
    for distance in (150.0, CLOSE, 400.0, 800.0):
        flat = _seen(PRINT, STEADY, distance=distance, grain=grain, seed=seed)

        depth = _depth(flat, STEADY)

        assert depth is None or depth == 0.0


@pytest.mark.parametrize(
    "shape", [dict(remember=0.9), dict(smoothed=5), dict(heavy=3.0),
              dict(lopsided=5.0)],
    ids=["an error that drifts", "a night camera's denoising",
         "an error with no finite variance", "one landmark five times worse"],
)
@pytest.mark.parametrize("seed", range(4))
def test_grain_that_outlives_a_frame_is_not_depth(shape, seed):
    # The fault that cost the micro-motion measure two rounds: grain which
    # stays like itself for longer than a frame reads as structure to
    # anything that assumes it does not. Here the depth is read as the part
    # of the nose's standing-out that rises and falls with the turn, and
    # grain of any of these shapes does not rise and fall with the turn.
    flat = _seen(PRINT, STEADY, distance=CLOSE, grain=2.0, seed=seed, **shape)

    signal = parallax(_faces(flat), STEADY)

    assert signal.score is None or signal.score < LEAK


@pytest.mark.parametrize("seed", range(4))
def test_a_print_delivered_twice_a_frame_is_not_depth(seed):
    # The stream sends the same picture twice under a clean even clock, which
    # this integration's ffmpeg invites by regenerating timestamps over
    # whatever arrives.
    flat = _seen(PRINT, STEADY, distance=CLOSE, grain=1.0, seed=seed)
    twice, clock = _delivered_twice(flat, STEADY)

    signal = parallax(_faces(twice), clock)

    assert signal.score is None or signal.score < FLAT


@pytest.mark.parametrize("width", [HALF, 60.0, DISTANT])
def test_depth_is_measured_in_sizes_of_the_face_not_in_pixels(width):
    # A visitor at the gate is twenty pixels across and one at the door two
    # hundred, and the nose stands the same fraction of the face out of the
    # plane in both. Done by moving the camera's focal length rather than the
    # distance, so that the perspective is held and only the size changes.
    near = _seen(HEAD, STEADY, focal=WIDE_LENS)
    far = _seen(HEAD, STEADY, focal=WIDE_LENS * width / 200.0)

    assert _depth(far, STEADY) == pytest.approx(_depth(near, STEADY), abs=0.02)


def test_a_face_walking_up_the_path_is_not_a_turn():
    # Coming nearer makes the face grow, which is a size and not a turn, and
    # no amount of it shows a nose. The run is refused for want of a turn
    # rather than scored as flat.
    walking = _seen(HEAD, STEADY, turn=0.0, approach=0.6, grain=GRAIN)

    signal = parallax(_faces(walking), STEADY)

    assert signal.score is None and "turn" in signal.why


def test_a_face_rolling_sideways_is_not_a_turn():
    # A head tipped towards a shoulder, or a print turned in its own plane:
    # the landmarks rotate and nothing is foreshortened, so there is no
    # parallax to read and nothing to accuse anybody of.
    rolling = _seen(HEAD, STEADY, turn=0.0, roll=40.0, grain=GRAIN)

    assert parallax(_faces(rolling), STEADY).score is None


@pytest.mark.parametrize(
    "bend, reads", [(5.0, 0.29), (10.0, 0.47), (20.0, 0.65), (30.0, 0.74)]
)
def test_a_print_bent_into_a_curve_reads_as_depth(bend, reads):
    # The honest hole, written out rather than hidden: a sheet of paper bent
    # round a hand is not a plane, and what is read from it is real depth.
    # Twenty millimetres of sagitta across a face's width -- a deliberate
    # curl, not an accident of holding -- reads as much as a nose. The curve
    # is pinned here so that whoever meets it can see its shape: a slight
    # bend reads nothing, a pronounced one reads as a face.
    #
    # The micro-motion measure has the same hole from the other side, and
    # both hand it on to the pulse and the moire. A curved print defeats
    # every measure that reads only where the landmarks fell.
    curved = _seen(PRINT, STEADY, bend=bend, grain=GRAIN)

    assert _depth(curved, STEADY) == pytest.approx(reads, abs=0.06)


def test_too_few_frames_refuses_rather_than_scoring_zero():
    head = _seen(HEAD, STEADY, grain=GRAIN)

    signal = parallax(_faces(head[:12]), STEADY[:12])

    assert signal.score is None and "too short" in signal.why


@pytest.mark.parametrize("count", [11, 13, 15])
def test_a_run_under_the_floor_is_refused_and_the_photograph_with_it(count):
    # The floor is a floor for the print as well as for the head, and that is
    # the half worth testing: a head on a run this thin is refused anyway for
    # want of evidence, while a print IS readable there and comes back flat.
    # A "flat" from a run nobody measured the floor on is the kind of
    # confident answer this layer is not allowed to give.
    clock = np.arange(count) / 5.0
    flat = _seen(PRINT, clock, distance=CLOSE, grain=GRAIN)

    signal = parallax(_faces(flat), clock)

    assert signal.score is None and "too short" in signal.why


@pytest.mark.parametrize("count", [16, 19])
def test_the_shortest_run_this_will_read_still_reads_a_living_face(count):
    # And where the floor is set was measured from both sides rather than
    # carried over from an earlier design. At five frames a second -- which
    # is what this stream falls to when it stalls -- a head is read on eight
    # runs in twelve at sixteen frames and on twelve in twelve at nineteen,
    # at 0.54 and up; under sixteen it is never read at all, so a floor any
    # lower would only let through runs that answer nothing. A print over the
    # same runs reads 0.000 every time.
    clock = np.arange(count) / 5.0
    head = _seen(HEAD, clock, grain=GRAIN)
    flat = _seen(PRINT, clock, distance=CLOSE, grain=GRAIN)

    deep = parallax(_faces(head), clock)
    plane = parallax(_faces(flat), clock)

    assert deep.score is None or deep.score > DEEP
    assert plane.score is not None and plane.score < FLAT


@pytest.mark.parametrize("span", [0.5, 1.0, 1.9])
def test_a_run_too_short_in_time_refuses_however_many_frames_it_holds(span):
    clock = np.linspace(0, span, 90)
    head = _seen(HEAD, clock, rate=1.0, grain=GRAIN)

    signal = parallax(_faces(head), clock)

    assert signal.score is None and "too short" in signal.why


@pytest.mark.parametrize("fps", [4.5, 4.0, 3.0])
def test_frames_too_far_apart_to_read_a_turn_refuse(fps):
    clock = np.arange(int(fps * 10)) / fps
    head = _seen(HEAD, clock, grain=GRAIN)

    signal = parallax(_faces(head), clock)

    assert signal.score is None and "frames a second" in signal.why


@pytest.mark.parametrize(
    "clock",
    [np.concatenate([np.arange(60) / 30.0, [1.9], np.arange(61, 120) / 30.0]),
     np.full(120, 1.0), np.arange(120)[::-1] / 30.0],
    ids=["one step back", "all the same instant", "backwards"],
)
def test_timestamps_that_repeat_or_go_backwards_refuse(clock):
    head = _seen(HEAD, STEADY, grain=GRAIN)

    signal = parallax(_faces(head), clock)

    assert signal.score is None and "clock" in signal.why


def test_four_landmarks_are_refused_because_a_plane_fits_them_exactly():
    # Four points of a plane and four points of anything else are the same
    # thing to a homography: it has eight numbers in it and four points give
    # it eight. Nothing would ever be left over, every head would read as
    # flat, and the measure would never refuse anything either. That is why
    # the count is checked rather than assumed.
    head = _seen(HEAD, STEADY, grain=GRAIN)
    faces = [
        Face(box=f.box, score=f.score, landmarks=f.landmarks[:4])
        for f in _faces(head)
    ]

    with pytest.raises(ValueError, match="5 points"):
        parallax(faces, STEADY)


def test_faces_and_times_of_different_lengths_are_refused():
    head = _seen(HEAD, STEADY, grain=GRAIN)

    with pytest.raises(ValueError, match="one run"):
        parallax(_faces(head[:100]), STEADY)


def test_landmarks_that_are_not_a_number_are_refused():
    head = _seen(HEAD, STEADY, grain=GRAIN)
    head[7, 2] = np.nan

    with pytest.raises(ValueError, match="not a number"):
        parallax(_faces(head, box=(220, 150, 200, 200)), STEADY)


@pytest.mark.parametrize("pixels", [10.0, 40.0])
@pytest.mark.parametrize("seed", range(3))
def test_a_landmark_the_detector_mislays_is_not_depth(pixels, seed):
    # A landmark lost and found again -- a reflection on glass, a crease in
    # a print, a shadow -- moves one point and leaves the other four, and a
    # homography fitted through that is fitted through nothing. It is a
    # steady direction of its own over a whole run, which is exactly what a
    # nose is, and read as the nose's own direction it scored higher than a
    # face. It is answered here by asking not how far the nose stood out but
    # how much its standing-out rose and fell with the turn, which a mislaid
    # landmark does not do.
    flat = _mislaid(
        _seen(PRINT, STEADY, distance=CLOSE, grain=GRAIN, seed=seed),
        pixels, 6, 8, seed=seed,
    )

    signal = parallax(_faces(flat), STEADY)

    assert signal.score is None or signal.score < LEAK


def test_what_was_measured_is_said_in_words_with_the_score():
    head = _seen(HEAD, STEADY, grain=GRAIN)

    signal = parallax(_faces(head), STEADY)

    assert "120 frames" in signal.why
    assert "4.0 s" in signal.why
    # The turn that was available and the detector's own unsteadiness, both
    # in the words, because what the measure could have seen is as much a
    # part of the answer as what it did see.
    assert "degree" in signal.why and "steady" in signal.why


def test_a_long_run_does_not_cost_the_square_of_its_own_length():
    # Nothing stops a caller handing over a run of minutes rather than
    # seconds, and this measure used to compare every frame with every other
    # to smooth the foreshortening: four thousand frames, a little over two
    # minutes of an ordinary stream, asked for 258 MB and nine thousand for
    # 1.3 GB, which on the box this runs on is the whole of Home Assistant
    # going down. Read by where each window begins and ends it is 11 MB, and
    # the same answer to the last digit.
    clock = np.arange(4000) / 30.0
    head = _seen(HEAD, clock, grain=GRAIN)
    faces = _faces(head)

    tracemalloc.start()
    try:
        signal = parallax(faces, clock)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert signal.score is not None and signal.score > DEEP
    assert peak < 60_000_000


def test_the_words_say_which_question_this_measure_answered():
    # Two measures read these same five points and they answer different
    # questions: the stirring asks whether the landmarks moved in a way no
    # flat thing could, this asks whether they moved as a thing with depth
    # in it does. A verdict carrying four scores needs to be able to tell
    # which is which without reading the code, and a nose that stood a
    # quarter of a face out of the plane is also the one number calibration
    # will want, since the score it is bent into is a scale of this file's
    # own choosing.
    head = _seen(HEAD, STEADY, grain=GRAIN)
    flat = _seen(PRINT, STEADY, grain=GRAIN)

    deep, plane = parallax(_faces(head), STEADY), parallax(_faces(flat), STEADY)

    assert "nose" in deep.why and "plane of the eyes" in deep.why
    assert "nose" in plane.why and "0.00 of a face" in plane.why
    # And the number in the words is the one the score was bent from, rather
    # than a second measurement nobody can check against the first.
    stood = float(re.search(r"stood ([0-9.]+) of a face", deep.why).group(1))
    assert stood > 0.5
    assert deep.score == pytest.approx(stood / (stood + 0.25), abs=0.005)


@pytest.mark.parametrize(
    "gap", [1.0, 60.0, 86400.0, 1.8e9],
    ids=["a second", "a minute", "a day", "half a century"],
)
def test_a_hole_in_the_clock_puts_no_depth_in_a_flat_thing(gap):
    # The stream regenerates its timestamps across a reconnect, and a run
    # whose clock holds one enormous hole passes every question asked about
    # the clock: its steps are still a thirtieth of a second apart in the
    # middle, and it still runs forwards. Swept over the size of the hole
    # from a second to half a century, because the two sides of it behave
    # differently and one value would have shown only one of them: up to a
    # minute both are read, the print flat and the head deep; past that the
    # foreshortening, which is smoothed over a stretch of SECONDS, has one
    # window per frame and nothing can stand clear of the detector, so both
    # are refused. What never happens at any size is a flat thing with depth
    # in it.
    flat = _seen(PRINT, STEADY, distance=CLOSE, grain=GRAIN)
    head = _seen(HEAD, STEADY, grain=GRAIN)
    clock = np.array(STEADY, dtype=np.float64)
    clock[60:] += gap

    plane = parallax(_faces(flat), clock)
    deep = parallax(_faces(head), clock)

    assert plane.score is None or plane.score < FLAT
    assert deep.score is None or deep.score > DEEP


def test_a_face_replayed_on_a_screen_turns_as_the_face_itself_did():
    # A video of a real person turning, played on a flat panel held up to the
    # door. The panel is flat; the face in it is not, and the parallax of the
    # recorded head is in the recording. Nothing in where the landmarks fall
    # says this is a recording -- the moire and the pulse are what catch it,
    # and this test exists so that nobody reads a high parallax as proof of
    # a living person.
    recorded = _seen(HEAD, STEADY, grain=GRAIN)

    assert _depth(recorded, STEADY) > DEEP
