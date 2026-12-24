"""The pulse in a face, over runs of frames made up for the purpose.

A frame here is three flat rectangles: the doorway behind, the rim of the head
as the detector draws its box, and the middle of that box, where a real face
has cheeks and a nose. The pulse is painted into the middle, a few counts of
colour swinging at a rate given on purpose, and the camera's noise over all of
it. What is under test is the measure -- what it finds, what it refuses to
measure, and what it refuses to be fooled by -- and never whether the real
peephole's picture carries enough colour for it, which only frames from a real
door can say.

The scores quoted in the comments were measured with this file's own fixtures.
They are not calibration: no number here comes from a real doorstep.
"""

from __future__ import annotations

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.conditions import (
    DAYLIGHT,
    INFRARED,
)
from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.pulse import pulse
from custom_components.imou_vd1_local.vision.signal import Signal

SIZE = 32
# The head, as a detector draws it, and the middle half of that box in both
# directions, which is the part the measure is meant to read.
BOX = (8, 8, 16, 16)
MIDDLE = (12, 12, 8, 8)
# The same head half off the left edge of the frame, so that the middle of its
# box has to be cut down to what the frame holds.
OFF_BOX = (-8, 8, 16, 16)
OFF_MIDDLE = (-4, 12, 8, 8)

# Blue, green, red, in the order the stream sends them.
SKIN = np.array([120.0, 140.0, 175.0])
HAIR = np.array([40.0, 45.0, 55.0])
DOORWAY = np.array([60.0, 70.0, 80.0])
# Blood takes most from green and least from red, so a beat moves the three
# channels apart rather than together. Five counts of green, which is far more
# than a face gives and enough to survive the rounding to uint8 in patches
# this small: what is under test is the measure, not how faint it can go.
BEAT = np.array([2.0, 5.0, 1.0])

# Four seconds at thirty frames a second.
STEADY = np.arange(120) / 30.0
# Two seconds of those, and then a stream that stalls to five frames a second
# for six seconds more -- a reconnect, or a device busy elsewhere.
STALLING = np.concatenate([np.arange(60) / 30.0, 2.0 + np.arange(1, 31) / 5.0])
# A second of frames, six seconds of nothing while the stream comes back, and
# a second more.
HOLED = np.concatenate([np.arange(30) / 30.0, 7.0 + np.arange(30) / 30.0])
# A clock that never settles: every interval drawn between 5 and 120 ms, all
# of them inside what the band needs, none of them like the one before.
_SPREAD = np.random.default_rng(7).uniform(0.005, 0.12, 120)
JITTER = np.cumsum(_SPREAD) - _SPREAD[0]
# Thirty frames a second with a quarter of the frames gone, which is what a
# take looks like once the frames without exactly one face are dropped.
_SENT = np.arange(160) / 30.0
_KEPT = _SENT[np.random.default_rng(3).random(160) > 0.25]
DROPPED = _KEPT - _KEPT[0]

# Every clock a doorstep really produces, beside the even one.
UNEVEN = {
    "a stream that stalls": STALLING,
    "a hole while it reconnects": HOLED,
    "a clock that never settles": JITTER,
    "a quarter of the frames dropped": DROPPED,
}


def _paint(frame: np.ndarray, rect: tuple[int, int, int, int], colour) -> None:
    """Fill ``rect`` of ``frame`` with ``colour``, cut down to the frame."""
    x, y, width, height = rect
    frame[
        max(0, y) : min(SIZE, y + height), max(0, x) : min(SIZE, x + width)
    ] = colour


def _run(
    times: np.ndarray,
    *,
    beat: np.ndarray | None = None,
    rate: float = 1.2,
    noise: float = 1.5,
    seed: int = 0,
    lamp: float = 0.0,
    drift: np.ndarray | None = None,
    rim_beat: np.ndarray | None = None,
    rim_rate: float = 10.0,
    skin: np.ndarray = SKIN,
    box: tuple[int, int, int, int] = BOX,
    middle: tuple[int, int, int, int] = MIDDLE,
) -> list[np.ndarray]:
    """A run of frames of one face, with whatever was asked moving in it.

    ``beat`` swings the middle's colour at ``rate``; ``lamp`` multiplies the
    whole face, as a light dimming does; ``drift`` walks its colour across the
    run; ``rim_beat`` swings the rim of the box, which is what stands behind
    the head rather than the head itself.
    """
    rng = np.random.default_rng(seed)
    span = float(times[-1] - times[0]) or 1.0
    frames = []
    for at in times:
        turn = 2 * np.pi * rate * at
        frame = np.zeros((SIZE, SIZE, 3)) + DOORWAY
        rim = HAIR if rim_beat is None else HAIR + rim_beat * np.cos(
            2 * np.pi * rim_rate * at
        )
        _paint(frame, box, rim)
        face = np.array(skin, dtype=np.float64)
        if beat is not None:
            face = face + beat * np.cos(turn)
        if drift is not None:
            face = face + drift * (at - times[0]) / span
        if lamp:
            face = face * (1 + lamp * np.cos(turn))
        _paint(frame, middle, face)
        if noise:
            frame = frame + rng.normal(0, noise, frame.shape)
        frames.append(np.clip(frame, 0, 255).astype(np.uint8))
    return frames


def _faces(
    count: int, box: tuple[int, int, int, int] = BOX
) -> list[Face]:
    """One face per frame, all of them where the frames were painted."""
    return [
        Face(box=box, score=0.9, landmarks=np.zeros((5, 2), np.float32))
        for _ in range(count)
    ]


FACES = _faces(len(STEADY))
LIVING = _run(STEADY, beat=BEAT)
PHOTOGRAPH = _run(STEADY, noise=0.0)


@pytest.mark.parametrize("rate", [0.9, 1.2, 2.5, 3.5])
def test_a_synthetic_pulse_at_a_known_rate_is_found(rate):
    # 54, 72, 150 and 210 beats a minute: the band's own ends and two
    # ordinary rates between them. All four measure above 0.95 here.
    assert pulse(_run(STEADY, beat=BEAT, rate=rate), FACES, STEADY,
                 DAYLIGHT).score > 0.8


def test_a_still_photograph_has_no_pulse():
    assert pulse(PHOTOGRAPH, FACES, STEADY, DAYLIGHT).score < 0.2


@pytest.mark.parametrize("seed", range(5))
def test_the_grain_of_the_sensor_alone_is_not_a_pulse(seed):
    # A photograph as a camera really sends it: nothing moving, and a count
    # or two of noise on every pixel. Noise has no rate and so favours no
    # band, but the measure is gathered over a few dozen frequencies and
    # scatters about zero: over sixty seeds of this fixture it reached 0.24,
    # which is where the bar below comes from and which the bar the verdict
    # calls a pulse will have to clear by more.
    assert pulse(_run(STEADY, seed=seed), FACES, STEADY, DAYLIGHT).score < 0.3


# Where an uneven clock is concerned, the three tests below share one bar.
# It is measured: over sixty seeds on each of the four clocks, a photograph
# reached 0.26 on the stalling clock, 0.41 on the holed one, 0.37 on the
# jittery one and 0.34 on the dropped one -- scatter, not a leaning, since
# every one of those runs averages about 0.06, as the even clock does. The
# same clocks carrying a real pulse scored from 0.64 up. The bar sits between
# the two, and the point of the three tests is that there is a gap for it to
# sit in at all: with an even time base interpolated under the frames there
# was not one. A photograph on the stalling clock scored up to 0.80 then, and
# averaged 0.59.
UNEVEN_BAR = 0.5


@pytest.mark.parametrize("clock", UNEVEN.values(), ids=UNEVEN)
@pytest.mark.parametrize("seed", range(3))
def test_an_uneven_clock_does_not_put_a_pulse_in_a_photograph(clock, seed):
    signal = pulse(_run(clock, seed=seed), _faces(len(clock)), clock, DAYLIGHT)

    assert signal.score is None or signal.score < UNEVEN_BAR


@pytest.mark.parametrize("clock", UNEVEN.values(), ids=UNEVEN)
@pytest.mark.parametrize("seed", range(3))
def test_an_uneven_clock_does_not_put_a_pulse_in_a_screen(clock, seed):
    # Sixty swings a second, a panel's own refresh, which no clock samples
    # fast enough to see: it comes back as whatever the sampling folds it
    # into, and that must not be a heart.
    screen = _run(clock, beat=BEAT * 6, rate=60.0, seed=seed)

    signal = pulse(screen, _faces(len(clock)), clock, DAYLIGHT)

    assert signal.score is None or signal.score < UNEVEN_BAR


@pytest.mark.parametrize("clock", UNEVEN.values(), ids=UNEVEN)
def test_an_uneven_clock_does_not_lean_the_measure_into_the_band(clock):
    # Not the worst of ten photographs but their average, which is where a
    # leaning shows and scatter does not. On an even clock ten of them
    # average 0.05. Read off an even time base interpolated under the frames
    # they averaged 0.59 on the stalling clock, 0.35 on the jittery one and
    # 0.25 on the dropped one: the measure leaning, not the grain. Refusing
    # counts as not leaning, which is why a refusal reads as nothing here.
    grains = [
        pulse(_run(clock, seed=seed), _faces(len(clock)), clock, DAYLIGHT)
        for seed in range(10)
    ]
    read = [signal.score for signal in grains if signal.score is not None]

    assert np.mean(read or [0.0]) < 0.2


@pytest.mark.parametrize("clock", UNEVEN.values(), ids=UNEVEN)
def test_a_real_pulse_stands_clear_of_the_grain_on_the_same_clocks(clock):
    # The other side of the bar, and the reason refusing everything uneven
    # would be no answer: these clocks are what the device really sends.
    living = _run(clock, beat=BEAT)

    signal = pulse(living, _faces(len(clock)), clock, DAYLIGHT)

    assert signal.score > UNEVEN_BAR


@pytest.mark.parametrize("seed", range(5))
def test_a_slower_camera_does_not_turn_the_grain_into_a_pulse(seed):
    # The band is a fixed slice of hertz and a slower camera's whole spectrum
    # is narrower, so the band takes a larger share of it for nothing: at nine
    # frames a second the heart's band is three quarters of everything there
    # is to see, and grain alone would score 0.73 if the share were what was
    # measured. Set against how wide each side is, it scores what it scores
    # at thirty frames a second, which is nothing. The peephole's rate is not
    # ours to fix -- it falls when the device is busy -- so a measure that
    # moved with it would have no single bar.
    slow = np.arange(108) / 9.0

    assert pulse(_run(slow, seed=seed), _faces(len(slow)), slow,
                 DAYLIGHT).score < 0.4


def test_one_gap_in_the_middle_does_not_make_the_whole_run_slow():
    # A second at thirty frames, six seconds of nothing while the stream
    # reconnects, a second at thirty again. On average that is seven frames a
    # second and far too slow to read; in fact it never ran slowly at all,
    # and the sixty frames it did send hold a beat between them. The words
    # carry both counts, so whoever weighs this score can see how thin the
    # run was without being told a second time.
    signal = pulse(_run(HOLED, beat=BEAT), _faces(len(HOLED)), HOLED, DAYLIGHT)

    assert signal.score is not None
    assert "60 frames over 8.0 s" in signal.why


def test_a_run_that_is_mostly_gap_refuses_rather_than_fitting_it_all():
    # A hundred and twenty frames a millisecond apart and one a minute later.
    # Nothing in the clock repeats or goes backwards and the frames that are
    # there are dense, so every other rule lets it through, while the rates
    # such a run asks to be fitted at -- thirty thousand of them, for a
    # hundred and twenty frames to answer for -- are bounded by nothing.
    burst = np.concatenate([np.arange(119) * 0.001, [60.0]])

    signal = pulse(_run(burst), _faces(len(burst)), burst, DAYLIGHT)

    assert signal.score is None and "mostly gap" in signal.why


def test_infrared_refuses_to_measure_rather_than_guessing():
    signal = pulse(LIVING, FACES, STEADY, INFRARED)

    assert signal.score is None and "colour" in signal.why


def test_a_sequence_too_short_to_hold_a_cycle_refuses():
    signal = pulse(LIVING[:3], FACES[:3], STEADY[:3], DAYLIGHT)

    assert signal.score is None and "short" in signal.why


def test_a_run_of_exactly_one_beat_is_refused_like_a_shorter_one():
    # Thirteen frames over a second and three sevenths, which is one beat of
    # the slowest heart the band allows, at a shade over eight frames a
    # second. The rates are read in whole multiples of one over the run, so
    # the lowest of them lands exactly on the floor of the band and every one
    # of them is inside it: there is then nothing outside the band to set the
    # band against, and the share of it would be a nothing over a nothing.
    one_beat = np.linspace(0, 1 / 0.7, 13)

    signal = pulse(_run(one_beat), _faces(len(one_beat)), one_beat, DAYLIGHT)

    assert signal.score is None and "short" in signal.why


def test_a_run_of_no_frames_at_all_refuses_rather_than_scoring_zero():
    signal = pulse([], [], [], DAYLIGHT)

    assert signal.score is None and "short" in signal.why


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
    # The stream regenerates its timestamps across a reconnect, and two frames
    # at one instant would be a rate of infinity. The run is long enough and
    # fast enough otherwise, so only the clock can be what stops it.
    bad = np.concatenate([clock, STEADY[5:] + 1.0])

    signal = pulse(LIVING, FACES, bad, DAYLIGHT)

    assert signal.score is None and "clock" in signal.why


def test_frames_too_far_apart_to_catch_a_fast_heart_refuse():
    # Five frames a second cannot tell four beats a second from anything
    # quicker: whatever is faster folds back into the band and is read there.
    slow = np.arange(25) / 5.0
    frames = _run(slow, beat=BEAT)

    signal = pulse(frames, _faces(len(slow)), slow, DAYLIGHT)

    assert signal.score is None and "slow" in signal.why


@pytest.mark.parametrize(
    "rate", [4.5, 10.0], ids=["over the fastest heart", "a screen's flicker"]
)
def test_a_rate_outside_the_human_band_is_not_a_pulse(rate):
    # Ten swings a second is what a screen can produce and a heart cannot.
    # Four and a half is 270 beats a minute, just over the top of the band
    # and the side of it a screen would have to be mistaken for: a band that
    # reached up to a screen's own rate would let every panel through.
    flicker = _run(STEADY, beat=BEAT * 6, rate=rate)

    assert pulse(flicker, FACES, STEADY, DAYLIGHT).score < 0.2


def test_a_swell_slower_than_any_heart_is_not_a_pulse():
    # A quarter of a swing a second: a cloud going over, or a hand moving in
    # front of the lamp. Fifteen beats a minute is nobody's heart.
    swell = _run(STEADY, beat=BEAT * 4, rate=0.25)

    assert pulse(swell, FACES, STEADY, DAYLIGHT).score < 0.2


@pytest.mark.parametrize("seed", range(5))
def test_a_lamp_dimming_at_a_hearts_rate_is_not_a_pulse(seed):
    # The whole face brightening and dimming together at a rate a heart could
    # beat at. Blood moves the three channels apart; a light moves them
    # together, and the projection is what tells those two apart. What is left
    # of a light once it has cancelled is the grain of the sensor, and it
    # scatters like the grain, so the bar is the grain's.
    lamp = _run(STEADY, lamp=0.05, seed=seed)

    assert pulse(lamp, FACES, STEADY, DAYLIGHT).score < 0.3


@pytest.mark.parametrize("seed", range(3))
def test_a_light_whose_colour_wavers_at_a_hearts_rate_is_not_a_pulse(seed):
    # A cloud going over turns the light on a doorstep bluer and back, and
    # the camera hunting its own white balance does the same: the blue of the
    # face swings four times as far as its green, which no beat of a heart
    # does. The two directions the projection works in both carry it, so what
    # cancels it is the weight between them, tuned to this run. A fixed
    # weight would cancel only a light that moved them by the same amount.
    wavering = _run(
        STEADY, beat=np.array([48.0, 14.0, 35.0]), rate=1.0, seed=seed
    )

    assert pulse(wavering, FACES, STEADY, DAYLIGHT).score < 0.3


def test_a_light_that_changes_colour_across_the_run_does_not_hide_the_pulse():
    # The camera settles its white balance over the first seconds and the
    # face greens as it goes. That is a trend, not a rate, and a trend that
    # is left in spreads itself over every bin, the heart's band included.
    warming = _run(STEADY, beat=BEAT, drift=np.array([-30.0, 30.0, -30.0]))

    assert pulse(warming, FACES, STEADY, DAYLIGHT).score > 0.8


def test_the_pulse_is_read_from_the_middle_of_the_box_not_from_its_rim():
    # A screen on the wall behind the head, flickering ten times a second.
    # It falls on the rim of the box, which is hair and doorway, and the
    # middle of the box is the only place a pulse can honestly be read from.
    televised = _run(STEADY, beat=BEAT, rim_beat=np.array([12.0, 30.0, 6.0]))

    assert pulse(televised, FACES, STEADY, DAYLIGHT).score > 0.8


def test_the_rate_is_read_from_the_clock_even_when_the_stream_stalls():
    # Thirty frames a second for two seconds, then five a second for six.
    # Counted off as if they were evenly spaced, the same heart would read as
    # 0.49 Hz -- below the band, and no pulse at all. Read at the instants
    # the frames were taken it scores 0.82, against 0.98 on an even clock:
    # a stall costs something, and it does not cost the answer.
    stalling = _run(STALLING, beat=BEAT)

    signal = pulse(stalling, _faces(len(STALLING)), STALLING, DAYLIGHT)

    assert signal.score > UNEVEN_BAR


def test_a_box_that_runs_off_the_frame_is_read_from_what_is_inside_it():
    # Half the head is off the left edge, so half the middle of its box is
    # too. Read as a slice without care, a left edge of -4 counts back from
    # the right-hand side of the frame and reads the doorway instead.
    edged = _run(STEADY, beat=BEAT, box=OFF_BOX, middle=OFF_MIDDLE)

    signal = pulse(edged, _faces(len(STEADY), box=OFF_BOX), STEADY, DAYLIGHT)

    assert signal.score > 0.8


def test_a_face_with_no_light_on_it_refuses_rather_than_dividing_by_it():
    # Every channel of the face at nothing at all, which is what a sensor
    # sends of a face in deep shadow. There is no level to set a colour
    # against, and a colour set against nothing is every colour at once.
    dark = _run(STEADY, noise=0.0, skin=np.zeros(3))

    signal = pulse(dark, FACES, STEADY, DAYLIGHT)

    assert signal.score is None and "light" in signal.why


def test_what_was_measured_is_said_in_words_with_the_score():
    signal = pulse(LIVING, FACES, STEADY, DAYLIGHT)

    assert isinstance(signal, Signal)
    assert "120 frames" in signal.why and "4.0 s" in signal.why


@pytest.mark.parametrize(
    "faces, times",
    [(FACES[:-1], STEADY), (FACES, STEADY[:-1])],
    ids=["a face short", "a timestamp short"],
)
def test_frames_faces_and_times_of_different_lengths_are_refused(faces, times):
    with pytest.raises(ValueError, match="one run"):
        pulse(LIVING, faces, times, DAYLIGHT)


def test_a_light_nobody_knows_is_refused_rather_than_read_as_either():
    with pytest.raises(ValueError, match="daylight"):
        pulse(LIVING, FACES, STEADY, "moonlight")


@pytest.mark.parametrize(
    "frame",
    [np.zeros((SIZE, SIZE), np.uint8), np.zeros((SIZE, SIZE, 3), np.float32)],
    ids=["one channel", "not uint8"],
)
def test_what_is_not_a_frame_is_refused(frame):
    frames = [frame] + LIVING[1:]

    with pytest.raises(ValueError, match="frame"):
        pulse(frames, FACES, STEADY, DAYLIGHT)


@pytest.mark.parametrize(
    "box",
    [(-20, 8, 16, 16), (8, 8, 0, 16)],
    ids=["wholly outside", "no width"],
)
def test_a_face_the_frame_does_not_hold_is_refused(box):
    with pytest.raises(ValueError, match="box"):
        pulse(LIVING, _faces(len(STEADY), box=box), STEADY, DAYLIGHT)
