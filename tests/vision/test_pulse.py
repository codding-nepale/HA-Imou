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
# Four seconds of those, and then a stream that stalls to five frames a
# second for four seconds more -- a device busy elsewhere, or a slow link.
STALLING = np.concatenate(
    [np.arange(120) / 30.0, 4.0 + np.arange(1, 21) / 5.0]
)
# Two seconds of frames, twelve seconds of nothing while the stream comes
# back, and two seconds more.
HOLED = np.concatenate([np.arange(60) / 30.0, 14.0 + np.arange(60) / 30.0])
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


# Hair, an ear and the edge of a head are not one colour, and a doorway
# behind them is not either: the rim of a face's box carries detail, and the
# measure wants some there to set the face against. A fixture whose rim is
# one flat colour is a backlit doorstep or a photograph on a white mount,
# which is a case of its own below and not the ordinary one.
TEXTURE = np.random.default_rng(11).uniform(0.6, 1.4, (BOX[3], BOX[2], 1))


def _paint(frame: np.ndarray, rect: tuple[int, int, int, int], colour) -> None:
    """Fill ``rect`` of ``frame`` with ``colour``, cut down to the frame.

    ``colour`` is one colour or a picture the size of the rectangle.
    """
    x, y, width, height = rect
    first_col, first_row = max(0, x), max(0, y)
    last_col, last_row = min(SIZE, x + width), min(SIZE, y + height)
    whole = np.broadcast_to(np.asarray(colour, float), (height, width, 3))
    frame[first_row:last_row, first_col:last_col] = whole[
        first_row - y : last_row - y, first_col - x : last_col - x
    ]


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
    rim_level: float | None = None,
    rim_detail: float = 1.0,
    skin: np.ndarray = SKIN,
    box: tuple[int, int, int, int] = BOX,
    middle: tuple[int, int, int, int] = MIDDLE,
) -> list[np.ndarray]:
    """A run of frames of one face, with whatever was asked moving in it.

    ``beat`` swings the middle's colour at ``rate``; ``lamp`` multiplies the
    whole face, as a light dimming does; ``drift`` walks its colour across the
    run; ``rim_beat`` swings the rim of the box, which is what stands behind
    the head rather than the head itself. ``rim_level`` makes that rim one
    flat level -- blown out, crushed, or a blank wall -- and ``rim_detail``
    takes the detail of an ordinary rim down by degrees towards it.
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
        if rim_level is None:
            _paint(frame, box, rim * (1 + (TEXTURE - 1) * rim_detail))
        else:
            _paint(frame, box, np.full(3, float(rim_level)))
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


def _screen(
    times: np.ndarray,
    rate: float,
    seed: int = 0,
    rim_level: float | None = None,
) -> list[np.ndarray]:
    """A face replayed on a panel, the whole of which flickers at ``rate``.

    A panel's own refresh is far faster than any camera here can follow, so
    what reaches the frames is whatever the sampling folds it down to. It
    falls on the face and on everything around it alike, which is the one
    thing that tells it from blood.
    """
    return _run(
        times, beat=BEAT * 6, rate=rate, rim_beat=BEAT * 6, rim_rate=rate,
        seed=seed, rim_level=rim_level,
    )


def _printed(
    times: np.ndarray,
    wobble: float,
    rate: float = 1.2,
    seed: int = 0,
    noise: float = 1.0,
    coloured: bool = True,
    rim_level: float | None = None,
) -> list[np.ndarray]:
    """A printed face held in a hand, sliding by less than a pixel.

    Where the flat fixtures above are one colour, a print is grain: ink laid
    in dots that differ from channel to channel. Slid under the camera by a
    fraction of a pixel, each channel of a pixel takes a different share of
    its neighbours, so the three move apart -- which is what the projection
    keeps, and what blood is supposed to be the only cause of.

    ``rim_level`` mounts the print on a blank card, or blows its border out:
    the rim of the box is then one flat level and has nothing on it to slide.
    """
    rng = np.random.default_rng(seed)
    wide = SIZE + 4
    ink = rng.uniform(0.55, 1.45, (wide, wide, 3 if coloured else 1))
    sheet = ink * SKIN
    frames = []
    for at in times:
        slid = wobble * np.cos(2 * np.pi * rate * at)
        whole = int(np.floor(slid))
        part = slid - whole
        left = 2 + whole
        shifted = (
            (1 - part) * sheet[:, left : left + SIZE]
            + part * sheet[:, left + 1 : left + 1 + SIZE]
        )
        frame = shifted[2 : 2 + SIZE] + rng.normal(0, noise, (SIZE, SIZE, 3))
        if rim_level is not None:
            held = frame[
                MIDDLE[1] : MIDDLE[1] + MIDDLE[3],
                MIDDLE[0] : MIDDLE[0] + MIDDLE[2],
            ].copy()
            _paint(frame, BOX, np.full(3, float(rim_level)))
            frame[
                MIDDLE[1] : MIDDLE[1] + MIDDLE[3],
                MIDDLE[0] : MIDDLE[0] + MIDDLE[2],
            ] = held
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
# A photograph as a camera really sends one: nothing in it moving, and a
# count or two of grain on every pixel of it.
PHOTOGRAPH = _run(STEADY, seed=7)
# And one as no camera sends it, with not a count of grain anywhere.
DEAD_STILL = _run(STEADY, noise=0.0)


# What a living face must clear on an even clock, and what nothing else may:
# over every fixture in this file a face read 0.65 or better on an even clock
# and 0.50 or better on the four uneven ones, while grain, a screen, a lamp
# and a wobbling print stayed at or under 0.34. The two bars sit in that gap,
# and they are test bars: where the real one goes is for calibration at a
# door, which has no fixture here to measure.
LIVING_BAR = 0.6
UNEVEN_BAR = 0.4


@pytest.mark.parametrize("rate", [0.9, 1.2, 2.5, 3.5])
def test_a_synthetic_pulse_at_a_known_rate_is_found(rate):
    # 54, 72, 150 and 210 beats a minute: the band's own ends and two
    # ordinary rates between them. All four measure 0.74 or better here, and
    # what holds them under one is the rim they are measured against, which
    # carries the grain of the sensor and takes its own share of the band
    # away with it.
    assert pulse(_run(STEADY, beat=BEAT, rate=rate), FACES, STEADY,
                 DAYLIGHT).score > LIVING_BAR


def test_a_still_photograph_has_no_pulse():
    assert pulse(PHOTOGRAPH, FACES, STEADY, DAYLIGHT).score < 0.3


def test_a_picture_with_no_grain_at_all_is_refused_rather_than_read():
    # Not a camera's picture but a made-up one, and it is here because the
    # rim is told from a blank one by how far its pixels stand apart against
    # how far they move from frame to frame. Nothing moves at all in this
    # one, so there is nothing to measure that against, and a rim that never
    # moves could not show a thing that did.
    signal = pulse(DEAD_STILL, FACES, STEADY, DAYLIGHT)

    assert signal.score is None and "blank" in signal.why


@pytest.mark.parametrize("seed", range(5))
def test_the_grain_of_the_sensor_alone_is_not_a_pulse(seed):
    # A photograph as a camera really sends it: nothing moving, and a count
    # or two of noise on every pixel. Noise has no rate and so favours no
    # band, but the measure is gathered over a few dozen frequencies and
    # scatters about zero: over sixty seeds of this fixture it reached 0.24,
    # which is where the bar below comes from and which the bar the verdict
    # calls a pulse will have to clear by more.
    assert pulse(_run(STEADY, seed=seed), FACES, STEADY, DAYLIGHT).score < 0.3


# Over sixty seeds on each of the four uneven clocks a photograph reached
# 0.13 on the stalling clock, 0.18 on the holed one, 0.34 on the jittery one
# and 0.34 on the dropped one -- scatter, not a leaning, since every one of
# those runs averages about 0.05, as the even clock does. The same clocks
# carrying a real pulse scored from 0.50 up. The point of the three tests
# below is that there is a gap for a bar to sit in at all: with an even time
# base interpolated under the frames there was not one, and a photograph on
# the stalling clock scored up to 0.80.
@pytest.mark.parametrize("clock", UNEVEN.values(), ids=UNEVEN)
@pytest.mark.parametrize("seed", range(3))
def test_an_uneven_clock_does_not_put_a_pulse_in_a_photograph(clock, seed):
    signal = pulse(_run(clock, seed=seed), _faces(len(clock)), clock, DAYLIGHT)

    assert signal.score is None or signal.score < UNEVEN_BAR


@pytest.mark.parametrize("clock", UNEVEN.values(), ids=UNEVEN)
@pytest.mark.parametrize("rate", [28.8, 59.94, 89.0])
def test_an_uneven_clock_does_not_put_a_pulse_in_a_screen(clock, rate):
    signal = pulse(_screen(clock, rate), _faces(len(clock)), clock, DAYLIGHT)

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
                 DAYLIGHT).score < UNEVEN_BAR


@pytest.mark.parametrize("rate", [0.9, 1.2, 2.5])
@pytest.mark.parametrize("seed", range(4))
def test_a_slower_camera_still_finds_a_real_pulse(rate, seed):
    # The other half of that, and the half that says the widths are needed
    # rather than merely tidy: measured by share alone, a face here falls as
    # low as 0.31 -- under the grain beside it -- because the rim it is set
    # against takes three quarters of the band for nothing too, and the two
    # no longer come off against each other. Swept over seeds as well as
    # rates, since it is the third seed that shows it.
    slow = np.arange(108) / 9.0
    living = _run(slow, beat=BEAT, rate=rate, seed=seed)

    assert pulse(living, _faces(len(slow)), slow, DAYLIGHT).score > UNEVEN_BAR


def test_frames_spread_thin_over_a_run_are_fewer_rates_than_they_look():
    # One second of frames, six seconds of nothing, one second more. The run
    # is eight seconds long, so it is read at rates one eighth of a hertz
    # apart -- a hundred and nineteen of them -- but sixty frames cannot tell
    # a hundred and nineteen rates apart. Counted as though they could, the
    # run looks as well measured as a hundred and twenty frames over four
    # seconds, and it is not: grain reached 0.34 there and a living face fell
    # to 0.33, the two of them meeting.
    thin = np.concatenate([np.arange(30) / 30.0, 7.0 + np.arange(30) / 30.0])

    signal = pulse(_run(thin, beat=BEAT), _faces(len(thin)), thin, DAYLIGHT)

    assert signal.score is None and "grain" in signal.why


def test_one_gap_in_the_middle_does_not_make_the_whole_run_slow():
    # A second at thirty frames, six seconds of nothing while the stream
    # reconnects, a second at thirty again. On average that is seven frames a
    # second and far too slow to read; in fact it never ran slowly at all,
    # and the sixty frames it did send hold a beat between them. The words
    # carry both counts, so whoever weighs this score can see how thin the
    # run was without being told a second time.
    signal = pulse(_run(HOLED, beat=BEAT), _faces(len(HOLED)), HOLED, DAYLIGHT)

    assert signal.score is not None
    assert "120 frames over 16.0 s" in signal.why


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
    "rate",
    [28.8, 29.0, 29.94, 31.2, 33.0, 58.8, 59.0, 59.94, 61.2, 89.0, 121.2],
)
def test_a_panel_flickering_faster_than_the_frames_can_follow_is_refused(rate):
    # None of these can be seen at thirty frames a second: every one folds
    # down into something slower, and most of them fold into the band a heart
    # beats in. Read from the face alone they scored 0.98 -- above the living
    # face beside them -- at every rate here but the two that happen to fold
    # onto nothing. They are kept out by what they have in common with the
    # wall behind the head, which blood has not.
    #
    # Swept, and not probed at one rate: the one rate the old test asked
    # about, sixty exactly, is the single safe one in this list.
    assert pulse(_screen(STEADY, rate), FACES, STEADY,
                 DAYLIGHT).score < UNEVEN_BAR


# A blank rim, and which of the two refusals it earns: the ends of the scale
# are where a pixel has stopped answering at all, and between them a flat rim
# is answering and still showing nothing.
BLANK_RIMS = [
    (0, "ends of the scale"),
    (20, "blank"),
    (128, "blank"),
    (200, "blank"),
    (250, "ends of the scale"),
    (255, "ends of the scale"),
]


@pytest.mark.parametrize("level, reason", BLANK_RIMS, ids=[
    f"{level}" for level, _ in BLANK_RIMS])
@pytest.mark.parametrize(
    "subject",
    [
        lambda level: _printed(STEADY, 0.5, rim_level=level),
        lambda level: _screen(STEADY, 29.0, rim_level=level),
        lambda level: _run(STEADY, beat=BEAT, rim_level=level),
    ],
    ids=["a print on a blank mount", "a screen in a blank room",
         "a living face against a blank wall"],
)
def test_a_rim_with_nothing_on_it_is_refused_rather_than_believed(
    subject, level, reason
):
    # The rim answers for the face only while something is on it to answer
    # with. Blown out by the sky behind a visitor, crushed to black, or
    # simply blank -- a white mount around a photograph, a plain wall -- it
    # reads as grain whatever happens in front of it, the subtraction takes
    # off nothing, and the measure is back to reading the face alone, which
    # a screen beats: 0.993 for a screen and 0.386 for a wobbling print, each
    # against 0.98 for a living face. Swept over the level because the fault
    # has nothing to do with how bright the blank is: at 8, at 128 and at
    # 255 the rim scored the very same number, which was the tell.
    #
    # The living face is in the sweep on purpose. It too must say it could
    # not look, rather than quietly scoring whatever it likes.
    frames = subject(level)

    signal = pulse(frames, FACES, STEADY, DAYLIGHT)

    assert signal.score is None and reason in signal.why


@pytest.mark.parametrize(
    "detail, read",
    [(1.0, True), (0.75, True), (0.5, True), (0.4, False), (0.3, False),
     (0.2, False), (0.0, False)],
)
def test_a_rim_is_only_a_witness_while_it_stands_above_the_grain(
    detail, read
):
    # The same thing by degrees rather than at once, since a rim does not go
    # blank all at once. The fixture's rim is hair at seven times the grain;
    # at half of that it stands at 3.5 and is still read, at two fifths it
    # stands at 2.8 and is not, and at none it stands at 1.01 -- which is
    # grain measured against itself, and the number a rim with nothing
    # whatever on it gives.
    living = _run(STEADY, beat=BEAT, rim_detail=detail)

    signal = pulse(living, FACES, STEADY, DAYLIGHT)

    assert (signal.score is not None) is read


def _mounted(
    frames: list[np.ndarray],
    pattern: np.ndarray,
    grain: float = 1.0,
    seed: int = 0,
) -> list[np.ndarray]:
    """``frames`` with the rim of the box replaced by a mount of ``pattern``.

    The middle is left as it was, so the face goes on doing whatever it was
    doing while the rim is given something that cannot witness it.
    """
    rng = np.random.default_rng(seed)
    mounted = []
    for frame in frames:
        laid = frame.astype(np.float64)
        held = laid[
            MIDDLE[1] : MIDDLE[1] + MIDDLE[3],
            MIDDLE[0] : MIDDLE[0] + MIDDLE[2],
        ].copy()
        _paint(laid, BOX, pattern + rng.normal(0, grain, pattern.shape))
        laid[
            MIDDLE[1] : MIDDLE[1] + MIDDLE[3],
            MIDDLE[0] : MIDDLE[0] + MIDDLE[2],
        ] = held
        mounted.append(np.clip(laid, 0, 255).astype(np.uint8))
    return mounted


def _two_tone(dark: float, light: float) -> np.ndarray:
    """A mount of two flat tones, with one edge down the middle of it."""
    pattern = np.zeros((BOX[3], BOX[2], 3)) + dark
    pattern[:, BOX[2] // 2 :] = light
    return pattern


def _striped(dark: float, light: float, pitch: int) -> np.ndarray:
    """A mount of flat stripes, one light column every ``pitch``."""
    pattern = np.zeros((BOX[3], BOX[2], 3)) + dark
    pattern[:, ::pitch] = light
    return pattern


def _one_sided(seed: int = 1) -> np.ndarray:
    """A mount with detail along its top edge and nothing anywhere else."""
    pattern = np.zeros((BOX[3], BOX[2], 3)) + DOORWAY
    rough = np.random.default_rng(seed).uniform(0.6, 1.4, (4, BOX[2], 1))
    pattern[:4] = DOORWAY * rough
    return pattern


MOUNTS = {
    "two flat tones, 30 and 225": _two_tone(30.0, 225.0),
    "two flat tones, 60 and 200": _two_tone(60.0, 200.0),
    "two flat tones, 90 and 140": _two_tone(90.0, 140.0),
    "stripes every other pixel": _striped(30.0, 225.0, 2),
    "stripes every third": _striped(30.0, 225.0, 3),
    "stripes every fourth": _striped(30.0, 225.0, 4),
    "stripes every eighth": _striped(30.0, 225.0, 8),
    "detail down one side only": _one_sided(),
}


@pytest.mark.parametrize("pattern", MOUNTS.values(), ids=MOUNTS)
@pytest.mark.parametrize("grain", [0.5, 1.0, 2.0])
@pytest.mark.parametrize(
    "subject",
    [lambda: _screen(STEADY, 29.0), lambda: _printed(STEADY, 0.5)],
    ids=["a screen", "a wobbling print"],
)
def test_a_mount_that_cannot_show_a_disturbance_is_refused(
    subject, pattern, grain
):
    # Two flat tones have an enormous spread taken as a whole -- 30 against
    # 225 -- and can show nothing at all: slide a print over such a mount and
    # only the one edge in it moves. Measured as one lump the rim passed, the
    # subtraction took off nothing, and a screen read 0.993 behind it against
    # 0.98 for a living face. What is asked instead is how far *neighbouring*
    # pixels stand apart, on each side of the face separately, and by that
    # reckoning every mount here stands between 0.95 and 1.78 -- grain, near
    # enough -- where a doorway's hair stands at 7.
    #
    # Swept over the tones, over the pitch of the stripes, and over the grain
    # laid on them, since the fault has nothing to do with any of the three.
    mounted = _mounted(subject(), pattern, grain=grain)

    signal = pulse(mounted, FACES, STEADY, DAYLIGHT)

    assert signal.score is None and "blank" in signal.why


@pytest.mark.parametrize("wobble", [0.3, 0.5, 1.0])
@pytest.mark.parametrize("seed", range(3))
def test_a_print_wobbling_under_a_light_that_falls_off_is_not_a_pulse(
    wobble, seed
):
    # The light on a doorstep is never even: it falls off across the frame,
    # and a sheet of paper sliding under it carries its own grain through a
    # gradient as well as through itself. Read with a weight tuned to itself
    # the rim sometimes cancelled the very disturbance it was there to
    # report -- the weight cancels whatever dominates the trace it is tuned
    # on -- and a print wobbling by a pixel then scored 0.74. Read with the
    # face's own weight it scores nothing.
    slope = np.linspace(0.6, 1.6, SIZE)[None, :, None]
    lit = [
        np.clip(frame * slope, 0, 255).astype(np.uint8)
        for frame in _printed(STEADY, wobble, seed=seed)
    ]

    signal = pulse(lit, FACES, STEADY, DAYLIGHT)

    assert signal.score is None or signal.score < UNEVEN_BAR


def _burning(
    times: np.ndarray, depth: float, gain: float, seed: int = 0
) -> list[np.ndarray]:
    """A still print whose face alone swings, under a light of ``gain``.

    Nothing moves in it and nothing is alive: the only thing happening is a
    swing of ``depth`` in the light on the face, far too small to see. The
    brighter the light, the more of the picture sits against the top of the
    scale, where a measure that chose its pixels frame by frame would find
    the swing moving them in and out of its own reckoning.
    """
    rng = np.random.default_rng(seed)
    sheet = rng.uniform(0.55, 1.45, (SIZE, SIZE, 3)) * SKIN * gain
    frames = []
    for at in times:
        frame = sheet.copy()
        frame[
            MIDDLE[1] : MIDDLE[1] + MIDDLE[3],
            MIDDLE[0] : MIDDLE[0] + MIDDLE[2],
        ] *= 1 + depth * np.cos(2 * np.pi * 1.2 * at)
        frames.append(
            np.clip(frame + rng.normal(0, 1.0, frame.shape), 0, 255).astype(
                np.uint8
            )
        )
    return frames


@pytest.mark.parametrize("gain", [1.0, 1.3, 1.6, 2.2, 3.0])
@pytest.mark.parametrize("depth", [0.0005, 0.002, 0.005, 0.02])
def test_brightness_does_not_turn_a_swing_too_small_to_see_into_a_pulse(
    gain, depth
):
    # Which pixels are worth reading was decided frame by frame once, and
    # near the top of the scale that choice moved with the light: the swing
    # pushed pixels out of the reckoning on its way up and let them back in
    # on the way down, which is a lever on the measure rather than a reading
    # of it. A half-percent swing on a still print scored 0.09 unclipped and
    # 0.59 at one and a half times the light. One set of pixels is chosen
    # for the whole run now, and the same set is read in every frame.
    #
    # Swept over both, because the fault lived in a narrow window of the two
    # together and a single point would have walked straight past it.
    still = _burning(STEADY, depth, gain)

    signal = pulse(still, FACES, STEADY, DAYLIGHT)

    assert signal.score is None or signal.score < UNEVEN_BAR


def test_a_face_that_burns_out_halfway_is_read_from_what_held_throughout():
    # The sun comes out at the halfway mark and the top half of the face
    # goes to the end of the scale and stays there. The pixels that held all
    # the way through are a smaller patch, and they are the patch for the
    # whole run -- not the big one before and the small one after, which
    # would read the change of patch as a change of colour.
    living = _run(STEADY, beat=BEAT)
    burning = []
    for at, frame in enumerate(living):
        lit = frame.astype(np.float64)
        if at >= len(living) // 2:
            top = MIDDLE[1] + MIDDLE[3] // 2
            lit[MIDDLE[1] : top, MIDDLE[0] : MIDDLE[0] + MIDDLE[2]] = 255
        burning.append(np.clip(lit, 0, 255).astype(np.uint8))

    signal = pulse(burning, FACES, STEADY, DAYLIGHT)

    assert signal.score > UNEVEN_BAR


@pytest.mark.parametrize("rate", [7.0, 10.0, 13.0])
def test_a_rim_with_a_flicker_of_its_own_still_witnesses_the_screen(rate):
    # A television on the wall behind the head, going at its own rate, while
    # the face in front is itself a panel replaying a video. The rim's own
    # flicker falls outside the band and dilutes what the rim has to say
    # about the band, which costs: the screen reads 0.23 here where a quiet
    # rim holds it to 0.00. It does not cost enough to let it through.
    frames = _screen(STEADY, 29.0)
    shaken = []
    for frame, at in zip(frames, STEADY):
        swing = BEAT * 0.75 * np.cos(2 * np.pi * rate * at)
        loud = frame.astype(np.float64)
        _paint(loud, BOX, loud[BOX[1] : BOX[1] + BOX[3],
                               BOX[0] : BOX[0] + BOX[2]] + swing)
        _paint(loud, MIDDLE, frame[MIDDLE[1] : MIDDLE[1] + MIDDLE[3],
                                   MIDDLE[0] : MIDDLE[0] + MIDDLE[2]])
        shaken.append(np.clip(loud, 0, 255).astype(np.uint8))

    assert pulse(shaken, FACES, STEADY, DAYLIGHT).score < UNEVEN_BAR


@pytest.mark.parametrize("wobble", [0.2, 0.3, 0.5, 1.0])
@pytest.mark.parametrize("rate", [1.2, 2.5])
def test_a_printed_face_wobbling_in_a_hand_is_not_a_pulse(wobble, rate):
    # A print is grain, and a hand is never still. Slid by a fifth of a pixel
    # the three channels of this sheet move apart exactly as blood would move
    # them, and nothing in a measure of colour can tell the two apart: read
    # from the face alone a print wobbling by a pixel scored 0.96. What keeps
    # it out is that the hand carries the rim of the box with it. A hand that
    # carries it far enough leaves the rim too disturbed to witness anything,
    # and then the run is refused rather than scored, which is the same
    # answer said more plainly.
    held = _printed(STEADY, wobble, rate=rate)

    signal = pulse(held, FACES, STEADY, DAYLIGHT)

    assert signal.score is None or signal.score < UNEVEN_BAR


@pytest.mark.parametrize(
    "fps, seconds",
    [(9, 2.0), (9, 4.0), (12, 3.0), (15, 2.0), (20, 3.0), (30, 1.5)],
)
def test_a_run_with_too_few_rates_to_compare_refuses(fps, seconds):
    # Short runs, or slow ones, leave few rates on each side of the
    # comparison, and a mean of a handful of ragged numbers against a mean of
    # one or two is not a measure at all. At nine frames a second over two
    # seconds one single rate carried the whole outside of the band, and a
    # photograph of a face scored 0.997 there -- higher than any living face
    # on the same clock.
    clock = np.arange(int(round(fps * seconds)) + 1) / fps

    signal = pulse(_run(clock, seed=3), _faces(len(clock)), clock, DAYLIGHT)

    assert signal.score is None and "grain" in signal.why


@pytest.mark.parametrize("seed", range(6))
def test_the_shortest_run_it_will_read_still_tells_grain_from_a_face(seed):
    # The other side of that refusal: at the shortest run the rule admits at
    # thirty frames a second, grain must still stay under a living face.
    clock = np.arange(106) / 30.0

    grain = pulse(_run(clock, seed=seed), _faces(len(clock)), clock, DAYLIGHT)
    living = pulse(_run(clock, beat=BEAT, seed=seed), _faces(len(clock)),
                   clock, DAYLIGHT)

    assert grain.score < UNEVEN_BAR < living.score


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


@pytest.mark.parametrize(
    "seconds, rate, found",
    [(4.0, 0.5, False), (4.0, 0.69, True), (4.0, 0.75, True),
     (12.0, 0.6, False), (12.0, 0.69, False), (12.0, 0.75, True)],
    ids=["4 s, 30 bpm", "4 s, 41 bpm", "4 s, 45 bpm",
         "12 s, 36 bpm", "12 s, 41 bpm", "12 s, 45 bpm"],
)
def test_the_band_s_floor_is_only_as_sharp_as_the_run_is_long(
    seconds, rate, found
):
    # The rates are read in whole multiples of one over the run, so the floor
    # of the band is blurred by that much: over four seconds a swing at 0.69
    # Hz cannot be told from one at 0.7 and is read as a heart (0.88, with
    # 0.6 Hz half-way at 0.46), while over twelve, where the rates are three
    # times finer, both are read as what they are. The blur is not a leak
    # to be filtered away -- an
    # ordinary beat at 0.65 Hz measures the very same 0.76 as a swell there,
    # because 39 beats a minute and 42 are the same thing to a four-second
    # run. Whoever shortens the run shortens the band with it.
    clock = np.arange(int(seconds * 30)) / 30.0
    swell = _run(clock, beat=BEAT * 4, rate=rate)

    score = pulse(swell, _faces(len(clock)), clock, DAYLIGHT).score

    assert (score > LIVING_BAR) is found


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

    assert pulse(warming, FACES, STEADY, DAYLIGHT).score > LIVING_BAR


def test_the_pulse_is_read_from_the_middle_of_the_box_not_from_its_rim():
    # A screen on the wall behind the head, flickering ten times a second.
    # It falls on the rim of the box, which is hair and doorway, and the
    # middle of the box is the only place a pulse can honestly be read from.
    televised = _run(STEADY, beat=BEAT, rim_beat=np.array([12.0, 30.0, 6.0]))

    assert pulse(televised, FACES, STEADY, DAYLIGHT).score > 0.8


def test_the_rate_is_read_from_the_clock_even_when_the_stream_stalls():
    # Thirty frames a second for four seconds, then five a second for four.
    # Read at the instants the frames were taken, this heart scores 0.73
    # against 0.75 on an even clock: a stall costs little. Relabelled as
    # evenly spaced over the same stretch -- which is not interpolation, and
    # which the suite did not catch until a reviewer tried it -- it scores
    # 0.23, because the six sevenths of the frames that came quickly are
    # stretched to 0.69 Hz, a hair under the floor of the band.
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


def test_a_face_lost_in_the_dark_is_refused_rather_than_divided_by():
    # Every channel of the face at nothing at all, which is what a sensor
    # sends of a face in deep shadow, while the rim beside it is lit and
    # grainy as usual. Nothing there answers, so there is no level to set a
    # colour against, and a colour set against nothing is every colour at
    # once.
    dark = []
    for frame in _run(STEADY, beat=BEAT):
        shadowed = frame.copy()
        _paint(shadowed, MIDDLE, np.zeros(3))
        dark.append(shadowed)

    signal = pulse(dark, FACES, STEADY, DAYLIGHT)

    assert signal.score is None and "ends of the scale" in signal.why


def test_half_a_rim_blown_out_does_not_make_the_other_half_a_witness():
    # A visitor with the sky behind them: the top of the box is burnt to
    # white and the rest of the rim is the flat shade of a wall. Pixels at
    # the end of the scale do not answer -- the light may change and they
    # will not move -- so what is left to witness with is the flat part,
    # which is nothing. Counted in with the burnt ones it looks like a rim
    # of enormous detail, 255 against 120, and the screen in front of it
    # would then be measured against a witness that cannot see.
    frames = _screen(STEADY, 29.0, rim_level=120)
    bleached = []
    for frame in frames:
        burnt = frame.copy()
        burnt[BOX[1] : MIDDLE[1], BOX[0] : BOX[0] + BOX[2]] = 255
        bleached.append(burnt)

    signal = pulse(bleached, FACES, STEADY, DAYLIGHT)

    assert signal.score is None and "blank" in signal.why


@pytest.mark.parametrize(
    "frames",
    [
        _run(STEADY, beat=BEAT),
        _run(STEADY, seed=2),
        PHOTOGRAPH,
        _screen(STEADY, 28.8),
        _printed(STEADY, 1.0),
        _run(STEADY, beat=BEAT * 6, rate=10.0),
        _run(STEADY, lamp=0.05),
    ],
    ids=["a face", "grain", "a still", "a screen", "a print", "a flicker",
         "a lamp"],
)
def test_the_score_stays_on_the_scale_it_promises(frames):
    # Not a flourish: the verdict weighs these against other signals, and a
    # measure that went below zero when the band held less than the rest
    # would be read there as evidence of something. Unclamped these fixtures
    # reach -0.97, and every test that asks for "no pulse" is satisfied by a
    # negative number without noticing it.
    score = pulse(frames, FACES, STEADY, DAYLIGHT).score

    assert 0.0 <= score <= 1.0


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
    [(-20, 8, 16, 16), (8, 8, 0, 16), (8, 8, 1, 1)],
    ids=["wholly outside", "no width", "no room for a rim"],
)
def test_a_face_the_frame_does_not_hold_is_refused(box):
    with pytest.raises(ValueError, match="box"):
        pulse(LIVING, _faces(len(STEADY), box=box), STEADY, DAYLIGHT)
