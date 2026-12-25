"""Reading what state a picture is in, and putting a veiled one back on scale.

Four frames of a corridor are the evidence here: a corridor with dark walls
and a doorway blown out at the end of it, the same corridor under a veil with
somebody standing in it, the same corridor under a heavier veil still, and
the same corridor at night with the timed light off and one blue lamp burning
in a corner. They are the reason the module exists and every number this file
asserts about them was measured on them, not chosen.

They were the owner's own frames and they are not in a public repository.
What is committed is stand-ins carrying the same measured properties;
``VD1_CORRIDOR_FRAMES`` points this at the real ones, and
``tests/vision/frames.py`` keeps one record of measurements per set of
frames, so that no number taken off one set is ever asserted about another.

The night one is the case the owner lives with every evening and it is the
one the first round of this module got wrong twice: it darkened an already
near-black picture by a third to gain one count of contrast, and it read
zero grain off a frame its own camera had denoised flat, which set the cap
on the stretch from a default standing in for a measurement that failed. It
is kept as the JPEG the device sent, because the smoothing that JPEG did is
half of what the test is about.

Everything else is made up, and says so. Where a made-up case stands for a
real one -- a night sensor's grain, a corridor light switching on, a red door
filling the frame -- it is swept across the parameter that matters rather
than asked at one value, because this project has shipped more than one test
that passed on a lucky point.
"""

from __future__ import annotations

import functools
import io
import math
from dataclasses import replace

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.conditions import (
    DAYLIGHT,
    INFRARED,
    chroma,
    own_colour,
)
from custom_components.imou_vd1_local.vision.exposure import (
    BARE,
    BLANK,
    COLOURLESS,
    NOTHING,
    QUIET,
    SETTLING,
    SPILL,
    STEP,
    VISIBLE,
    Estimate,
    Exposure,
    Stretch,
    correct,
    curve,
    decide,
    follow,
    look,
)
from tests.vision import frames

DARK_WALLS = frames.load("dark-walls-blown-end")
VEILED = frames.load("veiled-with-figure")
HEAVY_VEIL = frames.load("heavy-veil")
# The two kept as the camera sends them, at the size it really sends them:
# 2880 by 1620, through the encoder, which is half of what they are for.
NIGHT = frames.load("night-blue-light")
TIMED_LIGHT = frames.load("lit-by-the-timed-light")
LIT = {name: frames.load(name) for name in frames.STILLS}
REAL = {name: frames.load(name) for name in frames.NAMES}
MEASURED = frames.MEASURED


# -- how a picture is scored here, so the before and after are comparable ----


def _grey(frame: np.ndarray) -> np.ndarray:
    return frame.astype(np.float64).mean(axis=2)


def _black_point(frame: np.ndarray) -> float:
    """Where the darkest hundredth of the picture sits: the veil, in counts."""
    return float(np.percentile(_grey(frame), 1))


def _contrast(frame: np.ndarray) -> float:
    return float(_grey(frame).std())


def _blown(frame: np.ndarray) -> float:
    """The share of channel values stopped at the top of the scale."""
    return float((frame >= 254).mean())


def _off_the_bottom(frame: np.ndarray) -> float:
    """The share of channel values pushed right off the bottom of the scale."""
    return float((frame == 0).mean())


def _off_the_top(frame: np.ndarray) -> float:
    return float((frame == 255).mean())


def _detail(frame: np.ndarray) -> float:
    """Mean difference between neighbouring pixels: local contrast, in counts."""
    grey = _grey(frame)
    return float(
        (np.abs(np.diff(grey, axis=0)).mean() + np.abs(np.diff(grey, axis=1)).mean())
        / 2
    )


def _grain(frame: np.ndarray) -> float:
    """The sensor's noise in counts, measured here by hand over every pixel.

    Immerkaer's mask, the same shape the module uses, so that a claim about
    the grain the correction left behind is checked against the whole frame
    and not against the sample the module happened to read.
    """
    block = [[frame[down:, across:] for across in range(3)] for down in range(3)]
    high = min(part.shape[0] for row in block for part in row) - 2
    wide = min(part.shape[1] for row in block for part in row) - 2
    block = [[part[:high, :wide].astype(np.int32) for part in row] for row in block]
    stirred = (
        block[0][0] + block[0][2] + block[2][0] + block[2][2]
        - 2 * (block[0][1] + block[2][1] + block[1][0] + block[1][2])
        + 4 * block[1][1]
    )
    answering = np.ones(stirred.shape, bool)
    for row in block:
        for part in row:
            answering &= (part > 1) & (part < 254)
    live = np.abs(stirred)[answering]
    if live.size == 0:
        return 0.0
    return float(np.median(live)) / (0.6745 * 6.0)


def _grain_where(frame: np.ndarray, mask: np.ndarray) -> float:
    """The same grain reading, kept to the part of the frame ``mask`` covers."""
    block = [[frame[down:, across:] for across in range(3)] for down in range(3)]
    high = min(part.shape[0] for row in block for part in row) - 2
    wide = min(part.shape[1] for row in block for part in row) - 2
    block = [[part[:high, :wide].astype(np.int32) for part in row] for row in block]
    stirred = (
        block[0][0] + block[0][2] + block[2][0] + block[2][2]
        - 2 * (block[0][1] + block[2][1] + block[1][0] + block[1][2])
        + 4 * block[1][1]
    )
    answering = np.ones(stirred.shape, bool)
    for row in block:
        for part in row:
            answering &= (part > 1) & (part < 254)
    answering &= mask[1 : 1 + high, 1 : 1 + wide][:, :, None]
    live = np.abs(stirred)[answering]
    if live.size == 0:
        return 0.0
    return float(np.median(live)) / (0.6745 * 6.0)


# -- frames to try it on ----------------------------------------------------


def _ramp(
    height: int = 96,
    width: int = 128,
    seed: int = 0,
    contrast: float = 1.0,
) -> np.ndarray:
    """A made-up scene that uses the whole scale, with a little grain on it.

    ``contrast`` squeezes it towards the middle of the scale without moving
    its middle, so that how much a scene has to lose is a parameter the tests
    can sweep rather than a property of one fixture.
    """
    rng = np.random.default_rng(seed)
    across = np.linspace(0, 255, width)[None, :]
    down = np.linspace(-40, 40, height)[:, None]
    grey = np.clip((across + down - 127.5) * contrast + 127.5, 0, 255)
    frame = np.repeat(grey[:, :, None], 3, axis=2) + rng.normal(0, 1.0, (height, width, 3))
    return np.clip(frame, 0, 255).astype(np.uint8)


def _veiled(frame: np.ndarray, veil: float, tint=(1.0, 1.0, 1.0)) -> np.ndarray:
    """``frame`` as the peephole's optics hand it over: light added everywhere.

    Scattering inside the glass adds light to every pixel and squashes what is
    left of the scale into what remains above it, which is exactly an affine
    map, and the same one for every pixel of a channel.
    """
    added = np.array(tint, dtype=np.float64) * veil
    squashed = frame.astype(np.float64) * (1.0 - added / 255.0) + added
    return np.clip(squashed, 0, 255).astype(np.uint8)


def _grey_plate(level: float, grain: float, seed: int = 0, size=(96, 128)) -> np.ndarray:
    """A flat scene with nothing in it but the sensor's grain."""
    rng = np.random.default_rng(seed)
    return np.clip(
        level + rng.normal(0, grain, (size[0], size[1], 3)), 0, 255
    ).astype(np.uint8)


def _infrared(level: float, grain: float, seed: int = 0) -> np.ndarray:
    """A night frame: one scene carried identically by all three channels.

    The peephole's night sensor has no colour filter, so what reaches the
    three channels is the same light and the same grain, and any colour in
    the result was invented by whatever touched it.
    """
    rng = np.random.default_rng(seed)
    across = np.linspace(-18, 18, 128)[None, :]
    down = np.linspace(-10, 10, 96)[:, None]
    one = np.clip(level + across + down + rng.normal(0, grain, (96, 128)), 0, 255)
    return np.repeat(one.astype(np.uint8)[:, :, None], 3, axis=2)


def _night_sensor(
    level: float, grain: float, tint=(0.0, 0.0, 0.0), seed: int = 0
) -> np.ndarray:
    """A night frame as a sensor really sends one.

    Still no colour in the scene, but each channel gets its own draw of grain
    and its own small offset, because the colour filters over the pixels do
    not pass infrared quite alike. Those few counts are what three separate
    curves would be fitted to, and they say nothing about the scene.
    """
    rng = np.random.default_rng(seed)
    across = np.linspace(-18, 18, 128)[None, :]
    down = np.linspace(-10, 10, 96)[:, None]
    scene = (level + across + down)[:, :, None] + np.array(tint)[None, None, :]
    return np.clip(scene + rng.normal(0, grain, (96, 128, 3)), 0, 255).astype(np.uint8)


def _well_exposed(seed: int = 0) -> np.ndarray:
    """A frame with no veil on it and nothing to gain from being touched."""
    return _ramp(seed=seed)


def _measured(
    floor: float,
    ceiling: float = 255.0,
    grain: float = 1.0,
    light: str = DAYLIGHT,
    scatter: float = 60.0,
    flat: float = 0.15,
    bright: float | None = None,
) -> Exposure:
    """What a frame with that black point would have measured.

    The clock is what the smoothing tests are about, so they are fed readings
    rather than pictures: a frame's black point is a whole number of counts
    and a tenth of a count of lag cannot be seen through it. The scatter and
    the flat share default to what the owner's own lit frames read, 53 to 68
    counts and 11% to 21%, so that nothing here is refused for a reason the
    test is not about.
    """
    return Exposure(
        floor=(floor,) * 3,
        ceiling=(ceiling,) * 3,
        crushed=0.0,
        blown=0.0,
        span=ceiling - floor,
        bright=((floor + ceiling) / 2.0 if bright is None else bright,) * 3,
        scatter=(scatter,) * 3,
        grain=grain,
        flat=flat,
        light=light,
    )


def _held(
    floor,
    ceiling,
    grain: float = 1.0,
    light: str = DAYLIGHT,
    scatter: float = 60.0,
    flat: float = 0.15,
    bright=None,
    at: float = 0.0,
) -> Estimate:
    """A running estimate built by hand, for the decisions that need no frame."""
    middle = tuple((low + top) / 2.0 for low, top in zip(floor, ceiling))
    return Estimate(
        floor=floor,
        ceiling=ceiling,
        bright=middle if bright is None else bright,
        scatter=(scatter,) * 3 if isinstance(scatter, float) else scatter,
        grain=grain,
        flat=flat,
        light=light,
        at=at,
    )


# ===========================================================================
# What one frame measures
# ===========================================================================


@pytest.mark.parametrize("name", list(LIT))
def test_the_frames_on_the_bench_are_the_ones_measured_here(name):
    # Guarding the evidence rather than the module: if these ever stop
    # matching, the frames have been replaced and every number below is about
    # some other camera. What they are matched against is the record for the
    # set of frames in use, which is why pointing ``VD1_CORRIDOR_FRAMES`` at
    # the owner's own does not quietly assert the stand-ins' numbers of them.
    frame = REAL[name]
    grey = _grey(frame)
    reading = MEASURED[name]

    assert grey.mean() == pytest.approx(reading["mean"], abs=0.1)
    assert _black_point(frame) == pytest.approx(reading["black"], abs=1.0)
    assert (grey >= 254).mean() == pytest.approx(reading["grey_blown"], abs=0.002)
    assert grey.std() == pytest.approx(reading["contrast"], abs=0.1)


def test_the_night_frame_the_camera_really_sends_is_the_one_measured_here():
    # The same guard over the evidence, for the one frame that is kept as the
    # JPEG the device sent rather than as a lossless copy.
    grey = _grey(NIGHT)
    reading = MEASURED["night-blue-light"]

    assert NIGHT.shape == (1620, 2880, 3)
    assert grey.mean() == pytest.approx(reading["mean"], abs=0.1)
    assert _black_point(NIGHT) == pytest.approx(reading["black"], abs=0.5)
    assert grey.std() == pytest.approx(reading["contrast"], abs=0.2)
    assert chroma(NIGHT) == pytest.approx(reading["chroma"], abs=0.002)


def test_the_night_frames_blue_lamp_is_read_as_colour_and_not_as_infrared():
    # Its cast is a real blue light in the corridor, not a night sensor with
    # no colour in it, and nothing about the module's night path applies.
    assert look(NIGHT).light == DAYLIGHT


@pytest.mark.parametrize(
    "name", [*LIT, "night-blue-light"],
)
def test_the_veil_is_read_as_the_level_nothing_in_the_picture_falls_below(name):
    # The veil is coloured, and it has to be read per channel or half of it
    # stays behind: on the heaviest frame the three floors stand 36 counts
    # apart. The night frame has almost none of it: nothing was added to a
    # picture that was never bright enough to scatter.
    assert look(REAL[name]).floor == pytest.approx(
        MEASURED[name]["floor"], abs=1.0
    )


def test_a_frame_that_already_uses_the_whole_scale_measures_almost_no_veil():
    exposure = look(_well_exposed())

    assert max(exposure.floor) < 4.0
    assert min(exposure.ceiling) > 251.0


@pytest.mark.parametrize("name", list(REAL))
def test_a_doorway_blown_out_at_the_end_is_counted_as_lost(name):
    assert look(REAL[name]).blown == pytest.approx(_blown(REAL[name]), abs=0.01)


@pytest.mark.parametrize("name", list(LIT))
def test_the_top_of_the_scale_is_already_owned_by_the_blown_doorway(name):
    # Which is why the top end cannot be anchored on a fixed high percentile:
    # on these frames every such percentile is 255 already, and on a veiled
    # frame with no blown region it is far below it.
    assert look(REAL[name]).ceiling == (255.0, 255.0, 255.0)


@pytest.mark.parametrize("veil", [0, 20, 60, 100, 140])
def test_the_contrast_left_in_the_picture_is_what_the_veil_has_not_taken(veil):
    exposure = look(_veiled(_ramp(), veil))

    assert exposure.span == pytest.approx(255.0 - veil, abs=6.0)


@pytest.mark.parametrize("grain", [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0])
def test_the_grain_is_measured_in_counts_and_follows_what_the_sensor_put_there(grain):
    # Robust to the picture because it is a median: an edge is in the tail.
    measured = look(_grey_plate(128, grain, seed=4)).grain

    assert measured == pytest.approx(max(grain, 0.0), abs=1.2)


@pytest.mark.parametrize("name", list(LIT))
def test_the_frames_on_the_bench_carry_well_under_a_count_of_grain(name):
    # Which is the whole reason a stretch is allowed on them at all: the
    # heaviest of them is multiplied by two and comes out at a count and a
    # half, under what this layer is willing to show. The estimate can only
    # land on multiples of a quarter count, since it is a median of whole
    # numbers, and the darkest frame sits on the boundary between two of
    # them; both are far under the count the gain cap is reckoned from, so
    # which one it lands on changes nothing.
    assert look(REAL[name]).grain == pytest.approx(
        MEASURED[name]["grain"], abs=0.25
    )
    assert look(REAL[name]).grain < QUIET


def test_pixels_that_have_stopped_answering_are_left_out_of_the_grain():
    # Half the frame burnt to white carries no grain and would otherwise halve
    # the reading, letting the correction stretch what is left twice as far.
    plate = _grey_plate(128, 4.0, seed=6)
    plate[:, :64] = 255

    assert look(plate).grain == pytest.approx(4.0, abs=1.0)


@pytest.mark.parametrize("name", list(REAL))
def test_every_frame_the_owners_camera_sent_is_read_as_carrying_colour(name):
    # This peephole has no infrared illuminator at all, so there is no frame
    # it can send that is not a colour frame, and every one of the five must
    # come out that way. It did not: the measure this used to ask -- how far
    # the three channels stand apart -- reads the camera's own cast rather
    # than the scene's, and called his fully lit corridor colourless at
    # 0.031 against a bar of 0.04, which on this camera is a permanent
    # misreading. ``own_colour`` divides the cast out first and reads 0.073.
    assert look(REAL[name]).light == DAYLIGHT


@pytest.mark.parametrize("name", list(REAL))
def test_how_much_colour_of_its_own_each_frame_carries(name):
    # The evidence the bar is set on, guarded so that a change to the measure
    # under it cannot pass silently.
    assert own_colour(REAL[name]) == pytest.approx(
        MEASURED[name]["own_colour"], abs=0.002
    )


def _made_colourless(frame, tint, seed, grain=1.5, quality=85):
    """``frame`` with its colour taken out, as an illuminator would leave it.

    One cast over a copied picture is all an infrared lamp does, so this is
    the frame's own brightness tinted, grained a channel at a time, and sent
    back out through an encoder like the camera's. There is no real infrared
    frame to test against and there cannot be: this peephole has no
    illuminator, so none could ever be taken.
    """
    from PIL import Image

    luma = frame.astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
    rng = np.random.default_rng(seed)
    out = luma[:, :, None] * np.array(tint, np.float32)[None, None, :]
    out = np.clip(out + rng.normal(0, grain, frame.shape), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(out[:, :, ::-1]).save(buffer, format="JPEG", quality=quality)
    return np.ascontiguousarray(
        np.asarray(Image.open(buffer).convert("RGB"))[:, :, ::-1]
    )


TINTS = [
    (1.00, 1.00, 1.00),
    (1.15, 1.00, 0.85),
    (0.85, 1.00, 1.15),
    (1.00, 0.90, 1.10),
    (1.20, 0.95, 0.90),
    (0.90, 0.95, 1.20),
]


@functools.lru_cache(maxsize=None)
def _colourless(name: str, tint_at: int) -> np.ndarray:
    """One made-colourless frame, kept rather than built again.

    Thirty of these, each a re-encode of a 2880 by 1620 frame, and the bar is
    swept over all of them at eight places.
    """
    return _made_colourless(REAL[name], TINTS[tint_at], seed=tint_at)


@functools.lru_cache(maxsize=1)
def _the_gap() -> tuple[float, float]:
    """The faintest real frame and the loudest made-colourless one."""
    faintest = min(own_colour(frame) for frame in REAL.values())
    loudest = max(
        own_colour(_colourless(name, at))
        for name in REAL
        for at in range(len(TINTS))
    )
    return faintest, loudest


@pytest.mark.parametrize("name", list(REAL))
@pytest.mark.parametrize("tint_at", range(len(TINTS)))
def test_a_frame_with_its_colour_taken_out_is_read_as_having_none(name, tint_at):
    assert look(_colourless(name, tint_at)).light == INFRARED


@pytest.mark.parametrize(
    "bar", [0.013, 0.018, 0.022, 0.025, 0.030, 0.035, 0.040, 0.047]
)
def test_the_bar_is_swept_across_the_gap_and_not_asserted_at_one_point(bar):
    # Everything from 0.013 to 0.047 tells the five frames of either bench
    # from a hundred and twenty made colourless out of them. The bar shipped
    # sits in the middle of that, which is the only part of the range with
    # room on both sides: the faintest frame reads 0.047 on the owner's own
    # and 0.054 on the stand-ins, the loudest made one 0.0105 and 0.0083.
    faintest, loudest = _the_gap()

    assert loudest < bar < faintest
    assert loudest < COLOURLESS < faintest


def test_the_bar_sits_in_the_middle_of_the_gap_and_not_at_its_edge():
    # Where it has to err it errs low: a colourless frame called coloured
    # gets three curves fitted to its noise, which is small, and a coloured
    # frame called colourless gets one curve that multiplies what the cast
    # left behind -- 0.047 of its own colour to 0.302 on the owner's warmest
    # frame. The old bar of 0.04 left 15% of headroom under that frame and
    # was what let the misreading through. 0.0105 is the loudest frame made
    # colourless out of his own five; the stand-ins' loudest is quieter
    # still, so the headroom asked for here is his and not theirs.
    faintest, _ = _the_gap()

    assert COLOURLESS < 0.6 * faintest
    assert COLOURLESS > 2.0 * 0.0105


@pytest.mark.parametrize("grain", [0.0, 1.0, 3.0, 6.0])
def test_a_night_frame_is_read_as_infrared_however_grainy_it_is(grain):
    assert look(_infrared(90, grain)).light == INFRARED


@pytest.mark.parametrize("name", list(LIT))
def test_the_light_may_be_handed_in_rather_than_read_off_the_frame(name):
    # Reading it costs twenty times the rest of the measurement, and it does
    # not change between the frames of a run, so a caller reading a run may
    # measure it once and pass it back. What is handed in is used as it
    # stands, with nothing else about the reading changed by it.
    frame = REAL[name]
    read = look(frame)
    told = look(frame, light=INFRARED)

    assert read.light == DAYLIGHT
    assert told.light == INFRARED
    assert told.floor == read.floor
    assert told.ceiling == read.ceiling
    assert told.grain == read.grain


@pytest.mark.parametrize("stride_test", [2, 3, 5, 7])
def test_the_sample_is_dense_enough_that_the_anchors_have_stopped_moving(stride_test):
    # Sweeping the frame's size rather than the module's stride, since the
    # stride follows the size: the same picture at four sizes must measure the
    # same veil.
    big = np.repeat(np.repeat(HEAVY_VEIL, stride_test, axis=0), stride_test, axis=1)

    assert look(big).floor == pytest.approx(look(HEAVY_VEIL).floor, abs=1.0)
    assert look(big).ceiling == look(HEAVY_VEIL).ceiling


@pytest.mark.parametrize("grain", [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_grain_read_from_a_sample_is_the_grain_every_pixel_would_give(
    grain, seed
):
    # The sampling has to be dense enough that reading a fraction of the
    # frame and reading all of it come to the same answer. Swept over the
    # whole range of grain a sensor shows, at three draws each: the sample
    # is never more than one step of this estimate's own resolution away,
    # where a tenth as many blocks is ten steps away at the loud end.
    plate = _grey_plate(128, grain, seed=seed, size=(512, 512))

    assert look(plate).grain == pytest.approx(_grain(plate), abs=0.26)


@pytest.mark.parametrize("name", list(REAL))
def test_the_sample_reads_the_owners_frames_as_every_pixel_would(name):
    assert look(REAL[name]).grain == pytest.approx(_grain(REAL[name]), abs=0.26)


def test_a_face_patch_is_measured_from_every_pixel_it_has():
    patch = HEAVY_VEIL[200:360, 180:340]

    assert look(patch).span > 0


@pytest.mark.parametrize(
    "shape", [(1, 1, 3), (2, 2, 3), (1, 9, 3), (9, 1, 3)], ids=str
)
def test_a_frame_too_small_to_hold_the_grain_mask_says_so(shape):
    # A face detected at the very edge of the frame can be clipped to a few
    # pixels. There is no three-by-three block in one of those, so the grain
    # is not quietly reported as nothing -- it is reported as unread, which
    # is what it is.
    frame = np.random.default_rng(0).integers(10, 200, shape, dtype=np.uint8)
    exposure = look(frame)
    _, stretch = follow(None, exposure, 0.0)

    assert exposure.flat == 1.0
    assert stretch.changes_nothing
    assert "could not be read" in stretch.why


@pytest.mark.parametrize(
    "frame",
    [np.zeros((6, 8), np.uint8), np.zeros((6, 8, 3), np.float32)],
    ids=["one channel", "not uint8"],
)
def test_what_is_not_a_frame_is_refused(frame):
    with pytest.raises(ValueError, match="frame"):
        look(frame)


@pytest.mark.parametrize("level", [0, 255])
def test_a_frame_with_nothing_in_it_is_measured_without_dividing_by_zero(level):
    exposure = look(np.full((16, 16, 3), level, np.uint8))

    # One count, which is the width of the single level the frame occupies.
    assert exposure.span <= 1.0
    assert np.isfinite(exposure.grain)


# ===========================================================================
# Doing nothing, which is most of the work
# ===========================================================================


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_a_well_exposed_frame_comes_back_bit_identical(seed):
    frame = _well_exposed(seed)
    estimate, stretch = follow(None, look(frame), 0.0)

    assert stretch.changes_nothing
    assert correct(frame, stretch) is frame


@pytest.mark.parametrize(
    "veil", [0, 1, 2, 3, 4, 6, 8, 10, 11, 12, 14, 20, 40, 90]
)
def test_the_dead_zone_holds_until_the_correction_would_be_worth_seeing(veil):
    # Swept rather than probed: the point of the dead zone is where it ends,
    # and a test at one veil depth says nothing about it. Two refusals share
    # this edge and both are swept through. Under four counts the correction
    # moves no pixel as far as a person could see it. From four to eleven it
    # would be seen, and is still not made, because what it would add to this
    # scene's contrast -- 0.9 of a count at four, 3.0 at eleven -- is less
    # than the least a person can see, while every pixel pays the veil in
    # brightness.
    frame = _veiled(_ramp(), veil)
    _, stretch = follow(None, look(frame), 0.0)

    if veil <= 11:
        assert stretch.changes_nothing, f"a veil of {veil} counts was worth correcting"
    if veil >= 12:
        assert not stretch.changes_nothing, f"a veil of {veil} counts was left alone"


def _dark_corridor(
    top: float, lamp: float, floor: float = 9.0, seed: int = 0
) -> np.ndarray:
    """A dark scene reaching ``top`` counts, with ``lamp`` of it burnt white.

    The shape of the owner's own night frame: a corridor sitting in the
    bottom fifth of the scale, a small pedestal of light under all of it, and
    one saturated lamp in a corner that owns the top of the scale by itself.
    """
    across = np.linspace(0, 1, 128)[None, :]
    down = np.linspace(0, 0.3, 96)[:, None]
    grey = np.clip((across + down) / 1.3 * top + floor, 0, 255)
    frame = np.repeat(grey[:, :, None], 3, axis=2)
    frame = frame + np.random.default_rng(seed).normal(0, 1.5, (96, 128, 3))
    frame = np.clip(frame, 0, 255)
    burnt = int(round(lamp * 128))
    if burnt:
        frame[:, :burnt] = 255.0
    return frame.astype(np.uint8)


@pytest.mark.parametrize("top", [40, 80, 150])
@pytest.mark.parametrize("lamp", [0.01, 0.05])
def test_a_dark_scene_whose_top_is_owned_by_one_lamp_is_left_alone(top, lamp):
    # The owner's own night frame, generalised. A saturated lamp in a corner
    # pins the top of the scale at 255, so there is nothing above the picture
    # to stretch into and the correction can only take the pedestal away:
    # measured on the real frame, 30% of its brightness for one count of
    # contrast. Swept over how dark the scene is and how much of it the lamp
    # burns, since one point would say nothing.
    frame = _dark_corridor(top, lamp)
    _, stretch = follow(None, look(frame), 0.0)

    assert look(frame).ceiling == (255.0, 255.0, 255.0)
    if top <= 80:
        assert stretch.changes_nothing
        assert "contrast" in stretch.why


@pytest.mark.parametrize("top", [40, 80, 150, 240])
def test_the_same_dark_scene_with_no_lamp_in_it_is_corrected(top):
    # Without this the test above would pass on a module that refused every
    # dark frame. The only difference is the lamp: with the top of the scale
    # free, the same pedestal over the same picture is worth lifting.
    frame = _dark_corridor(top, lamp=0.0)
    _, stretch = follow(None, look(frame), 0.0)
    after = correct(frame, stretch)

    assert look(frame).ceiling[0] < 255.0
    assert not stretch.changes_nothing
    # The curve only ever lifts, and only where the stretch took light away.
    # With the top of the scale free, these three dark scenes come out at 48,
    # 83 and 127 counts where they arrived at 28, 48 and 83, so there is
    # nothing to put back and the power stays at one; this layer does not dim
    # a scene on its own account. The fourth was never dark, and its veil of
    # 17 counts does outweigh its gain, so a power of 0.99 holds it where it
    # was rather than letting it slip.
    assert stretch.gamma <= 1.0
    assert _grey(after).mean() >= _grey(frame).mean() - 1.0
    if top <= 150:
        assert stretch.gamma == 1.0
        assert _grey(after).mean() > 1.3 * _grey(frame).mean()


@pytest.mark.parametrize("rate", [9.0, 30.0])
def test_a_wavering_average_does_not_make_the_curve_swing(rate):
    # The average the curve is aimed at is carried like the rest. A figure
    # crossing the frame moves it, and the curve must not open and close
    # behind them. Taken fresh, these two readings alone give 0.53 and 0.85.
    estimate = None
    powers = []
    for i in range(int(rate * 12)):
        bright = 60.0 if i % 2 else 140.0
        estimate, stretch = follow(
            estimate, _measured(60.0, bright=bright), i / rate
        )
        powers.append(stretch.gamma)

    settled = powers[-int(rate * 2) :]
    assert max(settled) - min(settled) < 0.05


def test_an_average_that_falls_outside_the_levels_does_not_bend_the_curve():
    # The average is read from the whole picture and the levels from its
    # tails, so nothing stops a caller handing over an estimate where the
    # two disagree. Where they do, what the stretch would make of the
    # average is held to the scale rather than extrapolated off it.
    below = _held(
        floor=(120.0,) * 3, ceiling=(255.0,) * 3, bright=(10.0,) * 3, scatter=60.0
    )
    above = _held(
        floor=(10.0,) * 3, ceiling=(60.0,) * 3, bright=(250.0,) * 3, scatter=20.0
    )

    assert 0.0 < decide(below).gamma <= 1.0
    assert 0.0 < decide(above).gamma <= 1.0


def test_nothing_is_what_the_dead_zone_answers_with_and_it_says_so():
    assert NOTHING.changes_nothing
    assert NOTHING.strength == 0.0
    assert "already" in NOTHING.why


@pytest.mark.parametrize("level", [0, 128, 255])
def test_a_frame_of_one_flat_colour_is_not_blown_up_by_division(level):
    flat = np.full((32, 32, 3), level, np.uint8)
    exposure = look(flat)
    _, stretch = follow(None, exposure, 0.0)

    assert stretch.changes_nothing
    assert correct(flat, stretch) is flat
    # All of it, including an all-white frame where every block has stopped
    # answering and there is not one live pair of pixels to read from. That
    # is still a reading that failed and still says so.
    assert exposure.flat == 1.0
    assert "could not be read" in stretch.why


@pytest.mark.parametrize("grain", [0.0, 0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize("level", [8, 40, 128, 230])
def test_a_scene_that_is_nothing_but_grain_is_left_alone(grain, level):
    # A wall at night, a lens cap, a blank mount: the span such a frame shows
    # is its own grain and fitting a stretch to it magnifies nothing else.
    plate = _grey_plate(level, grain, seed=11)
    _, stretch = follow(None, look(plate), 0.0)

    assert stretch.changes_nothing


@pytest.mark.parametrize("grain", [3.0, 4.0, 6.0, 9.0, 14.0, 20.0])
def test_a_dark_grainy_frame_is_not_turned_into_noise(grain):
    # There is a real picture in here -- a gradient across the whole frame --
    # so the "nothing but grain" refusal does not cover it. What covers it is
    # that the grain is already as loud as anything this layer will show.
    dark = np.clip(
        _ramp(seed=2).astype(np.float64) * 0.35
        + np.random.default_rng(9).normal(0, grain, (96, 128, 3)),
        0,
        255,
    ).astype(np.uint8)
    _, stretch = follow(None, look(dark), 0.0)
    after = correct(dark, stretch)

    assert _grain(after) <= max(_grain(dark), VISIBLE) + 0.6


@pytest.mark.parametrize("grain", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0])
def test_the_grain_left_behind_never_rises_above_what_the_layer_promises(grain):
    # The single most important curve in the module: strength against grain.
    # Below a count and a half the correction runs at full strength; by three
    # counts it has stopped entirely, and in between it gives back exactly as
    # much as keeps the grain under three counts.
    veiled = _veiled(_ramp(seed=3), 110)
    noisy = np.clip(
        veiled.astype(np.float64) + np.random.default_rng(12).normal(0, grain, veiled.shape),
        0,
        255,
    ).astype(np.uint8)
    _, stretch = follow(None, look(noisy), 0.0)
    after = correct(noisy, stretch)

    assert _grain(after) <= max(_grain(noisy), VISIBLE) + 0.6
    if grain >= 3.0:
        assert stretch.changes_nothing


@pytest.mark.parametrize("grain", [0.0, 0.5, 1.0])
def test_a_quiet_veiled_frame_is_corrected_at_full_strength(grain):
    veiled = _veiled(_ramp(seed=3), 110)
    noisy = np.clip(
        veiled.astype(np.float64) + np.random.default_rng(13).normal(0, grain, veiled.shape),
        0,
        255,
    ).astype(np.uint8)
    _, stretch = follow(None, look(noisy), 0.0)

    assert stretch.strength == 1.0


# ===========================================================================
# What it does to the owner's corridor
# ===========================================================================


@pytest.mark.parametrize("name", list(LIT))
def test_the_veil_comes_off_the_frames_on_the_bench(name):
    # Measured on the owner's own, after the curve that puts the light back:
    # contrast 64.9 to 70.0 and a black point of 30 down to 6; 56.0 to 66.4
    # and 78 down to 25; 42.7 to 54.9 and 113 down to 42. Asserted a count
    # either side of whatever the frames on the bench came to, so that a
    # correction that quietly stopped lifting fails here.
    frame = REAL[name]
    reading = MEASURED[name]
    _, stretch = follow(None, look(frame), 0.0)
    after = correct(frame, stretch)

    assert _contrast(after) >= reading["contrast_after"] - 1.0
    assert _contrast(after) > _contrast(frame)
    assert _black_point(after) <= reading["black_after"] + 1.0
    assert _black_point(after) < _black_point(frame)
    assert _detail(after) > _detail(frame)


@pytest.mark.parametrize("name", list(LIT))
def test_the_correction_leaves_the_picture_no_dimmer_than_it_found_it(name):
    # The rule the owner's eye found before any number here did. Taking a
    # veil off is subtraction, and a straight line after it cannot put the
    # mid-tones back: on his veiled frame the walls fell from 96 counts to 32
    # and went muddy, which reads as worse however much contrast it bought.
    # Lifting a veil and dimming the room are the same arithmetic and must
    # not come out as the same picture.
    frame = REAL[name]
    _, stretch = follow(None, look(frame), 0.0)
    after = correct(frame, stretch)

    assert _grey(after).mean() >= 0.9 * _grey(frame).mean()


@pytest.mark.parametrize("name", list(LIT))
def test_the_curve_lifts_the_shadows_the_straight_line_crushed(name):
    # The statistic that showed the fault is the shadow end, not the mean: on
    # the owner's veiled frame the tenth percentile fell from 95.7 to 32.0
    # while the contrast rose, so two numbers of three improved and the
    # picture got worse. The curve does not put the wall tones all the way
    # back -- matching them exactly overshoots the average and costs two
    # thirds of the contrast gained -- but it recovers most of the way, and
    # the straight line it is measured against is worked out here rather
    # than remembered.
    frame = REAL[name]
    reading = MEASURED[name]
    _, stretch = follow(None, look(frame), 0.0)
    shadows = float(np.percentile(_grey(correct(frame, stretch)), 10))
    flat = float(
        np.percentile(_grey(correct(frame, replace(stretch, gamma=1.0))), 10)
    )

    assert float(np.percentile(_grey(frame), 10)) == pytest.approx(
        reading["shadows"], abs=0.5
    )
    assert flat == pytest.approx(reading["shadows_straight"], abs=1.0)
    assert shadows == pytest.approx(reading["shadows_after"], abs=1.0)
    assert shadows > 1.5 * flat


@pytest.mark.parametrize("name", list(LIT))
def test_the_curve_does_not_raise_the_shadow_grain_past_what_is_allowed(name):
    # The curve is steepest where it lifts, so the grain at the shadow end
    # rises by more than the cap reckons with -- the cap is a median over the
    # whole picture. Measured in the darkest quarter of the worst frame: 1.24
    # counts to 2.72, which is 2.2 times and still under the three allowed.
    frame = REAL[name]
    _, stretch = follow(None, look(frame), 0.0)
    after = correct(frame, stretch)
    shadows = _grey(frame) <= np.percentile(_grey(frame), 25)

    assert _grain_where(after, shadows) <= VISIBLE


@pytest.mark.parametrize("veil", [40, 80, 120, 160, 200])
@pytest.mark.parametrize("noise", [0.0, 1.0, 2.0])
def test_the_grain_left_behind_stays_under_the_ceiling_with_the_curve_on(
    veil, noise
):
    # Swept over the veil and over what the sensor put there, because the
    # curve is new and the cap it has to respect was measured before it
    # existed. Worst over the whole sweep: 2.97 counts against the three
    # this layer promises.
    scene = _veiled(_ramp(height=192, width=256), veil)
    frame = np.clip(
        scene.astype(float) + np.random.default_rng(7).normal(0, noise, scene.shape),
        0,
        255,
    ).astype(np.uint8)
    _, stretch = follow(None, look(frame), 0.0)

    assert look(correct(frame, stretch)).grain <= VISIBLE


@pytest.mark.parametrize("name", list(LIT))
def test_the_curve_joins_the_ends_of_the_scale_rather_than_moving_them(name):
    # A power on the stretched value leaves 0 at 0 and 255 at 255, which is
    # why it can lift the shadows without one more pixel joining either end.
    frame = REAL[name]
    _, stretch = follow(None, look(frame), 0.0)
    table = curve(stretch)

    assert stretch.gamma < 1.0
    assert all(table[channel][255] == 255 for channel in range(3))
    assert _off_the_top(correct(frame, stretch)) <= _off_the_top(frame)


@pytest.mark.parametrize("name", list(REAL))
def test_not_one_extra_pixel_is_lost_at_the_top_of_the_owners_frames(name):
    # The blown doorway owns the top of the scale and the correction has to
    # leave it exactly where it is: a stretch that brightens the walls by
    # burning more of the doorway has traded detail for detail.
    frame = REAL[name]
    _, stretch = follow(None, look(frame), 0.0)

    assert _blown(correct(frame, stretch)) <= _blown(frame)


@pytest.mark.parametrize("name", list(REAL))
def test_no_more_is_lost_at_the_bottom_than_the_layer_said_it_would_spend(name):
    # Half of one per cent of each channel is what the anchors are allowed to
    # spend, and the darkest half per cent of a veiled frame is the veil
    # itself. Measured at 0.25%, 0.38% and 0.45% on the three.
    frame = REAL[name]
    _, stretch = follow(None, look(frame), 0.0)

    assert _off_the_bottom(correct(frame, stretch)) <= SPILL + _off_the_bottom(frame)


def test_the_owners_night_frame_comes_back_exactly_as_it_arrived():
    # It arrived at a mean of 24.5 counts. The first round of this module
    # took it to 17.1 -- a third of what little light there was -- for one
    # count of contrast, and a person looking at the two side by side cannot
    # read the second any better than the first.
    _, stretch = follow(None, look(NIGHT), 0.0)

    assert stretch.changes_nothing
    assert correct(NIGHT, stretch) is NIGHT


@pytest.mark.parametrize("veil", [0, 20, 60, 100, 150])
def test_the_owners_night_frame_is_refused_however_it_is_veiled(veil):
    # Swept, because a refusal that only holds for the one frame on disk is
    # a refusal that holds for nothing. Laying a veil over it does not make
    # its grain readable: the camera smoothed the picture before the veil was
    # ever added, and 96% of it still has no difference between neighbours.
    _, stretch = follow(None, look(_veiled(NIGHT, veil)), 0.0)

    assert stretch.changes_nothing


def test_the_night_frame_says_that_its_grain_could_not_be_read():
    # Not a quiet sensor: a picture the camera denoised and its JPEG smoothed
    # again, where the noise a stretch would raise has gone somewhere a
    # three-by-three mask cannot see it. The guard that would be set from
    # that reading says so in the same words as its verdict, instead of
    # taking the quantisation floor as if it were a measurement.
    exposure = look(NIGHT)
    _, stretch = follow(None, exposure, 0.0)

    assert exposure.grain == 0.0
    assert exposure.flat == pytest.approx(
        MEASURED["night-blue-light"]["flat"], abs=0.01
    )
    assert exposure.flat > BLANK
    assert "could not be read" in stretch.why


@pytest.mark.parametrize("name", list(LIT))
def test_the_owners_lit_frames_have_grain_enough_to_be_read(name):
    # The other side of it, without which the refusal above could be refusing
    # everything. The three lit frames are 11%, 14% and 21% flat.
    assert look(REAL[name]).flat < BLANK


def test_the_night_frame_is_refused_a_second_time_on_what_it_would_gain():
    # Its own anchors and its own scatter, with a grain that can be read, so
    # that the second guard is tested where the first is not covering for it.
    # There is no veil here to lift and the top of the scale is already taken
    # by the blue lamp, so the stretch is 1.05 and buys 1.0 count of contrast.
    exposure = look(NIGHT)
    readable = _held(
        floor=exposure.floor,
        ceiling=exposure.ceiling,
        scatter=exposure.scatter,
        grain=0.5,
        flat=0.2,
    )
    stretch = decide(readable)

    assert stretch.changes_nothing
    assert "contrast" in stretch.why


@pytest.mark.parametrize(
    "smoothed", [0.0, 0.2, 0.4, 0.49, 0.51, 0.6, 0.8, 1.0]
)
def test_where_the_grain_stops_being_readable_is_swept_not_asserted_at_one_point(
    smoothed,
):
    # A picture with a controlled share of it smoothed flat. The line sits at
    # a half because the grain is read as a median, and a median of mostly
    # zeroes is zero: at 49% smoothed the reading is still 0.25 counts and the
    # correction is made, at 51% it is 0.00 and the frame is handed back.
    level = np.clip(np.linspace(20, 200, 128)[None, :] + np.zeros((96, 1)), 0, 255)
    flat_scene = np.repeat(level[:, :, None], 3, axis=2)
    noisy = flat_scene + np.random.default_rng(1).normal(0, 3.0, (96, 128, 3))
    keep = np.zeros((96, 128, 1), bool)
    keep[:, : int(round((1.0 - smoothed) * 128))] = True
    frame = np.clip(np.where(keep, noisy, flat_scene), 0, 255).astype(np.uint8)
    exposure = look(frame)
    _, stretch = follow(None, exposure, 0.0)

    assert exposure.flat == pytest.approx(smoothed, abs=0.03)
    if smoothed > BLANK:
        assert exposure.grain == 0.0
        assert "could not be read" in stretch.why
    elif smoothed >= 0.2:
        assert exposure.grain > 0.0
        assert not stretch.changes_nothing


@pytest.mark.parametrize("times", [1, 2, 3, 4, 6])
def test_a_frame_that_has_been_enlarged_is_refused_and_says_why(times):
    # Worth writing down rather than being surprised by later: enlarging a
    # picture makes neighbouring pixels copies of each other, which is the
    # same thing to this reading as the camera having denoised it. The same
    # frame reads 11% flat as it came, 25% at twice the size, and 67% at
    # three times, where it is refused for the stated reason. Correct the
    # frame the camera sent and enlarge afterwards, not the other way round.
    bigger = np.repeat(np.repeat(HEAVY_VEIL, times, axis=0), times, axis=1)
    exposure = look(bigger)
    _, stretch = follow(None, exposure, 0.0)

    if times >= 3:
        assert exposure.flat > BLANK
        assert stretch.changes_nothing
        assert "could not be read" in stretch.why
    else:
        assert not stretch.changes_nothing


def test_a_veiled_frame_with_no_blown_doorway_keeps_its_highlights():
    # The left wall of the heaviest frame, which is veiled and has no doorway
    # in it. Anchoring the top end on a fixed high percentile -- the obvious
    # thing, and the baseline this was measured against -- throws 3.3% of
    # this over the top of the scale, where 0.02% was there before. Reading
    # where the picture really ends instead costs 0.17% and buys 1.72 times
    # the contrast and 1.90 times the local detail on the owner's own frame,
    # 1.36 and 1.32 on the stand-ins, whose wall is less deeply veiled. Both
    # are asserted as the measurement they are, and both clear a third again
    # of what they started with.
    wall = np.ascontiguousarray(HEAVY_VEIL[:, :150])
    _, stretch = follow(None, look(wall), 0.0)
    after = correct(wall, stretch)

    assert _off_the_top(after) <= SPILL + _off_the_top(wall)
    assert _contrast(after) / _contrast(wall) == pytest.approx(
        frames.BENCH["wall_contrast_gain"], rel=0.05
    )
    assert _detail(after) / _detail(wall) == pytest.approx(
        frames.BENCH["wall_detail_gain"], rel=0.05
    )
    assert _contrast(after) > 1.3 * _contrast(wall)
    assert _detail(after) > 1.3 * _detail(wall)


# ===========================================================================
# Colour, which is never invented
# ===========================================================================


@pytest.mark.parametrize("level", [40, 90, 150, 210])
@pytest.mark.parametrize("grain", [1.0, 2.0])
def test_an_infrared_frame_comes_back_with_the_three_channels_still_equal(level, grain):
    # The strongest form of "no colour was invented": pixels that were equal
    # across the channels before are equal after. One shared curve guarantees
    # it and three separate ones cannot, because each would fit itself to its
    # own share of the grain.
    night = _infrared(level, grain)
    _, stretch = follow(None, look(night), 0.0)
    after = correct(night, stretch)

    assert np.array_equal(after[:, :, 0], after[:, :, 1])
    assert np.array_equal(after[:, :, 1], after[:, :, 2])


@pytest.mark.parametrize(
    "tint",
    [(0.0, 0.0, 0.0), (0.0, 2.0, 4.0), (0.0, -3.0, -6.0)],
    ids=["no tint at all", "a warm sensor", "a cool sensor"],
)
@pytest.mark.parametrize("grain", [1.0, 2.0])
def test_an_infrared_frame_is_corrected_on_one_curve_for_all_three_channels(
    tint, grain
):
    # The guarantee underneath the test above, and the one that still holds
    # when the channels are not identical to start with. Three curves fitted
    # to a frame with no colour in it differ by whichever way the grain fell
    # in each channel's tail, which is a difference the scene never put
    # there and which changes from one frame to the next.
    night = _veiled(_night_sensor(150, grain, tint), 80)
    _, stretch = follow(None, look(night), 0.0)
    table = curve(stretch)

    assert np.array_equal(table[0], table[1])
    assert np.array_equal(table[1], table[2])


def test_an_infrared_frame_that_needs_correcting_does_get_corrected():
    # Without this the test above would pass on a module that refused every
    # night frame outright.
    night = _infrared(150, 1.0)
    veiled = _veiled(night, 90)
    _, stretch = follow(None, look(veiled), 0.0)

    assert not stretch.changes_nothing
    assert _contrast(correct(veiled, stretch)) > 1.4 * _contrast(veiled)


@pytest.mark.parametrize("grain", [1.0, 2.0, 3.0, 5.0])
def test_a_flat_infrared_scene_has_its_grain_left_where_it_was(grain):
    # ffmpeg's own adaptive filter stretches a scene like this four and a half
    # times, which is the failure the owner asked for this layer to avoid.
    plate = _grey_plate(46, grain, seed=21)
    _, stretch = follow(None, look(plate), 0.0)
    after = correct(plate, stretch)

    assert stretch.changes_nothing
    assert _grain(after) == pytest.approx(_grain(plate), abs=0.1)


def _painted(seed: int = 0) -> np.ndarray:
    """A scene with several differently painted things in it.

    Not one tint laid over a grey picture, which is what the earlier version
    of these tests used: that is a cast, and a cast is exactly what the light
    measure divides out, so such a frame is read as carrying no colour of its
    own and goes down the night path. These tests are about the day path, so
    the colour has to be in the scene and not over it.
    """
    rng = np.random.default_rng(seed)
    down, across = np.mgrid[0:256, 0:384]
    shade = 60.0 + 150.0 * (across / 384) + 18.0 * np.sin(down / 9.0)
    hue = np.ones((256, 384, 3))
    for at, paint in enumerate(
        [(0.35, 0.42, 1.00), (1.00, 0.62, 0.34), (0.45, 1.00, 0.50), (0.95, 0.98, 0.92)]
    ):
        hue[:, at * 96 : (at + 1) * 96] = paint
    scene = shade[:, :, None] * hue + rng.normal(0, 1.0, (256, 384, 3))
    return np.clip(scene, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("veil", [60, 95, 140])
@pytest.mark.parametrize(
    "tint", [(1.0, 1.0, 1.0), (0.42, 0.74, 1.0)], ids=["neutral", "warm"]
)
def test_a_scene_with_a_colour_of_its_own_keeps_it(seed, veil, tint):
    # A channel that falls short of the top of the scale falls short because
    # the scene has little of that colour in it, not because the scale was
    # squashed, so the top end is shared and only the veil is taken off each
    # channel separately. Swept over how deep the veil is and what colour it
    # is: the scene's own colour comes out higher than it went in every time,
    # 0.14 to 0.27 before and 0.37 to 0.45 after, because what is taken off
    # is the cast that was hiding it.
    scene = _veiled(_painted(seed), veil, tint=tint)
    exposure = look(scene)
    _, stretch = follow(None, exposure, 0.0)
    after = correct(scene, stretch)

    assert exposure.light == DAYLIGHT
    assert own_colour(after) > own_colour(scene)
    assert chroma(after) >= chroma(scene)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_coloured_scene_behind_a_coloured_veil_loses_the_veil_and_keeps_it(
    seed,
):
    scene = _veiled(_painted(seed), 95, tint=(0.42, 0.74, 1.0))
    _, stretch = follow(None, look(scene), 0.0)
    after = correct(scene, stretch)

    assert _contrast(after) > 1.4 * _contrast(scene)
    assert chroma(after) >= 0.7 * chroma(scene)


# ===========================================================================
# Carrying the estimate over time
# ===========================================================================


@pytest.mark.parametrize("rate", [9.0, 15.0, 30.0])
def test_the_estimate_lags_a_drift_by_the_same_time_whatever_the_frame_rate(rate):
    # The camera runs at thirty frames a second idle and falls to nine when it
    # is busy. A window counted in frames would mean three different things;
    # counted in seconds it means one. A light coming up on a dimmer at ten
    # counts a second is followed a fixed number of seconds behind it, and a
    # smoother that counted frames would be three times further behind at nine
    # frames a second than at thirty.
    # Four counts a second, which is slow enough that the lag it settles at
    # stays inside the jump: a drift faster than STEP / SETTLING, six counts a
    # second here, outruns the smoothing and is followed as a run of steps.
    climb = 4.0
    estimate = None
    at = 0.0
    while at < 8.0:
        estimate, _ = follow(estimate, _measured(climb * at), at)
        at += 1.0 / rate

    behind = (climb * (at - 1.0 / rate) - estimate.floor[0]) / climb
    # Two seconds, said out loud rather than taken from the module, so that
    # changing the constant has to change this line too. It is provisional
    # and belongs to calibration, but it is not free to drift unnoticed.
    assert behind == pytest.approx(2.0, abs=0.1)
    assert behind == pytest.approx(SETTLING, abs=0.1)


@pytest.mark.parametrize("rate", [9.0, 15.0, 30.0])
def test_a_drift_faster_than_the_smoothing_can_hold_is_followed_as_steps(rate):
    # Worth knowing rather than hiding: past six counts a second the estimate
    # is never more than a jump behind, which is the behaviour wanted, and the
    # smoothing has stopped doing anything.
    climb = 40.0
    estimate = None
    at = 0.0
    while at < 4.0:
        estimate, _ = follow(estimate, _measured(climb * at), at)
        at += 1.0 / rate

    assert estimate.floor[0] == pytest.approx(climb * (at - 1.0 / rate), abs=STEP)


@pytest.mark.parametrize("rate", [9.0, 15.0, 30.0])
def test_a_drift_is_smoothed_rather_than_followed_frame_by_frame(rate):
    estimate, _ = follow(None, _measured(0.0), 0.0)
    estimate, _ = follow(estimate, _measured(STEP - 2.0), 1.0 / rate)

    # One frame in, the estimate has moved by about dt/SETTLING of the way and
    # not all of it.
    share = 1.0 - np.exp(-(1.0 / rate) / SETTLING)
    assert estimate.floor[0] == pytest.approx(share * (STEP - 2.0), abs=0.01)


@pytest.mark.parametrize("rate", [9.0, 15.0, 30.0])
@pytest.mark.parametrize("size", [14, 20, 40, 83])
def test_a_light_switching_on_is_jumped_to_in_one_frame(rate, size):
    # The corridor's own light moves the black point by 37 and by 46 counts
    # between the owner's three frames; crawling to that over a time constant
    # is a second of a wrongly exposed picture, which is the second he is
    # looking at.
    before = _veiled(_ramp(), 0)
    after = _veiled(_ramp(), size)
    estimate, _ = follow(None, look(before), 0.0)
    estimate, _ = follow(estimate, look(after), 1.0 / rate)

    assert estimate.floor[0] == pytest.approx(look(after).floor[0], abs=1.0)


def _still_run(wobble: float, grain: float, seed: int = 31):
    """Forty frames of one unchanging scene, as a sensor really sends them."""
    rng = np.random.default_rng(seed)
    base = _veiled(_ramp(), 70).astype(np.float64)
    estimate = None
    moved = []
    for i in range(40):
        frame = np.clip(
            base * (1 + rng.normal(0, wobble / 100)) + rng.normal(0, grain, base.shape),
            0,
            255,
        ).astype(np.uint8)
        before = estimate
        estimate, _ = follow(estimate, look(frame), i / 30.0)
        if before is not None:
            moved.append(abs(estimate.floor[0] - before.floor[0]))
    return moved


@pytest.mark.parametrize("wobble", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_a_cameras_own_exposure_wobble_is_not_mistaken_for_a_light_switching_on(
    wobble,
):
    # Measured over forty frames of one scene with a count of grain on it: the
    # black point wanders 1.4 counts from one frame to the next on average and
    # 5 at worst at one per cent of exposure wobble, which is the most this
    # camera's own gain control shows. The jump is set at twelve. Past about
    # two per cent the exposure really has changed and jumping to it is the
    # right answer, so the sweep stops where the premise does.
    assert max(_still_run(wobble, 1.0)) < 4.0


@pytest.mark.parametrize("grain", [0.5, 1.0, 2.0, 4.0, 8.0])
def test_grain_alone_never_moves_the_estimate_far_however_loud_it_is(grain):
    assert max(_still_run(1.0, grain)) < 4.0


@pytest.mark.parametrize("size", [0, 2, 4, 6, 8, 10, 12, 14, 20, 40])
def test_where_the_jump_begins_is_swept_rather_than_asserted_at_one_point(size):
    before = _veiled(_ramp(), 20)
    after = _veiled(_ramp(), 20 + size)
    estimate, _ = follow(None, look(before), 0.0)
    estimate, _ = follow(estimate, look(after), 1.0 / 30.0)

    moved = abs(estimate.floor[0] - look(before).floor[0])
    wanted = abs(look(after).floor[0] - look(before).floor[0])
    if wanted > STEP + 2:
        assert moved == pytest.approx(wanted, abs=1.5), "a step was crawled to"
    if wanted < STEP - 2:
        assert moved < 0.2 * max(wanted, 1.0), "a wobble was jumped to"


def test_the_first_frame_is_corrected_at_once_with_no_history_behind_it():
    # A cold start looks exactly like the frame after a light switches on, and
    # it is treated as one. It can be, because the estimate a single frame
    # gives is a count over thirty thousand pixels and not a fit to a handful.
    estimate, stretch = follow(None, look(HEAVY_VEIL), 0.0)

    assert not stretch.changes_nothing
    assert estimate.floor == pytest.approx(look(HEAVY_VEIL).floor, abs=0.01)


def test_a_first_frame_that_is_already_good_is_still_left_alone():
    frame = _well_exposed()
    _, stretch = follow(None, look(frame), 0.0)

    assert correct(frame, stretch) is frame


def test_a_clock_that_goes_backwards_starts_the_estimate_again():
    # The stream's clock repeats across a reconnect, and a negative gap makes
    # the share of the way to move more than the whole of it: at five minutes
    # backwards the smoothing would throw the estimate off the scale
    # entirely. The change here is small enough that the jump would not
    # otherwise fire, so nothing else can be covering for this.
    estimate, _ = follow(None, _measured(80.0), 500.0)
    estimate, _ = follow(estimate, _measured(80.0 + STEP - 2.0), 4.0)

    assert estimate.floor == pytest.approx((80.0 + STEP - 2.0,) * 3, abs=0.01)


@pytest.mark.parametrize(
    "broken", [float("nan"), float("inf"), -float("inf")], ids=["nan", "inf", "-inf"]
)
def test_a_clock_that_is_not_a_number_does_not_poison_the_estimate(broken):
    # Written into the estimate, it makes every later gap not a number, and
    # every refusal in the decision answers no to one of those -- so a frame
    # would come out the far end with a table of nothing in it. The picture
    # is still corrected; only the broken clock is dropped.
    estimate, _ = follow(None, _measured(90.0), 5.0)
    estimate, stretch = follow(estimate, _measured(90.0), broken)

    assert math.isfinite(estimate.at)
    assert all(math.isfinite(level) for level in estimate.floor + estimate.ceiling)
    assert not stretch.changes_nothing


@pytest.mark.parametrize("where", ["floor", "ceiling", "bright", "scatter", "grain"])
def test_an_estimate_carrying_something_that_is_not_a_number_is_turned_away(where):
    # The same thing from the other side, for a caller who builds one.
    parts = {
        "floor": (90.0,) * 3,
        "ceiling": (255.0,) * 3,
        "bright": (150.0,) * 3,
        "scatter": (50.0,) * 3,
        "grain": 1.0,
    }
    parts[where] = (float("nan"),) * 3 if where != "grain" else float("nan")
    estimate = Estimate(flat=0.2, light=DAYLIGHT, at=0.0, **parts)
    stretch = decide(estimate)

    assert stretch.changes_nothing
    assert "not a number" in stretch.why
    with np.errstate(all="raise"):
        curve(stretch)


def test_a_clock_that_has_not_moved_leaves_the_estimate_where_it_was():
    # Two frames stamped with the same instant, which a stalling stream
    # sends: no time has passed, so the estimate has nowhere to move to.
    estimate, _ = follow(None, _measured(80.0), 7.0)
    again, _ = follow(estimate, _measured(80.0 + STEP - 2.0), 7.0)

    assert again.floor == pytest.approx(estimate.floor, abs=0.01)


def test_the_light_changing_kind_starts_the_estimate_again():
    # Day to night is not a drift to be smoothed through: the two are not
    # corrected by the same shape of curve at all, so an estimate half made
    # of each describes neither. The anchors here move by less than the jump
    # asks for, so only the change of light can carry this.
    estimate, _ = follow(None, _measured(40.0), 0.0)
    estimate, _ = follow(
        estimate, _measured(40.0 + STEP - 2.0, light=INFRARED), 1.0 / 30.0
    )

    assert estimate.light == INFRARED
    assert estimate.floor == pytest.approx((40.0 + STEP - 2.0,) * 3, abs=0.01)


@pytest.mark.parametrize("level", [40, 120, 200])
def test_a_night_frame_that_follows_a_day_one_is_read_as_night(level):
    # The same thing through real pixels, where the anchors do move a long
    # way too, so that the branch above is not the only thing holding it.
    estimate, _ = follow(None, look(_veiled(_ramp(), 40)), 0.0)
    night = _veiled(_night_sensor(level, 1.0), 40)
    estimate, _ = follow(estimate, look(night), 1.0 / 30.0)

    assert estimate.light == INFRARED
    assert estimate.floor == pytest.approx(look(night).floor, abs=0.01)


def test_the_estimate_is_a_value_the_caller_holds_and_nothing_is_kept_behind_it():
    # Two cameras, or two threads, sharing the module must not share a state.
    bright = _well_exposed()
    veiled = _veiled(_ramp(), 90)
    one, two = None, None
    for i in range(6):
        one, first = follow(one, look(bright), i / 30.0)
        two, second = follow(two, look(veiled), i / 30.0)

    assert first.changes_nothing
    assert not second.changes_nothing
    assert one.floor != two.floor


def test_the_estimate_cannot_be_edited_once_it_is_made():
    estimate, _ = follow(None, look(HEAVY_VEIL), 0.0)

    with pytest.raises(Exception):
        estimate.floor = (0.0, 0.0, 0.0)


# ===========================================================================
# Deciding and applying are two calls, because the live path only wants the first
# ===========================================================================


def test_the_decision_is_available_as_plain_numbers_without_touching_a_pixel():
    exposure = look(HEAVY_VEIL)
    _, stretch = follow(None, exposure, 0.0)

    assert len(stretch.floor) == 3
    assert len(stretch.ceiling) == 3
    assert 0.0 <= stretch.strength <= 1.0
    assert all(0.0 <= value <= 255.0 for value in stretch.floor + stretch.ceiling)


def test_the_numbers_are_the_ones_ffmpegs_colorlevels_filter_asks_for():
    # The live picture is corrected inside ffmpeg, not here, so whoever opens
    # the pipeline has to be able to hand these straight over. Named in the
    # filter's own order, red first, where the frame's own order is blue first.
    _, stretch = follow(None, look(HEAVY_VEIL), 0.0)
    levels = stretch.colorlevels()

    assert levels["rimin"] == pytest.approx(stretch.floor[2] / 255.0)
    assert levels["gimin"] == pytest.approx(stretch.floor[1] / 255.0)
    assert levels["bimin"] == pytest.approx(stretch.floor[0] / 255.0)
    assert levels["rimax"] == pytest.approx(stretch.ceiling[2] / 255.0)
    assert levels["gimax"] == pytest.approx(stretch.ceiling[1] / 255.0)
    assert levels["bimax"] == pytest.approx(stretch.ceiling[0] / 255.0)
    assert all(0.0 <= value <= 1.0 for value in levels.values())


@pytest.mark.parametrize(
    ("floor", "ceiling"), [(-40.0, 300.0), (400.0, 500.0), (-1.0, -2.0)]
)
def test_the_filter_is_never_handed_a_level_off_the_scale(floor, ceiling):
    # These go into an argument to another program. A number outside the
    # range this promises would be a filter string nobody wrote, so nothing
    # a caller can build leaves here out of range.
    levels = Stretch((floor,) * 3, (ceiling,) * 3, 1.0, 1.0, "x").colorlevels()

    assert all(0.0 <= value <= 1.0 for value in levels.values())


@pytest.mark.parametrize("name", list(LIT))
def test_the_two_levels_and_the_power_together_are_the_whole_curve(name):
    # The contract the streaming side has to meet. ``colorlevels`` carries
    # only the levels, because that filter has no power in it; a pipeline
    # that stops there gets the dim picture this module exists to avoid.
    # Composed the stated way, the two halves are the table exactly.
    _, stretch = follow(None, look(REAL[name]), 0.0)
    levels = stretch.colorlevels()
    scale = np.arange(256, dtype=np.float64)
    by_hand = np.empty((3, 256), np.uint8)
    for channel, (low, top) in enumerate(
        [("bimin", "bimax"), ("gimin", "gimax"), ("rimin", "rimax")]
    ):
        lifted = np.clip(
            (scale - levels[low] * 255.0)
            * (255.0 / (levels[top] * 255.0 - levels[low] * 255.0)),
            0.0,
            255.0,
        )
        lifted = 255.0 * np.power(lifted / 255.0, stretch.gamma)
        by_hand[channel] = np.clip(np.rint(lifted), 0, 255).astype(np.uint8)

    # To the count, not to the bit: the levels go out as fractions of the
    # scale and come back through a division and a multiplication, and ffmpeg
    # will round for itself anyway.
    apart = np.abs(curve(stretch).astype(np.int16) - by_hand.astype(np.int16))
    assert apart.max() <= 1


def test_a_stretch_that_does_nothing_gives_the_filter_the_whole_scale():
    assert NOTHING.colorlevels() == {
        "rimin": 0.0,
        "gimin": 0.0,
        "bimin": 0.0,
        "rimax": 1.0,
        "gimax": 1.0,
        "bimax": 1.0,
    }


def test_the_curve_and_the_correction_are_the_same_thing_said_twice():
    # ffmpeg is handed the numbers and works them out itself, so the two have
    # to agree pixel for pixel or the live picture and the still will differ.
    frame = HEAVY_VEIL
    _, stretch = follow(None, look(frame), 0.0)
    table = curve(stretch)
    by_hand = np.stack([table[c][frame[:, :, c]] for c in range(3)], axis=2)

    assert np.array_equal(correct(frame, stretch), by_hand)


@pytest.mark.parametrize("value", [0, 1, 50, 100, 128, 200, 254, 255])
def test_the_curve_is_the_straight_line_between_the_two_levels(value):
    # Worked out here rather than taken from the module, and rounded to the
    # nearest count rather than down: rounding down takes half a count off
    # every pixel in the picture, which is a darkening nobody asked for.
    stretch = Stretch(
        floor=(40.0,) * 3, ceiling=(220.0,) * 3, gamma=1.0, strength=1.0, why="x"
    )
    wanted = min(255, max(0, round((value - 40.0) * 255.0 / 180.0)))

    assert curve(stretch)[0][value] == wanted


@pytest.mark.parametrize("name", list(LIT))
def test_the_curve_is_built_without_raising_a_power_to_a_negative_base(name):
    # Everything below the floor maps below nought, and a fractional power of
    # a negative number is not a number. It happens to land on zero after the
    # cast on this machine, which is exactly the kind of accident that stops
    # being true somewhere else, so the line is held to the scale first and
    # numpy is asked to treat the warning as the error it is.
    _, stretch = follow(None, look(REAL[name]), 0.0)

    with np.errstate(all="raise"):
        table = curve(stretch)

    assert table.dtype == np.uint8
    assert not np.isnan(table.astype(np.float64)).any()


def test_the_curve_only_ever_climbs():
    # A curve that dips would reorder two pixels' brightness, which is not a
    # correction of anything.
    _, stretch = follow(None, look(HEAVY_VEIL), 0.0)

    assert (np.diff(curve(stretch).astype(np.int16), axis=1) >= 0).all()


def test_the_curve_of_a_stretch_that_does_nothing_is_the_identity():
    identity = np.tile(np.arange(256, dtype=np.uint8), (3, 1))

    assert np.array_equal(curve(NOTHING), identity)


def test_the_correction_can_be_written_into_an_array_the_caller_already_has():
    # Fourteen megabytes at the device's own size, which is worth not
    # allocating twice on a small box.
    frame = HEAVY_VEIL.copy()
    _, stretch = follow(None, look(frame), 0.0)
    wanted = correct(frame, stretch)
    same = correct(frame, stretch, out=frame)

    assert same is frame
    assert np.array_equal(frame, wanted)


@pytest.mark.parametrize("name", list(LIT))
def test_correcting_in_place_gives_the_same_answer_as_into_a_new_array(name):
    # The curve is applied a block of rows at a time, and a block read after
    # it has been written over would come out corrected twice.
    frame = REAL[name].copy()
    _, stretch = follow(None, look(frame), 0.0)
    fresh = correct(frame, stretch)
    correct(frame, stretch, out=frame)

    assert np.array_equal(frame, fresh)


@pytest.mark.parametrize("level", [40, 150])
def test_correcting_an_infrared_frame_in_place_is_the_same_too(level):
    # The night path takes one lookup over the whole block rather than three,
    # which is a different piece of code and has to be checked separately.
    frame = _veiled(_infrared(level, 1.0), 70)
    _, stretch = follow(None, look(frame), 0.0)
    fresh = correct(frame, stretch)
    correct(frame, stretch, out=frame)

    assert np.array_equal(frame, fresh)


def test_a_correction_that_does_nothing_still_fills_an_array_the_caller_asked_for():
    frame = _well_exposed()
    out = np.zeros_like(frame)
    _, stretch = follow(None, look(frame), 0.0)

    assert correct(frame, stretch, out=out) is out
    assert np.array_equal(out, frame)


@pytest.mark.parametrize(
    "frame",
    [np.zeros((6, 8), np.uint8), np.zeros((6, 8, 3), np.float32)],
    ids=["one channel", "not uint8"],
)
def test_what_is_not_a_frame_is_refused_by_the_correction_too(frame):
    with pytest.raises(ValueError, match="frame"):
        correct(frame, NOTHING)


def test_a_stretch_decided_on_one_frame_applies_to_another_of_a_different_size():
    # The live stream, the still and a face patch are three sizes of the same
    # scene and all three take the same decision.
    _, stretch = follow(None, look(HEAVY_VEIL), 0.0)
    patch = np.ascontiguousarray(HEAVY_VEIL[100:260, 120:280])

    assert correct(patch, stretch).shape == patch.shape


# ===========================================================================
# What the pieces promise on their own
# ===========================================================================


def test_what_a_frame_measures_cannot_be_edited_afterwards():
    exposure = look(HEAVY_VEIL)

    with pytest.raises(Exception):
        exposure.floor = (0.0, 0.0, 0.0)


def test_a_decision_is_taken_from_the_running_estimate_alone():
    # No pixels: whoever holds the estimate can re-derive the filter's numbers
    # at any time without a frame in hand.
    estimate = _held(floor=(90.0, 110.0, 126.0), ceiling=(255.0, 255.0, 255.0))

    assert decide(estimate).floor == pytest.approx((90.0, 110.0, 126.0))


@pytest.mark.parametrize("grain", [1.0, 1.5, 2.0, 2.5])
@pytest.mark.parametrize(
    "floor",
    [(0.0, 60.0, 120.0), (120.0, 60.0, 0.0), (40.0, 45.0, 180.0), (10.0, 90.0, 20.0)],
)
def test_no_channel_slips_past_the_cap_when_the_veil_is_coloured(grain, floor):
    # The cap has to be reckoned from the channel with least room, which is
    # the one that will be stretched furthest. Reckoned from the roomiest
    # instead, a frame whose channels sit 120 counts apart puts its tightest
    # channel at 1.89 where the cap is 1.50.
    estimate = _held(floor=floor, ceiling=(255.0,) * 3, grain=grain)
    stretch = decide(estimate)

    for low, top in zip(stretch.floor, stretch.ceiling):
        gain = 255.0 / (top - low) if top > low else 1.0
        assert gain <= max(1.0, VISIBLE / max(grain, QUIET)) + 1e-6


@pytest.mark.parametrize("veil", [40, 90, 140])
def test_the_contrast_present_is_what_is_left_in_the_most_veiled_channel(veil):
    # A veil is coloured, so it takes more of one channel than of another,
    # and what is left to work with is what the worst of them has left.
    frame = _veiled(_ramp(), veil, tint=(0.4, 0.7, 1.0))
    exposure = look(frame)
    widths = [top - low for low, top in zip(exposure.floor, exposure.ceiling)]

    assert exposure.span == pytest.approx(min(widths))
    assert min(widths) < max(widths) - 10


@pytest.mark.parametrize("grain", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("floor", [0.0, 30.0, 90.0, 150.0, 220.0, 250.0])
def test_the_gain_is_capped_however_deep_the_veil(grain, floor):
    # The cap is the grain the layer is willing to show divided by the grain
    # it found, with a count under it for the step of the scale itself, which
    # a stretch magnifies as surely as it magnifies the sensor.
    estimate = _held(floor=(floor,) * 3, ceiling=(255.0,) * 3, grain=grain)
    stretch = decide(estimate)
    span = stretch.ceiling[0] - stretch.floor[0]
    gain = 255.0 / span if span > 0 else 1.0

    # Never less than one, since refusing to stretch at all is always allowed.
    assert gain <= max(1.0, VISIBLE / max(grain, QUIET)) + 1e-6


@pytest.mark.parametrize("span", [1.0, 4.0, 8.0, 15.0, 16.0, 17.0, 24.0, 40.0])
def test_a_span_no_wider_than_the_grain_is_read_as_no_picture_at_all(span):
    # A picture that occupies ``span`` counts cannot scatter further than
    # about a quarter of them, so the two are kept consistent.
    estimate = _held(
        floor=(120.0,) * 3, ceiling=(120.0 + span,) * 3, scatter=span / 4.0
    )
    stretch = decide(estimate)

    if span <= BARE * QUIET:
        assert stretch.changes_nothing
    else:
        assert not stretch.changes_nothing


def test_one_channels_grain_does_not_decide_the_night_curve_for_the_others():
    # The three floors of a night frame differ only by the sensor's own
    # grain and by how its filters pass infrared. Taking one of them would
    # let whichever channel happened to be noisiest set the curve for all.
    estimate = _held(
        floor=(100.0, 110.0, 120.0),
        ceiling=(200.0, 210.0, 220.0),
        light=INFRARED,
    )
    stretch = decide(estimate)
    short = 255.0 - 210.0

    assert stretch.floor[0] == pytest.approx(110.0 * stretch.strength)
    assert stretch.floor == pytest.approx((stretch.floor[0],) * 3)
    assert stretch.ceiling[0] == pytest.approx(255.0 - short * stretch.strength)
    assert stretch.ceiling == pytest.approx((stretch.ceiling[0],) * 3)


@pytest.mark.parametrize("level", [0, 255])
def test_what_has_already_stopped_at_an_end_is_counted_at_that_end(level):
    # ``crushed`` and ``blown`` are what no correction can bring back, and
    # one standing in for the other would say a crushed frame was a blown one.
    frame = _ramp()
    frame[:48] = level
    exposure = look(frame)

    if level == 0:
        assert exposure.crushed > 0.4
        assert exposure.blown < 0.2
    else:
        assert exposure.blown > 0.4
        assert exposure.crushed < 0.2


@pytest.mark.parametrize("rate", [9.0, 30.0])
def test_a_grain_reading_that_wavers_does_not_make_the_picture_pump(rate):
    # The grain estimate can only land on quarter counts, so a scene sitting
    # near the line where the strength starts coming off alternates between
    # two readings. Carried like the rest of the estimate, that is a wobble
    # of a few hundredths of strength; taken fresh each frame it is a visible
    # swing in brightness thirty times a second.
    # Fresh each frame, the two readings alone give 0.19 and 0.66.
    estimate = None
    strengths = []
    for i in range(int(rate * 12)):
        grain = 2.3 if i % 2 else 2.8
        estimate, stretch = follow(estimate, _measured(90.0, grain=grain), i / rate)
        strengths.append(stretch.strength)

    settled = strengths[-int(rate * 2) :]
    assert max(settled) - min(settled) < 0.05


@pytest.mark.parametrize("rate", [9.0, 30.0])
def test_a_scene_wavering_at_the_edge_of_readable_does_not_flicker(rate):
    # The share of the picture with nothing in it is carried like everything
    # else, for the same reason: a scene sitting near the line where the
    # grain stops being readable would otherwise be corrected on one frame
    # and handed back on the next, which is the picture blinking at a person
    # thirty times a second. Taken fresh, the 0.55 frames are all refused.
    estimate = None
    refused = []
    for i in range(int(rate * 12)):
        flat = 0.55 if i % 2 else 0.35
        estimate, stretch = follow(
            estimate, _measured(90.0, flat=flat), i / rate
        )
        refused.append(stretch.changes_nothing)

    assert not any(refused[-int(rate * 2) :])


@pytest.mark.parametrize("rate", [9.0, 30.0])
def test_a_scatter_reading_that_wavers_does_not_make_the_picture_flicker(rate):
    # The same for the contrast a scene has to give back: a figure crossing
    # the frame moves it, and the guard that weighs it must not switch the
    # correction on and off as they pass. Taken fresh, the thin frames fall
    # under the bar and the thick ones do not.
    estimate = None
    refused = []
    for i in range(int(rate * 12)):
        scatter = 60.0 if i % 2 else 110.0
        estimate, stretch = follow(
            estimate, _measured(9.0, scatter=scatter), i / rate
        )
        refused.append(stretch.changes_nothing)

    settled = refused[-int(rate * 2) :]
    assert all(settled) or not any(settled)


def test_an_exposure_says_everything_the_decision_needs():
    exposure = look(HEAVY_VEIL)

    assert isinstance(exposure, Exposure)
    assert exposure.light in (DAYLIGHT, INFRARED)
    assert 0.0 <= exposure.crushed <= 1.0
    assert 0.0 <= exposure.blown <= 1.0
    assert exposure.span >= 0.0
    assert exposure.grain >= 0.0


def test_a_stretch_says_in_words_why_it_decided_what_it_did():
    _, stretch = follow(None, look(HEAVY_VEIL), 0.0)

    assert isinstance(stretch, Stretch)
    assert stretch.why
    assert not stretch.changes_nothing
