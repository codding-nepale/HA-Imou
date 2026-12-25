"""Telling daylight from a night lit by an infrared illuminator.

Five frames of a corridor are the evidence for daylight, and every number
this file asserts about them was measured on them: the corridor under its own
timed light at the size the camera really sends, the same corridor at night
with nothing lit but the backlight of a door keypad, a corridor with dark
walls and a doorway blown out at the end of it, the same corridor under a
veil with somebody standing in it, and the same under a heavier veil still.

They were the owner's own frames, they are pictures of where he lives, and
they are not in a public repository. What is committed is five stand-ins
painted to carry the same measured properties; ``VD1_CORRIDOR_FRAMES``
points this at the real ones, and ``tests/vision/frames.py`` holds what each
set measures. Both have to pass.

The infrared side has no real frame behind it and cannot have one. This
peephole has no illuminator at all -- the blue in the corner of the night
frame is a keypad's backlight, not a sensor's -- so every frame it will ever
send is a colour frame. Every infrared frame here is therefore made: a real
scene's luma, which is all an illuminator leaves, under one tint, with noise
put on each channel separately because a Bayer sensor reads its channels
separately, and back out through an encoder like the camera's own at 4:2:0.
That is the weakest evidence in this file and it is called made wherever it
is used. What it stands in for is the other models of the range, which do
have illuminators; what it must never let through is a colour frame, because
the pulse refuses outright on infrared and would then never vote at this door.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.conditions import (
    DAYLIGHT,
    INFRARED,
    chroma,
    light_of,
    own_colour,
)
from tests.vision.frames import BENCH, MEASURED, NAMES, load

# The reference: a face is readable in this one. 2880 by 1620, the size the
# camera really sends.
LIT = load("lit-by-the-timed-light")
# The same door with the corridor light off: 24.5 counts of brightness out of
# 255, one blue keypad glowing in the corner.
NIGHT = load("night-blue-light")
DARK_WALLS = load("dark-walls-blown-end")
VEILED = load("veiled-with-figure")
HEAVY_VEIL = load("heavy-veil")
REAL = {name: load(name) for name in NAMES}

# A piece of the lit corridor that is painted wall and nothing else: a frame
# of a scene with no colour of its own, which is the hard case this measure
# cannot win -- see the test that names what it costs. The stand-in is
# painted so that this window of it is wall, for the same reason the owner's
# frame happened to be.
WALL = np.ascontiguousarray(LIT[400:900, 300:1000])

# Measured here: the five frames carry 0.047 to 0.132 of colour on the
# owner's bench and 0.054 to 0.129 on the stand-ins, while the thirty-odd
# made infrared frames below carry at most 0.013 on either, so a bar belongs
# between them. 0.025 is the middle of that gap in proportion, 1.9 times
# either way. Task 7 calibrates the bar the integration will use; this file
# only needs one inside the gap, and sweeps the rest of it.
BAR = 0.025
# The whole gap. No bar anywhere in it may change any verdict in this file.
BARS = (0.015, 0.02, 0.025, 0.03, 0.04)


# -- infrared, as near as it can be made without a camera that has any -------


def _jpeg(frame: np.ndarray, quality: int) -> np.ndarray:
    """Through an encoder like the camera's: 4:2:0 chroma, quantised, blocky.

    This matters more than anything else in the synthesis. A sensor's chroma
    noise is what an infrared frame could be mistaken for, and an encoder
    halves the resolution of the colour channels and then quantises them,
    which takes most of that noise away before any of this code sees it.
    """
    from PIL import Image

    held = io.BytesIO()
    Image.fromarray(frame[:, :, ::-1]).save(
        held, "JPEG", quality=quality, subsampling="4:2:0"
    )
    held.seek(0)
    return np.ascontiguousarray(
        np.asarray(Image.open(held).convert("RGB"))[:, :, ::-1]
    )


def _made_infrared(
    scene: np.ndarray = DARK_WALLS,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    noise: float = 0.0,
    quality: int | None = 85,
    level: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """A real scene as a sensor lit only by an illuminator would send it.

    The luma is all such a sensor has: one picture, put into three channels.
    ``tint`` is the cast the camera gives it -- many render infrared red --
    and is the same everywhere in the frame, which is the one assumption this
    whole measure rests on. ``noise`` is added to each channel on its own,
    which is what makes a grey frame carry colour at all.
    """
    grey = scene.astype(np.float32).mean(axis=2) * level
    made = grey[:, :, None] * np.asarray(tint, np.float32)
    if noise:
        grain = np.random.default_rng(seed).normal(0.0, noise, made.shape)
        made = made + grain
    made = np.clip(made, 0, 255).astype(np.uint8)
    return _jpeg(made, quality) if quality is not None else made


TINTS = {
    "none": (1.0, 1.0, 1.0),
    "faint red": (0.96, 0.98, 1.0),
    "red": (0.85, 0.92, 1.0),
    "deep red": (0.60, 0.80, 1.0),
    "blue": (1.0, 0.95, 0.88),
    "red over the top of the scale": (0.80, 0.90, 1.20),
}
# Noise and quality together: an uncompressed frame keeps all of its chroma
# noise, a hard-compressed one keeps the artefacts instead.
GRAINS = {
    "clean": (0.0, None),
    "quiet, barely compressed": (3.0, 90),
    "noisy, compressed": (6.0, 80),
    "very noisy": (12.0, 85),
    "very noisy, uncompressed": (12.0, None),
    "quiet, hard compressed": (3.0, 60),
}
MADE_INFRARED = {
    f"{tint_name}, {grain_name}": _made_infrared(
        tint=tint, noise=noise, quality=quality
    )
    for tint_name, tint in TINTS.items()
    for grain_name, (noise, quality) in GRAINS.items()
}


# -- scenes made up from nothing, where nothing real is needed ---------------


def _two_colours(height: int = 256, width: int = 256) -> np.ndarray:
    """A made-up scene with two different colours in big patches."""
    frame = np.empty((height, width, 3), np.uint8)
    frame[:, : width // 2] = (150, 120, 90)
    frame[:, width // 2 :] = (90, 110, 140)
    return frame


def _grey_with_noise(
    level: int = 90, grain: float = 2.0, seed: int = 0, side: int = 256
) -> np.ndarray:
    """Grey as a sensor gives it, with no encoder to take the colour out."""
    noise = np.random.default_rng(seed).normal(0.0, grain, (side, side, 3))
    return np.clip(level + noise, 0, 255).astype(np.uint8)


def _uniform(blue: int, green: int, red: int, side: int = 256) -> np.ndarray:
    return np.full((side, side, 3), (blue, green, red), np.uint8)


SCENE = _two_colours()
GREY_NIGHT = _grey_with_noise()


# -- the frames the owner's door really sends --------------------------------


@pytest.mark.parametrize("name", list(REAL))
@pytest.mark.parametrize("bar", BARS)
def test_every_frame_this_door_has_ever_sent_is_read_as_daylight(name, bar):
    # The whole defect, in one line: this camera has no illuminator, so a
    # verdict of infrared on any of its frames is wrong, and the pulse, which
    # refuses outright on infrared, would then never vote at this door.
    assert light_of([REAL[name]], bar=bar) == DAYLIGHT


@pytest.mark.parametrize("name", list(MADE_INFRARED))
@pytest.mark.parametrize("bar", BARS)
def test_no_made_infrared_frame_is_taken_for_daylight_at_any_bar(name, bar):
    assert light_of([MADE_INFRARED[name]], bar=bar) == INFRARED


def test_the_weakest_real_frame_carries_more_colour_than_any_made_night():
    # The gap the bar sits in, stated as a number: the weakest real frame
    # against the strongest made infrared one. Measured 0.047 against 0.013.
    weakest = min(own_colour(frame) for frame in REAL.values())
    strongest = max(own_colour(frame) for frame in MADE_INFRARED.values())

    assert strongest < 0.02 < weakest
    assert weakest > 3.0 * strongest


def test_the_average_colour_of_a_frame_runs_backwards_to_the_light():
    # Why the verdict is not read from chroma, and the whole of the first
    # defect: the lit corridor is pale walls and averages almost no colour,
    # 0.031 on the owner's frame, while the near-black night frame is all
    # blue cast and averages 0.111. Against any bar between them the two come
    # out the wrong way round, and the one a face can be read in is the one
    # called infrared.
    assert chroma(LIT) < chroma(NIGHT)
    assert chroma(LIT) < 0.04 < chroma(NIGHT)
    # Once the cast is divided out they are both what they are: daylight.
    assert own_colour(LIT) > BAR
    assert own_colour(NIGHT) > BAR


@pytest.mark.parametrize("name", NAMES)
def test_what_each_frame_on_the_bench_measures(name):
    # Measured, not chosen, and measured on whichever set of frames is on the
    # bench: ``frames.py`` keeps one record per set. If one of these moves,
    # the bar below moves too.
    assert own_colour(REAL[name]) == pytest.approx(
        MEASURED[name]["own_colour"], abs=0.002
    )


def test_the_blown_doorway_does_not_decide_the_colour_of_the_frame():
    # A sixth of the heaviest veiled frame is stopped at the top of the scale,
    # where channels are equal because they are clipped, not because the
    # scene is grey. Those pixels are left out, and the frame still answers.
    assert float((HEAVY_VEIL >= 254).mean()) > 0.1
    assert own_colour(HEAVY_VEIL) > BAR


def test_a_frame_reads_the_same_whatever_size_it_arrives_at():
    # The camera sends 2880 by 1620 and other parts of vision hand on
    # something smaller. The frame is averaged into about a thousand tiles
    # whatever its size, so the answer must not depend on the size.
    smaller = np.ascontiguousarray(LIT[::4, ::4])

    assert own_colour(smaller) == pytest.approx(own_colour(LIT), abs=0.004)


# -- what a cast is, and that it divides out ---------------------------------


@pytest.mark.parametrize("tint", list(TINTS.values()), ids=list(TINTS))
def test_a_cast_that_is_the_same_everywhere_divides_out_of_a_real_scene(tint):
    # An illuminator leaves one picture in three channels, and the camera may
    # put any cast on it. Scaling each channel to a common level takes any
    # such cast away whatever its strength, which is the whole method. What
    # survives is a thousandth: the rounding of a tinted channel into whole
    # counts, which no scaling can undo. The bar is twenty times that.
    made = _made_infrared(tint=tint, noise=0.0, quality=None)

    assert own_colour(made) < 0.002


@pytest.mark.parametrize("strength", [0.0, 0.1, 0.3, 0.6, 1.0, 2.0, 4.0])
def test_a_cast_cannot_be_made_strong_enough_to_pass_for_colour(strength):
    tint = (1.0, 1.0 / (1.0 + strength), 1.0 / (1.0 + 2.0 * strength))
    made = _made_infrared(tint=tint, noise=3.0, quality=85)

    assert light_of([made] * 3, bar=BAR) == INFRARED


@pytest.mark.parametrize("strength", [0.1, 0.3, 0.6, 1.0, 2.0])
def test_that_same_cast_over_a_real_scene_leaves_its_own_colour(strength):
    # The twin of the test above, and the reason the method is not simply
    # "call everything grey": a cast laid over a frame that does have colour
    # divides out and leaves the colour behind.
    cast = np.asarray(
        (1.0, 1.0 / (1.0 + strength), 1.0 / (1.0 + 2.0 * strength)), np.float32
    )
    over = DARK_WALLS.astype(np.float32) * cast
    tinted = np.clip(over, 0, 255).astype(np.uint8)

    assert light_of([_jpeg(tinted, 85)] * 3, bar=BAR) == DAYLIGHT


@pytest.mark.parametrize("level", [0.2, 0.35, 0.5, 0.75, 1.0])
def test_an_illuminator_is_infrared_however_far_it_reaches(level):
    # An illuminator lights the doorstep well or badly and the frame comes
    # back brighter or darker for it. Neither makes it colour.
    made = _made_infrared(
        tint=(0.9, 0.95, 1.0), noise=3.0, quality=85, level=level
    )

    assert light_of([made] * 3, bar=BAR) == INFRARED


@pytest.mark.parametrize("grain", [0.0, 1.0, 2.0, 4.0, 8.0, 16.0])
@pytest.mark.parametrize("side", [64, 128, 256, 480])
def test_the_grain_of_a_night_sensor_is_not_colour_however_coarse(grain, side):
    # Swept over two parameters, because both matter and the first draft of
    # this measure failed the second. The noise of a sensor is the one thing
    # that can put colour into a grey frame, and it is averaged away over a
    # tile -- so how big a tile is, which is to say how large the frame is,
    # decides how much of it survives. On small frames the tiles were four
    # pixels and sixteen counts of grain read as colour; a tile now averages
    # at least 256 pixels whatever the frame.
    run = [_grey_with_noise(grain=grain, seed=n, side=side) for n in range(5)]

    assert light_of(run, bar=BAR) == INFRARED


@pytest.mark.parametrize("quality", [95, 85, 75, 60, 40])
def test_what_an_encoder_leaves_of_a_grey_frame_is_still_not_colour(quality):
    made = _made_infrared(tint=(0.85, 0.92, 1.0), noise=6.0, quality=quality)

    assert light_of([made] * 3, bar=BAR) == INFRARED


def test_a_frame_of_one_colour_through_and_through_is_read_as_a_cast():
    # Said plainly because it is a limit, not an accident: a frame that is one
    # colour everywhere cannot be told from a camera casting that colour over
    # a grey scene, and the answer on an undecidable frame is the one that
    # stops the pulse. Real scenes are never one flat colour.
    assert own_colour(_uniform(40, 40, 200)) < 1e-6
    assert light_of([_uniform(40, 40, 200)] * 3, bar=BAR) == INFRARED


def test_two_colours_in_the_same_frame_are_a_scene_and_not_a_cast():
    assert own_colour(SCENE) > BAR
    assert light_of([SCENE] * 3, bar=BAR) == DAYLIGHT


# -- what the measure cannot do, measured rather than hoped ------------------


def test_a_wall_with_no_colour_of_its_own_is_called_infrared():
    # A crop of the corridor that is painted wall and nothing else. It
    # measures 0.022 on both benches, under the bar, so a scene that is
    # genuinely without colour -- a grey wall filling the frame, fog, snow --
    # is read as
    # infrared and the pulse abstains. That is the safe direction and it is
    # paid for in availability: at this door it would cost any run where the
    # camera sees nothing but wall. It still stands well clear of made
    # infrared, which is the ordering that matters.
    assert own_colour(WALL) < BAR
    assert light_of([WALL] * 3, bar=BAR) == INFRARED
    assert own_colour(WALL) > 1.5 * max(
        own_colour(frame) for frame in MADE_INFRARED.values()
    )


@pytest.mark.parametrize(
    ("drift", "verdict"),
    [
        (0.025, INFRARED),
        (0.05, INFRARED),
        (BENCH["drift_holds"], INFRARED),
        (BENCH["drift_breaks"], DAYLIGHT),
        (2.0 * BENCH["drift_breaks"], DAYLIGHT),
    ],
)
def test_a_cast_that_drifts_across_the_frame_divides_out_only_so_far(
    drift, verdict
):
    # The limit of the method, pinned where it really falls rather than left
    # to be found later, and measured on whichever frames are on the bench
    # rather than remembered off one set of them. One cast for the whole
    # frame divides out exactly; a cast that drifts -- a lens whose shading
    # correction does not match between channels, an illuminator hotter in
    # the middle -- does not. The crossing sits at a tenth on the owner's own
    # frames and a ninth on the stand-ins, measured from the middle of the
    # frame to its corners: past it an infrared frame reads as daylight and
    # the pulse would run on it. Nothing in this
    # module can see that happen, and no camera to hand has an illuminator to
    # find out how much drift a real one has. Fitting a smooth field instead
    # of one cast was measured and pushed the crossing out to about a half,
    # but it cost a quarter of the margin on the owner's real frames and left
    # another hole just as wide, so it is not here.
    scene = DARK_WALLS.astype(np.float32).mean(axis=2)
    height, width = scene.shape
    down = np.linspace(-1.0, 1.0, height)[:, None]
    across = np.linspace(-1.0, 1.0, width)[None, :]
    away = np.sqrt(down * down + across * across) / np.sqrt(2.0)
    drifting = 1.0 + drift * away
    made = np.stack([scene / drifting, scene, scene * drifting], axis=2)
    made = _jpeg(np.clip(made, 0, 255).astype(np.uint8), 85)

    assert light_of([made] * 3, bar=BAR) == verdict


# -- whether the measure can see at all --------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2, 4, 6])
def test_a_frame_too_dark_to_divide_by_answers_nothing_at_all(level):
    # Under about eight counts out of 255 a channel's level is grain and
    # rounding, and dividing one channel by another there invents colour out
    # of both. The measure says it has nothing, which is the infrared side,
    # the side that stops the pulse.
    dark = np.clip(
        np.full((256, 256, 3), float(level))
        + np.random.default_rng(1).normal(0.0, 1.5, (256, 256, 3)),
        0,
        255,
    ).astype(np.uint8)

    assert own_colour(dark) == 0.0
    assert light_of([dark] * 3, bar=BAR) == INFRARED


@pytest.mark.parametrize("level", [0.03, 0.06, 0.12, 0.25, 0.5])
def test_a_colour_scene_dimmed_past_that_floor_is_refused_not_guessed(level):
    # The twin, and the cost, stated: dimming the owner's night frame takes
    # its dimmest channel under the floor -- at half brightness already --
    # and the verdict turns to infrared although the scene does have colour
    # in it. Refusing is the safe direction; reading colour out of a channel
    # that is within a few counts of black is not.
    dimmed = _jpeg(
        np.clip(NIGHT.astype(np.float32) * level, 0, 255).astype(np.uint8), 85
    )

    assert light_of([dimmed] * 3, bar=BAR) == INFRARED


def test_the_darkest_frame_the_owner_has_is_still_answered():
    # The floor must not swallow a real frame, and this is the whole margin
    # it has: the frame averages 24.5 counts out of 255 and its dimmest
    # channel stands at 10.6, against a floor of 8.
    assert NIGHT.mean() < 30.0
    assert own_colour(NIGHT) > BAR


def test_a_cast_deep_enough_to_put_a_channel_out_is_refused_not_balanced():
    # The mistake this guard replaces. Dividing by a floor instead of
    # refusing leaves a deep cast half-corrected, and what is left of it
    # reads as scene colour: this frame, a grey corridor under a red night
    # cast, measured 0.163 that way -- six times the bar, and infrared called
    # daylight, which is the one thing that must not happen.
    grey = DARK_WALLS.astype(np.float32).mean(axis=2)
    cast = np.asarray((0.05, 0.5, 1.0), np.float32)
    made = np.clip(
        grey[:, :, None] * cast
        + np.random.default_rng(2).normal(0.0, 3.0, (*grey.shape, 3)),
        0,
        255,
    ).astype(np.uint8)
    made = _jpeg(made, 85)
    assert made.reshape(-1, 3).mean(axis=0).min() < 8.0

    assert own_colour(made) == 0.0
    assert light_of([made] * 3, bar=BAR) == INFRARED


def test_a_frame_blown_white_everywhere_answers_nothing():
    blown = np.full((256, 256, 3), 255, np.uint8)

    assert own_colour(blown) == 0.0
    assert light_of([blown], bar=BAR) == INFRARED


def test_a_frame_with_only_a_corner_left_unblown_answers_nothing():
    # What is left is too little of the picture to tell a cast from a scene:
    # the few readable tiles set the common level themselves, so whatever
    # colour they have divides out of them and any answer is their own echo.
    frame = np.full((256, 256, 3), 255, np.uint8)
    frame[:32, :32] = (40, 90, 160)

    assert own_colour(frame) == 0.0


def test_a_tenth_of_a_real_frame_left_unblown_is_not_enough_to_answer_from():
    # The share is asked of the frame, not only of the tile count: a tenth of
    # the owner's corridor is 102 readable tiles, plenty to take a percentile
    # of, and still a tenth of a picture. Without the share it reads 0.018,
    # a number about one band of wall and about nothing else.
    frame = np.full_like(DARK_WALLS, 255)
    tenth = DARK_WALLS.shape[0] // 10
    frame[:tenth] = DARK_WALLS[:tenth]

    assert own_colour(frame) == 0.0


def test_a_small_frame_wants_whole_tiles_and_not_a_handful():
    # The other half of the same guard, for frames too small for a share to
    # mean anything: four tiles out of sixteen is an eighth of the frame
    # twice over and still four numbers, which no percentile can be read
    # from. Four coloured tiles in a blown frame answer nothing.
    frame = np.full((64, 64, 3), 255, np.uint8)
    frame[:16, :16] = (150, 120, 90)
    frame[:16, 16:32] = (90, 110, 140)
    frame[16:32, :16] = (90, 110, 140)
    frame[16:32, 16:32] = (150, 120, 90)

    assert own_colour(frame) == 0.0


def test_a_frame_half_blown_still_answers_from_the_half_that_is_left():
    frame = np.full((256, 256, 3), 255, np.uint8)
    frame[:, :128] = _two_colours(256, 128)

    assert own_colour(frame) > BAR


def test_a_run_whose_frames_cannot_be_read_is_infrared_not_daylight():
    black = np.zeros((256, 256, 3), np.uint8)

    assert light_of([black] * 3, bar=BAR) == INFRARED


# -- how a run of frames is judged -------------------------------------------


@pytest.mark.parametrize("at", [0, 2, 4])
def test_the_light_is_judged_over_the_whole_run_and_not_one_frame(at):
    frames = [GREY_NIGHT] * 4
    frames.insert(at, SCENE)
    # The one colourful frame is enough to carry a mean over the bar.
    assert np.mean([own_colour(frame) for frame in frames]) > BAR

    assert light_of(frames, bar=BAR) == INFRARED


def test_a_few_grey_frames_do_not_turn_a_day_into_night():
    # The mirror of the case above, without which the smallest value, or a
    # low quantile, would pass for the median. The grey frames sit second and
    # in the middle, where one frame picked by position would be taken.
    frames = [SCENE, GREY_NIGHT, GREY_NIGHT, SCENE, SCENE]

    assert light_of(frames, bar=BAR) == DAYLIGHT


def test_frames_stacked_in_one_array_are_judged_like_a_list_of_them():
    assert light_of(np.stack([SCENE] * 3), bar=BAR) == DAYLIGHT


def test_a_run_no_more_coloured_than_the_bar_is_infrared():
    bar = own_colour(SCENE)

    assert light_of([SCENE] * 3, bar=bar) == INFRARED


def test_no_frames_at_all_are_refused_not_called_infrared():
    with pytest.raises(ValueError, match="no frames"):
        light_of([], bar=BAR)


@pytest.mark.parametrize(
    "measure", [chroma, own_colour], ids=["chroma", "own_colour"]
)
@pytest.mark.parametrize(
    "frame",
    [np.zeros((6, 8), np.uint8), np.zeros((6, 8, 3), np.float32)],
    ids=["one channel", "not uint8"],
)
def test_what_is_not_a_frame_is_refused(measure, frame):
    with pytest.raises(ValueError, match="frame"):
        measure(frame)


@pytest.mark.parametrize(
    "strip",
    [LIT[:, :1], LIT[:1], LIT[:10], LIT[:, :8]],
    ids=["one column", "one row", "ten rows", "eight columns"],
)
def test_a_frame_narrower_than_one_tile_is_still_read(strip):
    # A tile is sixteen pixels across, and a frame thinner than that would
    # otherwise be cut into no tiles at all and refused for being unreadable
    # -- a guard going off where nothing is wrong. The tile is shrunk to fit
    # the frame instead, and these strips of the owner's corridor answer.
    assert own_colour(np.ascontiguousarray(strip)) > 0.0


# -- the average colour, which stays for whoever wants that question ---------


def test_a_grey_frame_has_no_chroma():
    assert chroma(_uniform(90, 90, 90)) == 0.0


def test_a_coloured_frame_has_some():
    assert chroma(_uniform(40, 40, 200)) > 0.1


def test_a_pure_primary_is_as_far_apart_as_channels_can_be():
    assert chroma(_uniform(0, 0, 255)) == pytest.approx(1.0)


def test_the_noise_of_a_dark_night_is_not_more_colourful_than_a_dull_day():
    # Measured against the frame's own brightness, two counts of noise in the
    # dark outweighed a real but faint colour in daylight, and then no bar
    # could tell the two apart.
    assert chroma(_grey_with_noise(level=10)) < chroma(_uniform(105, 110, 118))


def test_colours_that_would_average_to_grey_are_still_colour():
    frame = _uniform(40, 40, 200)
    frame[:, 32:] = (200, 200, 40)

    assert chroma(frame) > 0.1
