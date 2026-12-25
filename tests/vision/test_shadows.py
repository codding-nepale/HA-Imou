"""Lifting the shadows a single curve cannot reach.

The evidence is the same four corridor frames ``test_exposure`` uses, and
every number asserted about them was measured on them. They were the owner's
own and are not in a public repository; what is committed is stand-ins, and
``tests/vision/frames.py`` keeps what each set measures.

The made-up frames are made up on purpose and say what they stand for: what
this layer exists for is a scene lit unevenly -- a doorway burning white at
the end of a corridor whose walls are in shadow -- and the three lit frames
are only moderately that, so the case it was built for is swept rather than
assumed.

The question this file answers first is whether it is worth doing at all.
The layer before it already takes the veil off and puts the brightness back,
so what is asked here is what a *local* lift adds over that, on the three
things it must not spend: the contrast in the shadows, the pixels at the top
of the scale, and the grain.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.conditions import DAYLIGHT, chroma
from custom_components.imou_vd1_local.vision.exposure import (
    BLANK,
    QUIET,
    VISIBLE,
    Exposure,
    correct,
    follow,
    look,
)
from custom_components.imou_vd1_local.vision.shadows import (
    COARSE,
    EDGE,
    GRANULAR,
    REACH,
    Lift,
    lighten,
    weigh,
)
from tests.vision import frames

DARK_WALLS = frames.load("dark-walls-blown-end")
VEILED = frames.load("veiled-with-figure")
HEAVY_VEIL = frames.load("heavy-veil")
NIGHT = frames.load("night-blue-light")
LIT = {name: frames.load(name) for name in frames.STILLS}
MEASURED = frames.MEASURED


# -- what a picture is scored on --------------------------------------------


def _grey(frame: np.ndarray) -> np.ndarray:
    return frame.astype(np.float64).mean(axis=2)


def _shadows(frame: np.ndarray) -> np.ndarray:
    """The darkest third of a picture, which is what this layer is for."""
    grey = _grey(frame)
    return grey <= np.percentile(grey, 33)


def _level(frame: np.ndarray, where: np.ndarray) -> float:
    return float(_grey(frame)[where].mean())


def _spread(frame: np.ndarray, where: np.ndarray) -> float:
    return float(_grey(frame)[where].std())


def _texture(frame: np.ndarray, where: np.ndarray) -> float:
    """Neighbour difference over the level it sits at, inside ``where``.

    What a person reads as contrast is the ratio and not the counts: the same
    two counts of difference are plain on a dark wall and invisible on a
    bright one. This is the number the choice between multiplying the picture
    by the lift and adding the lift to it was settled on.
    """
    grey = _grey(frame)
    down = np.abs(np.diff(grey, axis=0))
    across = np.abs(np.diff(grey, axis=1))
    both_down = where[:-1] & where[1:]
    both_across = where[:, :-1] & where[:, 1:]
    level_down = (grey[:-1] + grey[1:]) / 2
    level_across = (grey[:, :-1] + grey[:, 1:]) / 2
    total = (
        (down[both_down] / np.maximum(level_down[both_down], 1)).sum()
        + (across[both_across] / np.maximum(level_across[both_across], 1)).sum()
    )
    return float(total / (both_down.sum() + both_across.sum()))


def _off_the_top(frame: np.ndarray) -> float:
    return float((frame == 255).mean())


def _grain(frame: np.ndarray) -> float:
    """The sensor's noise in counts, over every pixel, as ``exposure`` reads it."""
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


# -- frames to try it on ----------------------------------------------------


def _corrected(frame: np.ndarray) -> tuple[np.ndarray, Exposure, Exposure]:
    """What this layer is handed, with the readings either side of the stretch."""
    sent = look(frame)
    _, stretch = follow(None, sent, 0.0)
    held = correct(frame, stretch)
    return held, sent, look(held)


def _two_sided(
    shade: float, lit: float, veil: float = 60.0, seed: int = 0
) -> np.ndarray:
    """Half a scene in shadow and half of it lit, with one texture over both.

    What the owner asked about: a hard transition with a big bright patch on
    one side of it. The texture is the same on both halves on purpose, so
    that whatever is read in the shadow can be compared with what was put
    there.
    """
    down, across = np.mgrid[0:256, 0:384]
    grain = np.random.default_rng(seed).normal(0, 1.0, (256, 384, 3))
    texture = 0.10 * (
        np.sin(across / 4.0) + np.sin(down / 6.0) + np.sin((across + down) / 9.0)
    )
    level = np.where(across < 192, shade, lit).astype(np.float64)
    scene = level * (1.0 + texture)
    scene = scene * (1.0 - veil / 255.0) + veil
    return np.clip(np.repeat(scene[:, :, None], 3, axis=2) + grain, 0, 255).astype(
        np.uint8
    )


def _measured(
    bright: float = 150.0,
    grain: float = 1.0,
    flat: float = 0.15,
) -> Exposure:
    """A measurement built by hand, for the decisions that need no frame."""
    return Exposure(
        floor=(10.0,) * 3,
        ceiling=(250.0,) * 3,
        crushed=0.0,
        blown=0.0,
        span=240.0,
        bright=(bright,) * 3,
        scatter=(50.0,) * 3,
        grain=grain,
        flat=flat,
        light=DAYLIGHT,
    )


# ===========================================================================
# Whether it is worth doing at all
# ===========================================================================


@pytest.mark.parametrize("name", list(LIT))
def test_the_shadows_of_the_frames_on_the_bench_come_up(name):
    # Measured. The first number is the darkest third as the camera sent it,
    # the second after the veil came off, the third after this layer -- and
    # the order of the three is what this layer exists for: the stretch
    # alone leaves the shadows below where they started.
    frame = LIT[name]
    reading = MEASURED[name]
    stretched, sent, held = _corrected(frame)
    lifted = lighten(stretched, weigh(sent, held))
    where = _shadows(frame)

    assert _level(frame, where) == pytest.approx(reading["dark_third"], abs=0.5)
    assert _level(stretched, where) == pytest.approx(
        reading["dark_third_stretched"], abs=0.5
    )
    assert _level(lifted, where) == pytest.approx(
        reading["dark_third_lifted"], abs=0.5
    )
    assert reading["dark_third_stretched"] < reading["dark_third_lifted"]


@pytest.mark.parametrize("name", list(LIT))
def test_it_beats_the_single_curve_on_contrast_in_the_shadows(name):
    # The bar this layer had to clear to be worth shipping. On the owner's
    # own frames it was a small win -- 14.5 to 16.0, 22.7 to 24.1, 33.2 to
    # 33.3 -- because those three are only moderately uneven. The case it was
    # built for is the test below.
    frame = LIT[name]
    stretched, sent, held = _corrected(frame)
    lifted = lighten(stretched, weigh(sent, held))
    where = _shadows(frame)

    assert _spread(lifted, where) >= _spread(stretched, where)


@pytest.mark.parametrize(
    ("lit", "at_least"),
    # Measured against a shadowed half at 40 counts: a lit half at 130 brings
    # the shadows up by 9%, at 180 by 51%, at 240 by 50% and at 255 by 33%.
    # It is not a straight line, and it is not meant to be -- past about 200
    # the stretch before this one is already working hard and the grain it
    # leaves takes some of the cap away again.
    [(130, 1.05), (180, 1.4), (240, 1.4), (255, 1.25)],
)
def test_the_more_unevenly_a_scene_is_lit_the_more_this_layer_adds(lit, at_least):
    # Swept, because one point would say nothing about where this earns its
    # cost.
    frame = _two_sided(40.0, float(lit))
    stretched, sent, held = _corrected(frame)
    lifted = lighten(stretched, weigh(sent, held))
    where = _shadows(frame)

    assert _level(lifted, where) > at_least * _level(stretched, where)
    assert _spread(lifted, where) > _spread(stretched, where)


def _evenly_lit(veil: float = 0.0, seed: int = 0) -> np.ndarray:
    """A scene lit the same all over, using most of the scale as it stands."""
    down, across = np.mgrid[0:256, 0:384]
    scene = (
        20.0
        + 215.0 * (across / 384)
        + 12.0 * np.sin(across / 5.0)
        + 8.0 * np.sin(down / 7.0)
    )
    scene = np.clip(scene, 0, 255) * (1.0 - veil / 255.0) + veil
    grain = np.random.default_rng(seed).normal(0, 1.0, (256, 384, 3))
    return np.clip(np.repeat(scene[:, :, None], 3, axis=2) + grain, 0, 255).astype(
        np.uint8
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_an_evenly_lit_scene_is_handed_straight_back(seed):
    # The mirror of it, and the whole of why there is no strength to set: the
    # power is whatever brings the picture to the brightness the camera sent,
    # and on an even scene the curve before this one has already got there.
    #
    # The plan is checked to be a willing one first. An earlier version of
    # this test used a scene so dim that the stretch before it spent the
    # whole grain allowance, so every case was refused on the grain and the
    # test passed without ever reaching the thing it is named for.
    frame = _evenly_lit(seed=seed)
    stretched, sent, held = _corrected(frame)
    plan = weigh(sent, held)

    assert not plan.changes_nothing
    assert lighten(stretched, plan) is stretched


@pytest.mark.parametrize("name", list(LIT))
def test_what_a_person_reads_as_contrast_comes_out_where_it_went_in(name):
    # The difference between neighbouring pixels over the level they sit at.
    # Multiplying the picture by the lift holds it: 0.0676 to 0.0694, 0.0502
    # to 0.0502, 0.0848 to 0.0847. Adding the lift instead -- the obvious
    # reading of putting the texture back untouched -- halves it, to 0.0372,
    # 0.0332 and 0.0637, because a fixed number of counts on a brighter
    # background is less to see and not more.
    frame = LIT[name]
    stretched, sent, held = _corrected(frame)
    lifted = lighten(stretched, weigh(sent, held))
    where = _shadows(frame)

    assert _texture(lifted, where) == pytest.approx(
        _texture(stretched, where), rel=0.05
    )


# ===========================================================================
# What it must not spend
# ===========================================================================


@pytest.mark.parametrize("name", list(LIT))
def test_not_one_pixel_joins_the_top_of_the_scale(name):
    # The doorway is already 13% and 15% of two of these frames and nothing
    # here brings any of it back. What it must not do is take any more: every
    # pixel is held to the room it has left, so this is arithmetic and not a
    # hope, and it holds at every power.
    frame = LIT[name]
    stretched, sent, held = _corrected(frame)
    lifted = lighten(stretched, weigh(sent, held))

    assert _off_the_top(lifted) == _off_the_top(stretched)


@pytest.mark.parametrize("lit", [130, 180, 240, 255])
def test_nothing_joins_the_top_of_the_scale_on_a_hard_transition_either(lit):
    frame = _two_sided(40.0, float(lit))
    stretched, sent, held = _corrected(frame)
    lifted = lighten(stretched, weigh(sent, held))

    assert _off_the_top(lifted) == _off_the_top(stretched)


@pytest.mark.parametrize("lit", [130, 180, 240, 255])
@pytest.mark.parametrize("noise", [0.0, 1.0, 2.0])
def test_the_grain_left_behind_stays_under_what_the_layer_promises(lit, noise):
    # The owner's stated fear, and the reason the lift is capped by the grain
    # that was found. Swept over how uneven the scene is and over what the
    # sensor put there: the worst point of the sweep leaves 2.97 counts
    # against the three this project allows, which is the cap biting exactly
    # where it was meant to.
    scene = _two_sided(40.0, float(lit))
    frame = np.clip(
        scene.astype(float)
        + np.random.default_rng(5).normal(0, noise, scene.shape),
        0,
        255,
    ).astype(np.uint8)
    stretched, sent, held = _corrected(frame)
    lifted = lighten(stretched, weigh(sent, held))

    # Where the stretch before this one has already spent the whole
    # allowance, this layer declines and leaves the grain exactly where it
    # found it -- which is why what is asked is that it not be raised past
    # the ceiling, not that the ceiling be met from wherever it started.
    assert _grain(lifted) <= max(_grain(stretched), VISIBLE) + 0.25


@pytest.mark.parametrize("name", list(LIT))
def test_it_never_leaves_the_picture_brighter_than_the_camera_sent_it(name):
    # There is no strength to turn up. The lift stops at the brightness the
    # frame arrived with, so this layer puts back what the veil's removal
    # took and does not go on to brighten a room on its own account.
    frame = LIT[name]
    stretched, sent, held = _corrected(frame)
    lifted = lighten(stretched, weigh(sent, held))

    assert _grey(lifted).mean() <= _grey(frame).mean() + 1.0
    assert _grey(lifted).mean() > _grey(stretched).mean()


@pytest.mark.parametrize("name", list(LIT))
def test_it_invents_no_colour(name):
    # Every channel of a pixel is multiplied by the same number, so the
    # ratios between them -- which is the whole of its colour -- come through
    # untouched except where a channel runs out of room at the top.
    frame = LIT[name]
    stretched, sent, held = _corrected(frame)
    lifted = lighten(stretched, weigh(sent, held))

    assert chroma(lifted) == pytest.approx(chroma(stretched), rel=0.15)


@pytest.mark.parametrize("level", [40, 120, 200])
def test_a_grey_picture_comes_back_grey(level):
    # The strongest form of it: pixels equal across the channels before are
    # equal after, whatever the lift did to them.
    down, across = np.mgrid[0:128, 0:192]
    one = np.clip(level + 40 * np.sin(across / 11.0) + 20 * np.sin(down / 7.0), 0, 255)
    grey = np.repeat(one.astype(np.uint8)[:, :, None], 3, axis=2)
    stretched, sent, held = _corrected(grey)
    lifted = lighten(stretched, weigh(sent, held))

    assert np.array_equal(lifted[:, :, 0], lifted[:, :, 1])
    assert np.array_equal(lifted[:, :, 1], lifted[:, :, 2])


def test_it_puts_no_halo_round_a_hard_edge():
    # The failure that killed the first attempt at this, tile by tile. The
    # base follows a real step instead of smoothing over it, so the lift
    # either side of a black-to-white edge is flat: measured at 3 counts of
    # variation across the dark side at this radius, under the least this
    # project calls visible, and none at a quarter of it.
    edge = np.zeros((256, 256, 3), np.uint8)
    edge[:, :128] = 40
    edge[:, 128:] = 230
    stretched, sent, held = _corrected(edge)
    lifted = lighten(stretched, weigh(sent, held))
    profile = _grey(lifted).mean(axis=0)
    dark_side = profile[:118]

    assert dark_side.max() - dark_side.min() <= VISIBLE


# ===========================================================================
# When it declines, and in what words
# ===========================================================================


def test_a_frame_whose_grain_could_not_be_read_is_refused_with_words():
    # The same guard the stretch keeps, for the same reason: the cap on the
    # lift is reckoned from the grain, so a grain that could not be read is a
    # cap that was never set.
    plan = weigh(look(NIGHT), look(NIGHT))

    assert plan.changes_nothing
    assert "could not be read" in plan.why
    assert look(NIGHT).flat > BLANK


@pytest.mark.parametrize("flat", [0.0, 0.3, 0.49, 0.51, 0.8, 1.0])
def test_where_the_grain_stops_being_readable_is_swept(flat):
    plan = weigh(_measured(), _measured(flat=flat))

    assert plan.changes_nothing == (flat > BLANK)


@pytest.mark.parametrize("grain", [0.5, 1.0, 2.0, 2.7, 2.8, 3.0, 4.0, 8.0])
def test_a_scene_already_as_grainy_as_the_layer_allows_is_refused(grain):
    plan = weigh(_measured(), _measured(grain=grain))

    if grain + GRANULAR >= VISIBLE:
        assert plan.changes_nothing
        assert "already as much as" in plan.why
    else:
        assert not plan.changes_nothing
        # Reckoned against the reading plus one step of its own resolution,
        # which is the largest the grain can really be.
        assert plan.most == pytest.approx(
            VISIBLE / max(grain + GRANULAR, QUIET)
        )


@pytest.mark.parametrize(
    "where", ["bright", "grain", "flat"]
)
@pytest.mark.parametrize(
    "broken", [float("nan"), float("inf"), -float("inf")], ids=["nan", "inf", "-inf"]
)
def test_a_reading_that_is_not_a_number_is_turned_away(where, broken):
    # Every comparison in the weighing answers no to a number that is not
    # one, so one of those would pass all of them and come out as a scale of
    # nothing -- which the cast back to whole counts turns into whatever the
    # machine felt like. Found by handing the module nonsense on purpose.
    sent = _measured(bright=broken if where == "bright" else 150.0)
    held = _measured(
        grain=broken if where == "grain" else 1.0,
        flat=broken if where == "flat" else 0.15,
    )
    plan = weigh(sent, held)
    frame = np.random.default_rng(0).integers(20, 200, (64, 96, 3), dtype=np.uint8)

    assert plan.changes_nothing
    with np.errstate(all="raise"):
        assert lighten(frame, plan) is frame


@pytest.mark.parametrize("bright", [0.0, 255.0])
def test_a_picture_with_no_brightness_of_its_own_is_refused(bright):
    plan = weigh(_measured(bright=bright), _measured())

    assert plan.changes_nothing
    assert "brightness" in plan.why


@pytest.mark.parametrize("level", [0, 128, 255])
def test_a_frame_of_one_flat_colour_is_handed_straight_back(level):
    flat = np.full((64, 64, 3), level, np.uint8)
    stretched, sent, held = _corrected(flat)

    assert lighten(stretched, weigh(sent, held)) is stretched


def test_a_plan_that_lifts_nothing_hands_the_frame_back_without_copying_it():
    frame = VEILED
    plan = weigh(look(NIGHT), look(NIGHT))

    assert plan.changes_nothing
    assert lighten(frame, plan) is frame


def test_a_plan_cannot_be_edited_once_it_is_made():
    plan = weigh(look(HEAVY_VEIL), look(correct(HEAVY_VEIL, follow(None, look(HEAVY_VEIL), 0.0)[1])))

    with pytest.raises(Exception):
        plan.most = 99.0


def test_a_plan_says_in_words_what_it_decided():
    plan = weigh(look(HEAVY_VEIL), look(correct(HEAVY_VEIL, follow(None, look(HEAVY_VEIL), 0.0)[1])))

    assert not plan.changes_nothing
    assert plan.why
    assert "\n" not in plan.why


# ===========================================================================
# What it is, as a piece of code
# ===========================================================================


@pytest.mark.parametrize(
    "frame",
    [np.zeros((6, 8), np.uint8), np.zeros((6, 8, 3), np.float32)],
    ids=["one channel", "not uint8"],
)
def test_what_is_not_a_frame_is_refused(frame):
    with pytest.raises(ValueError, match="frame"):
        lighten(frame, weigh(_measured(), _measured()))


@pytest.mark.parametrize(
    "shape", [(1, 1, 3), (2, 2, 3), (3, 3, 3), (1, 40, 3), (40, 1, 3)], ids=str
)
def test_a_frame_too_small_to_smooth_is_handled_without_raising(shape):
    frame = np.random.default_rng(0).integers(10, 200, shape, dtype=np.uint8)
    stretched, sent, held = _corrected(frame)

    with np.errstate(all="raise"):
        lifted = lighten(stretched, weigh(sent, held))

    assert lifted.shape == frame.shape
    assert lifted.dtype == np.uint8


@pytest.mark.parametrize("name", list(LIT))
def test_the_lift_can_be_written_into_an_array_the_caller_already_has(name):
    # Fourteen megabytes at the device's own size, and this layer already
    # holds three times a frame while it works.
    frame = LIT[name].copy()
    stretched, sent, held = _corrected(frame)
    stretched = stretched.copy()
    plan = weigh(sent, held)
    wanted = lighten(stretched, plan)
    same = lighten(stretched, plan, out=stretched)

    assert same is stretched
    assert np.array_equal(stretched, wanted)


def test_a_lift_that_does_nothing_still_fills_an_array_the_caller_asked_for():
    frame = VEILED
    out = np.zeros_like(frame)
    plan = weigh(look(NIGHT), look(NIGHT))

    assert lighten(frame, plan, out=out) is out
    assert np.array_equal(out, frame)


@pytest.mark.parametrize("enlarged", [2, 3, 4])
def test_the_same_scene_at_different_sizes_is_lifted_the_same_way(enlarged):
    # The base is worked out at a fixed size whatever the frame's, and its
    # radius is a share of the picture and not a count, so a face patch and a
    # full frame of the same scene are read alike. Compared on the brightness
    # it reaches, which is the whole of the decision.
    small, sent, held = _corrected(VEILED)
    plan = weigh(sent, held)
    bigger = np.repeat(np.repeat(small, enlarged, axis=0), enlarged, axis=1)
    one = lighten(small, plan)
    other = lighten(np.ascontiguousarray(bigger), plan)

    assert _grey(other).mean() == pytest.approx(_grey(one).mean(), abs=1.0)


# Swept from the coarsest base at which this bench's answer has stopped
# moving up to a base two and a half times the one shipped. Where it stops
# moving is a property of the scene and not of the module: the owner's own
# frames settle by a longest side of 100, the stand-ins -- which carry more
# fine structure, a figure with hard edges and a tiled floor -- by 150. The
# module ships 200, past both, which is the thing worth knowing.
SETTLED = tuple(
    coarse
    for coarse in (100, 150, 200, 300, 450)
    if coarse >= frames.BENCH["base_settles_at"]
)


@pytest.mark.parametrize("coarse", SETTLED)
def test_the_base_is_worked_out_finely_enough_that_the_answer_has_settled(
    coarse, monkeypatch
):
    import custom_components.imou_vd1_local.vision.shadows as module

    stretched, sent, held = _corrected(VEILED)
    plan = weigh(sent, held)
    monkeypatch.setattr(module, "COARSE", coarse)
    theirs = lighten(stretched, plan)
    monkeypatch.setattr(module, "COARSE", COARSE)
    ours = lighten(stretched, plan)

    assert _grey(theirs).mean() == pytest.approx(_grey(ours).mean(), abs=0.5)


@pytest.mark.parametrize("reach", [0.02, 0.04, 0.16, 0.30])
def test_how_wide_the_base_is_smoothed_is_not_a_knob_in_disguise(
    reach, monkeypatch
):
    # Swept from a fiftieth of the picture to a third of it: the brightness
    # it reaches moves by under two counts across all of that. A constant
    # that changed the answer would have to be calibrated; this one does not.
    import custom_components.imou_vd1_local.vision.shadows as module

    stretched, sent, held = _corrected(VEILED)
    plan = weigh(sent, held)
    monkeypatch.setattr(module, "REACH", reach)
    theirs = lighten(stretched, plan)
    monkeypatch.setattr(module, "REACH", REACH)
    ours = lighten(stretched, plan)

    assert _grey(theirs).mean() == pytest.approx(_grey(ours).mean(), abs=2.0)


@pytest.mark.parametrize("edge", [4.0, 8.0, 50.0, 90.0])
def test_what_counts_as_an_edge_is_not_a_knob_in_disguise(edge, monkeypatch):
    import custom_components.imou_vd1_local.vision.shadows as module

    stretched, sent, held = _corrected(VEILED)
    plan = weigh(sent, held)
    monkeypatch.setattr(module, "EDGE", edge)
    theirs = lighten(stretched, plan)
    monkeypatch.setattr(module, "EDGE", EDGE)
    ours = lighten(stretched, plan)

    assert _grey(theirs).mean() == pytest.approx(_grey(ours).mean(), abs=2.0)


def test_a_lift_is_a_value_and_carries_no_pixels():
    plan = weigh(look(HEAVY_VEIL), look(correct(HEAVY_VEIL, follow(None, look(HEAVY_VEIL), 0.0)[1])))

    assert isinstance(plan, Lift)
    assert isinstance(plan.target, float)
    assert isinstance(plan.most, float)
    assert math.isfinite(plan.target) and math.isfinite(plan.most)
