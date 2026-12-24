"""Telling daylight from the peephole's infrared.

The frames are made up, and so is the bar between the two: what is under test
is the measure and the way a run of frames is judged, not where the bar of a
real door lies.
"""

from __future__ import annotations

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.conditions import (
    DAYLIGHT,
    INFRARED,
    chroma,
    light_of,
)

BAR = 0.05


def _uniform(blue: int, green: int, red: int) -> np.ndarray:
    return np.full((6, 8, 3), (blue, green, red), np.uint8)


# One channel apart from the other two.
FRAME_RED = _uniform(40, 40, 200)
# The muted colour of a lit wall, far from any primary.
FRAME_DAY = _uniform(90, 110, 140)
# Daylight on a scene that has nearly no colour of its own.
FRAME_NEUTRAL_DAY = _uniform(105, 110, 118)


def _grey_with_noise(level: int) -> np.ndarray:
    """Grey as a sensor gives it: each channel off by up to two counts."""
    noise = np.random.default_rng(0).integers(-2, 3, (48, 64, 3))
    return (level + noise).astype(np.uint8)


FRAME_NIGHT = _grey_with_noise(90)
FRAME_DARK_NIGHT = _grey_with_noise(10)


def test_a_grey_frame_has_no_chroma():
    assert chroma(_uniform(90, 90, 90)) == 0.0


def test_a_coloured_frame_has_some():
    assert chroma(FRAME_RED) > 0.1


def test_a_pure_primary_is_as_far_apart_as_channels_can_be():
    assert chroma(_uniform(0, 0, 255)) == pytest.approx(1.0)


def test_the_noise_of_a_dark_night_is_not_more_colourful_than_a_dull_day():
    # Measured against the frame's own brightness, two counts of noise in the
    # dark outweighed a real but faint colour in daylight, and then no bar
    # could tell the two apart.
    assert chroma(FRAME_DARK_NIGHT) < chroma(FRAME_NEUTRAL_DAY)


def test_a_dim_scene_with_real_colour_is_still_daylight():
    assert light_of([_uniform(10, 10, 50)] * 3, bar=BAR) == DAYLIGHT


def test_colours_that_would_average_to_grey_are_still_colour():
    frame = _uniform(40, 40, 200)
    frame[:, 4:] = (200, 200, 40)

    assert chroma(frame) > 0.1


def test_the_night_the_peephole_actually_sends_is_read_as_infrared():
    assert light_of([FRAME_NIGHT] * 5, bar=BAR) == INFRARED


def test_a_daylight_sequence_is_read_as_daylight():
    assert light_of([FRAME_DAY] * 5, bar=BAR) == DAYLIGHT


@pytest.mark.parametrize("at", [0, 4])
def test_the_light_is_judged_over_the_whole_sequence_not_one_frame(at):
    frames = [FRAME_NIGHT] * 4
    frames.insert(at, FRAME_RED)
    # The one colourful frame is enough to carry a mean over the bar.
    assert np.mean([chroma(frame) for frame in frames]) > BAR

    assert light_of(frames, bar=BAR) == INFRARED


def test_a_few_grey_frames_do_not_turn_a_day_into_night():
    # The mirror of the case above, without which the smallest value, or a
    # low quantile, would pass for the median. The grey frames sit second and
    # in the middle, where one frame picked by position would be taken.
    frames = [FRAME_DAY, FRAME_NIGHT, FRAME_NIGHT, FRAME_DAY, FRAME_DAY]

    assert light_of(frames, bar=BAR) == DAYLIGHT


def test_frames_stacked_in_one_array_are_judged_like_a_list_of_them():
    assert light_of(np.stack([FRAME_DAY] * 3), bar=BAR) == DAYLIGHT


def test_a_run_no_more_coloured_than_the_bar_is_infrared():
    bar = chroma(FRAME_DAY)

    assert light_of([FRAME_DAY] * 3, bar=bar) == INFRARED


def test_no_frames_at_all_are_refused_not_called_infrared():
    with pytest.raises(ValueError, match="no frames"):
        light_of([], bar=BAR)


@pytest.mark.parametrize(
    "frame",
    [np.zeros((6, 8), np.uint8), np.zeros((6, 8, 3), np.float32)],
    ids=["one channel", "not uint8"],
)
def test_what_is_not_a_frame_is_refused(frame):
    with pytest.raises(ValueError, match="frame"):
        chroma(frame)
