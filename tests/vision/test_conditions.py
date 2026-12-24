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
# Grey as a sensor gives it: each channel off by a count or two of its own.
FRAME_NIGHT = (
    90 + np.random.default_rng(0).integers(-2, 3, (48, 64, 3))
).astype(np.uint8)


def test_a_grey_frame_has_no_chroma():
    assert chroma(_uniform(90, 90, 90)) == 0.0


def test_a_black_frame_has_no_chroma_rather_than_a_division_by_zero():
    assert chroma(_uniform(0, 0, 0)) == 0.0


def test_a_coloured_frame_has_some():
    assert chroma(FRAME_RED) > 0.1


def test_a_pure_primary_is_as_far_apart_as_channels_can_be():
    assert chroma(_uniform(0, 0, 200)) == pytest.approx(1.0)


def test_exposure_does_not_move_the_chroma():
    assert chroma(_uniform(20, 40, 60)) == pytest.approx(
        chroma(_uniform(80, 160, 240))
    )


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
