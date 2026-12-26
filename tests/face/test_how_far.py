"""The step between a run and the distance sensor.

Nothing here runs a model: a run is stood in for by what it came back with,
and what is pinned is which of those runs are allowed to become a number.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from custom_components.imou_vd1_local.face import asking
from custom_components.imou_vd1_local.face.distance import OVER_FRAMES

#: The eyes 60 px apart at one metre, through this door's lens.
FIT = {"focal_px": 60.0, "residual": 0.02, "points": 2}

#: A face in the middle of a 640x480 frame, where the fisheye bends least.
MIDDLE = (300, 220, 40, 40)


def _run(spacings, boxes=(MIDDLE,)):
    """What the worker said about one run, as far as this cares."""
    return SimpleNamespace(spacings=tuple(spacings), boxes=tuple(boxes))


def _fit(settings):
    return asking._fitted(settings)


def test_a_door_nobody_measured_for_distance_offers_no_fit():
    assert _fit({"face_distance_fit": None}) is None
    assert _fit({}) is None


def test_a_stored_fit_of_the_wrong_shape_is_no_fit_at_all():
    """Settings are a file on disk, and a file is not a promise.

    Read loosely, a focal length of "sixty" or of nought reaches a
    division; refused here, it reaches nothing.
    """
    for broken in ({"focal_px": "sixty"}, {"focal_px": 0.0}, {}, [60.0], "60"):
        assert _fit({"face_distance_fit": broken}) is None


def test_a_fit_that_misses_by_more_than_the_bar_says_nothing():
    missed = {"focal_px": 60.0, "residual": 0.9, "points": 2}
    fitted = _fit({"face_distance_fit": missed})

    assert fitted is not None  # it is read
    assert asking._how_far(_run([60.0] * OVER_FRAMES), fitted, 640, 480) is None


def test_a_run_whose_frames_carried_eyes_comes_back_in_metres():
    fitted = _fit({"face_distance_fit": FIT})

    got = asking._how_far(_run([60.0] * OVER_FRAMES), fitted, 640, 480)

    assert got == pytest.approx(1.0)


def test_a_run_measured_over_too_few_frames_says_nothing():
    fitted = _fit({"face_distance_fit": FIT})

    assert asking._how_far(
        _run([60.0] * (OVER_FRAMES - 1)), fitted, 640, 480
    ) is None


def test_a_run_the_worker_sent_no_spacings_for_says_nothing():
    """The figure is a property of the frames, not of the last of them.

    Measured on a real arrival, the distance read off one frame moves 4.9 %
    between neighbours and as much as 72 %; over seven it is 0.1 %. A run
    that carried no per-frame spacings has nothing to take a median of.
    """
    fitted = _fit({"face_distance_fit": FIT})

    assert asking._how_far(_run([]), fitted, 640, 480) is None
    assert asking._how_far(SimpleNamespace(boxes=()), fitted, 640, 480) is None


def test_a_face_out_at_the_edge_of_the_picture_says_nothing():
    fitted = _fit({"face_distance_fit": FIT})
    corner = _run([60.0] * OVER_FRAMES, boxes=((0, 0, 40, 40),))

    assert asking._how_far(corner, fitted, 640, 480) is None


def test_a_face_whose_place_in_the_picture_is_unknown_says_nothing():
    fitted = _fit({"face_distance_fit": FIT})

    assert asking._how_far(
        _run([60.0] * OVER_FRAMES, boxes=()), fitted, 640, 480
    ) is None


def test_no_fit_is_no_number_whatever_the_run_saw():
    assert asking._how_far(_run([60.0] * OVER_FRAMES), None, 640, 480) is None
