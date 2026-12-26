"""How far away, from the two eyes the detector already found.

Nothing here runs a model or opens a frame: the arithmetic is given eye
spacings in pixels and distances in metres, and says what it can. Most of
these tests are about what it refuses to say.
"""

from __future__ import annotations

import pytest

from custom_components.imou_vd1_local.face.distance import (
    FURTHEST_OUT,
    OVER_FRAMES,
    SMALLEST_SPACING,
    WORST_RESIDUAL,
    Fit,
    fit,
    metres,
    off_centre,
    steady,
)

# A lens and a face that together put the eyes 120 px apart at one metre.
FOCAL = 120.0


def at(distance: float) -> tuple[float, float]:
    """The reading a perfect lens would give at ``distance`` metres."""
    return (FOCAL / distance, distance)


def test_two_points_at_known_distances_give_one_focal_length():
    got = fit([at(1.0), at(3.0)])

    assert got is not None
    assert got.focal_px == pytest.approx(FOCAL)
    assert got.residual == pytest.approx(0.0, abs=1e-9)
    assert got.points == 2
    assert got.good


def test_one_point_is_not_a_fit():
    assert fit([at(1.0)]) is None
    assert fit([]) is None


def test_a_point_whose_eyes_are_too_close_together_is_left_out():
    # Dividing by a spacing that small turns one pixel of landmark error
    # into more than a twentieth of the answer.
    assert fit([at(1.0), (SMALLEST_SPACING - 1, 9.0)]) is None


def test_a_distance_of_nothing_is_left_out():
    assert fit([at(1.0), (100.0, 0.0)]) is None
    assert fit([at(1.0), (100.0, -2.0)]) is None


def test_points_that_do_not_describe_one_lens_are_refused():
    # The second reading says the eyes are 120 px apart at three metres,
    # which no single lens does alongside the first.
    got = fit([at(1.0), (FOCAL, 3.0)])

    assert got is not None  # a fit was computed
    assert not got.good  # and it is not to be used
    assert got.residual > WORST_RESIDUAL
    assert metres(FOCAL, got) is None


def test_one_bad_point_among_good_ones_moves_the_answer_by_nothing():
    # The median, not the mean: a tape measure read off by a metre shows
    # up in the residual rather than in the figure everybody then reads.
    good = [at(1.0), at(2.0), at(3.0)]

    assert fit(good + [(FOCAL, 4.0)]).focal_px == pytest.approx(FOCAL)


def test_the_distance_is_the_fit_over_the_spacing():
    fitted = fit([at(1.0), at(3.0)])

    assert metres(FOCAL, fitted) == pytest.approx(1.0)
    assert metres(FOCAL / 2, fitted) == pytest.approx(2.0)
    assert metres(FOCAL / 4, fitted) == pytest.approx(4.0)


def test_nothing_is_said_without_a_fit():
    assert metres(FOCAL, None) is None


def test_a_face_too_small_for_its_eyes_to_be_apart_gets_no_distance():
    fitted = fit([at(1.0), at(3.0)])

    assert metres(SMALLEST_SPACING - 0.1, fitted) is None
    assert metres(SMALLEST_SPACING, fitted) is not None


def test_a_face_out_at_the_edge_of_a_fisheye_gets_no_distance():
    """A peephole sees about 160 degrees.

    It compresses hardest at its edge, which is exactly where the
    straight-line relation underneath this is furthest from true. A number
    there would be confidently wrong, which is worse than no number.
    """
    fitted = fit([at(1.0), at(3.0)])

    assert metres(FOCAL, fitted, out_of_middle=FURTHEST_OUT) is not None
    assert metres(FOCAL, fitted, out_of_middle=FURTHEST_OUT + 0.01) is None
    assert metres(FOCAL, fitted, out_of_middle=1.0) is None


def test_a_fit_that_misses_by_exactly_the_bar_is_still_used():
    # The bar is a bar, not a gap.
    assert Fit(focal_px=FOCAL, residual=WORST_RESIDUAL, points=2).good
    assert not Fit(focal_px=FOCAL, residual=WORST_RESIDUAL + 1e-9, points=2).good


def test_a_real_approach_fits_and_reads_back_within_a_tenth_of_a_metre():
    """The figure is shown to a tenth of a metre, so it must hold to one.

    Readings as a camera gives them -- rounded to whole pixels, which is
    all a landmark ever is.
    """
    steps = (1.0, 1.5, 2.0, 3.0, 4.0)
    walked = [round(FOCAL / step) for step in steps]
    fitted = fit(list(zip(walked, steps)))

    assert fitted is not None and fitted.good
    for spacing, truth in zip(walked, steps):
        assert abs(metres(spacing, fitted) - truth) < 0.1


# -- never off one frame -----------------------------------------------------


def test_a_run_is_measured_over_its_last_frames_not_its_first():
    """"How far away are they" means now, not on average while they walked."""
    fitted = fit([at(1.0), at(3.0)])
    walked = [FOCAL / 4, FOCAL / 3, FOCAL / 2, FOCAL / 1.5] + [FOCAL] * OVER_FRAMES

    assert steady(walked, fitted) == pytest.approx(1.0)


def test_one_wild_frame_among_steady_ones_moves_the_answer_by_nothing():
    # Measured on a real arrival, a single frame's reading wobbles by up
    # to 72 %. A median over seven brings that to 20 %, and the 20 % is a
    # person really moving rather than a figure being wrong.
    fitted = fit([at(1.0), at(3.0)])
    steadyish = [FOCAL / 2] * OVER_FRAMES
    wild = list(steadyish)
    wild[len(wild) // 2] = FOCAL * 4  # one frame claiming a quarter-metre

    assert steady(wild, fitted) == pytest.approx(steady(steadyish, fitted))


def test_too_few_frames_with_a_face_say_nothing():
    fitted = fit([at(1.0), at(3.0)])
    enough = [FOCAL] * OVER_FRAMES

    assert steady(enough, fitted) is not None
    assert steady(enough[:-1], fitted) is None
    # Frames with nobody in them are not frames with a face in them.
    assert steady([0.0] * 50 + enough[:-1], fitted) is None


def test_frames_too_small_to_divide_by_do_not_count_towards_the_few():
    fitted = fit([at(1.0), at(3.0)])
    tiny = [SMALLEST_SPACING - 1] * 50

    assert steady(tiny + [FOCAL] * (OVER_FRAMES - 1), fitted) is None


def test_a_run_at_the_edge_of_the_fisheye_still_says_nothing():
    fitted = fit([at(1.0), at(3.0)])

    assert steady([FOCAL] * OVER_FRAMES, fitted, out_of_middle=1.0) is None


def test_the_owners_own_door_steadies_to_within_a_tenth_of_a_metre():
    """The measurement that set OVER_FRAMES, held over the recording.

    No tape measure was taken at this door, so the truth of the distance
    is unknown -- what is checked is the thing that decided the design:
    that the figure stops jumping about once it is taken over a few
    frames. The fixture carries eye spacings, never frames.
    """
    import json
    from pathlib import Path
    from statistics import median

    raw = json.loads(
        (Path(__file__).parent / "fixtures" / "door-26dec-scores.json").read_text()
    )
    walked = [
        row[2] for row in raw["near"]["640"] if row[0] > 0.5 and row[2] > 0
    ]
    assert len(walked) > 50, "the recording should hold a real approach"

    def wobble(series):
        return [
            abs(1 / series[i] - 1 / series[i - 1]) * series[i]
            for i in range(1, len(series))
        ]

    one_frame = median(wobble(walked))
    smoothed = median(
        wobble(
            [
                median(walked[max(0, i - OVER_FRAMES + 1) : i + 1])
                for i in range(len(walked))
            ]
        )
    )

    # Measured: 4.9 % off one frame, 0.1 % over seven. The bar is loose
    # enough to survive another recording and tight enough to fail if the
    # smoothing is taken out.
    assert one_frame > 0.02
    assert smoothed < one_frame / 3


# -- where in the picture the face stood --------------------------------------


def test_a_face_in_the_middle_of_the_picture_is_not_out_at_its_edge():
    assert off_centre((310, 230, 20, 20), 640, 480) == pytest.approx(0.0, abs=0.02)


def test_a_face_in_the_corner_is_as_far_out_as_a_face_can_be():
    assert off_centre((0, 0, 20, 20), 640, 480) == pytest.approx(1.0, abs=0.06)


def test_a_face_halfway_out_is_read_against_the_half_diagonal():
    # Dead centre across, at the very top: half the picture's height out of
    # a half-diagonal of 400 px, which is 240/400.
    assert off_centre((310, 0, 20, 0), 640, 480) == pytest.approx(0.6, abs=0.001)


def test_a_face_the_fisheye_bent_worst_is_refused_a_distance():
    fitted = fit([at(1.0), at(3.0)])
    corner = off_centre((0, 0, 20, 20), 640, 480)

    assert corner > FURTHEST_OUT
    assert steady([FOCAL] * OVER_FRAMES, fitted, corner) is None


def test_a_shape_nobody_checked_is_as_far_out_as_a_face_can_be():
    """A refusal, not a nought.

    Reading an unusable box as "in the middle" would let exactly the runs
    nothing is known about through the one gate that keeps the fisheye's
    worst corner from being quoted to a tenth of a metre.
    """
    assert off_centre(None, 640, 480) == 1.0
    assert off_centre((0, 0), 640, 480) == 1.0
    assert off_centre(("x", 0, 20, 20), 640, 480) == 1.0
    assert off_centre((10, 10, 20, 20), 0, 480) == 1.0


def test_a_box_of_nonsense_is_at_the_edge_and_not_in_the_middle():
    """The gate's own words, made true.

    NaN compares false against everything, so a share that is NaN would
    sail through `out_of_middle > FURTHEST_OUT` -- the one gate keeping
    the fisheye's worst corner from being quoted to a tenth of a metre.
    """
    nowhere = float("nan")

    assert off_centre((nowhere, 0.0, 10.0, 10.0), 640.0, 480.0) == 1.0
    assert metres(
        50.0,
        Fit(focal_px=1000.0, residual=0.0, points=2),
        off_centre((nowhere, 0.0, 10.0, 10.0), 640.0, 480.0),
    ) is None
