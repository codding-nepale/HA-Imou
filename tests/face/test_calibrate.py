"""Choosing a threshold from two phases, and refusing when it cannot.

The last tests are the ones that matter: the rule is run over a real
arrival at a real door and has to land where the measurement by hand
landed. The fixture carries the scores, never the frames.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from custom_components.imou_vd1_local.face.calibrate import (
    LEAST_SEEN,
    MARGIN,
    SMALLEST_FACE,
    Reading,
    choose,
)

CEILING = 0.9
FLOOR = 0.3
BIG = 300.0  # a face well clear of SMALLEST_FACE, in the source frame


def seen(scores, face_px=BIG):
    return [Reading(s, face_px if s else 0.0) for s in scores]


def test_it_takes_the_cheap_size_when_the_cheap_size_separates():
    near = {320: seen([0.8] * 10), 640: seen([0.95] * 10)}
    far = {320: seen([0.1] * 10), 640: seen([0.1] * 10)}

    got = choose(near, far, CEILING, FLOOR)

    assert got.size == 320
    assert got.measured
    # Halfway between the worst the scene gave and the ordinary sighting.
    assert got.threshold == pytest.approx(0.45)
    assert "320 px" in got.why


def test_it_falls_back_to_the_larger_size_when_the_small_one_cannot_see():
    # At 320 the face is never told apart from the scene; at 640 it is.
    near = {320: seen([0.12] * 10), 640: seen([0.9] * 10)}
    far = {320: seen([0.1] * 10), 640: seen([0.1] * 10)}

    got = choose(near, far, CEILING, FLOOR)

    assert got.size == 640
    assert got.evidence["by_size"][320]["refused"]


def test_it_refuses_when_the_two_sets_overlap():
    # The scene scores as highly as the face does: no bar separates them.
    near = {320: seen([0.8] * 10)}
    far = {320: seen([0.8] * 10)}

    got = choose(near, far, CEILING, FLOOR)

    assert got.size is None and got.threshold is None
    assert not got.measured
    assert "too rarely" in got.why


def test_it_refuses_when_the_face_is_too_small_for_the_recogniser():
    # Seen perfectly well -- and useless, because the crop handed to the
    # recogniser would be an upscale of nothing.
    near = {320: seen([0.9] * 10, face_px=SMALLEST_FACE - 1)}
    far = {320: seen([0.1] * 10)}

    got = choose(near, far, CEILING, FLOOR)

    assert got.threshold is None
    assert "too small" in got.why


def test_exactly_the_least_seen_share_is_enough():
    # The floor is a floor, not a gap: a run that just reaches it is kept.
    wanted = int(LEAST_SEEN * 10)
    near = {320: seen([0.9] * wanted + [0.0] * (10 - wanted))}
    far = {320: seen([0.1] * 10)}

    assert choose(near, far, CEILING, FLOOR).measured


def test_a_face_only_just_above_the_scene_is_not_believed():
    # 0.52 does not clear 0.5 by the margin, so nothing separates.
    near = {320: seen([0.52] * 10)}
    far = {320: seen([0.5] * 10)}

    assert choose(near, far, CEILING, FLOOR).threshold is None


def test_the_margin_is_what_decides_that_last_case():
    near = {320: seen([0.5 + MARGIN + 0.01] * 10)}
    far = {320: seen([0.5] * 10)}

    got = choose(near, far, CEILING, FLOOR)

    assert got.measured
    assert got.threshold >= 0.5 + MARGIN


def test_the_threshold_never_goes_over_the_bundles_own():
    # Everything scores at the top; the bar must not climb past what the
    # model was shipped with.
    near = {320: seen([1.0] * 10)}
    far = {320: seen([0.88] * 10)}

    got = choose(near, far, CEILING, FLOOR)

    assert got.threshold == pytest.approx(CEILING)


def test_a_refusal_carries_its_measurements_but_names_no_threshold():
    near = {320: seen([0.8] * 10)}
    far = {320: seen([0.8] * 10)}

    got = choose(near, far, CEILING, FLOOR)

    assert got.threshold is None and got.size is None
    found = got.evidence["by_size"][320]
    assert found["far_max"] == pytest.approx(0.8)
    assert found["near_frames"] == 10 and found["far_frames"] == 10
    assert found["threshold"] is None


def test_no_frames_at_all_is_a_refusal_and_not_a_crash():
    got = choose({320: []}, {320: []}, CEILING, FLOOR)

    assert got.threshold is None
    assert "no frames" in got.evidence["by_size"][320]["refused"]


def test_nothing_measured_at_all_refuses_without_naming_a_size():
    got = choose({}, {}, CEILING, FLOOR)

    assert got.size is None and got.threshold is None
    assert got.evidence["by_size"] == {}


# -- the door this rule was written from ---------------------------------


def door() -> tuple[dict, dict]:
    raw = json.loads(
        (Path(__file__).parent / "fixtures" / "door-26dec-scores.json").read_text()
    )
    return (
        {int(s): [Reading(*r) for r in rows] for s, rows in raw["near"].items()},
        {int(s): [Reading(*r) for r in rows] for s, rows in raw["far"].items()},
    )


def test_the_owners_own_door():
    near, far = door()

    got = choose(near, far, CEILING, FLOOR)

    # 320 is taken: it separates, and it costs a quarter of 640.
    assert got.size == 320
    # Found by hand on this recording: 0.5. The rule has to arrive near it
    # from the measurement rather than be told.
    assert 0.45 <= got.threshold <= 0.70
    found = got.evidence["by_size"][320]
    # And the point of the whole exercise: nothing raised at a distance.
    assert found["false_alarms_at_threshold"] == 0
    # Where the bundle's own 0.9 found the face on 19 of these 140 frames.
    assert found["seen_at_threshold"] > 60


def test_the_owners_door_would_also_work_at_640_but_costs_four_times_more():
    near, far = door()

    got = choose(near, far, CEILING, FLOOR)

    bigger = got.evidence["by_size"][640]
    assert bigger["threshold"] is not None  # it separates too
    assert bigger["false_alarms_at_threshold"] == 0
    assert got.size == 320  # and is still not the one taken


def test_the_bar_never_goes_under_the_floor_the_page_also_enforces():
    # Weak scores all round: the midpoint would land at 0.2, which the
    # settings page would refuse if somebody typed it. Two writers, one
    # bound -- otherwise a measurement can set what a person could not.
    near = {320: seen([0.4] * 10)}
    far = {320: seen([0.0] * 10)}

    got = choose(near, far, CEILING, FLOOR)

    assert got.threshold == pytest.approx(FLOOR)
    assert got.evidence["floor"] == FLOOR


def test_a_bar_that_still_raises_at_a_distance_is_refused():
    """The ceiling can drag the bar back down into the scene.

    `min` runs last, so a far phase reaching the model's own threshold
    leaves no room above it: a door whose radiator scores 0.90, against a
    model shipped at 0.90, would otherwise come out "measured" while the
    page said nothing was raised at a distance.
    """
    near = {320: seen([1.0] * 10)}
    far = {320: seen([0.9] * 10)}

    got = choose(near, far, CEILING, FLOOR)

    assert got.threshold is None and got.size is None
    assert "ignores what stands at a distance" in got.why
    assert got.evidence["by_size"][320]["false_alarms_at_threshold"] > 0


def test_every_measurement_that_is_kept_raises_nothing_at_a_distance():
    # The claim the page makes, held over the real recording as well.
    near, far = door()

    got = choose(near, far, CEILING, FLOOR)

    assert got.measured
    assert got.evidence["by_size"][got.size]["false_alarms_at_threshold"] == 0
