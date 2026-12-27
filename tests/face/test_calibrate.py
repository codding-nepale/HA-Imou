"""Choosing a threshold from two phases, and refusing when it cannot.

The last tests are the ones that matter: the rule is run over a real
arrival at a real door and has to land where the measurement by hand
landed. The fixture carries the scores, never the frames.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from custom_components.imou_vd1_local.face import calibrate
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


# -- how sure before a name is said ------------------------------------------


def _pairs(middle: float, spread: float, many: int = 60):
    """A spread of similarities around ``middle``, evenly laid out."""
    return [middle - spread + 2 * spread * one / (many - 1) for one in range(many)]


def test_the_bars_sit_between_the_two_kinds_of_pair():
    """Strangers below, the household above, and a band in between."""
    same = _pairs(0.60, 0.10)        # 0.50 to 0.70
    others = _pairs(0.15, 0.10)      # 0.05 to 0.25

    found = calibrate.choose_bars(same, others)

    assert found.measured
    assert found.doubt < found.certain
    # Above everything a stranger managed.
    assert found.doubt >= round(max(others) * 100) - 1
    # And at the low end of what the household scores -- above its worst
    # frame on purpose, so that one blurred pair cannot set the bar, and
    # well below its middle, so that an ordinary sighting still passes.
    assert round(min(same) * 100) <= found.certain < round(0.60 * 100)


def test_the_lower_bar_never_goes_below_what_the_model_claims():
    """Strangers scoring near nothing does not license naming near nothing.

    Under SFace's own published line the model makes no claim, and a door
    whose strangers happened to be easy is not evidence against it.
    """
    same = _pairs(0.60, 0.05)
    others = _pairs(0.02, 0.02)

    found = calibrate.choose_bars(same, others)

    assert found.doubt >= round(calibrate.PUBLISHED_SAME * 100)


def test_a_door_where_the_two_overlap_measures_nothing():
    """And says so, rather than splitting the difference.

    A number that separates nothing is worse than no number: it reads as
    measured and behaves as a coin.
    """
    same = _pairs(0.40, 0.20)        # 0.20 to 0.60
    others = _pairs(0.45, 0.20)      # 0.25 to 0.65

    found = calibrate.choose_bars(same, others)

    assert not found.measured
    assert found.certain is None and found.doubt is None
    assert "no bar between them" in found.why


def test_too_few_pairs_is_a_refusal_and_not_a_guess():
    """One person enrolled and one photograph is not a measurement."""
    found = calibrate.choose_bars([0.6] * 3, [0.1] * 3)

    assert not found.measured
    assert "too little to measure" in found.why
    assert found.evidence["same_pairs"] == 3


def test_what_was_measured_is_carried_whether_it_worked_or_not():
    """A page has to be able to show why, not merely assert."""
    same, others = _pairs(0.60, 0.05), _pairs(0.15, 0.05)

    found = calibrate.choose_bars(same, others)

    assert found.evidence["same_pairs"] == len(same)
    assert found.evidence["other_pairs"] == len(others)
    assert 0.0 < found.evidence["strangers_p99"] < 1.0
    assert 0.0 < found.evidence["household_p10"] < 1.0


def test_the_bars_are_whole_percentages_the_settings_will_take():
    """The settings hold integers from 1 to 100, and refuse a doubt that
    is not below the certain. Both writers have to agree about that.
    """
    found = calibrate.choose_bars(_pairs(0.60, 0.05), _pairs(0.15, 0.05))

    assert isinstance(found.certain, int) and isinstance(found.doubt, int)
    assert 1 <= found.doubt < found.certain <= 100


def test_two_bars_that_would_round_together_are_pulled_apart():
    """Otherwise the page refuses what the measurement produced."""
    same = _pairs(0.3655, 0.0005)
    others = _pairs(0.20, 0.02)

    found = calibrate.choose_bars(same, others)

    if found.measured:
        assert found.doubt < found.certain


# -- the pairs a clip gives up ------------------------------------------------


def _box(x, y, side=40):
    return [float(x), float(y), float(side), float(side)]


def test_two_faces_in_one_frame_are_two_people():
    """Nobody is in two places at once. The strongest label there is."""
    frames = [[(_box(0, 0), [1.0, 0.0]), (_box(300, 0), [0.0, 1.0])]]

    same, others = calibrate.pair_up(frames)

    assert same == []
    assert len(others) == 1
    assert others[0] == pytest.approx(0.0, abs=1e-6)


def test_a_box_that_carries_over_is_one_person():
    frames = [
        [(_box(0, 0), [1.0, 0.0])],
        [(_box(5, 0), [0.9, 0.1])],
    ]

    same, others = calibrate.pair_up(frames)

    assert others == []
    assert len(same) == 1
    assert same[0] > 0.9


def test_a_box_that_jumps_is_not_the_same_track():
    """Two people passing must not be read as one person moving."""
    frames = [
        [(_box(0, 0), [1.0, 0.0])],
        [(_box(400, 0), [0.0, 1.0])],
    ]

    same, others = calibrate.pair_up(frames)

    assert same == [] and others == []


def test_a_face_with_no_vector_is_left_out_of_both():
    """It could not be compared, which is not the same as being unalike."""
    frames = [
        [(_box(0, 0), []), (_box(300, 0), [0.0, 1.0])],
        [(_box(0, 0), []), (_box(300, 0), [0.0, 1.0])],
    ]

    same, others = calibrate.pair_up(frames)

    assert others == []
    assert len(same) == 1


def test_a_landing_with_two_people_gives_both_kinds_at_once():
    frames = [
        [(_box(0, 0), [1.0, 0.0]), (_box(300, 0), [0.0, 1.0])],
        [(_box(6, 0), [0.95, 0.05]), (_box(306, 0), [0.05, 0.95])],
    ]

    same, others = calibrate.pair_up(frames)

    assert len(others) == 2, "one pair of people a frame"
    assert len(same) == 2, "one carried box each"
    assert min(same) > max(others)


def test_the_cosine_of_nothing_is_nothing_rather_than_a_crash():
    assert calibrate._cosine([], []) == 0.0
    assert calibrate._cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert calibrate._cosine([1.0], [1.0, 0.0]) == 0.0


# -- the pairing the door really makes ----------------------------------------


def test_a_track_is_joined_across_frames_and_split_when_it_parts():
    frames = [
        [(_box(0, 0), [1.0, 0.0])],
        [(_box(6, 0), [1.0, 0.0])],
        [(_box(400, 0), [0.0, 1.0])],
    ]

    tracks = calibrate.tracks_of(frames)

    assert len(tracks) == 2
    assert tracks[0] == [(0, 0), (1, 0)]
    assert tracks[1] == [(2, 0)]


def test_a_face_with_no_vector_is_in_no_track():
    """It cannot be compared, so it can carry no label either."""
    frames = [[(_box(0, 0), [])], [(_box(0, 0), [])]]

    assert calibrate.tracks_of(frames) == []


def test_the_whole_track_is_named_by_its_best_frame():
    """The far, blurred faces are the ones a bar has to admit, and they
    are only labelled because the near one was.
    """
    enrolled = {"maman": [[1.0, 0.0]]}
    frames = [
        [(_box(0, 0), [0.30, 0.95])],   # far: would never be named alone
        [(_box(6, 0), [1.00, 0.00])],   # near: unmistakable
    ]

    positives, negatives = calibrate.pairs_against(frames, enrolled)

    assert len(positives) == 2
    assert min(positives) < calibrate.LABEL_AT, "the far one is kept, low as it is"
    assert negatives == []


def test_a_face_beside_a_named_track_is_somebody_else():
    """Nobody is in two places at once, so this is a labelled negative of
    exactly the kind production makes.
    """
    enrolled = {"maman": [[1.0, 0.0]]}
    frames = [[(_box(0, 0), [1.0, 0.0]), (_box(300, 0), [0.0, 1.0])]]

    positives, negatives = calibrate.pairs_against(frames, enrolled)

    assert positives == [pytest.approx(1.0)]
    assert negatives == [pytest.approx(0.0, abs=1e-6)]


def test_a_track_nobody_enrolled_resembles_is_left_out():
    """It is evidence of nothing: it may be a stranger or a resident
    nobody has enrolled, and the two are not the same.

    Resembling them *a little* is the case that matters -- 0.3 against a
    bar of 0.45 -- because a track that scores nothing at all is refused
    by the arithmetic whether the bar is there or not. A mutation run
    found this test standing on that.
    """
    enrolled = {"maman": [[1.0, 0.0]]}
    near = [0.31, 0.95]            # about 0.31 against the enrolled one
    frames = [[(_box(0, 0), near)], [(_box(6, 0), near)]]
    assert 0.0 < calibrate._cosine(near, [1.0, 0.0]) < calibrate.LABEL_AT

    positives, negatives = calibrate.pairs_against(frames, enrolled)

    assert positives == [] and negatives == []


def test_nobody_enrolled_at_all_gives_no_pairs():
    frames = [[(_box(0, 0), [1.0, 0.0])]]

    assert calibrate.pairs_against(frames, {}) == ([], [])


def test_one_stranger_who_came_close_is_not_stepped_over():
    """The percentile keeps one odd pair from setting the lower bar. It
    must not become a way of ignoring the nearest misses.

    Here a single stranger pair reaches above where the household falls
    to. With a hundred negatives the 99th percentile would discard it and
    the upper bar would land underneath -- which is a bar that names that
    stranger. Found by a security reading of this very function.
    """
    same = _pairs(0.60, 0.05)                        # 0.55 to 0.65
    # Two hundred of them, so that the 99th percentile really does step
    # over the near miss. With a hundred it lands on it and this test
    # would pass with the guard gone -- which is what a mutation run
    # showed the first version of it doing.
    others = _pairs(0.10, 0.05, 199) + [0.62]

    assert calibrate._at(others, 0.99) < 0.62, "the percentile steps over it"
    found = calibrate.choose_bars(same, others)

    assert not found.measured
    assert "0.620" in found.why


def test_the_worst_a_stranger_managed_is_what_is_reported():
    """Not its hundredth: a page showing the tidier number would be
    telling somebody the door is safer than it is.
    """
    same, others = _pairs(0.60, 0.05), _pairs(0.15, 0.05, 99) + [0.30]

    found = calibrate.choose_bars(same, others)

    assert found.measured
    assert "0.300" in found.why
    assert found.evidence["strangers_max"] == pytest.approx(0.30)


def test_the_bar_kept_is_above_the_worst_stranger_in_whole_percents():
    """The check is in cosines and the keeping is in whole percents.

    A household holding 0.554 against a stranger at 0.553 clears every
    test on the floats, and rounded to the nearest it would be kept as
    55 -- a bar of 0.55, underneath the stranger it was meant to clear.
    Raised by a security reading of this function.
    """
    same = [0.554] * 20 + [0.70] * 40
    others = [0.05] * 59 + [0.553]

    found = calibrate.choose_bars(same, others)

    assert found.measured
    assert found.certain / 100 > max(others), (
        f"a stranger at {max(others)} reaches a bar of {found.certain}%"
    )


def test_neither_bar_is_ever_kept_lower_than_it_was_measured():
    """Down is the only direction that costs anything: a bar kept lower
    admits faces the measurement excluded.
    """
    same = [0.6149] * 60
    others = [0.10] * 60

    found = calibrate.choose_bars(same, others)

    assert found.certain / 100 >= found.evidence["household_p10"]
    assert found.doubt / 100 >= calibrate.PUBLISHED_SAME


def test_the_lower_bar_never_rounds_below_the_published_line():
    """0.363 rounds to 36, and 0.36 is under the line SFace draws."""
    found = calibrate.choose_bars([0.80] * 60, [0.05] * 60)

    assert found.doubt / 100 >= calibrate.PUBLISHED_SAME


def test_a_bar_that_would_be_off_the_scale_measures_nothing():
    """A cosine cannot pass 1, so neither can a percentage of one.

    Reached only where strangers come within a thousandth of residents,
    which is a door with no bar at all -- but the arithmetic has to land
    somewhere, and refusing is where.
    """
    same = [0.998] * 60
    others = [0.996] * 59 + [0.997]

    found = calibrate.choose_bars(same, others)

    assert not found.measured
    assert "above anything a cosine can be" in found.why
