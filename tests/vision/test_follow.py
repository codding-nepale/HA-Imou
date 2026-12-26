"""Carrying a box across the frames nobody detected on.

The scenes here are made up, because what a carried box has to do is
geometric: hold the same thing in the picture while that thing moves. The
numbers the module refuses at were **not** taken from these scenes -- they
come from the owner's own arrival at his door, measured in
``docs/superpowers/records/2026-12-26-carrying-the-box.md`` -- and what these
tests check is that the rules are applied, not that the rules are right. The
clip is what says they are right, and it cannot be committed.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision import follow
from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.follow import (
    HOLDS,
    REACH,
    SINCE,
    Carried,
    Track,
)

RATE = 12.6  # the owner's own camera, and the rate every number was taken at


# -- a scene that can be followed ------------------------------------------


def _texture(
    rng: np.random.Generator, height: int, width: int, block: int = 8
) -> np.ndarray:
    """Blocky noise: detail that survives being resized, as a face's does.

    Pure per-pixel noise would average away the moment the correlator shrank
    it to its own 48 pixels across, and a test scene that vanishes under the
    thing under test proves nothing.
    """
    small = rng.integers(
        40, 216, (height // block + 2, width // block + 2, 3), dtype=np.int64
    )
    big = np.kron(small, np.ones((block, block, 1), dtype=np.int64))
    return big[:height, :width].astype(np.uint8)


def _scene(
    at: tuple[float, float],
    side: int = 60,
    size: tuple[int, int] = (240, 320),
    face: bool = True,
    flat: bool = False,
    seed: int = 7,
) -> np.ndarray:
    """The same corridor with a face pasted at ``at``, or without one."""
    rng = np.random.default_rng(seed)
    frame = _texture(rng, *size, block=10)
    if not face:
        return frame
    patch = (
        np.full((side, side, 3), 128, np.uint8)
        if flat
        else _texture(np.random.default_rng(seed + 100), side, side, block=5)
    )
    x, y = int(round(at[0])), int(round(at[1]))
    frame[y : y + side, x : x + side] = patch
    return frame


def _face(at: tuple[float, float], side: int = 60) -> Face:
    """What the detector would have said about the face pasted at ``at``."""
    x, y = at
    marks = np.array(
        [
            [x + side * 0.3, y + side * 0.35],
            [x + side * 0.7, y + side * 0.35],
            [x + side * 0.5, y + side * 0.55],
            [x + side * 0.35, y + side * 0.75],
            [x + side * 0.65, y + side * 0.75],
        ],
        dtype=np.float32,
    )
    return Face(box=(int(x), int(y), side, side), score=0.8, landmarks=marks)


def _walk(
    steps: int, step: tuple[float, float] = (3.0, 1.0), start=(90.0, 70.0)
) -> list[tuple[float, float]]:
    return [
        (start[0] + step[0] * at, start[1] + step[1] * at)
        for at in range(steps + 1)
    ]


# -- it follows ------------------------------------------------------------


def test_a_carried_box_follows_a_face_that_moved():
    """The box is handed on where the face went, not where it was."""
    places = _walk(REACH)
    track = Track(_scene(places[0]), _face(places[0]), 0.0)
    for step, where in enumerate(places[1:], start=1):
        carried = track.carry(_scene(where), step / RATE)
        assert carried is not None, f"refused the face at step {step}"
        drift = np.hypot(
            carried.box[0] + carried.box[2] / 2 - (where[0] + 30),
            carried.box[1] + carried.box[3] / 2 - (where[1] + 30),
        )
        # A twentieth of the face. The owner's own arrival puts the carried
        # centre a median 0.049 of a face from the detector's own, so a
        # made-up scene with no blur in it has no excuse for more.
        assert drift / 60 < 0.05, f"step {step} drifted {drift / 60:.3f}"


def test_a_carried_face_says_it_was_carried_and_how_well():
    """Nothing downstream can mistake a carried box for a detection."""
    places = _walk(1)
    track = Track(_scene(places[0]), _face(places[0]), 0.0)
    carried = track.carry(_scene(places[1]), 1 / RATE)
    assert isinstance(carried, Carried)
    assert isinstance(carried, Face)
    assert carried.held >= HOLDS
    assert carried.since == 1


def test_a_carried_face_moves_the_anchors_landmarks_with_the_box():
    """The landmarks travel with the box, and say so by being a carry.

    They are the detector's five points of the anchor, moved and scaled by
    where the box went -- which is **not** a measurement of where those
    points now are. ``micro_motion`` and ``parallax`` read exactly the
    difference between those two things, which is why ``Take.detected``
    exists and why they must be given that and not this.
    """
    places = _walk(1)
    anchor = _face(places[0])
    track = Track(_scene(places[0]), anchor, 0.0)
    carried = track.carry(_scene(places[1]), 1 / RATE)
    assert carried is not None
    moved = carried.landmarks - anchor.landmarks
    # The same shift for all five, to within the correlator's own step.
    assert np.ptp(moved, axis=0).max() < 1.0
    assert abs(moved[:, 0].mean() - 3.0) < 2.0


# -- it refuses ------------------------------------------------------------


def test_a_face_that_is_no_longer_there_is_refused_rather_than_guessed_at():
    """The hard rule: a box that has lost the face hands back nothing."""
    places = _walk(1)
    track = Track(_scene(places[0]), _face(places[0]), 0.0)
    assert track.carry(_scene(places[1], face=False), 1 / RATE) is None


def test_a_face_that_jumped_out_of_the_search_is_refused():
    """Looked for within half a face, it is not found two faces away."""
    track = Track(_scene((90.0, 70.0)), _face((90.0, 70.0)), 0.0)
    assert track.carry(_scene((210.0, 150.0)), 1 / RATE) is None


def test_a_perfect_match_at_the_wall_of_the_search_is_still_refused():
    """A box is never carried to the limit of where it was looked for.

    The face here has moved exactly half its own width, which is as far as
    the search reaches, so the match is **perfect** -- 1.000 on this scene.
    It is refused anyway: a peak against the wall says the real one may lie
    beyond it, and a box placed at the wall is a guess about a face nobody
    saw. This is the one of the three refusals that the appearance bar
    cannot stand in for.
    """
    track = Track(_scene((90.0, 70.0)), _face((90.0, 70.0)), 0.0)
    assert track.carry(_scene((120.0, 70.0)), 1 / RATE) is None
    # A pixel inside the wall, the same face is carried.
    again = Track(_scene((90.0, 70.0)), _face((90.0, 70.0)), 0.0)
    assert again.carry(_scene((119.0, 70.0)), 1 / RATE) is not None


def test_a_carry_past_its_reach_is_refused_however_well_it_matches():
    """The clearest possible match does not buy a fifth frame.

    The face here does not move at all, so every carry is perfect; the
    reach is a bound on how stale an anchor may be, and a perfect match is
    exactly the case where nothing else would stop it. The clock runs at 30
    a second here so that it is the frame count that refuses and not
    ``SINCE``, which at the camera's own 12.6 would land a hair inside.
    """
    still = _scene((90.0, 70.0))
    track = Track(still, _face((90.0, 70.0)), 0.0)
    for step in range(1, REACH + 1):
        assert track.carry(still, step / 30.0) is not None
    assert track.carry(still, (REACH + 1) / 30.0) is None


def test_a_carry_later_than_the_measured_span_is_refused():
    """A slow camera reaches the clock's limit before the frame count's."""
    still = _scene((90.0, 70.0))
    track = Track(still, _face((90.0, 70.0)), 0.0)
    assert track.carry(still, SINCE) is not None
    assert track.carry(still, SINCE + 0.01) is None


def test_the_way_back_is_really_walked_and_really_decides(monkeypatch):
    """The third refusal, asked of the rule because no scene can ask it.

    The backward track is run from the carried box into the anchor's own
    frame and must land on the anchor. On a made-up corridor it always
    does -- even a carry that lands on a *copy* of the face 0.4 of a face
    away comes home to the original, because the original is what the
    anchor's frame holds. It fires on real drift and nowhere else, which is
    why it is worth having and why it cannot be shown on a fixture: over
    the owner's own arrival it returns to a median 0.021 of a face where
    the match is honest and 0.199 where the box has slid off, and at the
    shipped bars it removes two of every five lies the appearance bar let
    through.

    So what is under test here is that the number is computed and consulted
    at all. Asked for more than any carry can give, every carry refuses.
    """
    places = _walk(1)
    track = Track(_scene(places[0]), _face(places[0]), 0.0)
    assert track.carry(_scene(places[1]), 1 / RATE) is not None

    strict = Track(_scene(places[0]), _face(places[0]), 0.0)
    monkeypatch.setattr(follow, "RETURNS", -1.0)
    assert strict.carry(_scene(places[1]), 1 / RATE) is None


def test_a_face_with_no_detail_on_it_has_nothing_to_follow():
    """A flat patch matches everything equally, so it matches nothing.

    Not a contrived case: a face blown white by the corridor light is flat,
    and that is the instant this layer is most tempted to carry a box.
    """
    flat = _scene((90.0, 70.0), flat=True)
    track = Track(flat, _face((90.0, 70.0)), 0.0)
    assert track.carry(_scene((93.0, 71.0), flat=True), 1 / RATE) is None


def test_a_refused_frame_does_not_end_a_track_within_its_reach():
    """One hard frame costs that frame, not the rest of the gap.

    A blurred frame or a passing shadow is one frame; the anchor is still
    good and the face is still where it was.
    """
    places = _walk(2)
    track = Track(_scene(places[0]), _face(places[0]), 0.0)
    assert track.carry(_scene(places[1], face=False), 1 / RATE) is None
    assert track.carry(_scene(places[2]), 2 / RATE) is not None


def test_a_clock_that_goes_backwards_is_refused():
    """``genpts`` can hand this layer a time before the anchor's."""
    still = _scene((90.0, 70.0))
    track = Track(still, _face((90.0, 70.0)), 1.0)
    assert track.carry(still, 0.9) is None


# -- what it costs ---------------------------------------------------------


def test_a_carry_is_far_cheaper_than_a_detection():
    """The whole point: YuNet at 320 costs 0.106 s a frame on one core.

    Measured at 10.8 ms a carry on that machine, which is a tenth of a
    detection. The bar here is a fifth, loose enough to survive a test
    machine with fifteen other things running on it and tight enough to
    catch somebody making this as expensive as the thing it replaces.
    """
    places = _walk(1)
    track = Track(_scene(places[0]), _face(places[0]), 0.0)
    began = time.perf_counter()
    track.carry(_scene(places[1]), 1 / RATE)
    assert time.perf_counter() - began < 0.106 / 5


# -- it does not fall over -------------------------------------------------


def test_a_face_against_the_edge_of_the_frame_answers_one_way_or_the_other():
    """At a peephole a face reaches the edge; neither answer may be a crash."""
    for at in ((0.0, 0.0), (260.0, 180.0)):
        track = Track(_scene(at), _face(at), 0.0)
        got = track.carry(_scene(at), 1 / RATE)
        assert got is None or isinstance(got, Carried)


@pytest.mark.parametrize(
    "box",
    [(400, 400, 60, 60), (90, 70, 0, 60)],
    ids=["its middle is off the picture", "no width at all"],
)
def test_a_box_the_frame_does_not_hold_is_refused_at_the_anchor(box):
    """A track cannot start on a face that is not in the picture."""
    face = Face(box, 0.9, np.zeros((5, 2), np.float32))
    with pytest.raises(ValueError):
        Track(_scene((90.0, 70.0)), face, 0.0)
    # The same face through the door a caller is meant to use: nothing to
    # carry, which at a peephole is an ordinary afternoon and not a fault.
    assert Track.on(_scene((90.0, 70.0)), face, 0.0) is None


def test_a_run_of_the_wrong_arrays_still_raises_at_the_anchor():
    """``on`` swallows an unfollowable face, never an unreadable frame."""
    with pytest.raises(ValueError, match="frame"):
        Track.on(np.zeros((40, 40), np.uint8), _face((10.0, 10.0)), 0.0)


def test_a_frame_of_another_shape_is_refused():
    """Two frames of different sizes are not one run."""
    track = Track(_scene((90.0, 70.0)), _face((90.0, 70.0)), 0.0)
    with pytest.raises(ValueError):
        track.carry(_scene((90.0, 70.0), size=(120, 160)), 1 / RATE)


def test_a_sliver_is_not_a_face_and_is_not_followed():
    """Following one costs more than detecting it.

    The search window is a share of the box, so a box a pixel wide and a
    frame tall asks for a window the size of the picture: measured, 209
    ms and 50 MB at 640x360 and 1.5 s and 240 MB at full size, against
    106 ms for the detection this exists to save.
    """
    frame = np.full((360, 640, 3), 120, np.uint8)

    sliver = Face(box=(10, 0, 1, 359), score=0.9,
                  landmarks=_face((10.0, 10.0)).landmarks)

    assert follow.Track.on(frame, sliver, 0.0) is None
    # And the ordinary shape it is measured against still is followed.
    assert follow.Track.on(frame, _face((10.0, 10.0)), 0.0) is not None


def test_a_box_of_fewer_numbers_than_a_box_is_not_followed():
    frame = np.full((360, 640, 3), 120, np.uint8)
    class Half:
        box = (10.0, 10.0)
        score = 1.0
        landmarks = None

    assert follow.Track.on(frame, Half(), 0.0) is None
