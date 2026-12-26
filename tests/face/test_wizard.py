"""The two phases of a calibration, and what it refuses to decide.

The peephole and the models are stood in for: what is measured here is the
orchestration — the precondition, the order of the phases, the batching
that keeps a doorbell from waiting out a measurement, and the rule that a
refusal writes nothing.
"""

from __future__ import annotations

import dataclasses
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from custom_components.imou_vd1_local.const import (
    DOMAIN,
    FACE_SCORE_BATCH,
    FACE_SCORE_SIZES,
    POWER_MODE_AOV,
    POWER_MODE_DATA,
)
from custom_components.imou_vd1_local.face import wizard
from custom_components.imou_vd1_local.face.calibrate import Reading

ENTRY = SimpleNamespace(entry_id="entry-1")
FRAME = np.zeros((8, 8, 3), np.uint8)


class _Worker:
    """Scores whatever it is given, by the rule the test has set.

    One worker for the whole run, read afresh each time: that is how the
    real one behaves -- it is the instance's single worker, shared with the
    doorbell, and a calibration does not get one of its own.
    """

    def __init__(self, door) -> None:
        self._door = door
        self.batches: list[int] = []

    async def score(self, frames, sizes):
        self.batches.append(len(frames))
        return {
            size: [Reading(*self._door.rule(size)) for _ in frames]
            for size in sizes
        }


@pytest.fixture
def door(hass, tmp_path, monkeypatch):
    """A set-up entry in always-on video, with the engine stood in for."""
    hass.data[DOMAIN] = {ENTRY.entry_id: SimpleNamespace(stream=object())}
    hass.data[POWER_MODE_DATA] = {ENTRY.entry_id: POWER_MODE_AOV}

    bundle = tmp_path / "yunet"
    bundle.mkdir()
    (bundle / "graph.json").write_text('{"meta": {"score_threshold": 0.9}}')

    made = SimpleNamespace(frames=20, closed=0, rule=None)
    made.worker = _Worker(made)
    made.rule = made

    class _Tap:
        def __init__(self, stream):
            pass

        async def take(self, seconds):
            pictures = [FRAME] * made.frames
            return pictures, [at / 10 for at in range(len(pictures))]

        async def close(self):
            made.closed += 1

    fake_client = types.ModuleType("fake_client")
    fake_client.ScoringFailed = type("ScoringFailed", (Exception,), {})
    fake_client.Worker = lambda hass_: made.worker
    fake_frames = types.ModuleType("fake_frames")
    fake_frames.Tap = _Tap
    fake_fetch = types.ModuleType("fake_fetch")
    fake_fetch.async_fetch_model = AsyncMock(return_value=bundle)

    from custom_components.imou_vd1_local.face import calibrate

    async def _import(hass_, name):
        return {
            ".client": fake_client,
            ".frames": fake_frames,
            "..vision.fetch": fake_fetch,
            ".calibrate": calibrate,
        }[name]

    monkeypatch.setattr(wizard, "_import", _import)
    made.client = fake_client
    return made


def _seen(size):
    return (0.9, 300.0)


def _nothing(size):
    return (0.1, 0.0)


async def test_a_phase_that_does_not_exist_is_refused(hass, door):
    with pytest.raises(wizard.CalibrationError, match="no such phase"):
        await wizard.measure(hass, ENTRY, "middle")


async def test_nothing_is_taken_while_the_peephole_is_not_in_always_on_video(
    hass, door
):
    hass.data[POWER_MODE_DATA] = {ENTRY.entry_id: 0}
    door.rule = _seen

    with pytest.raises(wizard.CalibrationError, match="always-on video"):
        await wizard.measure(hass, ENTRY, "near")

    assert door.closed == 0  # the peephole was never even woken


async def test_the_far_phase_refuses_before_the_near_one_has_happened(hass, door):
    door.rule = _nothing

    with pytest.raises(wizard.CalibrationError, match="close up first"):
        await wizard.measure(hass, ENTRY, "far")


async def test_the_near_phase_keeps_what_it_saw_and_decides_nothing(hass, door):
    door.rule = _seen

    got = await wizard.measure(hass, ENTRY, "near")

    assert got == {"phase": "near", "frames": 20, "anything_seen": True}


async def test_a_near_phase_that_saw_nothing_says_so(hass, door):
    door.rule = lambda size: (0.0, 0.0)

    got = await wizard.measure(hass, ENTRY, "near")

    assert got["anything_seen"] is False


async def test_the_far_phase_weighs_both_and_comes_back_with_a_choice(hass, door):
    door.rule = _seen
    await wizard.measure(hass, ENTRY, "near")
    door.rule = _nothing

    got = await wizard.measure(hass, ENTRY, "far")

    choice = got["choice"]
    assert choice["measured"] is True
    assert choice["size"] == min(FACE_SCORE_SIZES)  # the cheap one that worked
    assert 0.0 < choice["threshold"] < 0.9
    assert got["near_frames"] == 20


async def test_a_measurement_that_does_not_separate_refuses_and_says_why(
    hass, door
):
    # The same scores close up and far away: nothing tells a face from the
    # corridor, and no threshold ever will.
    door.rule = _seen
    await wizard.measure(hass, ENTRY, "near")
    door.rule = _seen

    got = await wizard.measure(hass, ENTRY, "far")

    assert got["choice"]["measured"] is False
    assert got["choice"]["threshold"] is None
    assert got["choice"]["why"]


async def test_the_frames_go_over_a_few_at_a_time(hass, door):
    # A doorbell pressed during a calibration waits for one batch, not for
    # the whole measurement.
    door.frames = FACE_SCORE_BATCH * 2 + 3
    door.rule = _seen
    worker = door.worker

    await wizard.measure(hass, ENTRY, "near")

    assert worker.batches == [FACE_SCORE_BATCH, FACE_SCORE_BATCH, 3]


async def test_the_tap_is_let_go_of_even_when_the_take_brings_nothing(hass, door):
    door.frames = 0
    door.rule = _seen

    with pytest.raises(wizard.CalibrationError, match="no picture"):
        await wizard.measure(hass, ENTRY, "near")

    assert door.closed == 1


# -- accepting what was measured ---------------------------------------------


class _Store:
    def __init__(self) -> None:
        self.written: dict = {}

    async def async_set(self, entry_id, changes):
        self.written = changes
        return {"settings": "as they now stand", **changes}


async def _measured(hass, door):
    door.rule = _seen
    await wizard.measure(hass, ENTRY, "near")
    door.rule = _nothing
    await wizard.measure(hass, ENTRY, "far")


async def test_accepting_writes_the_number_and_the_evidence(hass, door):
    await _measured(hass, door)
    recorder = SimpleNamespace(store=_Store())

    await wizard.accept(hass, ENTRY, recorder)

    written = recorder.store.written
    assert written["face_detect_size"] == min(FACE_SCORE_SIZES)
    assert 0.0 < written["face_detect_threshold"] < 0.9
    evidence = written["face_detect_calibration"]
    assert evidence["near_frames"] == 20 and evidence["far_frames"] == 20
    assert evidence["why"] and evidence["at"]
    assert "by_size" in evidence and "ceiling" in evidence
    # And nothing is left to accept a second time.
    with pytest.raises(wizard.CalibrationError, match="no measurement"):
        await wizard.accept(hass, ENTRY, recorder)


async def test_accepting_a_refusal_writes_nothing_at_all(hass, door):
    door.rule = _seen
    await wizard.measure(hass, ENTRY, "near")
    door.rule = _seen  # nothing separates
    await wizard.measure(hass, ENTRY, "far")
    recorder = SimpleNamespace(store=_Store())

    with pytest.raises(wizard.CalibrationError, match="could be used"):
        await wizard.accept(hass, ENTRY, recorder)

    assert recorder.store.written == {}


async def test_accepting_with_nothing_measured_says_so(hass, door):
    recorder = SimpleNamespace(store=_Store())

    with pytest.raises(wizard.CalibrationError, match="no measurement"):
        await wizard.accept(hass, ENTRY, recorder)


async def test_a_half_finished_measurement_can_be_thrown_away(hass, door):
    door.rule = _seen
    await wizard.measure(hass, ENTRY, "near")

    wizard.forget(hass, ENTRY.entry_id)

    with pytest.raises(wizard.CalibrationError, match="close up first"):
        await wizard.measure(hass, ENTRY, "far")


async def test_a_worker_that_cannot_score_stops_the_calibration(hass, door):
    class _Broken:
        async def score(self, frames, sizes):
            raise door.client.ScoringFailed("the worker died")

    door.worker = _Broken()

    with pytest.raises(wizard.CalibrationError, match="the worker died"):
        await wizard.measure(hass, ENTRY, "near")


async def test_unloading_the_entry_throws_a_half_measurement_away(hass, door):
    # Otherwise the far phase of one run could be weighed against the near
    # phase of the run before a reload: two different takes, told apart by
    # nothing at all.
    from custom_components.imou_vd1_local import face

    door.rule = _seen
    await wizard.measure(hass, ENTRY, "near")

    await face.async_release(hass, ENTRY)

    with pytest.raises(wizard.CalibrationError, match="close up first"):
        await wizard.measure(hass, ENTRY, "far")


async def test_two_calibrations_of_one_peephole_do_not_both_wake_it(hass, door):
    # Two pages open on the same door, or one impatient second click: the
    # second must be turned away rather than take a second run of frames
    # off a battery for one measurement.
    import asyncio

    door.rule = _seen
    started = asyncio.Event()
    let_go = asyncio.Event()
    real = _Worker.score

    async def slow(self, frames, sizes):
        started.set()
        await let_go.wait()
        return await real(self, frames, sizes)

    door.worker.score = slow.__get__(door.worker, _Worker)
    first = asyncio.create_task(wizard.measure(hass, ENTRY, "near"))
    await started.wait()

    # Bounded on purpose. Without the guard this second call does not fail,
    # it *waits* -- behind the first one's frames -- and a test that hangs
    # tells a mutation run nothing at all.
    with pytest.raises(wizard.CalibrationError, match="already in hand"):
        await asyncio.wait_for(wizard.measure(hass, ENTRY, "near"), 2)

    let_go.set()
    await first
    assert door.closed == 1  # one take, not two


async def test_a_calibration_that_fails_does_not_block_the_next_one(hass, door):
    door.frames = 0
    door.rule = _seen

    with pytest.raises(wizard.CalibrationError, match="no picture"):
        await wizard.measure(hass, ENTRY, "near")

    door.frames = 20
    assert await wizard.measure(hass, ENTRY, "near")


async def test_a_peephole_reloaded_mid_measurement_writes_nothing(hass, door):
    # The take and the scoring are a minute or more together. A near phase
    # written down after a reload would later be weighed against a far
    # phase of a different runtime -- two runs told apart by nothing.
    door.rule = _seen

    class _Swapping(_Worker):
        async def score(self, frames, sizes):
            hass.data[DOMAIN] = {ENTRY.entry_id: SimpleNamespace(stream=object())}
            return await _Worker.score(self, frames, sizes)

    door.worker = _Swapping(door)

    with pytest.raises(wizard.CalibrationError, match="reloaded"):
        await wizard.measure(hass, ENTRY, "near")


async def test_a_peephole_that_leaves_always_on_video_mid_measurement(hass, door):
    door.rule = _seen

    class _Dozing(_Worker):
        async def score(self, frames, sizes):
            hass.data[POWER_MODE_DATA] = {ENTRY.entry_id: 0}
            return await _Worker.score(self, frames, sizes)

    door.worker = _Dozing(door)

    with pytest.raises(wizard.CalibrationError, match="left always-on video"):
        await wizard.measure(hass, ENTRY, "near")


# -- how far away, put to the two stands already taken -----------------------


def _standing(eyes_px, score=0.9, face_px=300.0):
    """Somebody seen, with their eyes this far apart in the source frame."""
    return lambda size: (score, face_px, eyes_px)


async def _stood(hass, door, near_eyes=120.0, far_eyes=24.0):
    """The two phases of a threshold calibration, with eyes in both.

    The far phase is a person standing at the end of the corridor, so it
    carries a face as surely as the near one does -- only smaller, and
    scored low enough that the threshold still separates.
    """
    door.rule = _standing(near_eyes)
    await wizard.measure(hass, ENTRY, "near")
    door.rule = _standing(far_eyes, score=0.1, face_px=40.0)
    await wizard.measure(hass, ENTRY, "far")


async def test_the_two_stands_already_taken_become_a_focal_length(hass, door):
    # 120 px at half a metre and 24 px at two and a half: 60 pixel-metres
    # both ways, so the two points describe one lens exactly.
    await _stood(hass, door)

    got = await wizard.how_far(hass, ENTRY, 0.5, 2.5)

    assert got["fit"]["focal_px"] == pytest.approx(60.0)
    assert got["fit"]["residual"] == pytest.approx(0.0, abs=1e-9)
    assert got["fit"]["good"] is True
    assert got["near"] == {"metres": 0.5, "eyes_px": 120.0}
    assert got["far"] == {"metres": 2.5, "eyes_px": 24.0}
    assert got["why"]


async def test_asking_how_far_before_anybody_stood_there_is_refused(hass, door):
    with pytest.raises(wizard.CalibrationError, match="no stand"):
        await wizard.how_far(hass, ENTRY, 0.5, 2.5)


async def test_asking_how_far_with_only_the_near_stand_taken_is_refused(hass, door):
    door.rule = _standing(120.0)
    await wizard.measure(hass, ENTRY, "near")

    with pytest.raises(wizard.CalibrationError, match="no stand"):
        await wizard.how_far(hass, ENTRY, 0.5, 2.5)


async def test_a_far_stand_no_further_away_than_the_near_one_is_refused(hass, door):
    await _stood(hass, door)

    with pytest.raises(wizard.CalibrationError, match="further away"):
        await wizard.how_far(hass, ENTRY, 2.5, 2.5)


@pytest.mark.parametrize(
    "near, far",
    [(0.0, 2.5), (-1.0, 2.5), (0.5, 500.0), (0.001, 2.5), ("far", 2.5)],
)
async def test_a_distance_nobody_stood_at_is_refused(hass, door, near, far):
    await _stood(hass, door)

    with pytest.raises(wizard.CalibrationError, match="stood at"):
        await wizard.how_far(hass, ENTRY, near, far)


async def test_eyes_too_close_together_to_divide_by_are_a_refusal(hass, door):
    # Four pixels apart at the far end: one pixel of landmark error is a
    # quarter of the answer, and the answer is shown to a tenth of a metre.
    await _stood(hass, door, far_eyes=4.0)

    got = await wizard.how_far(hass, ENTRY, 0.5, 2.5)

    assert got["fit"] is None
    assert got["why"]


async def test_two_stands_that_do_not_describe_one_lens_are_refused(hass, door):
    # 120 px at half a metre and 100 px at two and a half: whoever walked
    # away hardly got smaller, so one of the four numbers is not what it
    # says it is, and which one cannot be told from here.
    await _stood(hass, door, far_eyes=100.0)

    got = await wizard.how_far(hass, ENTRY, 0.5, 2.5)

    assert got["fit"]["good"] is False
    assert got["fit"]["residual"] > 0.15


async def test_the_fit_is_taken_at_the_size_the_threshold_was_measured_at(hass, door):
    # The eye spacing is in the source frame either way, but the size that
    # separated is the one whose readings are known to be of the face.
    await _stood(hass, door)

    got = await wizard.how_far(hass, ENTRY, 0.5, 2.5)

    assert got["size"] == min(FACE_SCORE_SIZES)


async def test_accepting_writes_the_fitted_distance_beside_the_threshold(hass, door):
    await _stood(hass, door)
    await wizard.how_far(hass, ENTRY, 0.5, 2.5)
    recorder = SimpleNamespace(store=_Store())

    await wizard.accept(hass, ENTRY, recorder)

    written = recorder.store.written["face_distance_fit"]
    assert written["focal_px"] == pytest.approx(60.0)
    assert written["residual"] == pytest.approx(0.0, abs=1e-9)
    assert written["points"] == 2
    assert written["near_metres"] == 0.5 and written["far_metres"] == 2.5
    assert written["near_eyes_px"] == 120.0 and written["far_eyes_px"] == 24.0
    assert written["at"]


async def test_a_distance_that_did_not_fit_is_never_written(hass, door):
    await _stood(hass, door, far_eyes=100.0)
    await wizard.how_far(hass, ENTRY, 0.5, 2.5)
    recorder = SimpleNamespace(store=_Store())

    await wizard.accept(hass, ENTRY, recorder)

    assert "face_distance_fit" not in recorder.store.written
    assert recorder.store.written["face_detect_threshold"]  # the rest stands


async def test_a_calibration_nobody_put_a_distance_to_writes_no_fit(hass, door):
    await _measured(hass, door)
    recorder = SimpleNamespace(store=_Store())

    await wizard.accept(hass, ENTRY, recorder)

    assert "face_distance_fit" not in recorder.store.written


async def test_the_fitted_distance_can_be_thrown_away(hass, door):
    recorder = SimpleNamespace(store=_Store())

    await wizard.forget_distance(hass, ENTRY, recorder)

    assert recorder.store.written == {"face_distance_fit": None}


async def test_a_threshold_outside_what_may_be_set_is_never_written(hass, door):
    # The calibration is the one writer that does not pass through the
    # page's validation, so it carries the same bound itself.
    await _measured(hass, door)
    held = hass.data[wizard.FACE_CALIBRATION_DATA][ENTRY.entry_id]
    held.choice = dataclasses.replace(held.choice, threshold=0.05)
    recorder = SimpleNamespace(store=_Store())

    with pytest.raises(wizard.CalibrationError, match="outside what may be set"):
        await wizard.accept(hass, ENTRY, recorder)

    assert recorder.store.written == {}
