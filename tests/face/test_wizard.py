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


# -- how sure before a name is said -------------------------------------------


class _Watcher:
    """A worker that answers a scripted set of faces, frame by frame."""

    def __init__(self, script, live=0.9) -> None:
        self.script = list(script)
        self.asked: list[int] = []
        self.live = live
        #: Which call to lose, counting from one. A batch in the middle,
        #: so that what is lost is a hole and not an end.
        self.fail_on = 0

    async def watch(self, frames, detect=None):
        self.asked.append(len(frames))
        if len(self.asked) == self.fail_on:
            raise RuntimeError("the models are gone")
        boxes, vectors = [], []
        for _ in frames:
            faces = self.script.pop(0) if self.script else []
            boxes.append([[*box, 0.9, self.live] for box, _vector in faces])
            vectors.append([list(vector) for _box, vector in faces])
        return boxes, vectors


@pytest.fixture
def recorded(hass, tmp_path, monkeypatch, door):
    """A door with clips on its disk and the engine stood in for."""
    root = tmp_path / "clips"
    root.mkdir()
    made = SimpleNamespace(root=root, watcher=None, written=None, people={})

    class _Store:
        def people(self_):
            return [{"id": one} for one in sorted(made.people)]

        def vectors(self_, person_id):
            return made.people[person_id]

        async def async_set(self_, entry_id, changes):
            made.written = changes
            return {"ok": True, **changes}

    made.recorder = SimpleNamespace(root=lambda: root, store=_Store())

    # **A real clip on a real disk, listed by the real module.** This
    # fixture used to build a module of its own with a `clips` on it --
    # a function the integration does not have anywhere. The test and
    # the code agreed with each other, and on every real door the
    # calibration raised `AttributeError` before it read a thing.
    day = root / "2026-12-27"
    day.mkdir()
    (day / "12-04-11.mp4").write_bytes(b"")
    fake_replay = types.ModuleType("fake_replay")
    fake_replay.ReplayError = type("ReplayError", (Exception,), {})

    async def frames_of(path, most, seconds=30.0, width=640):
        return [FRAME] * most, [at / 10 for at in range(most)]

    fake_replay.frames_of = frames_of
    fake_people = types.ModuleType("fake_people")

    async def async_store(hass_):
        return _Store()

    fake_people.async_store = async_store

    from custom_components.imou_vd1_local.face import calibrate

    real_import = wizard._import

    async def _import(hass_, name):
        if name == "..retention":
            from custom_components.imou_vd1_local import retention

            return retention
        if name == ".replay":
            return fake_replay
        if name == "..people":
            return fake_people
        if name == ".calibrate":
            return calibrate
        if name == ".client":
            client = types.ModuleType("fake_client")
            client.Worker = lambda hass__: made.watcher
            return client
        return await real_import(hass_, name)

    monkeypatch.setattr(wizard, "_import", _import)
    monkeypatch.setattr(wizard, "_measured_at", AsyncMock(return_value=None))
    monkeypatch.setattr(wizard, "FRAMES_EACH", 8)
    return made


def _walk(vector, many=8, drift=0.0):
    """One person walking: a box that carries over, frame after frame."""
    return [
        [([10.0 + at * 2, 10.0, 40.0, 40.0], [vector[0] + at * drift, vector[1]])]
        for at in range(many)
    ]


async def test_nothing_is_measured_from_too_little(hass, recorded):
    """One person, one approach: not enough of either kind to say anything.

    And that is the answer -- a door with nothing to learn from must not
    be handed a number, which is exactly how the 75 nobody measured came
    to be there.
    """
    recorded.watcher = _Watcher(_walk([1.0, 0.0]))
    from custom_components.imou_vd1_local.face import asking

    asking.shared(hass).worker = recorded.watcher

    bars = await wizard.measure_bars(hass, ENTRY, recorded.recorder)

    assert not bars.measured
    assert "too little to measure" in bars.why


async def test_the_frames_go_to_the_worker_a_few_at_a_time(hass, recorded):
    """A look carries a vector a face, so its answer has a size."""
    recorded.watcher = _Watcher(_walk([1.0, 0.0]))
    from custom_components.imou_vd1_local.face import asking

    asking.shared(hass).worker = recorded.watcher

    await wizard.measure_bars(hass, ENTRY, recorded.recorder)

    assert recorded.watcher.asked
    assert max(recorded.watcher.asked) <= wizard.AT_A_TIME


async def test_accepting_nothing_measured_is_refused(hass, recorded):
    recorded.watcher = _Watcher(_walk([1.0, 0.0]))
    from custom_components.imou_vd1_local.face import asking

    asking.shared(hass).worker = recorded.watcher
    await wizard.measure_bars(hass, ENTRY, recorded.recorder)

    with pytest.raises(wizard.CalibrationError, match="nothing was measured"):
        await wizard.accept_bars(hass, ENTRY, recorded.recorder)

    assert recorded.written is None


async def test_accepting_before_measuring_is_refused(hass, recorded):
    with pytest.raises(wizard.CalibrationError, match="no measurement"):
        await wizard.accept_bars(hass, ENTRY, recorded.recorder)


async def test_the_enrolled_photographs_are_weighed_too(hass, recorded):
    """Two photographs of one person, and of another: the strongest labels
    there are, and they cost nothing to collect.
    """
    recorded.people = {
        "a": [[1.0, 0.0], [0.99, 0.14], [0.98, 0.2]],
        "b": [[0.0, 1.0], [0.14, 0.99], [0.2, 0.98]],
    }
    recorded.watcher = _Watcher([])
    from custom_components.imou_vd1_local.face import asking

    asking.shared(hass).worker = recorded.watcher

    bars = await wizard.measure_bars(hass, ENTRY, recorded.recorder)

    assert bars.evidence["from_photos"]["same"] == 6, "three photographs each"
    assert bars.evidence["from_photos"]["others"] == 9, "every pair across"


async def test_what_is_measured_is_written_with_its_evidence(hass, recorded):
    """And a number somebody typed must never wear that evidence."""
    from custom_components.imou_vd1_local.face import asking, calibrate

    recorded.watcher = _Watcher([])
    asking.shared(hass).worker = recorded.watcher
    await wizard.measure_bars(hass, ENTRY, recorded.recorder)
    held = wizard._held(hass)[ENTRY.entry_id]
    held.bars = calibrate.Bars(52, 36, "because", {"same_pairs": 40})

    written = await wizard.accept_bars(hass, ENTRY, recorded.recorder)

    assert written["face_certain"] == 52
    assert written["face_doubt"] == 36
    kept = recorded.written["face_naming_calibration"]
    assert kept["why"] == "because" and kept["same_pairs"] == 40
    assert "at" in kept
    assert held.bars is None, "accepting twice would write it twice"


async def test_bars_that_the_page_would_refuse_are_never_written(hass, recorded):
    """One writer must not set what the other would have turned away."""
    from custom_components.imou_vd1_local.face import asking, calibrate

    recorded.watcher = _Watcher([])
    asking.shared(hass).worker = recorded.watcher
    await wizard.measure_bars(hass, ENTRY, recorded.recorder)
    wizard._held(hass)[ENTRY.entry_id].bars = calibrate.Bars(30, 60, "upside down", {})

    with pytest.raises(wizard.CalibrationError, match="outside what may be set"):
        await wizard.accept_bars(hass, ENTRY, recorded.recorder)

    assert recorded.written is None


async def test_a_face_the_spoof_model_refused_is_not_calibrated_on(hass, recorded):
    """A photograph of a resident held up at the door looks like that
    resident.

    So it would be labelled as them and counted among the faces the upper
    bar has to admit -- dragging that bar down towards what a photograph
    scores, which is the one direction nobody should be able to push it
    from outside. Found by a security reading of this file.
    """
    from custom_components.imou_vd1_local.const import FACE_LIVE_ENOUGH
    from custom_components.imou_vd1_local.face import asking

    recorded.people = {"a": [[1.0, 0.0]]}
    recorded.watcher = _Watcher(_walk([1.0, 0.0]), live=FACE_LIVE_ENOUGH - 0.01)
    asking.shared(hass).worker = recorded.watcher

    bars = await wizard.measure_bars(hass, ENTRY, recorded.recorder)

    assert bars.evidence["from_clips"] == {"same": 0, "others": 0}


async def test_a_face_nobody_could_weigh_is_not_calibrated_on(hass, recorded):
    """``-1`` is "nothing could be said", and unknown is not vouched for."""
    from custom_components.imou_vd1_local.face import asking

    recorded.people = {"a": [[1.0, 0.0]]}
    recorded.watcher = _Watcher(_walk([1.0, 0.0]), live=-1.0)
    asking.shared(hass).worker = recorded.watcher

    bars = await wizard.measure_bars(hass, ENTRY, recorded.recorder)

    assert bars.evidence["from_clips"] == {"same": 0, "others": 0}


async def test_a_batch_that_failed_does_not_join_two_tracks(
    hass, recorded, monkeypatch
):
    """The frame after a hole must not sit beside the frame before it.

    Here an enrolled person walks, a batch is lost, and somebody else
    walks through the same part of the picture. Joined across the hole
    they would be one track, and the second person's faces would be
    labelled as the first -- which is a stranger's face counted among
    those the upper bar has to admit. A track is one person only while
    nothing is missing from it.
    """
    from custom_components.imou_vd1_local.face import asking

    monkeypatch.setattr(wizard, "FRAMES_EACH", 12)
    recorded.people = {"a": [[1.0, 0.0]]}
    # Four frames of the enrolled person, then four of somebody else in
    # the same place. The middle batch is lost between them.
    recorded.watcher = _Watcher(
        _walk([1.0, 0.0], many=4) + _walk([0.0, 1.0], many=4)
    )
    recorded.watcher.fail_on = 2
    asking.shared(hass).worker = recorded.watcher

    bars = await wizard.measure_bars(hass, ENTRY, recorded.recorder)

    # Only the four faces that really are the enrolled person. Joined
    # across the hole it would have been eight.
    assert bars.evidence["from_clips"]["same"] == 4
