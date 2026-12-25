"""The gate: what may stop the peephole being asked, and what may never.

The rule under test, and the reason this file exists, is the one in
charge.py: **only a positive, measured signal refuses. Silence never does.**
A front door that goes blind because the integration was unsure is the one
failure here that cannot be walked back, so the first section below sweeps
every shape of ignorance there is and insists the answer is None every time.

The rest is the other direction: when something really was measured, the
refusal has to be immediate and in words, because what it replaces is
twenty-eight seconds of spinner and a 5XX with nothing in it.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from homeassistant.helpers.dispatcher import async_dispatcher_connect

from custom_components.imou_vd1_local import charge as charge_module
from custom_components.imou_vd1_local import local_stream as local_stream_module
from custom_components.imou_vd1_local.charge import (
    EVENT_MODE_CHANGED,
    Gate,
    PROP_BATTERY_INFO,
    Refused,
    describe,
    plainly,
)
from custom_components.imou_vd1_local.const import (
    ATTR_BLOCKED,
    EVENT_RECORDING_FAILED,
    GATE_FAILURES,
    GATE_SHUT_FOR,
    SIGNAL_SUPPLY_CHANGED,
    STARTUP_BUDGET,
)
from custom_components.imou_vd1_local.http_view import VD1StreamView
from custom_components.imou_vd1_local.local_stream import VD1Stream
from custom_components.imou_vd1_local.push import _dispatch, _signal
from custom_components.imou_vd1_local.recorder import VD1Recorder
from custom_components.imou_vd1_local.store import VD1Store


class Clock:
    """A clock the tests move by hand, rather than sleeping on."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def gate(clock: Clock) -> Gate:
    return Gate(clock=clock)


def shut(gate: Gate) -> None:
    """Shut the gate the only way it can be shut: by measured failures."""
    for _ in range(GATE_FAILURES):
        gate.start_failed("opening the local stream")


# ===========================================================================
# Not knowing never refuses
# ===========================================================================


def test_a_gate_that_has_heard_nothing_at_all_lets_everything_through(gate):
    assert gate.excuse() is None
    assert gate.charging is None
    gate.check()  # raises nothing


# Every power message this peephole declares, the two that were really seen
# on 25 December, the older wording Imou uses elsewhere, and a few nobody has
# ever seen -- because the point is that *recognising* a name is not what
# refuses. Only a recorded meaning is, and none of these has one.
POWER_NAMES = [
    "power.battery.full",
    "power.battery.low",
    "power.mode.changed",
    "power.battery.info",
    "power.mode.mode",
    "power.sleep.preview",
    "power.outlet.read",
    "power.charging.started",
    "power.supply.adapter",
    "power.dismount.detected",
]


@pytest.mark.parametrize("name", POWER_NAMES)
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"outputData": {}},
        {"outputData": {"status": 1}},
        {"outputData": {"status": 0}},
        {"outputData": {"charging": True}},
        {"outputData": [{"type": 1, "category": 1, "elecPercent": 100}]},
        {"outputData": None},
    ],
)
def test_no_power_message_refuses_anything_on_its_own(gate, name, body):
    assert gate.heard(name, body) is True
    assert gate.excuse() is None
    assert gate.charging is None


@pytest.mark.parametrize("name", ["detection.motion.detected", "iotEvent", "", "131330"])
def test_a_message_outside_the_power_domain_is_not_the_gates_business(gate, name):
    assert gate.heard(name, {"outputData": {"charging": True}}) is False
    assert gate.excuse() is None


# Every shape of battery report that could plausibly turn up, including the
# one the library documents and several that are nonsense. None of them is
# allowed to shut the door while nobody has recorded what the fields mean.
BATTERY_SHAPES = [
    [],
    [{"category": 1, "type": 0, "elecPercent": 100}],
    [{"category": 1, "type": 1, "elecPercent": 42}],
    [{"type": 2, "elecPercent": 7}],
    [{"category": 1, "type": 0, "elecPercent": 100}, {"category": 2, "type": 1}],
    [{"charging": True}],
    [{"state": "charging"}],
    {"category": 1},
    "charging",
    None,
    0,
    [None, 3, "x"],
]


@pytest.mark.parametrize("info", BATTERY_SHAPES)
def test_a_battery_report_of_any_shape_refuses_nothing_while_unread(gate, info):
    gate.reported({PROP_BATTERY_INFO: info})
    assert gate.excuse() is None
    assert gate.charging is None


def test_a_report_without_the_battery_property_is_passed_over(gate, caplog):
    with caplog.at_level(logging.WARNING):
        gate.reported({"detection.motion.enabled": True})
    assert gate.excuse() is None
    assert "detection.motion.enabled" not in caplog.text


# ===========================================================================
# Once somebody has read a real charging peephole
# ===========================================================================


@pytest.fixture
def field(monkeypatch):
    """Stand in for the reading nobody has taken yet: ``type`` says it."""
    monkeypatch.setattr(
        charge_module, "CHARGE_FIELD", ("type", {1: True, 0: False})
    )


def test_a_row_that_says_charging_shuts_the_gate(gate, field):
    gate.reported({PROP_BATTERY_INFO: [{"category": 1, "type": 1, "elecPercent": 80}]})
    assert gate.charging is True
    assert "charger" in gate.excuse()
    with pytest.raises(Refused):
        gate.check()


def test_a_row_that_says_it_is_back_on_its_battery_opens_it_again(gate, field):
    gate.reported({PROP_BATTERY_INFO: [{"type": 1}]})
    gate.reported({PROP_BATTERY_INFO: [{"type": 0}]})
    assert gate.charging is False
    assert gate.excuse() is None


def test_one_battery_charging_outweighs_the_others(gate, field):
    gate.reported({PROP_BATTERY_INFO: [{"type": 0}, {"type": 1}, {"type": 0}]})
    assert gate.charging is True


@pytest.mark.parametrize("row", [{}, {"category": 1}, {"type": 9}, {"type": "1"}, 5])
def test_a_row_that_does_not_answer_leaves_the_belief_alone(gate, field, row):
    gate.reported({PROP_BATTERY_INFO: [{"type": 1}]})
    gate.reported({PROP_BATTERY_INFO: [row]})
    # Still charging: a row that says nothing is not a row that says no.
    assert gate.charging is True


@pytest.mark.parametrize("value", [9, "1", None, True])
def test_a_value_nobody_has_recorded_is_read_as_neither(gate, field, value):
    gate.reported({PROP_BATTERY_INFO: [{"type": value}]})
    assert gate.charging is None
    assert gate.excuse() is None


def test_a_push_the_table_names_decides_it(gate, monkeypatch):
    monkeypatch.setattr(
        charge_module, "CHARGE_SAYS", {"power.supply.adapter": True}
    )
    gate.heard("power.supply.adapter", {})
    assert gate.charging is True
    assert "charger" in gate.excuse()


def test_a_supply_change_drops_whatever_was_believed(gate, field):
    gate.reported({PROP_BATTERY_INFO: [{"type": 1}]})
    assert gate.charging is True
    gate.heard(EVENT_MODE_CHANGED, {})
    # The supply moved, so what was believed is about the supply before it.
    assert gate.charging is None
    assert gate.excuse() is None


def test_being_on_charge_outranks_a_countdown(gate, field):
    shut(gate)
    gate.reported({PROP_BATTERY_INFO: [{"type": 1}]})
    assert "charger" in gate.excuse()


# ===========================================================================
# What we measured ourselves
# ===========================================================================


@pytest.mark.parametrize("failures", range(0, GATE_FAILURES * 3 + 1))
def test_the_gate_shuts_exactly_when_the_failures_reach_the_bar(clock, failures):
    gate = Gate(clock=clock)
    for _ in range(failures):
        gate.start_failed("opening the local stream")
    assert (gate.excuse() is not None) is (failures >= GATE_FAILURES)


def test_a_shut_gate_says_where_the_run_died(gate):
    shut(gate)
    why = gate.excuse()
    assert "no pictures" in why
    assert "opening the local stream" in why


@pytest.mark.parametrize("waited", [0.0, 1.0, GATE_SHUT_FOR - 0.1])
def test_it_stays_shut_for_as_long_as_it_said(gate, clock, waited):
    shut(gate)
    clock.now += waited
    assert gate.excuse() is not None


@pytest.mark.parametrize("waited", [GATE_SHUT_FOR, GATE_SHUT_FOR + 60])
def test_it_opens_again_by_itself_with_nobody_pressing_anything(gate, clock, waited):
    shut(gate)
    clock.now += waited
    assert gate.excuse() is None


def test_the_countdown_it_shows_runs_down(gate, clock):
    shut(gate)
    first = gate.excuse()
    clock.now += GATE_SHUT_FOR / 2
    assert gate.excuse() != first


def test_a_picture_opens_it_at_once(gate):
    shut(gate)
    gate.pictures_arrived()
    assert gate.excuse() is None


def test_a_picture_forgets_the_failures_that_came_before_it(gate):
    for _ in range(GATE_FAILURES * 2):
        gate.start_failed("opening the local stream")
    gate.pictures_arrived()
    # The count starts again: one failure must not shut it on its own.
    gate.start_failed("opening the local stream")
    assert (gate.excuse() is None) is (GATE_FAILURES > 1)


def test_shutting_it_twice_over_does_not_bury_the_log(gate, caplog):
    with caplog.at_level(logging.WARNING):
        for _ in range(GATE_FAILURES + 20):
            gate.start_failed("opening the local stream")
    assert caplog.text.count("sent no pictures") == 1


# ===========================================================================
# Learning what a charging peephole reports, without carrying a secret out
# ===========================================================================


def test_a_shape_is_written_down_once(gate, caplog):
    with caplog.at_level(logging.WARNING):
        for _ in range(10):
            gate.reported({PROP_BATTERY_INFO: [{"category": 1, "type": 0}]})
    assert caplog.text.count(PROP_BATTERY_INFO) == 1


def test_a_shape_that_changed_is_written_down_again(gate, caplog):
    with caplog.at_level(logging.WARNING):
        gate.reported({PROP_BATTERY_INFO: [{"category": 1, "type": 0}]})
        gate.reported({PROP_BATTERY_INFO: [{"category": 1, "type": 1}]})
    assert caplog.text.count(PROP_BATTERY_INFO) == 2


def test_the_shapes_remembered_stay_bounded(gate):
    for number in range(charge_module.MAX_SHAPES * 3):
        gate.reported({PROP_BATTERY_INFO: [{"n": number}]})
    assert len(gate._shapes) <= charge_module.MAX_SHAPES


# Things that must never be copied out of a push and into a log: a play
# token opens the peephole's video, a URL carries one, and a password is a
# password. They are fed in as every kind of field a report could hold.
SECRETS = [
    "eyJhbGciOiJIUzI1NiJ9.aaaaaaaaaaaaaaaaaaaa",
    "https://openapi.easy4ip.com/x?token=abc123",
    "hunter2",
    "TESTVD1000012345",
]


@pytest.mark.parametrize("secret", SECRETS)
@pytest.mark.parametrize(
    "wrap",
    [
        lambda s: {"token": s},
        lambda s: [{"url": s}],
        lambda s: {"a": {"b": {"c": s}}},
        lambda s: [s],
        lambda s: s,
    ],
)
def test_nothing_that_could_be_a_secret_reaches_the_log(gate, caplog, secret, wrap):
    with caplog.at_level(logging.DEBUG):
        gate.heard("power.battery.full", {"outputData": wrap(secret)})
        gate.reported({PROP_BATTERY_INFO: wrap(secret)})
    assert secret not in caplog.text


@pytest.mark.parametrize(
    "name",
    [
        "power.battery.info\nWARNING forged line",
        "power.battery.info\r\n2026-12-25 ERROR",
        "power.battery." + "x" * 500,
    ],
)
def test_a_name_off_the_wire_cannot_write_its_own_line(gate, caplog, name):
    with caplog.at_level(logging.WARNING):
        gate.heard(name, {"outputData": {"a": 1}})
    assert len(caplog.records) == 1
    written = caplog.records[0].getMessage()
    # The words survive -- that is the point of writing it down -- but not
    # the line breaks that would have made them look like a line of their
    # own, nor more of the name than any real one has.
    assert "\n" not in written and "\r" not in written
    assert len(written) < len(name) + 200


@pytest.mark.parametrize(
    ("value", "written"),
    [
        (None, "none"),
        (True, "true"),
        (False, "false"),
        (0, "0"),
        (-7, "-7"),
        (999_999, "number"),
        (1.5, "number"),
        ("anything", "text"),
        ({"b": 1, "a": 2}, "{a=2, b=1}"),
        ([1, 2], "[1, 2]"),
        ((1,), "[1]"),
        ({1: 2}, "{1=2}"),
        (object, "type"),
    ],
)
def test_a_value_is_written_down_as_what_it_is_shaped_like(value, written):
    assert describe(value) == written


def test_a_shape_too_deep_to_be_a_battery_row_stops_being_followed():
    assert "..." in describe({"a": {"b": {"c": {"d": 1}}}})


@pytest.mark.parametrize(
    ("given", "want"),
    [
        ("power.battery.info", "power.battery.info"),
        ("a\nb", "a?b"),
        ("a b", "a?b"),
        (12, "12"),
    ],
)
def test_a_name_is_cut_down_to_what_may_go_in_a_log(given, want):
    assert plainly(given) == want


# ===========================================================================
# The live view: refused at once, and in words
# ===========================================================================


def a_stream(gate=None, loop=None):
    return VD1Stream(
        loop,
        host_getter=None,
        password_getter=None,
        waker=None,
        cooldown=1,
        wake_gate=None,
        gate=gate,
    )


async def waiting(live, chunks) -> bool:
    """True when a subscription is waiting for a picture rather than
    refusing: nothing arrives, and nothing is raised either.

    Leaving goes through the same door a real viewer leaves by, so the
    cool-down it opens is let go of here rather than left running.
    """
    try:
        await asyncio.wait_for(anext(chunks), 0.02)
        return False
    except asyncio.TimeoutError:
        return True
    finally:
        if live._cooldown_task is not None:
            live._cooldown_task.cancel()
            live._cooldown_task = None


async def test_a_live_view_is_refused_at_once_and_in_words(gate):
    shut(gate)
    live = a_stream(gate, asyncio.get_running_loop())
    with pytest.raises(Refused) as refusal:
        await anext(live.subscribe())
    assert "no pictures" in refusal.value.why


async def test_a_stream_with_no_gate_at_all_refuses_nothing():
    live = a_stream(None, asyncio.get_running_loop())
    live._ffmpeg = object()  # a pipeline already up: nothing to start
    assert await waiting(live, live.subscribe())


async def test_a_reader_joining_a_running_pipeline_is_never_turned_away(gate):
    shut(gate)
    live = a_stream(gate, asyncio.get_running_loop())
    live._ffmpeg = object()
    # Pictures are flowing: whatever the gate believes, the door is visible.
    assert await waiting(live, live.subscribe())


async def test_a_warm_up_is_not_even_begun_while_the_gate_is_shut(gate):
    shut(gate)
    live = a_stream(gate, asyncio.get_running_loop())
    assert await live.async_prewarm(timeout=0.0) is False
    assert live._prewarm is None  # nothing started, nothing held


async def test_a_warm_up_runs_as_usual_when_the_gate_is_open():
    live = a_stream(Gate(), asyncio.get_running_loop())
    live._streaming = True
    live._ffmpeg = object()
    assert await live.async_prewarm(timeout=0.0) is True
    live._prewarm.cancel()


# ===========================================================================
# A run that came to nothing, and one that did not
# ===========================================================================


class FakeProc:
    def __init__(self) -> None:
        self.killed = False

    def terminate(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        return 0


async def test_a_run_that_produced_no_picture_at_all_is_counted(gate, clock):
    live = a_stream(gate)
    live._pipeline_since = clock.now
    live._phase = "opening the local stream"
    for _ in range(GATE_FAILURES):
        live._pipeline_since = clock.now
        live._streaming = False
        await live._stop()
    assert gate.excuse() is not None


async def test_a_run_that_produced_pictures_is_not_counted(gate, clock):
    live = a_stream(gate)
    for _ in range(GATE_FAILURES * 3):
        live._pipeline_since = clock.now
        live._streaming = True
        await live._stop()
    assert gate.excuse() is None


async def test_unloading_the_integration_is_not_a_failure(gate, clock):
    live = a_stream(gate)
    for _ in range(GATE_FAILURES * 3):
        live._pipeline_since = clock.now
        live._streaming = False
        live._closed = True
        await live._stop()
    assert gate.excuse() is None


async def test_a_start_that_never_reached_a_pipeline_is_not_counted(gate):
    live = a_stream(gate)
    for _ in range(GATE_FAILURES * 3):
        live._pipeline_since = 0.0  # no ffmpeg was ever spawned
        live._streaming = False
        await live._stop()
    assert gate.excuse() is None


# ===========================================================================
# The watchdog that was missing, and the eleven hours it cost
# ===========================================================================


@pytest.mark.parametrize(
    ("waited", "torn_down"),
    [(0.0, False), (STARTUP_BUDGET / 2, False), (STARTUP_BUDGET + 1, True)],
)
async def test_a_run_that_never_speaks_is_torn_down_once_its_budget_is_gone(
    monkeypatch, waited, torn_down
):
    loop = asyncio.get_running_loop()
    live = a_stream(Gate(), loop)
    proc = FakeProc()
    live._ffmpeg = proc
    live._streaming = False
    live._phase = "opening the local stream"
    live._pipeline_since = 100.0

    monkeypatch.setattr(
        "custom_components.imou_vd1_local.local_stream.time.monotonic",
        lambda: 100.0 + waited,
    )
    # The watchdog's own two-second wait, made instant without taking the
    # real one away from the test around it.
    slept = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda _s: slept(0))

    watcher = loop.create_task(live._watch_stall(proc))
    for _ in range(12):
        if watcher.done():
            break
        await slept(0)
    monkeypatch.undo()
    if not watcher.done():
        watcher.cancel()
    assert (live._ffmpeg is None) is torn_down


# ===========================================================================
# What the owner asked for: no recordings while the peephole is away
# ===========================================================================


DEVICE_ID = "TESTVD1000012345"


@pytest.fixture
async def recorder(hass, entry, tmp_path, gate):
    """A recorder whose peephole is behind the gate."""
    hass.config.media_dirs = {"local": str(tmp_path)}
    store = VD1Store(hass)
    await store.async_load()
    runtime = SimpleNamespace(
        stream=SimpleNamespace(async_prewarm=AsyncMock(return_value=True)),
        stream_url="http://127.0.0.1/main",
        assistant_url="http://127.0.0.1/assistant",
        coordinator=SimpleNamespace(
            device_id="DEV1", data=SimpleNamespace(device_name="Door Bell")
        ),
        gate=gate,
    )
    return VD1Recorder(hass, runtime, store, entry.entry_id), runtime


async def test_a_clip_is_given_up_at_once_while_the_peephole_is_shut_out(
    recorder, gate
):
    rec, runtime = recorder
    shut(gate)
    assert await rec.async_record(5) is None
    # Not one wake-up spent, and not seventy-five seconds of waiting first.
    assert runtime.stream.async_prewarm.await_count == 0
    assert "no pictures" in rec.status()["last_error"]


async def test_the_reason_a_clip_was_given_up_reaches_the_automations(
    hass, recorder, gate
):
    rec, _runtime = recorder
    shut(gate)
    told: list[dict] = []
    hass.bus.async_listen(EVENT_RECORDING_FAILED, lambda event: told.append(event.data))
    await rec.async_record(5)
    await hass.async_block_till_done()
    assert told and "no pictures" in told[0]["reason"]


async def test_a_clip_is_attempted_as_usual_when_nothing_is_known(recorder):
    rec, runtime = recorder
    await rec.async_record(5)
    assert runtime.stream.async_prewarm.await_count == 1


async def test_recording_resumes_by_itself_once_the_gate_opens(
    recorder, gate, clock
):
    rec, runtime = recorder
    shut(gate)
    await rec.async_record(5)
    clock.now += GATE_SHUT_FOR
    await rec.async_record(5)
    assert runtime.stream.async_prewarm.await_count == 1


# ===========================================================================
# The push stream, which is where all of this is learned
# ===========================================================================


@pytest.fixture
def coordinator():
    return SimpleNamespace(apply_push_status=Mock())


def a_report(properties: dict) -> dict:
    return {
        "deviceId": DEVICE_ID,
        "msgType": "device.property.report",
        "properties": properties,
    }


async def test_the_free_battery_report_reaches_the_gate(hass, coordinator, gate, field):
    _dispatch(hass, coordinator, DEVICE_ID, a_report({PROP_BATTERY_INFO: [{"type": 1}]}), gate)
    assert gate.charging is True


async def test_a_power_message_is_no_longer_thrown_away_as_unhandled(
    hass, coordinator, gate, caplog
):
    with caplog.at_level(logging.WARNING):
        _dispatch(
            hass,
            coordinator,
            DEVICE_ID,
            {"deviceId": DEVICE_ID, "msgType": "power.battery.full", "outputData": {}},
            gate,
        )
    assert "unhandled push" not in caplog.text


@pytest.mark.parametrize(
    "msg_type", ["power.battery.full", "power.battery.low", EVENT_MODE_CHANGED]
)
async def test_a_power_message_never_sets_the_motion_sensor(
    hass, coordinator, gate, msg_type
):
    seen: list = []
    async_dispatcher_connect(
        hass, _signal("imou_vd1_local_motion", DEVICE_ID), seen.append
    )
    _dispatch(
        hass, coordinator, DEVICE_ID, {"deviceId": DEVICE_ID, "msgType": msg_type}, gate
    )
    await hass.async_block_till_done()
    assert not seen


async def test_a_supply_change_asks_the_switch_to_look_again(hass, coordinator, gate):
    asked: list = []
    async_dispatcher_connect(
        hass, _signal(SIGNAL_SUPPLY_CHANGED, DEVICE_ID), lambda: asked.append(1)
    )
    _dispatch(
        hass,
        coordinator,
        DEVICE_ID,
        {"deviceId": DEVICE_ID, "msgType": EVENT_MODE_CHANGED},
        gate,
    )
    await hass.async_block_till_done()
    assert asked


async def test_a_push_with_no_gate_behind_it_still_works(hass, coordinator):
    _dispatch(hass, coordinator, DEVICE_ID, a_report({"status": "sleep"}), None)
    coordinator.apply_push_status.assert_called_once_with("sleep")


# ===========================================================================
# And what a reader of the stream is actually handed
# ===========================================================================


async def test_the_reason_reaches_whoever_asked_for_the_video(gate):
    shut(gate)
    view = VD1StreamView("a-token", a_stream(gate, asyncio.get_running_loop()))
    request = SimpleNamespace(remote="127.0.0.1", query={})
    with pytest.raises(web.HTTPServiceUnavailable) as answer:
        await view.get(request)
    assert "no pictures" in answer.value.text


async def test_a_caller_from_outside_learns_nothing_at_all(gate):
    shut(gate)
    view = VD1StreamView("a-token", a_stream(gate, asyncio.get_running_loop()))
    # A genuinely public address: Python counts the documentation ranges
    # (203.0.113.0/24 among them) as private, so one of those would have
    # been let straight through and proved nothing.
    request = SimpleNamespace(remote="8.8.8.8", query={})
    # Still a 404 rather than the reason: the gate must not become a way of
    # asking the internet's questions about this door.
    with pytest.raises(web.HTTPNotFound):
        await view.get(request)


# ===========================================================================
# The awaits that had no bound, which is what the eleven hours were made of
# ===========================================================================


async def hangs(*_args, **_kwargs):
    await asyncio.Event().wait()


async def test_the_cloud_half_of_a_cold_start_cannot_hold_the_lock_for_ever(
    monkeypatch,
):
    """It runs with the pipeline lock held, so every other viewer is behind
    it. Three cloud calls live in there, thirty seconds each at worst."""
    live = VD1Stream(
        asyncio.get_running_loop(),
        host_getter=hangs,
        password_getter=hangs,
        waker=AsyncMock(),
        cooldown=1,
        wake_gate=lambda: True,
        gate=Gate(),
    )
    monkeypatch.setattr(local_stream_module, "CLOUD_STEP_TIMEOUT", 0.05)
    monkeypatch.setattr(VD1Stream, "_port_open", AsyncMock(return_value=True))
    with pytest.raises(RuntimeError) as gave_up:
        await asyncio.wait_for(live._start_pipeline(), 2)
    assert "cloud took longer" in str(gave_up.value)


async def test_a_connection_that_never_answers_is_given_up_on(monkeypatch):
    """``open_connection`` waits out the kernel's SYN retries -- minutes --
    against a peephole that has left the network, and the loop's own
    deadline is only looked at between attempts. A pump stuck there opens no
    session and reports no failure: silence with nothing in the log, which is
    exactly what the owner's log shows."""
    live = a_stream(Gate(), asyncio.get_running_loop())
    monkeypatch.setattr(local_stream_module, "CONNECT_TIMEOUT", 0.05)
    monkeypatch.setattr(VD1Stream, "_attempt_connect", hangs)
    with pytest.raises(OSError) as gave_up:
        await asyncio.wait_for(live._connect_stream("10.0.0.9", "pw"), 2)
    assert "granted no session" in str(gave_up.value)


# ===========================================================================
# A picture settles it
# ===========================================================================


class FakeStdout:
    def __init__(self, chunks) -> None:
        self._chunks = list(chunks)

    async def read(self, _size):
        return self._chunks.pop(0) if self._chunks else b""


async def test_a_picture_out_of_ffmpeg_opens_the_gate_again(gate, hass):
    shut(gate)
    live = a_stream(gate, asyncio.get_running_loop())
    proc = FakeProc()
    proc.stdout = FakeStdout([b"a picture"])
    live._ffmpeg = proc
    await live._fan_out(proc)
    await asyncio.sleep(0)
    assert gate.excuse() is None


# ===========================================================================
# Where the owner reads it
# ===========================================================================


@pytest.fixture
def camera_module(monkeypatch):
    """The camera module, which reaches for turbojpeg that is absent here."""
    jpeg = types.ModuleType("turbojpeg")
    jpeg.TurboJPEG = object
    monkeypatch.setitem(sys.modules, "turbojpeg", jpeg)
    from custom_components.imou_vd1_local import camera

    return camera


def a_camera(camera_module, gate):
    made = camera_module.VD1Camera.__new__(camera_module.VD1Camera)
    made._runtime = SimpleNamespace(
        stream=SimpleNamespace(is_waking=False), gate=gate
    )
    return made


def test_the_camera_says_why_the_doorway_is_not_there(camera_module, gate):
    shut(gate)
    said = a_camera(camera_module, gate).extra_state_attributes
    assert "no pictures" in said[ATTR_BLOCKED]


def test_the_camera_says_nothing_when_there_is_nothing_to_say(camera_module):
    assert ATTR_BLOCKED not in a_camera(camera_module, Gate()).extra_state_attributes


def test_the_camera_shows_the_waiting_rather_than_a_reason_while_it_comes_up(
    camera_module, gate
):
    shut(gate)
    coming = a_camera(camera_module, gate)
    coming._runtime.stream = SimpleNamespace(
        is_waking=True, wake_progress=40, phase="opening the local stream"
    )
    # A peephole that is coming up has nothing to excuse: the percentage is
    # the honest thing to show, and it is what the loading screen reads.
    assert ATTR_BLOCKED not in coming.extra_state_attributes


async def test_the_switch_goes_and_asks_when_the_supply_changed(hass):
    from custom_components.imou_vd1_local.switch import VD1AovSwitch

    made = VD1AovSwitch.__new__(VD1AovSwitch)
    made.hass = hass
    made._confirming = None
    made._on_supply_changed()
    assert made._confirming is not None
    made._confirming()


async def test_a_pipeline_starts_the_clock_its_budget_is_measured_from(monkeypatch):
    """The budget runs from ffmpeg, not from the wake-up: a peephole that
    took fifteen seconds to open its port would otherwise have spent the
    whole of it before a single byte could arrive."""
    import time

    async def host():
        return "10.0.0.9"

    async def password():
        return "pw"

    async def nothing(*_args, **_kwargs):
        return None

    live = VD1Stream(
        asyncio.get_running_loop(),
        host_getter=host,
        password_getter=password,
        waker=AsyncMock(),
        cooldown=1,
        wake_gate=lambda: True,
        gate=Gate(),
    )
    monkeypatch.setattr(VD1Stream, "_port_open", AsyncMock(return_value=True))
    for quiet in ("_log_ffmpeg", "_pump_dhav", "_watch_stall", "_fan_out"):
        monkeypatch.setattr(VD1Stream, quiet, nothing)
    monkeypatch.setattr(
        local_stream_module.asyncio,
        "create_subprocess_exec",
        AsyncMock(return_value=FakeProc()),
    )
    before = time.monotonic()
    await live._start_pipeline()
    await asyncio.sleep(0)
    assert live._pipeline_since >= before
    live._ffmpeg = None


# ===========================================================================
# The socket an abandoned attempt was using
# ===========================================================================


class FakePeephole:
    """Port 8086 in miniature: a Digest challenge, then a granted session."""

    def __init__(self) -> None:
        self.challenged = False
        self.granted = False
        self.server = None
        self.port = 0

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def _serve(self, reader, writer) -> None:
        await reader.read(4096)
        if not self.challenged:
            self.challenged = True
            writer.write(
                b"HTTP/1.1 401 Unauthorized\r\n"
                b'WWW-Authenticate: Digest realm="vd1", nonce="n0nce"\r\n\r\n'
            )
        else:
            self.granted = True
            writer.write(
                b"HTTP/1.1 200 OK\r\nSession-Id: 7\r\nPrivate-Length: 0\r\n\r\n"
            )
        await writer.drain()

    async def stop(self) -> None:
        self.server.close()
        await self.server.wait_closed()


async def test_a_session_that_was_granted_is_not_closed_behind_the_pump(
    monkeypatch, socket_enabled
):
    """The pump owns it from the moment it is handed over, and closes it
    with ``_close_session``. Closing it here would end the live view at the
    instant it began."""
    peephole = FakePeephole()
    await peephole.start()
    monkeypatch.setattr(local_stream_module, "VIDEO_PORT", peephole.port)
    live = a_stream(Gate(), asyncio.get_running_loop())
    try:
        _reader, writer = await live._connect_stream("127.0.0.1", "pw")
        assert peephole.granted
        assert live._opening is None
        assert not writer.is_closing()
        writer.close()
    finally:
        await peephole.stop()


async def test_a_connection_given_up_on_does_not_leave_its_socket_open(monkeypatch):
    """This peephole grants one session: a socket left behind by an attempt
    nobody waited for makes the next attempt fail too."""
    closed: list[int] = []

    async def opens_then_hangs(self, _host, _password):
        self._opening = SimpleNamespace(close=lambda: closed.append(1))
        await asyncio.Event().wait()

    live = a_stream(Gate(), asyncio.get_running_loop())
    monkeypatch.setattr(local_stream_module, "CONNECT_TIMEOUT", 0.05)
    monkeypatch.setattr(VD1Stream, "_attempt_connect", opens_then_hangs)
    with pytest.raises(OSError):
        await asyncio.wait_for(live._connect_stream("10.0.0.9", "pw"), 2)
    assert closed == [1]


class FakeWriter:
    def __init__(self) -> None:
        self.closed = False

    def write(self, _bytes) -> None:
        pass

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        pass


async def test_an_attempt_that_failed_does_not_leave_its_socket_open(monkeypatch):
    """Each retry opens another connection, and a peephole that grants one
    session at a time is not helped by a pile of half-open ones."""
    made: list[FakeWriter] = []

    async def opens(_host, _port):
        writer = FakeWriter()
        made.append(writer)
        return SimpleNamespace(), writer

    async def says_nothing(_reader):
        raise OSError("the peephole said nothing")

    live = a_stream(Gate(), asyncio.get_running_loop())
    slept = asyncio.sleep
    monkeypatch.setattr(local_stream_module, "CONNECT_TIMEOUT", 0.05)
    monkeypatch.setattr(local_stream_module.asyncio, "open_connection", opens)
    monkeypatch.setattr(local_stream_module.asyncio, "sleep", lambda _s: slept(0.01))
    monkeypatch.setattr(VD1Stream, "_read_headers", staticmethod(says_nothing))
    with pytest.raises(OSError):
        await live._attempt_connect("10.0.0.9", "pw")
    monkeypatch.undo()
    assert len(made) > 1
    assert all(writer.closed for writer in made)
