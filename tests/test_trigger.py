"""The built-in trigger: what it records, what it refuses to record, and
what it holds awake -- never for longer than it was asked to."""

from __future__ import annotations

import dataclasses

import asyncio
import sys
import types
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.components import persistent_notification as pn
from homeassistant.components.stream.const import (
    ATTR_STREAMS,
    DOMAIN as STREAM_DOMAIN,
)
from homeassistant.helpers.storage import Store
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.imou_vd1_local import trigger as trigger_module
from custom_components.imou_vd1_local.const import (
    DOMAIN,
    FACE_EVENT,
    FACE_PRIVATE,
    FACE_SIGNAL,
    PREWARM_GRACE,
)
from custom_components.imou_vd1_local.panel import PANEL_URL_PATH
from custom_components.imou_vd1_local.store import VD1Store
from custom_components.imou_vd1_local.trigger import (
    ARRIVAL_ID,
    HOLD_RENEW,
    SETTINGS_RECHECK,
    WARM_DATA,
    VD1Trigger,
    async_announce,
    warm_stream,
)

MAIN_URL = "http://127.0.0.1/api/imou_vd1_local/a-secret-token"
MOTION = "binary_sensor.motion"
DOOR = "binary_sensor.someone_at_the_door"
OTHER = "binary_sensor.the_other_one"


class FakeWarmStream:
    """Stands in for Home Assistant's own ``Stream``, kept warm by the hold.

    Copied from that class where it matters, and the places it is awkward are
    the places the real one is:

    * ``stop`` drops every output in one go and says ``cleanup`` to none of
      them -- which is the whole reason the hold may not call it;
    * ``stop`` only quits the worker thread when ``preload_stream`` is false,
      so ``thread_alive`` stays set otherwise, exactly as the real thread
      stays running;
    * ``remove_provider`` cleans up one output, drops it, and stops the
      stream only once nothing is left.

    ``dynamic_stream_settings`` is a plain mutable object because Home
    Assistant's ``DynamicStreamSettings`` is a plain mutable dataclass.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self.providers: list[str] = []
        self.removed: list[str] = []
        self.cleaned: list[str] = []
        self.started = 0
        self.stopped = 0
        self.thread_alive = False
        self.dynamic_stream_settings = SimpleNamespace(preload_stream=True)
        self._outputs: dict[str, Any] = {}

    def add_provider(self, fmt: str, timeout: int | None = None):
        self.providers.append(fmt)
        output = SimpleNamespace(
            name=fmt, last_segment=None, cleanup=lambda: self.cleaned.append(fmt)
        )
        self._outputs[fmt] = output
        return output

    def outputs(self) -> dict[str, Any]:
        return dict(self._outputs)

    def buffered(self, fmt: str = "hls") -> None:
        """A segment has landed, so there is something to look back on."""
        self._outputs[fmt].last_segment = object()

    def outputs_gone(self) -> None:
        """The outputs went some other way, and nothing said ``stop``."""
        self._outputs = {}

    async def remove_provider(self, provider) -> None:
        if provider.name in self._outputs:
            self._outputs[provider.name].cleanup()
            self.removed.append(provider.name)
            del self._outputs[provider.name]
        if not self._outputs:
            await self.stop()

    async def start(self) -> None:
        self.started += 1
        self.thread_alive = True

    async def stop(self) -> None:
        self.stopped += 1
        self._outputs = {}
        if not self.dynamic_stream_settings.preload_stream:
            self.thread_alive = False


class FakeRecorder:
    """Only what the trigger is allowed to ask of the real one."""

    def __init__(self, store: VD1Store) -> None:
        self.store = store
        self.records: list[int | None] = []
        self.stops = 0
        self.hold = False
        self.running = asyncio.Event()
        self.finish = asyncio.Event()
        # What the real recorder counts: a hold begun, a hold ended.
        self.holds = 0
        self.began = 0
        self.ended = 0
        # The segment loop: whether it runs, and how often it was asked.
        self.looping = False
        self.starts = 0
        self.halts = 0

    async def async_record(self, seconds: int | None = None):
        self.records.append(seconds)
        if self.hold:
            self.running.set()
            await self.finish.wait()
        return "a clip"

    async def async_stop(self) -> bool:
        # Like the real one: it stops the loop before the running clip.
        self.stops += 1
        await self.async_stop_continuous()
        self.finish.set()
        return True

    async def async_start_continuous(self) -> None:
        # Idempotent, like the real one: a loop already running is left be.
        self.starts += 1
        self.looping = True

    async def async_stop_continuous(self) -> None:
        self.halts += 1
        self.looping = False

    def hold_began(self) -> None:
        self.holds += 1
        self.began += 1

    def hold_ended(self) -> None:
        self.holds = max(0, self.holds - 1)
        self.ended += 1

    def source_url(self) -> str:
        return MAIN_URL


@pytest.fixture
def listed(hass):
    """The list of streams Home Assistant's ``stream`` component keeps.

    ``create_stream`` adds whatever it makes to it, and Home Assistant
    walks the list at shutdown: a stream left there is a corpse it visits.
    """
    return hass.data.setdefault(STREAM_DOMAIN, {}).setdefault(ATTR_STREAMS, [])


@pytest.fixture
def warm(monkeypatch, listed):
    """Every stream the hold opens, in the order it opened them."""
    opened: list[FakeWarmStream] = []

    def open_stream(self, url):
        stream = FakeWarmStream(url)
        opened.append(stream)
        listed.append(stream)  # what create_stream does
        return stream

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    return opened


@pytest.fixture
def runtime(hass, entry):
    """The shared pipeline, where the rest of the integration looks for it."""
    prewarms: list[dict] = []

    async def async_prewarm(timeout=None, grace=None):
        prewarms.append({"timeout": timeout, "grace": grace})
        return True

    pipeline = SimpleNamespace(async_prewarm=async_prewarm, prewarms=prewarms)
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = SimpleNamespace(
        stream=pipeline,
        stream_url=MAIN_URL,
        assistant_url=MAIN_URL + "/assistant",
    )
    return pipeline


@pytest.fixture
async def made(hass, entry, runtime, warm):
    """The trigger, the engine it drives, and the store it reads back.

    ``listen()`` keeps the unsubscribe and hands it back at the end: a
    timer that outlives a test is exactly the fault we want to see here.
    """
    store = VD1Store(hass)
    await store.async_load()
    recorder = FakeRecorder(store)
    trigger = VD1Trigger(hass, store, recorder, entry.entry_id)
    stops: list = []
    setup = SimpleNamespace(
        trigger=trigger,
        recorder=recorder,
        store=store,
        listen=lambda: stops.append(trigger.async_listen()),
    )
    yield setup
    while stops:
        stops.pop()()
    await trigger.async_release()
    # A clip the fake engine is holding open has to close before the end:
    # a task that outlives the test is the fault we came here to look for.
    recorder.finish.set()
    for clip in list(trigger._clips):
        await clip
    await hass.async_block_till_done()


async def chosen(store, entry, **changes) -> None:
    """What the page writes when "record on this" is chosen."""
    await store.async_set(
        entry.entry_id,
        {"enabled": True, "trigger_entity": MOTION, "trigger_to": "on", **changes},
    )


async def arrive(hass, entity: str, state: str) -> None:
    hass.states.async_set(entity, state)
    await hass.async_block_till_done()


# -- what sets off a recording, and what does not ------------------------------


def test_what_a_verdict_puts_on_the_bus_is_what_a_verdict_has():
    """The field names are written out, so nothing is published by
    accident. This is what keeps them from drifting the other way.

    A name that `Verdict` no longer has would put `AttributeError` --
    or worse, silence -- on the bus of whoever automated against it.
    Adding a field to `Verdict` is *not* a failure here: publishing it
    stays a decision.
    """
    import dataclasses

    from custom_components.imou_vd1_local.trigger import SAID
    from custom_components.imou_vd1_local.vision.verdict import Verdict

    has = {one.name for one in dataclasses.fields(Verdict)}
    assert SAID, "a verdict that says nothing is not a verdict"
    assert len(set(SAID)) == len(SAID), "a field published twice"
    assert set(SAID) <= has, f"published, and no verdict has it: {set(SAID) - has}"


async def test_nothing_is_recorded_while_disabled(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, enabled=False)
    made.listen()
    await arrive(hass, MOTION, "on")
    assert recorder.records == []


async def test_nothing_is_recorded_until_a_trigger_has_been_chosen(
    hass, made, entry
):
    # Setting up chooses nothing: whoever wants no recording need only
    # touch nothing.
    recorder, store = made.recorder, made.store
    await store.async_set(entry.entry_id, {"enabled": True})
    made.listen()
    await arrive(hass, MOTION, "on")
    assert recorder.records == []


async def test_an_entity_with_no_state_chosen_records_nothing(hass, made, entry):
    # The page may well be half filled in: the entity chosen, the state
    # not yet. A clip for every state change would drain the battery in a
    # single evening, and nobody asked for that.
    recorder, store = made.recorder, made.store
    await store.async_set(
        entry.entry_id, {"enabled": True, "trigger_entity": MOTION}
    )
    made.listen()
    await arrive(hass, MOTION, "on")
    await arrive(hass, MOTION, "off")
    assert recorder.records == []


async def test_reaching_the_chosen_state_records(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, MOTION, "off")
    assert recorder.records == []
    await arrive(hass, MOTION, "on")
    # Nothing but "record": the length belongs to the store, which the
    # engine reads itself, and repeating it here would make two sources
    # for one setting.
    assert recorder.records == [None]


async def test_staying_in_the_chosen_state_records_once(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, MOTION, "on")
    hass.states.async_set(MOTION, "on", {"seen": 2})
    await hass.async_block_till_done()
    assert len(recorder.records) == 1


async def test_another_entity_reaching_that_state_records_nothing(
    hass, made, entry
):
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, OTHER, "on")
    assert recorder.records == []


async def test_the_trigger_entity_going_away_records_nothing(
    hass, made, entry, caplog
):
    # An entity that is removed is a state change like any other, minus
    # the new state. The bus swallows whatever is thrown in its face: the
    # line in the log is all that would be left of a peephole that
    # records nothing any more.
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, MOTION, "on")
    hass.states.async_remove(MOTION)
    await hass.async_block_till_done()
    assert len(recorder.records) == 1
    assert [r for r in caplog.records if r.levelname == "ERROR"] == []


async def test_the_skip_condition_prevents_the_recording(hass, made, entry):
    trigger, recorder, store = made.trigger, made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    made.listen()
    await arrive(hass, DOOR, "on")  # somebody is already at the peephole
    await arrive(hass, MOTION, "on")
    assert recorder.records == []
    # And no task at all: it is the check in `_on_state` that holds this
    # one back, not the re-read in `_record`. The two look alike, and
    # deleting the second would reopen the window in the same breath.
    assert trigger._clips == set()
    await arrive(hass, DOOR, "off")
    await arrive(hass, MOTION, "off")
    await arrive(hass, MOTION, "on")
    assert recorder.records == [None]


async def test_a_skip_entity_with_no_state_chosen_prevents_nothing(
    hass, made, entry
):
    # A half-filled exception excepts nothing: the page offers the entity
    # and the state separately, and blocking everything in between would
    # be a peephole gone silent with nothing to say why.
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR)
    made.listen()
    await arrive(hass, DOOR, "on")
    await arrive(hass, MOTION, "on")
    assert recorder.records == [None]


async def test_the_skip_condition_cuts_a_recording_that_has_begun(
    hass, made, entry
):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    recorder.hold = True
    made.listen()
    await arrive(hass, MOTION, "on")
    await recorder.running.wait()
    await arrive(hass, DOOR, "on")  # somebody arrives during the clip
    assert recorder.stops == 1


async def test_the_skip_condition_leaves_continuous_recording_alone(
    hass, made, entry
):
    # Cutting continuous recording short is switching it off for good:
    # nobody asked for that by saying "do not record if somebody is here".
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on", continuous=True)
    recorder.hold = True
    made.listen()
    await arrive(hass, MOTION, "on")
    await recorder.running.wait()
    await arrive(hass, DOOR, "on")
    assert recorder.stops == 0


async def test_an_exception_arriving_in_the_same_breath_stops_the_clip(
    hass, made, entry
):
    # Both handlers are `callback`s, and the bus runs them one after the
    # other without giving control back: a motion sensor and a door
    # contact in the same Zigbee report are both seen before the clip's
    # task has begun. Cutting there cuts nothing -- the engine has no clip
    # to stop yet -- and this one would run its full length.
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    await arrive(hass, DOOR, "off")
    made.listen()
    hass.states.async_set(MOTION, "on")
    hass.states.async_set(DOOR, "on")
    await hass.async_block_till_done()
    assert recorder.records == []


async def test_the_skip_entity_moving_elsewhere_cuts_nothing(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    await arrive(hass, DOOR, "off")
    recorder.hold = True
    made.listen()
    await arrive(hass, MOTION, "on")
    await recorder.running.wait()
    await arrive(hass, DOOR, "unavailable")  # a change, not the state aimed at
    assert recorder.stops == 0


async def test_finished_clips_are_not_kept(hass, made, entry):
    # Otherwise the set grows by one task per clip for the life of the
    # entry, and every skip condition walks through all of them.
    trigger, recorder, store = made.trigger, made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    for _ in range(2):
        await arrive(hass, MOTION, "on")
        await arrive(hass, MOTION, "off")
    await hass.async_block_till_done()
    assert len(recorder.records) == 2
    assert trigger._clips == set()


async def test_another_entity_reaching_the_skip_state_cuts_nothing(
    hass, made, entry
):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    recorder.hold = True
    made.listen()
    await arrive(hass, MOTION, "on")
    await recorder.running.wait()
    await arrive(hass, OTHER, "on")
    assert recorder.stops == 0


async def test_the_skip_condition_cuts_nothing_when_no_clip_is_running(
    hass, made, entry
):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    made.listen()
    await arrive(hass, DOOR, "on")
    assert recorder.stops == 0


async def test_changing_the_trigger_entity_moves_the_listener(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, MOTION, "on")
    assert len(recorder.records) == 1
    # The page writes the setting; the integration is not reloaded.
    await store.async_set(entry.entry_id, {"trigger_entity": OTHER})
    await arrive(hass, MOTION, "off")
    await arrive(hass, MOTION, "on")
    assert len(recorder.records) == 1  # the old entity says nothing now
    await arrive(hass, OTHER, "on")
    assert len(recorder.records) == 2


# -- recording without waiting to be set off -----------------------------------


async def test_continuous_recording_follows_its_switch(
    hass, made, entry, freezer
):
    # The switch carried its battery warning, the README its section, the
    # store its value -- and nothing started the loop.
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    made.listen()
    assert recorder.looping is False
    await chosen(store, entry, continuous=True)
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    await store.async_set(entry.entry_id, {"continuous": False})
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is False


async def test_nothing_loops_while_disabled(hass, made, entry, freezer):
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await store.async_set(
        entry.entry_id, {"enabled": False, "continuous": True}
    )
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is False
    assert recorder.starts == 0


async def test_switching_off_the_whole_thing_stops_the_loop(
    hass, made, entry, freezer
):
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry, continuous=True)
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    await store.async_set(entry.entry_id, {"enabled": False})
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is False


async def test_a_loop_stopped_from_elsewhere_is_started_again(
    hass, made, entry, freezer
):
    # `stop_record` stops whatever is recording, the loop included. A
    # switch left on while nothing records is a switch that lies: the
    # setting is the standing instruction.
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry, continuous=True)
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    await recorder.async_stop()  # what the stop_record action does
    assert recorder.looping is False
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True


async def test_a_quiet_tick_asks_nothing_of_the_loop(hass, made, entry, freezer):
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry)  # continuous off, and never switched on
    made.listen()
    for _ in range(3):
        freezer.tick(11)
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
    assert (recorder.starts, recorder.halts) == (0, 0)


async def test_continuous_and_hold_ready_live_side_by_side(
    hass, made, entry, warm, freezer
):
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry, continuous=True, hold_ready=True)
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    assert len(warm) == 1
    # One hold counted and no more: the segments pay for theirs from
    # inside the recorder, and the loop does not open a second one.
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 0, 1)


async def test_releasing_stops_the_loop_before_letting_the_pipeline_go(
    hass, made, entry, warm, freezer
):
    trigger, recorder, store = made.trigger, made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry, continuous=True, hold_ready=True)
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    await trigger.async_release()
    assert recorder.looping is False
    assert warm[0].stopped == 1
    assert recorder.holds == 0


# -- holding ready -------------------------------------------------------------


async def test_hold_ready_keeps_the_pipeline_warm_while_on(
    hass, made, runtime, warm, freezer
):
    trigger = made.trigger
    freezer.move_to("2026-12-21 08:00:00+00:00")
    await trigger.async_hold_ready(True)
    assert len(runtime.prewarms) == 1  # at once, not at the first tick
    # Started without waiting: a renewal that blocked for as long as a
    # cold start takes would be a renewal the next one waits behind.
    assert runtime.prewarms[0] == {"timeout": 0, "grace": 30.0}
    # And a live Home Assistant stream: that is what really keeps the
    # peephole on its feet, and its HLS buffer is the pre-roll.
    assert len(warm) == 1
    assert warm[0].providers == ["hls"]
    assert warm[0].started == 1
    assert warm[0].url == MAIN_URL
    # Ten seconds, well inside the thirty a prewarm lasts. Both numbers
    # are written out: a test that reads them back does not hold them.
    assert HOLD_RENEW == timedelta(seconds=10)
    assert PREWARM_GRACE == 30.0
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(runtime.prewarms) == 2
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(runtime.prewarms) == 3
    # One stream only: asking twice reopens nothing.
    await trigger.async_hold_ready(True)
    assert len(warm) == 1
    assert len(runtime.prewarms) == 3


async def test_hold_ready_stops_renewing_when_switched_off(
    hass, made, runtime, warm, freezer
):
    trigger = made.trigger
    freezer.move_to("2026-12-21 08:00:00+00:00")
    await trigger.async_hold_ready(True)
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(runtime.prewarms) == 2
    await trigger.async_hold_ready(False)
    assert warm[0].stopped == 1
    freezer.tick(120)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    # Not one prewarm more: a hold that outlives being switched off is
    # the worst fault this function could have.
    assert len(runtime.prewarms) == 2
    assert len(warm) == 1


async def test_the_hold_follows_the_setting_without_a_reload(
    hass, made, entry, warm, freezer
):
    trigger, store = made.trigger, made.store
    freezer.move_to("2026-12-21 08:00:00+00:00")
    made.listen()
    assert warm == []
    await chosen(store, entry, hold_ready=True)
    assert SETTINGS_RECHECK == timedelta(seconds=10)
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(warm) == 1
    await store.async_set(entry.entry_id, {"hold_ready": False})
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert warm[0].stopped == 1


async def test_nothing_is_held_awake_while_disabled(hass, made, entry, warm, freezer):
    trigger, store = made.trigger, made.store
    freezer.move_to("2026-12-21 08:00:00+00:00")
    await store.async_set(
        entry.entry_id, {"enabled": False, "hold_ready": True}
    )
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert warm == []


async def test_unloading_drops_the_listener_and_the_hold(
    hass, made, entry, runtime, warm, freezer
):
    trigger, recorder, store = made.trigger, made.recorder, made.store
    freezer.move_to("2026-12-21 08:00:00+00:00")
    await chosen(store, entry)
    unsubscribe = trigger.async_listen()
    await trigger.async_hold_ready(True)
    unsubscribe()
    await trigger.async_release()
    assert warm[0].stopped == 1
    freezer.tick(120)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(runtime.prewarms) == 1
    await arrive(hass, MOTION, "on")
    assert recorder.records == []


async def test_the_held_stream_is_offered_to_whoever_records(
    hass, made, entry, warm
):
    # It is the object, not the address, that carries the buffer: a
    # recording that opens its own stream will never have a pre-roll.
    trigger = made.trigger
    assert warm_stream(hass, entry.entry_id) is None
    await trigger.async_hold_ready(True)
    warm[0].buffered()
    assert warm_stream(hass, entry.entry_id) is warm[0]
    await trigger.async_hold_ready(False)
    assert warm_stream(hass, entry.entry_id) is None


async def test_a_held_stream_with_nothing_buffered_yet_is_not_offered(
    hass, made, entry, warm
):
    # The stream has only just opened: `recv()` waits for the *next*
    # segment, not the one that may already be there, and with no timeout.
    # A clip sent to it would sit there stuck, its `finally` would never
    # run, the hold would never be counted back down, and the page would
    # say "recording" for ever.
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    assert warm[0].started == 1
    assert warm_stream(hass, entry.entry_id) is None
    warm[0].buffered()
    assert warm_stream(hass, entry.entry_id) is warm[0]


async def test_a_held_stream_whose_output_has_gone_is_not_offered(
    hass, made, entry, warm
):
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    stream = warm[0]
    stream.buffered()
    assert warm_stream(hass, entry.entry_id) is stream
    await stream.remove_provider(stream.outputs()["hls"])
    assert warm_stream(hass, entry.entry_id) is None


async def test_the_hold_is_counted_from_end_to_end(hass, made, warm):
    # The engine's count is what turns awake seconds into a cost per
    # hour: a beginning with no end banks hours in which nothing was
    # recording, and the figure reads "cheap".
    trigger, recorder = made.trigger, made.recorder
    assert (recorder.began, recorder.ended, recorder.holds) == (0, 0, 0)
    await trigger.async_hold_ready(True)
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 0, 1)
    await trigger.async_hold_ready(False)
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 1, 0)


async def test_a_hold_whose_stream_will_not_start_is_not_left_counted(
    hass, made, warm, monkeypatch
):
    trigger, recorder = made.trigger, made.recorder

    class Broken(FakeWarmStream):
        async def start(self) -> None:
            raise RuntimeError("the worker would not start")

    def open_stream(self, url):
        stream = Broken(url)
        warm.append(stream)
        return stream

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    await trigger.async_hold_ready(True)
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 1, 0)
    assert warm[0].stopped == 1
    assert warm[0].dynamic_stream_settings.preload_stream is False


async def test_a_cancel_while_the_hold_starts_leaves_nothing_behind(
    hass, made, entry, warm, listed, monkeypatch
):
    # A cancel is a BaseException: no `except Exception` sees it. The
    # stream made just before would read the peephole for as long as the
    # process lives, with nobody left holding anything that stops it.
    trigger, recorder = made.trigger, made.recorder
    reached = asyncio.Event()

    class Slow(FakeWarmStream):
        async def start(self) -> None:
            self.thread_alive = True
            reached.set()
            await asyncio.Event().wait()

    def open_stream(self, url):
        stream = Slow(url)
        warm.append(stream)
        listed.append(stream)
        return stream

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    starting = hass.async_create_task(trigger.async_hold_ready(True))
    await reached.wait()
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    await hass.async_block_till_done()
    assert warm[0].stopped == 1
    assert warm[0].thread_alive is False
    assert warm_stream(hass, entry.entry_id) is None
    assert listed == []
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 1, 0)


async def test_a_second_cancel_cannot_cut_the_teardown_in_half(
    hass, made, entry, warm, listed, monkeypatch
):
    # The teardown is itself in the middle of an `await` when a second
    # cancel arrives. Cut there, it has already let `_warm` go, already
    # emptied the shelf and already counted the hold back down -- while
    # the stream reads on, thread alive. A leaked hold the books say does
    # not exist, and the figure reads "cheap" once again.
    trigger, recorder = made.trigger, made.recorder
    reached = asyncio.Event()
    letting_go = asyncio.Event()
    allowed = asyncio.Event()

    class Slow(FakeWarmStream):
        async def start(self) -> None:
            self.thread_alive = True
            reached.set()
            await asyncio.Event().wait()

        async def remove_provider(self, provider) -> None:
            letting_go.set()
            await allowed.wait()
            await super().remove_provider(provider)

    def open_stream(self, url):
        stream = Slow(url)
        warm.append(stream)
        listed.append(stream)
        return stream

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    starting = hass.async_create_task(trigger.async_hold_ready(True))
    await reached.wait()
    starting.cancel()  # the first: it gives up the start
    await letting_go.wait()  # the teardown has begun
    starting.cancel()  # the second: it must not take that down with it
    with pytest.raises(asyncio.CancelledError):
        await starting
    allowed.set()
    await hass.async_block_till_done()
    assert warm[0].stopped == 1
    assert warm[0].thread_alive is False
    assert warm[0].dynamic_stream_settings.preload_stream is False
    assert listed == []
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 1, 0)


async def test_letting_go_clears_preload_so_the_worker_can_quit(
    hass, made, warm, listed
):
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    stream = warm[0]
    assert stream.thread_alive is True
    assert listed == [stream]
    await trigger.async_hold_ready(False)
    # Without lowering the flag, `Stream.stop()` skips `_stop()` and the
    # thread goes on reading the peephole for ever -- measured on the real
    # classes, after `stop()` as after `remove_provider()`.
    assert stream.dynamic_stream_settings.preload_stream is False
    assert stream.removed == ["hls"]
    assert stream.cleaned == ["hls"]
    assert stream.stopped == 1
    assert stream.thread_alive is False
    # And no corpse left anywhere: not in the list Home Assistant walks at
    # shutdown, nor on the shelf where the recorder comes to look.
    assert listed == []
    assert hass.data[WARM_DATA] == {}


async def test_letting_go_of_a_stream_whose_output_has_gone_still_stops_it(
    hass, made, warm
):
    # The output may have gone some other way. Nobody then told the
    # reading thread to stop, and it would read the peephole for as long
    # as the process lives.
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    stream = warm[0]
    stream.outputs_gone()
    await trigger.async_hold_ready(False)
    assert stream.removed == []
    assert stream.stopped == 1
    assert stream.thread_alive is False


async def test_letting_go_while_a_clip_writes_leaves_the_clip_alone(
    hass, made, warm
):
    # `Stream.stop()` empties the outputs without saying `cleanup()` to
    # any of them: the clip's own output would stay inside `recv()` for
    # ever, with nothing left that could wake it.
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    stream = warm[0]
    clip = stream.add_provider("recorder")  # what Stream.async_record adds
    await trigger.async_hold_ready(False)
    assert stream.removed == ["hls"]
    assert stream.stopped == 0
    assert stream.thread_alive is True
    assert stream.dynamic_stream_settings.preload_stream is False
    # The clip over, its own timer closes everything, flag down and all.
    await stream.remove_provider(clip)
    assert stream.stopped == 1
    assert stream.thread_alive is False


async def test_two_holds_starting_at_once_open_one_stream(
    hass, made, runtime, warm, monkeypatch
):
    # The one that got forgotten would go on reading the pipeline for
    # ever, and nobody would be left holding what puts the peephole back
    # to sleep.
    trigger = made.trigger
    slow = asyncio.Event()
    opened = []

    def open_stream(self, url):
        stream = FakeWarmStream(url)
        opened.append(stream)
        warm.append(stream)
        return stream

    async def creep(timeout=None, grace=None):
        runtime.prewarms.append({"timeout": timeout, "grace": grace})
        await slow.wait()
        return True

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    runtime.async_prewarm = creep
    first = asyncio.create_task(trigger.async_hold_ready(True))
    second = asyncio.create_task(trigger.async_hold_ready(True))
    await asyncio.sleep(0)
    slow.set()
    await asyncio.gather(first, second)
    assert len(opened) == 1


async def test_releasing_while_a_hold_is_starting_still_lets_go(
    hass, made, runtime, warm
):
    # The unload lands while a hold is starting: if it leaves without
    # waiting, the stream opens behind it and nothing will close it again.
    trigger = made.trigger
    slow = asyncio.Event()

    async def creep(timeout=None, grace=None):
        runtime.prewarms.append({"timeout": timeout, "grace": grace})
        await slow.wait()
        return True

    runtime.async_prewarm = creep
    starting = asyncio.create_task(trigger.async_hold_ready(True))
    await asyncio.sleep(0)
    releasing = asyncio.create_task(trigger.async_release())
    await asyncio.sleep(0)
    slow.set()
    await asyncio.gather(starting, releasing)
    assert len(warm) == 1
    assert warm[0].stopped == 1


async def test_a_hold_that_cannot_start_never_prints_the_address(
    hass, made, entry, warm, monkeypatch, caplog
):
    # The stream's address carries the live view's access token: Home
    # Assistant's log goes where logs go.
    trigger, recorder = made.trigger, made.recorder
    hass.data[DOMAIN].pop(entry.entry_id)  # no runtime: the address stays

    def explode(self, url):
        raise RuntimeError(f"nothing answers at {url}")

    monkeypatch.setattr(VD1Trigger, "_open_stream", explode)
    await trigger.async_hold_ready(True)
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "a-secret-token" not in logged
    assert "<stream>" in logged
    # Nothing was made, so nothing is owed.
    assert (recorder.began, recorder.ended) == (0, 0)


async def test_the_address_not_in_use_is_struck_out_too(
    hass, made, warm, monkeypatch, caplog
):
    # Codec `copy`: the address in use is the assistant one, but
    # `stream_url` is a strict prefix of it and carries the same token. An
    # exception quoting the bare base would be struck out by nothing if
    # only the address in use were struck out.
    trigger = made.trigger
    monkeypatch.setattr(
        FakeRecorder, "source_url", lambda self: MAIN_URL + "/assistant"
    )

    def explode(self, url):
        raise RuntimeError(f"nothing answers at {MAIN_URL}")

    monkeypatch.setattr(VD1Trigger, "_open_stream", explode)
    await trigger.async_hold_ready(True)
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "a-secret-token" not in logged
    assert "<stream>" in logged


async def test_the_longer_address_is_struck_out_first(
    hass, made, warm, monkeypatch, caplog
):
    # Struck out from the longest to the shortest, or the prefix eats the
    # head of the other one and leaves its tail hanging in the line.
    trigger = made.trigger

    def explode(self, url):
        raise RuntimeError(f"nothing answers at {MAIN_URL}/assistant")

    monkeypatch.setattr(VD1Trigger, "_open_stream", explode)
    await trigger.async_hold_ready(True)
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "a-secret-token" not in logged
    assert "<stream>/assistant" not in logged


async def test_no_address_means_no_stream_and_nothing_counted(
    hass, made, warm, monkeypatch
):
    trigger, recorder = made.trigger, made.recorder

    def no_entry(self):
        raise RuntimeError("the config entry has gone")

    monkeypatch.setattr(FakeRecorder, "source_url", no_entry)
    await trigger.async_hold_ready(True)
    assert warm == []
    assert (recorder.began, recorder.ended) == (0, 0)


async def test_the_hold_asks_nothing_of_a_pipeline_that_has_gone(
    hass, made, entry, runtime, warm, caplog
):
    # On unload, `hass.data[DOMAIN][entry_id]` is taken away before the
    # unload callbacks run: the renewal then lands on nothing, and has to
    # go through that without a word.
    trigger = made.trigger
    hass.data[DOMAIN].pop(entry.entry_id)
    await trigger.async_hold_ready(True)
    assert runtime.prewarms == []
    assert [r for r in caplog.records if r.name == trigger_module.__name__] == []


async def test_the_held_stream_keeps_its_buffer_when_nobody_reads_it(
    hass, monkeypatch
):
    import homeassistant.components.stream as stream_module

    # `camera.prefs` lives inside the camera package, which reaches for
    # turbojpeg on import -- present in a real Home Assistant, absent here.
    jpeg = types.ModuleType("turbojpeg")
    jpeg.TurboJPEG = object
    monkeypatch.setitem(sys.modules, "turbojpeg", jpeg)

    seen: dict = {}

    def create_stream(hass_, url, options, dynamic, stream_label=None):
        seen.update(url=url, preload=dynamic.preload_stream, label=stream_label)
        return FakeWarmStream(url)

    monkeypatch.setattr(stream_module, "create_stream", create_stream)
    trigger = VD1Trigger(hass, None, None, "an entry")
    assert trigger._open_stream("http://127.0.0.1/main").url == (
        "http://127.0.0.1/main"
    )
    assert seen["url"] == "http://127.0.0.1/main"
    assert seen["label"] == DOMAIN
    # Without this, the HLS output's idle timer takes it away after thirty
    # seconds for want of a reader, and the buffer a pre-roll would come
    # from goes with it.
    assert seen["preload"] is True


# -- the arrival ---------------------------------------------------------------


async def test_the_arrival_notice_says_nothing_is_recorded_yet(hass):
    assert await async_announce(hass) is True
    notice = pn._async_get_or_create_notifications(hass)[ARRIVAL_ID]
    assert PANEL_URL_PATH in notice["message"]
    assert "nothing is recorded" in notice["message"].lower()


async def test_an_arrival_that_cannot_be_remembered_is_not_said(hass, monkeypatch):
    # Said first and remembered after, the same notice would come back at
    # every restart for ever on a read-only `.storage`.
    async def refuse(self, data):
        raise OSError("read-only .storage")

    monkeypatch.setattr(Store, "async_save", refuse)
    assert await async_announce(hass) is False
    assert ARRIVAL_ID not in pn._async_get_or_create_notifications(hass)


async def test_the_arrival_notice_is_shown_once_and_not_again(hass):
    assert await async_announce(hass) is True
    pn.async_dismiss(hass, ARRIVAL_ID)  # the user read it and closed it
    # A second config entry, then a restart: the mark is on the disk, not
    # in memory.
    assert await async_announce(hass) is False
    assert await async_announce(hass) is False
    assert ARRIVAL_ID not in pn._async_get_or_create_notifications(hass)


# -- asking the recogniser when somebody arrives ------------------------------


@pytest.fixture
def asked(monkeypatch):
    """What `look` was called with, without any engine behind it."""
    calls: list = []
    answer = SimpleNamespace(
        name="live", score=0.9, why="a face", signals={}, words={},
        conditions={}, frames=12, seconds=7.7,
    )
    seen = SimpleNamespace(calls=calls, answer=answer, fail=None)

    async def look(hass_, entry_):
        calls.append(entry_.entry_id)
        if seen.fail is not None:
            raise seen.fail
        return seen.answer

    from custom_components.imou_vd1_local import face

    monkeypatch.setattr(face, "look", look)
    return seen


async def test_an_arrival_asks_the_recogniser_when_the_setting_is_on(
    hass, made, entry, asked
):
    await chosen(made.store, entry, face_enabled=True)
    made.listen()

    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()

    assert asked.calls == [entry.entry_id]


async def test_an_arrival_asks_nothing_when_the_setting_is_off(
    hass, made, entry, asked
):
    # Off is the default, and an installation that never turns it on must
    # never wake an engine.
    await chosen(made.store, entry)
    made.listen()

    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()

    assert asked.calls == []


async def test_the_skip_condition_silences_the_recogniser_as_well(
    hass, made, entry, asked
):
    # "Do not record if somebody is already at the peephole" means do not
    # go looking at them either.
    await chosen(
        made.store, entry, face_enabled=True, skip_entity=DOOR, skip_when="on"
    )
    hass.states.async_set(DOOR, "on")
    made.listen()

    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()

    assert asked.calls == []


async def test_a_recogniser_that_fails_never_touches_the_recording(
    hass, made, entry, asked
):
    """The clip is what the owner asked for; the verdict is extra.

    A face engine that throws, hangs or is not installed at all must
    leave the one thing that already worked exactly as it was.
    """
    asked.fail = RuntimeError("the models are gone")
    await chosen(made.store, entry, face_enabled=True)
    made.listen()

    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()

    assert asked.calls == [entry.entry_id]
    assert made.recorder.records  # the clip happened anyway
    # And the run itself ended quietly. A task that dies with an unretrieved
    # exception is not "the clip was untouched", it is a second fault the
    # log reports at some later and unrelated moment.
    assert made.trigger._looking.done()
    assert made.trigger._looking.exception() is None


async def test_what_was_seen_is_said_on_the_bus(hass, made, entry, asked):
    events: list = []
    hass.bus.async_listen(FACE_EVENT, lambda event: events.append(event.data))
    await chosen(made.store, entry, face_enabled=True)
    made.listen()

    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()

    [said] = events
    assert said["entry_id"] == entry.entry_id
    assert said["name"] == "live" and said["why"] == "a face"
    assert said["frames"] == 12 and said["seconds"] == 7.7


async def test_who_it_was_never_reaches_the_bus(hass, made, entry, asked):
    """Home Assistant's recorder listens to the whole bus.

    `MATCH_ALL`, every event not explicitly excluded, with its data,
    written to the database and kept for as long as the owner keeps
    their history. So a timestamped row per sighting naming a person
    would be a record of a household's comings and goings, made by
    default, that nobody asked for.

    The event says what happened. The entity beside it says who, in
    process, where the recorder is not listening.
    """
    asked.answer = dataclasses.replace(
        asked.answer,
        conditions={
            "outcome": "known_live",
            "person": "a" * 32,
            "maybe_person": None,
            "certain": True,
            "resembles": 0.91,
            "face_px": 71,
            # Not identity, and the sensor beside this needs it.
            "metres": 1.2,
        },
    ) if dataclasses.is_dataclass(asked.answer) else SimpleNamespace(
        **{
            **vars(asked.answer),
            "conditions": {
                "outcome": "known_live",
                "person": "a" * 32,
                "maybe_person": None,
                "certain": True,
                "resembles": 0.91,
                "face_px": 71,
                "metres": 1.2,
            },
        }
    )
    events: list = []
    handed: list = []
    hass.bus.async_listen(FACE_EVENT, lambda event: events.append(event.data))
    async_dispatcher_connect(
        hass, f"{FACE_SIGNAL}_{entry.entry_id}", handed.append
    )
    await chosen(made.store, entry, face_enabled=True)
    made.listen()

    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()

    [said] = events
    assert not FACE_PRIVATE & set(said["conditions"]), said["conditions"]
    # What happened still travels, and so does the distance.
    assert said["name"] == "live"
    assert said["conditions"]["metres"] == 1.2
    # And this integration's own entities were handed the whole of it.
    [whole] = handed
    assert whole["conditions"]["person"] == "a" * 32
    assert whole["conditions"]["outcome"] == "known_live"


async def test_nothing_is_said_when_the_recogniser_failed(
    hass, made, entry, asked
):
    asked.fail = RuntimeError("the models are gone")
    events: list = []
    hass.bus.async_listen(FACE_EVENT, lambda event: events.append(event.data))
    await chosen(made.store, entry, face_enabled=True)
    made.listen()

    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()

    assert events == []
    assert made.trigger._looking.exception() is None


async def test_two_arrivals_in_one_breath_are_one_run(
    hass, made, entry, asked, monkeypatch
):
    """A motion sensor and a door contact in one Zigbee report.

    They are one person arriving, not two, and the engine takes the better
    part of a minute: a second run would queue behind the first and be
    judging a doorstep nobody is standing on any more.
    """
    held = asyncio.Event()
    original = asked.answer

    async def slow(hass_, entry_):
        asked.calls.append(entry_.entry_id)
        await held.wait()
        return original

    from custom_components.imou_vd1_local import face

    monkeypatch.setattr(face, "look", slow)
    await chosen(made.store, entry, face_enabled=True)
    made.listen()

    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()
    await arrive(hass, MOTION, "off")
    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()

    assert asked.calls == [entry.entry_id]
    held.set()
    await hass.async_block_till_done()


async def test_an_unload_lets_go_of_a_run_rather_than_sitting_through_it(
    hass, made, entry, asked, monkeypatch
):
    held = asyncio.Event()

    async def never(hass_, entry_):
        asked.calls.append(entry_.entry_id)
        await held.wait()

    from custom_components.imou_vd1_local import face

    monkeypatch.setattr(face, "look", never)
    await chosen(made.store, entry, face_enabled=True)
    made.listen()
    await arrive(hass, MOTION, "on")
    await hass.async_block_till_done()
    assert asked.calls == [entry.entry_id]

    await made.trigger.async_release()

    assert made.trigger._looking is None
