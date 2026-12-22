"""Le moteur d'enregistrement : un spectateur comme un autre, jamais une
deuxieme session, et jamais un echec passe sous silence."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util

from custom_components.imou_vd1_local import recorder as recorder_module
from custom_components.imou_vd1_local import trigger as trigger_module
from custom_components.imou_vd1_local.const import (
    CODEC_COPY,
    EVENT_RECORDING_FAILED,
    PREWARM_GRACE,
    RETRY_AFTER,
)
from custom_components.imou_vd1_local.coordinator import STATE
from custom_components.imou_vd1_local.recorder import MEDIA_SUBDIR, VD1Recorder
from custom_components.imou_vd1_local.store import VD1Store
from custom_components.imou_vd1_local.retention import clips

# The clip folder is the device id slugified, never the device name.
FOLDER = "dev1"


class FakeOutput:
    """La sortie HLS d'un flux tenu prêt : ce qui porte le tampon.

    ``last_segment`` is something rather than a Segment because nothing asks
    what it holds -- only whether there is one, which is the same question as
    "has this stream a pre-roll to give".
    """

    def __init__(self) -> None:
        self.last_segment = object()


class FakeStream:
    """Stands in for Home Assistant's stream: writes a file when it ends."""

    def __init__(self, url, behaviour):
        self.url = url
        self.behaviour = behaviour
        self.calls: list[tuple] = []
        self.stopped = False
        self.finish = asyncio.Event()
        # None, like a stream opened for one clip: an HLS output, and the
        # buffer with it, belongs to a stream that was already reading.
        self.hls: FakeOutput | None = None

    async def async_record(self, video_path, duration=30, lookback=5):
        self.calls.append((video_path, duration, lookback))
        if self.behaviour.write_error:
            raise OSError(self.behaviour.write_error)
        if self.behaviour.hold:
            await self.finish.wait()
        path = Path(video_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mp4")

    def outputs(self):
        # The HLS output is an object of its own, not the stream again: the
        # trigger lets go of its hold by removing that one provider, and a
        # fake that returned the stream there would answer that by ending
        # whatever clip is recording -- the very thing it must not do.
        found = {recorder_module.RECORDER_PROVIDER: self}
        if self.hls is not None:
            found[trigger_module.HLS_PROVIDER] = self.hls
        return found

    async def remove_provider(self, provider):
        self.finish.set()

    async def stop(self):
        self.stopped = True


class Behaviour:
    def __init__(self):
        self.write_error = None
        self.hold = False
        self.streams: list[FakeStream] = []


@pytest.fixture
def behaviour(monkeypatch):
    b = Behaviour()

    def open_stream(self, url):
        stream = FakeStream(url, b)
        b.streams.append(stream)
        return stream

    monkeypatch.setattr(VD1Recorder, "_open_stream", open_stream)
    return b


@pytest.fixture
def runtime():
    stream = SimpleNamespace(async_prewarm=AsyncMock(return_value=True))
    return SimpleNamespace(
        stream=stream,
        stream_url="http://127.0.0.1/main",
        assistant_url="http://127.0.0.1/assistant",
        coordinator=SimpleNamespace(
            device_id="DEV1", data=SimpleNamespace(device_name="Door Bell")
        ),
    )


@pytest.fixture
async def made(hass, entry, runtime, behaviour, tmp_path):
    hass.config.media_dirs = {"local": str(tmp_path)}
    store = VD1Store(hass)
    await store.async_load()
    return VD1Recorder(hass, runtime, store, entry.entry_id), tmp_path


@pytest.fixture
async def rec(made):
    return made[0]


async def test_record_waits_for_a_real_frame_before_recording(
    rec, runtime, behaviour
):
    release = asyncio.Event()

    async def prewarm(timeout=0.0, grace=0.0):
        if not release.is_set():
            await release.wait()
        return True

    runtime.stream.async_prewarm = prewarm
    task = asyncio.create_task(rec.async_record(5))
    await asyncio.sleep(0.05)
    assert behaviour.streams == []  # nothing opened on an empty stream
    release.set()
    assert await task is not None
    assert len(behaviour.streams) == 1


async def test_record_uses_the_assistant_url_when_the_codec_is_copy(
    hass, entry, rec, behaviour
):
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, "video_codec": CODEC_COPY}
    )
    await rec.async_record(5)
    assert behaviour.streams[0].url == "http://127.0.0.1/assistant"


async def test_record_uses_the_main_url_otherwise(rec, behaviour):
    await rec.async_record(5)
    assert behaviour.streams[0].url == "http://127.0.0.1/main"


async def test_the_clip_is_named_from_home_assistants_local_clock(
    rec, made, behaviour, freezer
):
    previous = dt_util.DEFAULT_TIME_ZONE
    dt_util.set_default_time_zone(dt_util.get_time_zone("Pacific/Kiritimati"))
    try:
        freezer.move_to("2026-12-20 23:30:05+00:00")
        path = await rec.async_record(5)
    finally:
        dt_util.set_default_time_zone(previous)
    # UTC+14: already the 21st, and 13:30:05
    assert path == made[1] / "imou_vd1_local" / FOLDER / "2026-12-21" / "13-30-05.mp4"
    assert path.read_bytes() == b"mp4"


async def test_the_hold_asked_of_the_pipeline_does_not_outlive_the_recording(
    rec, runtime
):
    await rec.async_record(3000)
    # One ask, with the short default hold: the clip's own reader keeps the
    # pipeline up, and a long hold could never be cut short by a stop.
    assert runtime.stream.async_prewarm.await_count == 1
    for call in runtime.stream.async_prewarm.call_args_list:
        assert call.kwargs.get("grace", PREWARM_GRACE) <= PREWARM_GRACE


async def test_a_second_record_while_one_runs_joins_it(rec, runtime, behaviour):
    behaviour.hold = True
    first = asyncio.create_task(rec.async_record(5))
    await asyncio.sleep(0.05)
    second = asyncio.create_task(rec.async_record(5))
    await asyncio.sleep(0.05)
    behaviour.streams[0].finish.set()
    a, b = await asyncio.gather(first, second)
    assert a == b is not None
    assert len(behaviour.streams) == 1
    assert runtime.stream.async_prewarm.await_count == 1


async def test_a_failed_wake_is_retried_once_after_thirty_seconds_then_given_up(
    rec, runtime, behaviour, monkeypatch
):
    assert RETRY_AFTER == 30.0
    sleeps = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(recorder_module.asyncio, "sleep", fake_sleep)
    runtime.stream.async_prewarm = AsyncMock(return_value=False)
    assert await rec.async_record(5) is None
    assert runtime.stream.async_prewarm.await_count == 2
    assert sleeps == [30.0]
    assert behaviour.streams == []
    assert rec.status()["missed"] == 1


async def test_the_retry_can_succeed(rec, runtime, behaviour, monkeypatch):
    monkeypatch.setattr(recorder_module, "RETRY_AFTER", 0)
    runtime.stream.async_prewarm = AsyncMock(side_effect=[False, True, True])
    assert await rec.async_record(5) is not None
    assert rec.status()["missed"] == 0


async def test_a_write_failure_counts_a_miss_and_keeps_its_reason(
    rec, made, behaviour
):
    behaviour.write_error = "disk full"
    assert await rec.async_record(5) is None
    status = rec.status()
    assert status["missed"] == 1
    assert "disk full" in status["last_error"]
    assert status["last_error_at"]
    assert clips(made[1] / "imou_vd1_local" / FOLDER) == []
    assert status["recording"] is False


async def test_a_good_clip_clears_the_last_error(rec, behaviour):
    behaviour.write_error = "disk full"
    assert await rec.async_record(5) is None
    assert rec.status()["last_error"]
    behaviour.write_error = None
    assert await rec.async_record(5) is not None
    status = rec.status()
    assert status["last_error"] is None
    assert status["last_error_at"] is None
    assert status["missed"] == 1  # the count is history; the error is not


async def test_a_clip_that_came_out_empty_is_a_miss(rec, behaviour, monkeypatch):
    async def nothing(self, video_path, duration=30, lookback=5):
        return

    monkeypatch.setattr(FakeStream, "async_record", nothing)
    assert await rec.async_record(5) is None
    assert rec.status()["missed"] == 1


async def test_a_partial_file_is_not_left_behind(rec, made, behaviour, monkeypatch):
    async def half(self, video_path, duration=30, lookback=5):
        Path(video_path).parent.mkdir(parents=True, exist_ok=True)
        Path(video_path).write_bytes(b"half")
        Path(video_path + ".tmp").write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(FakeStream, "async_record", half)
    assert await rec.async_record(5) is None
    left = [p for p in made[1].rglob("*") if p.is_file()]
    assert left == []


async def test_stop_ends_a_running_recording_and_returns_true(rec, behaviour):
    behaviour.hold = True
    task = asyncio.create_task(rec.async_record(300))
    await asyncio.sleep(0.05)
    assert rec.status()["recording"] is True
    assert rec.status()["since"] is not None
    assert await rec.async_stop() is True
    assert await task is not None
    assert rec.status()["recording"] is False


async def test_stop_returns_false_when_nothing_is_running(rec):
    assert await rec.async_stop() is False


async def test_a_failure_fires_the_recording_failed_event(hass, rec, behaviour):
    events = []
    hass.bus.async_listen(EVENT_RECORDING_FAILED, events.append)
    behaviour.write_error = "disk full"
    await rec.async_record(5)
    await hass.async_block_till_done()
    assert len(events) == 1
    assert "disk full" in events[0].data["reason"]
    assert events[0].data["entry_id"] == rec._entry_id


async def test_the_sweep_runs_after_the_clip_is_closed(
    rec, made, behaviour, monkeypatch
):
    seen = {}

    async def sweep(hass, root, kept, keep_days, keep_gigabytes):
        seen["files"] = [c.name for c in clips(root)]
        seen["root"] = root
        return 0

    monkeypatch.setattr(recorder_module, "async_sweep", sweep)
    path = await rec.async_record(5)
    assert seen["root"] == made[1] / "imou_vd1_local" / FOLDER
    assert seen["files"] == [f"{path.parent.name}/{path.name}"]


async def test_the_default_length_comes_from_the_settings(rec, behaviour):
    await rec.async_record()
    assert behaviour.streams[0].calls[0][1] == 30


async def test_continuous_records_segment_after_segment_until_stopped(
    hass, rec, behaviour, runtime
):
    await rec._store.async_set(rec._entry_id, {"segment_seconds": 7})
    behaviour.hold = True
    await rec.async_start_continuous()
    await asyncio.sleep(0.05)
    assert behaviour.streams[0].calls[0][1] == 7
    behaviour.streams[0].finish.set()
    await asyncio.sleep(0.05)
    assert len(behaviour.streams) == 2  # the next segment opened at once
    await rec.async_stop_continuous()
    assert rec.status()["recording"] is False


# -- ce qu'un maintien éveillé coûte à la batterie -----------------------------


def battery_at(runtime, level) -> None:
    """Ce que la dernière interrogation du cloud a laissé, sans rien réveiller."""
    runtime.coordinator.data = SimpleNamespace(
        device_name="Door Bell", sensors={"battery": {STATE: level}}
    )


@pytest.fixture
def clips_hold_the_clock(monkeypatch, freezer):
    """Des clips qui tiennent l'appareil éveillé le temps qu'ils durent."""

    async def clip(self, video_path, duration=30, lookback=5):
        freezer.tick(duration)
        Path(video_path).parent.mkdir(parents=True, exist_ok=True)
        Path(video_path).write_bytes(b"mp4")

    monkeypatch.setattr(FakeStream, "async_record", clip)
    freezer.move_to("2026-12-20 08:00:00+00:00")
    return freezer


def hold_for(rec, runtime, freezer, seconds, level) -> None:
    """Un maintien éveillé de la durée dite, sans passer par un clip."""
    battery_at(runtime, level)
    rec.hold_began()
    freezer.tick(seconds)
    rec.hold_ended()


async def test_the_cost_appears_once_the_battery_has_been_seen_to_fall(
    rec, runtime, behaviour, clips_hold_the_clock
):
    assert rec.status()["battery_cost"] is None
    for level in range(80, 72, -1):
        battery_at(runtime, level)
        assert await rec.async_record(1800) is not None
    # One percent per half-hour clip, awake from end to end: two an hour.
    assert rec.status()["battery_cost"] == [2.0, 2.0]


async def test_clips_too_far_apart_to_blame_the_hold_give_no_figure(
    rec, runtime, behaviour, clips_hold_the_clock
):
    # The same clips, the same falls, but a sleeping hour between each pair.
    # Most of what was lost was lost asleep, and charging it to the half-hour
    # awake would read as six percent an hour for a device that costs two.
    for level in range(80, 72, -1):
        battery_at(runtime, level)
        assert await rec.async_record(1800) is not None
        clips_hold_the_clock.tick(3600)
    assert rec.status()["battery_cost"] is None


async def test_dropping_the_oldest_readings_does_not_change_the_cost(
    rec, runtime, clips_hold_the_clock
):
    # Past the bound, so the deque has dropped readings. Each kept reading
    # carries the awake seconds counted up to it, so the hours covered by the
    # readings that went are not counted twice -- a plain running total would
    # hand the estimate hours no kept reading can account for. The count is
    # written out: a loop sized from the constant cannot see the bound move.
    assert recorder_module.MAX_BATTERY_SAMPLES == 200
    for i in range(210):
        hold_for(rec, runtime, clips_hold_the_clock, 1800, 100 - i % 101)
    assert len(rec._battery) == 200
    assert rec.status()["battery_cost"] == [2.0, 2.0]


async def test_the_battery_is_read_only_while_a_clip_holds_the_device(
    rec, runtime, behaviour
):
    battery_at(runtime, 80)
    await rec.async_record(5)
    assert len(rec._battery) == 1
    # It falls while nothing is recording: the integration is not going to
    # wake the peephole to find out, so it learns of it at the next clip.
    battery_at(runtime, 79)
    assert len(rec._battery) == 1
    await rec.async_record(5)
    assert len(rec._battery) == 2


async def test_reading_the_battery_never_wakes_the_device(rec, runtime, behaviour):
    runtime.coordinator.async_wake = AsyncMock()
    runtime.coordinator.async_request_refresh = AsyncMock()
    runtime.coordinator.cloud = SimpleNamespace(
        async_wake=AsyncMock(),
        async_update=AsyncMock(),
        async_get_ha_device=AsyncMock(),
    )
    battery_at(runtime, 80)
    await rec.async_record(5)
    # Not by the front door, and not by the back one either: a refresh would
    # cost a cloud call, and a cloud call on a sleeping peephole is a wake.
    runtime.coordinator.async_wake.assert_not_awaited()
    runtime.coordinator.async_request_refresh.assert_not_awaited()
    for ask in vars(runtime.coordinator.cloud).values():
        ask.assert_not_awaited()
    # The one ask the clip already needed, and not one more for a reading.
    assert runtime.stream.async_prewarm.await_count == 1


async def test_a_battery_that_cannot_be_read_never_costs_a_clip(
    rec, runtime, behaviour, caplog
):
    # The fixture's own device model has no sensors at all.
    assert await rec.async_record(5) is not None
    assert rec.status()["battery_cost"] is None
    # An ordinary state, and not something for the recorder to report.
    assert [r for r in caplog.records if r.name == recorder_module.__name__] == []

    class Exploding:
        device_name = "Door Bell"

        @property
        def sensors(self):
            raise AttributeError("the cloud model is in pieces")

    runtime.coordinator.data = Exploding()
    assert await rec.async_record(5) is not None
    assert rec.status()["missed"] == 0
    assert rec.status()["battery_cost"] is None
    # A model that breaks is a bug, and a bug that looks like "no battery"
    # would never be found.
    assert any("in pieces" in record.getMessage() for record in caplog.records)


async def test_a_reading_that_is_no_percent_is_not_a_reading(rec, runtime, behaviour):
    for value in (255, -5, 101, "", None, "n/a"):
        battery_at(runtime, value)
        await rec.async_record(5)
    assert list(rec._battery) == []
    battery_at(runtime, 100)
    await rec.async_record(5)
    assert len(rec._battery) == 1


async def test_the_readings_kept_in_memory_stay_bounded(rec, runtime):
    # Both counts written out rather than taken from the constant: a loop
    # sized from the bound grows and shrinks with it and never sees it move.
    assert recorder_module.MAX_BATTERY_SAMPLES == 200
    now = dt_util.now()
    for i in range(220):
        battery_at(runtime, 80 - i % 2)  # a reading that differs every time
        rec._observe(now + timedelta(seconds=i))
    assert len(rec._battery) == 200


async def test_a_clock_that_went_backwards_does_not_bank_awake_seconds(
    rec, runtime, clips_hold_the_clock
):
    # Home Assistant's local clock can step back, over a correction or an
    # hour of daylight saving. Awake seconds that went negative would hand
    # back seconds already banked, and read as cheaper than the truth.
    battery_at(runtime, 80)
    rec.hold_began()
    clips_hold_the_clock.move_to("2026-12-20 07:00:00+00:00")
    rec.hold_ended()
    assert rec._awake == 0.0


# -- plusieurs maintiens à la fois ---------------------------------------------


async def test_a_clip_inside_a_hold_is_one_stretch_of_awake_time(
    rec, runtime, clips_hold_the_clock
):
    battery_at(runtime, 80)
    rec.hold_began()  # the trigger holds the peephole ready
    clips_hold_the_clock.tick(600)
    rec.hold_began()  # a clip starts inside that hold
    clips_hold_the_clock.tick(1800)
    rec.hold_ended()  # the clip ends; the peephole is still held ready
    clips_hold_the_clock.tick(600)
    rec.hold_ended()
    # Not 4800: the half-hour the two holds share is owed to the battery
    # once, and the device was never asleep in between either.
    assert rec._awake == 3000.0
    assert rec._holds == 0


async def test_a_hold_that_outlives_several_clips_is_still_one_stretch(
    rec, runtime, clips_hold_the_clock
):
    battery_at(runtime, 80)
    rec.hold_began()
    for _ in range(3):
        rec.hold_began()
        clips_hold_the_clock.tick(1800)
        rec.hold_ended()
        clips_hold_the_clock.tick(600)
    rec.hold_ended()
    assert rec._awake == 7200.0  # three clips and the gaps between them


async def test_an_end_with_no_beginning_does_not_stop_the_counting(
    rec, runtime, clips_hold_the_clock
):
    # Whatever went wrong on the other side of the call, the count may not go
    # below zero: it would never climb back, and the seconds a real hold
    # costs would quietly stop being counted from then on.
    battery_at(runtime, 80)
    rec.hold_ended()
    assert rec._holds == 0
    assert rec._hold_since is None
    hold_for(rec, runtime, clips_hold_the_clock, 1800, 80)
    assert rec._awake == 1800.0


async def test_a_hold_that_never_ends_is_settled_by_the_sweep(
    rec, runtime, clips_hold_the_clock
):
    # hold_ready left on never reaches a count of zero on its own, and the
    # setting the figure exists to warn about would be the one it never sees.
    battery_at(runtime, 80)
    rec.hold_began()
    for level in range(79, 73, -1):
        clips_hold_the_clock.tick(1800)
        battery_at(runtime, level)
        await rec.async_sweep()
    assert rec._holds == 1  # still held: nothing was let go of
    assert rec.status()["battery_cost"] == [2.0, 2.0]


# -- le flux déjà tenu prêt, et les secondes d'avance qu'il porte -------------


def held_ready(hass, rec, behaviour, *, buffered: bool = True) -> FakeStream:
    """Un flux déjà tenu prêt, avec ou sans tampon à offrir."""
    stream = FakeStream("http://127.0.0.1/held", behaviour)
    stream.hls = FakeOutput() if buffered else None
    hass.data.setdefault(trigger_module.WARM_DATA, {})[rec._entry_id] = stream
    return stream


async def test_a_clip_records_on_the_stream_already_held_ready(
    hass, rec, runtime, behaviour
):
    held = held_ready(hass, rec, behaviour)
    path = await rec.async_record(5)
    assert path is not None
    assert behaviour.streams == []  # nothing was opened for the occasion
    assert held.calls[0][0] == str(path)
    # Ten seconds asked of its buffer: on this device the trigger is always
    # late, because movement arrives through the Imou cloud.
    assert held.calls[0][2] == recorder_module.LOOKBACK == 10


async def test_a_held_stream_with_nothing_buffered_is_not_recorded_on(
    hass, rec, runtime, behaviour
):
    # A stream that has produced no segment has no pre-roll to give, and
    # Home Assistant's own recording would sit waiting for the next one with
    # no timeout. The clip opens its own and goes ahead.
    held = held_ready(hass, rec, behaviour, buffered=False)
    path = await rec.async_record(5)
    assert path is not None
    assert held.calls == []
    assert len(behaviour.streams) == 1
    assert behaviour.streams[0].calls[0][0] == str(path)


async def test_a_stream_held_ready_is_not_closed_by_the_clip_it_served(
    hass, rec, runtime, behaviour
):
    held = held_ready(hass, rec, behaviour)
    path = await rec.async_record(5)
    # It really served the clip -- otherwise "it was not stopped" is just as
    # true of a stream nobody ever touched.
    assert held.calls[0][0] == str(path)
    assert behaviour.streams == []
    # And it belongs to the trigger, which is still holding the peephole
    # ready for whatever comes next.
    assert held.stopped is False
    assert hass.data[trigger_module.WARM_DATA][rec._entry_id] is held


async def test_stopping_a_clip_does_not_put_the_held_stream_down(
    hass, rec, runtime, behaviour
):
    behaviour.hold = True
    held = held_ready(hass, rec, behaviour)
    task = asyncio.create_task(rec.async_record(300))
    await asyncio.sleep(0.05)
    # The clip is running on the held stream, and on nothing else.
    assert held.calls[0][1] == 300
    assert behaviour.streams == []
    assert await rec.async_stop() is True
    assert await task is not None
    # The clip's own output is taken off the stream; the peephole stays held
    # ready, because somebody else asked for that and has not let go.
    assert held.stopped is False


async def test_a_stream_opened_for_the_clip_is_closed_by_it(rec, behaviour):
    await rec.async_record(5)
    assert behaviour.streams[0].stopped is True


async def test_the_address_a_clip_will_read_is_public(hass, entry, rec):
    # The warm stream has to read exactly this one, or the seconds it
    # buffered would be prepended to a file in another codec.
    assert rec.source_url() == "http://127.0.0.1/main"
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, "video_codec": CODEC_COPY}
    )
    assert rec.source_url() == "http://127.0.0.1/assistant"


async def test_an_estimate_that_misbehaves_does_not_take_the_page_with_it(
    rec, runtime, monkeypatch
):
    # The status is what the whole page is built from: losing the figure is
    # a shame, losing the page is a bug.
    def explode(samples):
        raise ZeroDivisionError("a figure went wrong")

    monkeypatch.setattr(recorder_module, "battery_cost", explode)
    battery_at(runtime, 80)
    rec._observe(dt_util.now())
    status = rec.status()
    assert status["battery_cost"] is None
    assert status["recording"] is False and status["missed"] == 0


# -- à quoi le dossier des clips est accroché ---------------------------------


def recorder_for(hass, store, entry_id, device_id, device_name):
    """Un enregistreur sur son propre judas, avec son propre identifiant."""
    runtime = SimpleNamespace(
        stream=SimpleNamespace(async_prewarm=AsyncMock(return_value=True)),
        stream_url="http://127.0.0.1/main",
        assistant_url="http://127.0.0.1/assistant",
        coordinator=SimpleNamespace(
            device_id=device_id,
            data=SimpleNamespace(device_name=device_name, sensors={}),
        ),
    )
    return VD1Recorder(hass, runtime, store, entry_id)


async def test_two_peepholes_named_alike_do_not_share_one_folder(made, hass):
    rec, media = made
    store = rec.store
    # Both called the same thing in the Imou app, which is a name, not a key.
    one = recorder_for(hass, store, "entry-one", "DEV-AAA", "Judas")
    two = recorder_for(hass, store, "entry-two", "DEV-BBB", "Judas")
    assert one.root() != two.root()
    assert one.root().parent == two.root().parent == media / MEDIA_SUBDIR


async def test_one_peepholes_pinned_clip_survives_the_others_sweep(made, hass):
    rec, media = made
    store = rec.store
    one = recorder_for(hass, store, "entry-one", "DEV-AAA", "Judas")
    two = recorder_for(hass, store, "entry-two", "DEV-BBB", "Judas")
    old = "2020-01-01/08-00-00.mp4"
    for owner in (one, two):
        path = owner.root() / old
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mp4")
    # Two's clip is pinned; one's is not, and one knows nothing of two's mark.
    await store.async_keep("entry-two", old, True)
    assert store.kept("entry-one") == set()
    await one.async_sweep()
    assert not (one.root() / old).exists()  # old, unpinned, and swept
    assert (two.root() / old).exists()  # the promise pinning makes


async def test_renaming_the_peephole_does_not_orphan_its_clips(rec, runtime):
    before = rec.root()
    # The name is read afresh from the cloud at every reload.
    runtime.coordinator.data = SimpleNamespace(
        device_name="Judas rebaptisé", sensors={}
    )
    assert rec.root() == before


async def test_a_peephole_with_no_name_yet_still_has_a_folder(rec, runtime):
    runtime.coordinator.data = None
    assert rec.root().name == FOLDER


async def test_no_media_folder_is_said_in_words_not_in_a_stack_trace(rec, hass):
    hass.config.media_dirs = {}
    with pytest.raises(HomeAssistantError, match="media folder"):
        rec.root()


# -- ce que l'échec d'un enregistrement a le droit de répéter -----------------


async def test_a_missed_recording_never_repeats_the_stream_address(
    hass, rec, runtime, behaviour
):
    # The addresses carry the live view's access token, and the reason goes
    # to the log and to anyone listening for the event.
    events = []
    hass.bus.async_listen(EVENT_RECORDING_FAILED, events.append)
    behaviour.write_error = (
        f"cannot open {runtime.stream_url} nor {runtime.assistant_url}"
    )
    assert await rec.async_record(5) is None
    await hass.async_block_till_done()

    said = [rec.status()["last_error"], events[0].data["reason"]]
    for reason in said:
        assert runtime.stream_url not in reason
        assert runtime.assistant_url not in reason
        assert reason.count("<stream>") == 2


# -- l'enregistreur d'une entrée, et ce qu'il advient d'un rechargement -------


async def test_the_recorder_of_an_entry_is_made_once_and_kept(hass, runtime, entry):
    first = await recorder_module.async_recorder_for(hass, runtime, entry.entry_id)
    again = await recorder_module.async_recorder_for(hass, runtime, entry.entry_id)
    assert again is first


async def test_a_recorder_left_over_from_a_reload_is_replaced_and_stopped(
    hass, runtime, entry, behaviour
):
    stale = await recorder_module.async_recorder_for(hass, runtime, entry.entry_id)
    await stale.async_start_continuous()
    # A reload builds a new runtime around a pipeline the old recorder's
    # continuous loop would go on recording from.
    fresh_runtime = SimpleNamespace(**vars(runtime))
    fresh = await recorder_module.async_recorder_for(
        hass, fresh_runtime, entry.entry_id
    )
    assert fresh is not stale
    assert stale._continuous is None
    assert fresh._store is stale._store  # one store for the whole instance


async def test_releasing_an_entry_stops_its_recorder_and_forgets_it(
    hass, runtime, entry
):
    recorder = await recorder_module.async_recorder_for(hass, runtime, entry.entry_id)
    await recorder.async_start_continuous()
    await recorder_module.async_release_recorder(hass, entry.entry_id)
    assert recorder._continuous is None
    assert hass.data[recorder_module._DATA]["recorders"] == {}
    # Releasing an entry nobody set up is not an error.
    await recorder_module.async_release_recorder(hass, "never-heard-of-it")
