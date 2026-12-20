"""Le moteur d'enregistrement : un spectateur comme un autre, jamais une
deuxieme session, et jamais un echec passe sous silence."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.util import dt as dt_util

from custom_components.imou_vd1_local import recorder as recorder_module
from custom_components.imou_vd1_local.const import (
    CODEC_COPY,
    EVENT_RECORDING_FAILED,
    PREWARM_GRACE,
    RETRY_AFTER,
)
from custom_components.imou_vd1_local.recorder import VD1Recorder
from custom_components.imou_vd1_local.store import VD1Store
from custom_components.imou_vd1_local.retention import clips


class FakeStream:
    """Stands in for Home Assistant's stream: writes a file when it ends."""

    def __init__(self, url, behaviour):
        self.url = url
        self.behaviour = behaviour
        self.calls: list[tuple] = []
        self.stopped = False
        self.finish = asyncio.Event()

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
        return {recorder_module.RECORDER_PROVIDER: self}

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
    assert path == made[1] / "imou_vd1_local" / "door_bell" / "2026-12-21" / "13-30-05.mp4"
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
    assert clips(made[1] / "imou_vd1_local" / "door_bell") == []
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
    assert seen["root"] == made[1] / "imou_vd1_local" / "door_bell"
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
