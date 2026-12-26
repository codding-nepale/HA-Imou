"""Letting go of a reader: the two ways the peephole was left awake.

Both defects were found by reading, not by a failure anyone saw, so each
test here is written to fail against the code as it was. They are about
one thing: a queue that stays in `_viewers` is a viewer that never leaves,
`_viewers` is never empty, no cool-down is ever armed, and a peephole that
runs on a battery never sleeps.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from custom_components.imou_vd1_local.local_stream import VD1Stream


def a_stream(loop) -> VD1Stream:
    return VD1Stream(
        loop,
        host_getter=None,
        password_getter=None,
        waker=None,
        cooldown=1,
        wake_gate=None,
        gate=None,
    )


def a_pipeline() -> Mock:
    """Something `_stop` can terminate and wait for."""
    return Mock(terminate=Mock(), wait=AsyncMock(return_value=0))


async def a_reader_parked_in_the_start(live: VD1Stream):
    """Subscribes, and leaves the subscriber suspended inside `_start`.

    Returns the task so the caller can cancel it exactly there -- which is
    what `http_view`'s first-chunk timeout and the prewarm cancel at
    shutdown both do.
    """
    starting = asyncio.Event()

    async def never_finishes() -> None:
        starting.set()
        await asyncio.sleep(3600)

    live._start = never_finishes
    chunks = live.subscribe()
    reader = asyncio.create_task(anext(chunks))
    await starting.wait()
    assert live._viewers, "it should be on the list while the pipeline comes up"
    return reader


async def test_a_subscriber_cancelled_while_the_pipeline_starts_is_let_go():
    live = a_stream(asyncio.get_running_loop())
    reader = await a_reader_parked_in_the_start(live)

    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader

    assert not live._viewers, "a cancelled start left a viewer that never leaves"
    assert not live._subscribers
    if live._cooldown_task is not None:
        live._cooldown_task.cancel()


async def test_a_cancelled_start_still_arms_the_cool_down_when_it_was_the_last():
    # Letting go of the queue is not enough on its own: a start that got
    # part-way may have left a pipeline running, and the cool-down is the
    # only thing that ever stops one.
    live = a_stream(asyncio.get_running_loop())
    reader = await a_reader_parked_in_the_start(live)

    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader

    assert live._cooldown_task is not None, "nothing would ever stop the stream"
    live._cooldown_task.cancel()


async def test_a_start_that_fails_outright_is_let_go_of_too():
    # The same path, with an ordinary failure rather than a cancellation:
    # it still raises to the caller, and still leaves nothing behind.
    live = a_stream(asyncio.get_running_loop())

    async def refuses() -> None:
        raise RuntimeError("no pictures")

    live._start = refuses
    with pytest.raises(RuntimeError):
        await anext(live.subscribe())

    assert not live._viewers
    assert not live._subscribers
    if live._cooldown_task is not None:
        live._cooldown_task.cancel()


async def test_shutdown_wakes_a_reader_parked_on_an_empty_queue():
    live = a_stream(asyncio.get_running_loop())
    live._ffmpeg = a_pipeline()  # already up, so subscribing starts nothing
    chunks = live.subscribe()
    reader = asyncio.create_task(anext(chunks))
    await asyncio.sleep(0)  # let it park on `queue.get()`
    assert live._subscribers

    await live.async_shutdown()

    # It returns rather than waiting for ever.
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(reader, 1)


async def test_shutdown_stops_the_pipeline_after_it_has_woken_the_readers():
    # Order is the whole defect: `_stop` wakes the readers by putting `None`
    # into every queue in `_subscribers`, so clearing that set first left it
    # nothing to put into.
    live = a_stream(asyncio.get_running_loop())
    live._ffmpeg = a_pipeline()
    chunks = live.subscribe()
    reader = asyncio.create_task(anext(chunks))
    await asyncio.sleep(0)

    seen: dict[str, int] = {}
    stopping = live._stop

    async def watched() -> None:
        seen["subscribers"] = len(live._subscribers)
        await stopping()

    live._stop = watched
    await live.async_shutdown()

    assert seen["subscribers"] == 1, "stopped with nobody left to wake"
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(reader, 1)
