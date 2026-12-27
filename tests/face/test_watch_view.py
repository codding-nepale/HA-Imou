"""Who may watch a replay, and how many may at once.

This endpoint streams video of the inside of somebody's home, so the two
things worth pinning are the two that would matter if they were wrong.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from aiohttp import web

from custom_components.imou_vd1_local.http_view import VD1WatchView

CLIP = "2026-12-27/10-31-06.mp4"


class _Request(dict):
    """Only the two things the view asks of a request."""

    def __init__(self, user) -> None:
        super().__init__()
        # A Home Assistant that knows of no such door, which is as far as
        # these tests ever get: what they are about is who may ask and
        # how many may at once.
        self.app = {"hass": SimpleNamespace(
            config_entries=SimpleNamespace(async_get_entry=lambda _id: None),
            data={},
        )}
        if user is not None:
            self["hass_user"] = user


def _user(is_admin: bool = True):
    return SimpleNamespace(is_admin=is_admin, id="u1")


async def test_a_signature_alone_does_not_make_somebody_an_admin():
    """A signed URL says *who* asked, not that they may.

    Home Assistant binds the signature to a refresh token and puts that
    token's live user on the request; whether that user may watch a
    recording of the landing is this door's decision, not the
    signature's.
    """
    view = VD1WatchView()

    with pytest.raises(web.HTTPNotFound):
        await view.get(_Request(_user(False)), "entry-1", CLIP)


async def test_a_request_carrying_no_user_at_all_is_refused():
    view = VD1WatchView()

    with pytest.raises(web.HTTPNotFound):
        await view.get(_Request(None), "entry-1", CLIP)


async def test_only_so_many_replays_run_at_once():
    """A signed URL is a bearer capability for ten minutes.

    Whoever holds one -- out of a proxy log, a screenshot, a shared
    screen -- can open it again, and each replay forks an ffmpeg and
    queues work on the executor every other integration uses. A hundred
    of them is a denial of service against the whole house.
    """
    view = VD1WatchView()
    VD1WatchView.running = VD1WatchView.AT_ONCE

    try:
        with pytest.raises(web.HTTPServiceUnavailable):
            await view.get(_Request(_user()), "entry-1", CLIP)
    finally:
        VD1WatchView.running = 0


async def test_the_door_and_the_recordings_share_one_bound():
    """Two streams of somebody's home at once is already one more than
    anybody watches, and it must not be two of each."""
    from custom_components.imou_vd1_local.http_view import VD1LiveWatchView

    VD1WatchView.running = VD1WatchView.AT_ONCE
    try:
        with pytest.raises(web.HTTPServiceUnavailable):
            await VD1LiveWatchView().get(_Request(_user()), "entry-1")
    finally:
        VD1WatchView.running = 0


async def test_a_view_that_refused_to_open_gives_its_place_back():
    """A view that kept its place on the way out would turn every later
    caller away for ever."""
    was = VD1WatchView.running

    for _ in range(VD1WatchView.AT_ONCE + 2):
        with pytest.raises(web.HTTPNotFound):
            await VD1WatchView().get(_Request(_user()), "no-such-entry", CLIP)

    assert VD1WatchView.running == was
