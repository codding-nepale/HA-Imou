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
        self.app = {"hass": SimpleNamespace()}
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
    await view.at_once.acquire()
    await view.at_once.acquire()

    try:
        with pytest.raises(web.HTTPServiceUnavailable):
            await view.get(_Request(_user()), "entry-1", CLIP)
    finally:
        view.at_once.release()
        view.at_once.release()


def test_the_bound_is_shared_by_every_replay_there_is():
    """One view serves the whole instance, so the count is the view's."""
    assert isinstance(VD1WatchView.at_once, asyncio.Semaphore)
    assert VD1WatchView().at_once is VD1WatchView().at_once
