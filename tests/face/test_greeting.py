"""The two ends of the add-on's socket, proving themselves to each other.

Run against each other rather than against a stub of the other: a handshake
tested only against a recording of itself passes however wrong it is, and
the whole reason this module exists in one file is that two implementations
of it would drift.
"""

from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path

import pytest

from custom_components.imou_vd1_local.face import greeting
from custom_components.imou_vd1_local.face.greeting import Unproven


class _Wire:
    """One direction of a socket: what is written here is read there."""

    def __init__(self) -> None:
        self._said = bytearray()
        self._more = asyncio.Event()
        self._ended = False

    def write(self, data: bytes) -> None:
        self._said.extend(data)
        self._more.set()

    def end(self) -> None:
        self._ended = True
        self._more.set()

    async def read_exactly(self, how_many: int) -> bytes:
        while len(self._said) < how_many:
            if self._ended:
                raise EOFError("nothing more is coming")
            self._more.clear()
            await self._more.wait()
        taken = bytes(self._said[:how_many])
        del self._said[:how_many]
        return taken


def _pair():
    """A wire each way, and the two ends that speak over them."""
    to_addon, to_core = _Wire(), _Wire()
    core = (to_core.read_exactly, to_addon.write)
    addon = (to_addon.read_exactly, to_core.write)
    return core, addon, to_addon, to_core


async def _both(secret_core: bytes, secret_addon: bytes):
    """Run both sides at once, and give back what each of them raised.

    A side that gives up hangs up, because that is what giving up on a
    socket does. Without it a refusal here would leave the other end
    waiting for bytes that are never coming, and the test would hang
    instead of saying what it found.
    """
    core, addon, to_addon, to_core = _pair()

    async def side(speaking, hangs_up):
        try:
            return await speaking
        finally:
            hangs_up()

    return await asyncio.gather(
        side(greeting.offer(*core, secret_core), to_addon.end),
        side(greeting.answer(*addon, secret_addon), to_core.end),
        return_exceptions=True,
    )


async def test_the_same_secret_on_both_sides_proves_both():
    secret = os.urandom(32)

    said = await _both(secret, secret)

    assert said == [None, None]


async def test_a_different_secret_proves_neither():
    """And the add-on's side refuses too, not only Home Assistant's.

    Both directions matter. If only the caller checked, anything that bound
    the path could still take a worker, four models and 250 MB off an
    add-on that had no idea who it was serving.
    """
    said = await _both(os.urandom(32), os.urandom(32))

    assert all(isinstance(one, Unproven) for one in said), said


def test_an_answer_cannot_be_turned_round_and_used_as_the_other():
    """The two macs are over the same nonces, so they are told apart by the
    word in front of them and by nothing else. Without it a stranger could
    challenge the add-on, keep its answer, and hand that answer back as its
    own.
    """
    secret = os.urandom(32)
    asked, answered = os.urandom(greeting.NONCE), os.urandom(greeting.NONCE)

    assert greeting._mac(secret, b"addon", asked, answered) != greeting._mac(
        secret, b"core", asked, answered
    )


async def test_the_nonces_are_fresh_every_time():
    """So a recording of one exchange cannot be played back as another."""
    secret = os.urandom(32)
    seen = []

    for _ in range(2):
        core, addon, _, _ = _pair()
        speaking = asyncio.ensure_future(greeting.offer(*core, secret))
        seen.append(await addon[0](len(greeting.MAGIC) + greeting.NONCE))
        speaking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await speaking

    assert len(seen) == 2
    assert seen[0] != seen[1]


async def test_a_caller_that_answers_wrongly_is_refused_by_the_add_on():
    """The half of this that hanging up first hides.

    When the two hold different secrets, Home Assistant notices first and
    closes; the add-on then fails on a stream that ended, not on an answer
    it checked -- so a test of that pair proves nothing about the add-on's
    own check. This is the caller that does not hang up: it says the right
    thing, is challenged, and guesses. A mutation run found this missing.
    """
    core, addon, to_addon, _ = _pair()
    secret = os.urandom(32)

    async def guessing():
        to_addon.write(greeting.MAGIC + os.urandom(greeting.NONCE))
        await core[0](greeting.NONCE + greeting.MAC)
        to_addon.write(os.urandom(greeting.MAC))

    said = await asyncio.gather(
        greeting.answer(*addon, secret), guessing(), return_exceptions=True
    )

    assert isinstance(said[0], Unproven), said
    assert "not this Home Assistant" in str(said[0])


async def test_a_read_that_comes_up_short_is_refused():
    """The add-on reads a raw socket, where a stream that ends gives back
    fewer bytes rather than raising -- unlike an asyncio stream, which is
    what Home Assistant's end holds. So the length is checked as well as
    the raising, and this is the end that needs it.
    """

    async def short(how_many: int) -> bytes:
        return (greeting.MAGIC + b"\0" * greeting.NONCE)[: how_many - 1]

    with pytest.raises(Unproven, match="ended early"):
        await greeting.answer(short, lambda data: None, os.urandom(32))


async def test_a_caller_that_does_not_say_what_it_is_is_refused():
    """The add-on hears something that is not this handshake at all."""
    _, addon, to_addon, _ = _pair()
    to_addon.write(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n" + b"\0" * 64)

    with pytest.raises(Unproven, match="did not say what it was"):
        await greeting.answer(*addon, os.urandom(32))


async def test_an_exchange_that_stops_halfway_is_not_an_answer():
    """A short read is a refusal and never a mac compared against nothing."""
    core, _, _, to_core = _pair()
    to_core.write(b"\0" * (greeting.NONCE + greeting.MAC - 1))
    to_core.end()

    with pytest.raises(Unproven, match="ended early"):
        await greeting.offer(*core, os.urandom(32))


async def test_a_write_that_fails_is_a_refusal_and_not_a_crash():
    def broken(_data):
        raise BrokenPipeError("gone")

    async def never(_how_many):
        raise AssertionError("nothing should be read after a failed write")

    with pytest.raises(Unproven, match="could not go on"):
        await greeting.offer(never, broken, os.urandom(32))


def test_the_secret_is_written_once_and_read_back(tmp_path):
    made = greeting.secret_at(tmp_path)
    again = greeting.secret_at(tmp_path)

    assert made == again
    assert len(made) >= greeting.SHORTEST


def test_the_secret_is_readable_by_nobody_else(tmp_path):
    """Written with its mode, never chmod-ed into it: an add-on that could
    read it for one instant has read it.
    """
    greeting.secret_at(tmp_path)

    mode = (tmp_path / greeting.SECRET_NAME).stat().st_mode

    assert stat.S_IMODE(mode) == 0o600


def test_nothing_is_left_beside_it(tmp_path):
    """The temporary name is moved into place, not left lying about."""
    greeting.secret_at(tmp_path)

    assert [one.name for one in tmp_path.iterdir()] == [greeting.SECRET_NAME]


def test_a_secret_too_short_to_be_one_is_refused(tmp_path):
    """And is replaced rather than used: a file a full disk truncated is not
    a key, and quietly accepting it would be a key nobody chose.
    """
    path = tmp_path / greeting.SECRET_NAME
    path.write_bytes(b"short")

    with pytest.raises(Unproven, match="too short"):
        greeting.read_secret(path)

    assert len(greeting.secret_at(tmp_path)) >= greeting.SHORTEST


def test_no_secret_at_all_says_so_rather_than_raising_os_error(tmp_path):
    with pytest.raises(Unproven, match="no secret at"):
        greeting.read_secret(tmp_path / "nothing")


def test_the_folder_is_made_if_it_is_not_there(tmp_path):
    made = greeting.secret_at(tmp_path / "imou_vd1_local")

    assert len(made) >= greeting.SHORTEST


def test_it_loads_on_its_own_without_home_assistant():
    """The add-on has only the standard library and loads this by path.

    A relative import, or anything of Home Assistant's, would break there
    and nowhere else -- and the first anybody would know of it is a door
    falling back to numpy for a reason nothing explains.
    """
    import importlib.util

    where = Path(greeting.__file__)
    spec = importlib.util.spec_from_file_location("greeting_alone", where)
    alone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alone)

    assert alone.MAGIC == greeting.MAGIC
    assert alone._mac(b"k", b"core", b"a", b"b") == greeting._mac(
        b"k", b"core", b"a", b"b"
    )
