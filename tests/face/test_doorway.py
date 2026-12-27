"""The socket the add-on calls, opened before the engine is loaded.

The point of this module existing at all is that it is the standard
library and nothing else: an installation that has a Supervisor but never
recognises a face must still never import numpy. So the first test here is
about what it does not load, and the rest are about the socket.
"""

from __future__ import annotations

import asyncio
import shutil
import socket
import stat
import tempfile
from pathlib import Path

import pytest
import pytest_socket

from custom_components.imou_vd1_local.face import doorway


@pytest.fixture
def unix_sockets():
    """Lets this file reach a unix socket at all."""
    pytest_socket.socket_allow_hosts(["127.0.0.1"], allow_unix_socket=True)
    yield
    pytest_socket.socket_allow_hosts(["127.0.0.1"])


@pytest.fixture
def home():
    # Short on purpose: a unix socket's path has about a hundred bytes.
    made = Path(tempfile.mkdtemp(prefix="vd1d-"))
    yield made
    shutil.rmtree(made, ignore_errors=True)


class _Hass:
    """As much of Home Assistant as this module touches: a dict."""

    def __init__(self) -> None:
        self.data: dict = {}


def test_it_imports_nothing_of_the_engine():
    """Opening the door must not cost an installation the whole engine.

    This is the reason the socket is not simply made by the worker, and
    the first thing that would quietly stop being true. Read off the
    module's own import list rather than from its words, so that a line
    added in a hurry fails here.
    """
    import ast

    allowed = {
        "__future__", "contextlib", "logging", "socket", "pathlib",
        "homeassistant.core", "..const",
    }
    tree = ast.parse(Path(doorway.__file__).read_text())
    named = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            named |= {one.name for one in node.names}
        elif isinstance(node, ast.ImportFrom):
            named.add("." * node.level + (node.module or ""))

    assert named <= allowed, named - allowed


def test_the_socket_is_made_and_is_the_doors_own(home, unix_sockets):
    hass = _Hass()
    path = home / "face-addon.sock"

    doorway.wait(hass, path)

    assert path.is_socket()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert hass.data[doorway.DATA][0] == path


def test_a_folder_that_is_not_there_is_made(home, unix_sockets):
    hass = _Hass()
    path = home / "imou_vd1_local" / "face-addon.sock"

    doorway.wait(hass, path)

    assert path.is_socket()


def test_waiting_twice_keeps_the_first_socket(home, unix_sockets):
    """Two doors in one Home Assistant, and the calls queued on the first.

    Rebinding would throw away every call the add-on had already made,
    which is the whole thing this is here to collect.
    """
    hass = _Hass()
    path = home / "face-addon.sock"
    doorway.wait(hass, path)
    first = hass.data[doorway.DATA][1]

    doorway.wait(hass, path)

    assert hass.data[doorway.DATA][1] is first


def test_a_second_door_does_not_move_the_first(home, unix_sockets):
    """One doorway to a Home Assistant, wherever the second asks for one.

    Asked for the same path, the kernel refuses the second bind and that
    is the end of it. Asked for a different one, nothing would refuse --
    and the first socket, with the add-on's calls already queued on it,
    would be left open with nobody holding it. A mutation run found this
    missing.
    """
    hass = _Hass()
    first = home / "face-addon.sock"
    doorway.wait(hass, first)

    doorway.wait(hass, home / "elsewhere.sock")

    assert hass.data[doorway.DATA][0] == first
    assert not (home / "elsewhere.sock").exists()


def test_a_name_left_behind_is_replaced(home, unix_sockets):
    """A Home Assistant that was killed leaves its name on the disk."""
    hass = _Hass()
    path = home / "face-addon.sock"
    left = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    left.bind(str(path))
    left.close()
    assert path.exists()

    doorway.wait(hass, path)

    assert hass.data.get(doorway.DATA) is not None


def test_a_name_something_is_answering_behind_is_left_alone(home, unix_sockets):
    """Another door in this same Home Assistant, still listening."""
    hass = _Hass()
    path = home / "face-addon.sock"
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    held.bind(str(path))
    held.listen(1)
    try:
        doorway.wait(hass, path)

        assert hass.data.get(doorway.DATA) is None
    finally:
        held.close()


def test_a_path_too_long_for_a_socket_is_only_a_debug_line(home, unix_sockets):
    """Said and carried on with: the worker answers either way."""
    hass = _Hass()
    deep = home.joinpath(*["a" * 40] * 4)

    doorway.wait(hass, deep / "face-addon.sock")

    assert hass.data.get(doorway.DATA) is None


def test_handing_it_over_gives_it_up_for_good(home, unix_sockets):
    """Whoever takes it is the only one who may close it.

    Otherwise an unload could close the socket a running worker was
    serving on, and the door would stop listening with nothing said.
    """
    hass = _Hass()
    path = home / "face-addon.sock"
    doorway.wait(hass, path)

    taken = doorway.taken(hass, path)

    assert taken is not None
    assert doorway.DATA not in hass.data
    assert doorway.taken(hass, path) is None
    doorway.close(hass)
    assert path.is_socket(), "closing took away a socket it had handed over"
    taken.close()


def test_a_different_path_is_not_handed_the_socket(home, unix_sockets):
    """A door listening somewhere else gets nothing from here."""
    hass = _Hass()
    path = home / "face-addon.sock"
    doorway.wait(hass, path)

    assert doorway.taken(hass, home / "elsewhere.sock") is None
    assert hass.data.get(doorway.DATA) is not None


def test_closing_leaves_no_name_behind(home, unix_sockets):
    hass = _Hass()
    path = home / "face-addon.sock"
    doorway.wait(hass, path)

    doorway.close(hass)

    assert not path.exists()
    assert doorway.DATA not in hass.data
    # And twice is not an error: the last door out closes it.
    doorway.close(hass)


async def test_a_call_made_before_anybody_asked_is_still_there(home, unix_sockets):
    """The whole purpose: the add-on calls while Home Assistant is starting,
    and its call is still queued when the first visitor arrives.
    """
    hass = _Hass()
    path = home / "face-addon.sock"
    doorway.wait(hass, path)
    _, writer = await asyncio.open_unix_connection(str(path))

    taken = doorway.taken(hass, path)
    link, _unused = taken.accept()

    try:
        assert link is not None
    finally:
        link.close()
        writer.close()
        taken.close()
