"""The add-on's listener, against the integration's own client.

The one file this image owns is `addon/imou_vd1_face/rootfs/.../listen.py`,
and it is run by a container rather than imported by anything, so it is
loaded here the way that container loads it: by path, with nothing of Home
Assistant on the import path.

What these prove is the property the whole handshake exists for -- that
something which connects to the shared socket without the secret is sent
away before it is given a worker or shown a picture. Both ends are the real
ones: a test of one against a stub of the other would pass however far
apart they had drifted.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import stat
from pathlib import Path

import pytest
import pytest_socket

from custom_components.imou_vd1_local.face import greeting

HERE = Path(__file__).resolve().parents[1]
LISTEN = HERE / "addon/imou_vd1_face/rootfs/usr/lib/imou-vd1-face/listen.py"


def _loaded(monkeypatch, config: Path, share: Path):
    """`listen.py` as the container runs it, pointed at a test's folders."""
    monkeypatch.setenv("VD1_HA_CONFIG", str(config))
    monkeypatch.setenv("VD1_SHARE", str(share))
    spec = importlib.util.spec_from_file_location("vd1_listen", LISTEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def unix_sockets():
    """Lets this file connect to a unix socket at all.

    Home Assistant's test plugin blocks ``socket.connect`` by host, and a
    unix socket has no host, so it blocks the very thing the add-on is
    reached by.
    """
    pytest_socket.socket_allow_hosts(["127.0.0.1"], allow_unix_socket=True)
    yield
    pytest_socket.socket_allow_hosts(["127.0.0.1"])


@pytest.fixture
def listener(tmp_path, monkeypatch, unix_sockets):
    """The listener, and a configuration directory holding the real
    `greeting.py` where it expects the integration to be mapped.
    """
    config = tmp_path / "homeassistant"
    component = config / "custom_components" / "imou_vd1_local" / "face"
    component.mkdir(parents=True)
    (component / "greeting.py").write_bytes(Path(greeting.__file__).read_bytes())
    share = tmp_path / "share"
    share.mkdir()
    return _loaded(monkeypatch, config, share), config


async def _serving(module, calls: list):
    """The accept loop, with the worker replaced by a note of being asked.

    What a proved caller is given is not the point here and costs four
    models to make; what matters is whether it is given anything at all.
    """

    async def _one(link):
        calls.append("served")

    module._one = _one
    running = asyncio.ensure_future(module.serve())
    # Let it bind before anybody knocks.
    for _ in range(50):
        await asyncio.sleep(0)
        if module.SOCKET.exists():
            break
    return running


async def _stop(running) -> None:
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running


async def _knock(path, secret: bytes | None) -> None:
    """Connect the way Home Assistant does, or the way an impostor would.

    ``None`` says nothing the handshake would recognise and reads whatever
    comes back, which is how an add-on that found the socket would start.
    """
    reader, writer = await asyncio.open_unix_connection(str(path))
    try:
        if secret is None:
            writer.write(b"\0" * (len(greeting.MAGIC) + greeting.NONCE))
            await writer.drain()
            await reader.read(1)
        else:
            await greeting.offer(reader.readexactly, writer.write, secret)
    finally:
        writer.close()


def test_it_is_the_integrations_own_handshake_that_is_loaded(listener):
    """Loaded from the mapped integration, never carried in the image.

    If this image ever grew a copy, the two would be free to drift, and the
    first sign of it would be a door quietly back on numpy.
    """
    module, _ = listener

    assert module._greeting().MAGIC == greeting.MAGIC
    assert not (LISTEN.parent / "greeting.py").exists()


async def test_a_caller_with_the_secret_is_served(listener):
    module, config = listener
    secret = greeting.secret_at(config / "imou_vd1_local")
    calls: list = []
    running = await _serving(module, calls)

    try:
        await _knock(module.SOCKET, secret)
        await asyncio.sleep(0.05)
    finally:
        await _stop(running)

    assert calls == ["served"]


async def test_a_caller_without_the_secret_is_given_nothing(listener):
    """The property the whole handshake exists for.

    An add-on with `share:rw` can reach this socket -- they all run as root
    and it is the same `/share` for all of them. Without the secret it is
    hung up on, and no worker is started: not four models, not 250 MB, and
    not one frame of anybody's doorstep.
    """
    module, config = listener
    greeting.secret_at(config / "imou_vd1_local")
    calls: list = []
    running = await _serving(module, calls)

    try:
        await _knock(module.SOCKET, None)
        await asyncio.sleep(0.05)
    finally:
        await _stop(running)

    assert calls == []


async def test_a_caller_holding_the_wrong_secret_is_given_nothing(listener):
    """And it is told so by the handshake rather than by a timeout."""
    module, config = listener
    greeting.secret_at(config / "imou_vd1_local")
    calls: list = []
    running = await _serving(module, calls)

    try:
        with pytest.raises(greeting.Unproven):
            await _knock(module.SOCKET, os.urandom(32))
        await asyncio.sleep(0.05)
    finally:
        await _stop(running)

    assert calls == []


async def test_with_no_secret_written_yet_nobody_is_served(listener):
    """An add-on started before Home Assistant ever asked for a worker.

    It says so in its log and serves nobody, rather than falling back to
    serving anybody.
    """
    module, _ = listener
    calls: list = []
    running = await _serving(module, calls)

    try:
        _, writer = await asyncio.open_unix_connection(str(module.SOCKET))
        writer.close()
        await asyncio.sleep(0.05)
    finally:
        await _stop(running)

    assert calls == []


async def test_one_refused_caller_does_not_stop_the_next_being_served(listener):
    """A refusal is not the end of the service.

    One caller is served at a time, so anything that could wedge the loop
    would be a way to keep the door off the add-on for good.
    """
    module, config = listener
    secret = greeting.secret_at(config / "imou_vd1_local")
    calls: list = []
    running = await _serving(module, calls)

    try:
        await _knock(module.SOCKET, None)
        await asyncio.sleep(0.05)
        await _knock(module.SOCKET, secret)
        await asyncio.sleep(0.05)
    finally:
        await _stop(running)

    assert calls == ["served"]


def test_the_socket_and_its_directory_are_closed_to_everybody_else(listener):
    """0700 and 0600: not what keeps another add-on out, but what keeps
    another user out, and still worth having.
    """
    module, _ = listener
    listening = module.bind()
    try:
        assert stat.S_IMODE(module.SHARED.stat().st_mode) == 0o700
        assert stat.S_IMODE(module.SOCKET.stat().st_mode) == 0o600
    finally:
        listening.close()
        module.SOCKET.unlink(missing_ok=True)
