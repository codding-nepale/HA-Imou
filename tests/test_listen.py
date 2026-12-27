"""The add-on's caller, against the integration's own listener.

The one file this image owns is `addon/imou_vd1_face/rootfs/.../listen.py`,
and it is run by a container rather than imported by anything, so it is
loaded here the way that container loads it: by path, with nothing of Home
Assistant on the import path.

What these prove is the shape the whole thing rests on -- that the add-on
*calls* and Home Assistant listens, inside a configuration directory the
add-on maps read-only, so that nothing can take Home Assistant's place and
relay. And that what took the call still has to prove whose it is. Both
ends are the real ones: a test of one against a stub of the other would
pass however far apart they had drifted.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import os
import shutil
import tempfile
from pathlib import Path

import pytest
import pytest_socket

from custom_components.imou_vd1_local.face import greeting

HERE = Path(__file__).resolve().parents[1]
LISTEN = HERE / "addon/imou_vd1_face/rootfs/usr/lib/imou-vd1-face/listen.py"


def _loaded(monkeypatch, config: Path):
    """`listen.py` as the container runs it, pointed at a test's folders."""
    monkeypatch.setenv("VD1_HA_CONFIG", str(config))
    spec = importlib.util.spec_from_file_location("vd1_listen", LISTEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def unix_sockets():
    """Lets this file use a unix socket at all.

    Home Assistant's test plugin blocks ``socket.connect`` by host, and a
    unix socket has no host, so it blocks the very thing the two
    containers meet on.
    """
    pytest_socket.socket_allow_hosts(["127.0.0.1"], allow_unix_socket=True)
    yield
    pytest_socket.socket_allow_hosts(["127.0.0.1"])


@pytest.fixture
def home():
    # Short on purpose: a Unix socket's path has about a hundred bytes, and
    # pytest's own temporary directories spend most of them on their name.
    made = Path(tempfile.mkdtemp(prefix="vd1l-"))
    yield made
    shutil.rmtree(made, ignore_errors=True)


@pytest.fixture
def listener(home, monkeypatch, unix_sockets):
    """The add-on, and a configuration directory holding the real
    `greeting.py` where it expects the integration to be mapped.
    """
    config = home / "ha"
    component = config / "custom_components" / "imou_vd1_local" / "face"
    component.mkdir(parents=True)
    (component / "greeting.py").write_bytes(Path(greeting.__file__).read_bytes())
    module = _loaded(monkeypatch, config)
    # Quick, so that a test which never answers does not sit through the
    # add-on's ordinary patience.
    module.BETWEEN_CALLS = 0.02
    return module, config


async def _running(module, calls: list):
    """The add-on's loop, with the worker replaced by a note of being asked.

    What a proved exchange is given is not the point here and costs four
    models to make; what matters is whether it is given anything at all.
    """

    async def _one(link):
        # Held, the way a real exchange is: one call, one session, and the
        # next call only once this one has ended. Without that the loop
        # would serve, hang up and call again as fast as it could.
        calls.append("served")
        await asyncio.sleep(3600)

    module._one = _one
    return asyncio.ensure_future(module.serve())


async def _stop(running) -> None:
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running


async def _listening(path: Path):
    """Home Assistant's end: a socket the add-on can call, and no more."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return await asyncio.start_unix_server(lambda r, w: None, path=str(path))


def test_it_is_the_integrations_own_handshake_that_is_loaded(listener):
    """Loaded from the mapped integration, never carried in the image.

    If this image ever grew a copy, the two would be free to drift, and the
    first sign of it would be a door quietly back on numpy.
    """
    module, _ = listener

    assert module._greeting().MAGIC == greeting.MAGIC
    assert not (LISTEN.parent / "greeting.py").exists()


def test_it_calls_home_assistant_and_binds_nothing_itself(listener):
    """The shape the whole thing rests on.

    Home Assistant's configuration directory is mapped here read-only, so
    nothing in this container can create a socket in it -- and nothing can
    replace the one Home Assistant created. That is what stops another
    add-on relaying between the two real ends, which a handshake alone
    would not have stopped.
    """
    module, config = listener

    assert module.CALL == config / "imou_vd1_local" / "face-addon.sock"
    source = LISTEN.read_text()
    assert "def bind(" not in source, "this end listens for nobody"
    assert "/share" not in source.replace("`/share`", "")


async def test_a_call_waits_without_a_clock_until_it_is_wanted(listener):
    """A call sits in Home Assistant's queue until there is a visitor.

    That may be hours, so nothing times out before the first byte. If it
    did, an add-on would hang up on a door that was simply quiet, and
    would be missing at the moment it was wanted.
    """
    module, config = listener
    greeting.secret_at(config / "imou_vd1_local")
    calls: list = []
    server = await _listening(module.CALL)
    running = await _running(module, calls)

    try:
        # Far longer than any timeout in there would be.
        await asyncio.sleep(module.PROVING + 0.2)
        assert not running.done(), running
        assert calls == []
    finally:
        await _stop(running)
        server.close()
        await server.wait_closed()


async def test_what_cannot_prove_itself_is_given_nothing(listener):
    """Home Assistant's own configuration directory is mapped by more than
    one kind of add-on, so taking this call is not proof of being Home
    Assistant. Without the secret, no worker is started: not four models,
    not 250 MB, and not one frame of anybody's doorstep.
    """
    module, config = listener
    greeting.secret_at(config / "imou_vd1_local")
    calls: list = []
    taken: list = []

    async def pretending(reader, writer):
        taken.append(True)
        # The add-on hangs up the moment the answer does not match, so this
        # write may never land. That is the answer, not a fault.
        with contextlib.suppress(ConnectionError):
            writer.write(greeting.MAGIC + bytes(greeting.NONCE))
            await writer.drain()
            await reader.readexactly(greeting.NONCE + greeting.MAC)
            writer.write(bytes(greeting.MAC))
            await writer.drain()

    module.CALL.parent.mkdir(parents=True, exist_ok=True)
    server = await asyncio.start_unix_server(pretending, path=str(module.CALL))
    running = await _running(module, calls)

    try:
        await asyncio.sleep(0.3)
    finally:
        await _stop(running)
        server.close()
        await server.wait_closed()

    assert taken, "the add-on never called"
    assert calls == []


async def test_the_real_handshake_is_served(listener):
    """And the one that does hold the secret is given a worker."""
    module, config = listener
    secret = greeting.secret_at(config / "imou_vd1_local")
    calls: list = []
    done = asyncio.Event()

    async def home_assistant(reader, writer):
        await greeting.offer(reader.readexactly, writer.write, secret)
        done.set()

    module.CALL.parent.mkdir(parents=True, exist_ok=True)
    server = await asyncio.start_unix_server(home_assistant, path=str(module.CALL))
    running = await _running(module, calls)

    try:
        await asyncio.wait_for(done.wait(), 5.0)
        await asyncio.sleep(0.1)
    finally:
        await _stop(running)
        server.close()
        await server.wait_closed()

    assert calls == ["served"]


async def test_with_no_secret_written_yet_nothing_is_served(listener):
    """An add-on started before Home Assistant ever asked for a worker.

    It says so in its log and serves nobody, rather than falling back to
    serving anybody.
    """
    module, _ = listener
    calls: list = []
    woken = asyncio.Event()

    async def home_assistant(reader, writer):
        # The add-on hangs up on this the moment it finds no secret, so the
        # write may never land. That is the answer, not a fault.
        with contextlib.suppress(ConnectionError):
            writer.write(greeting.MAGIC + bytes(greeting.NONCE))
            await writer.drain()
        woken.set()

    module.CALL.parent.mkdir(parents=True, exist_ok=True)
    server = await asyncio.start_unix_server(home_assistant, path=str(module.CALL))
    running = await _running(module, calls)

    try:
        await asyncio.wait_for(woken.wait(), 5.0)
        await asyncio.sleep(0.2)
    finally:
        await _stop(running)
        server.close()
        await server.wait_closed()

    assert calls == []


async def test_it_keeps_calling_while_nobody_is_listening(listener):
    """Home Assistant starting later, or recognition turned on later.

    The add-on starts before Home Assistant does -- `startup: services` --
    so a refusal is the ordinary first answer and not a reason to stop.
    """
    module, config = listener
    secret = greeting.secret_at(config / "imou_vd1_local")
    calls: list = []
    running = await _running(module, calls)
    done = asyncio.Event()

    async def home_assistant(reader, writer):
        await greeting.offer(reader.readexactly, writer.write, secret)
        done.set()

    server = None
    try:
        await asyncio.sleep(0.2)
        assert not running.done(), "it gave up before anybody listened"
        module.CALL.parent.mkdir(parents=True, exist_ok=True)
        server = await asyncio.start_unix_server(
            home_assistant, path=str(module.CALL)
        )
        await asyncio.wait_for(done.wait(), 5.0)
        await asyncio.sleep(0.1)
    finally:
        await _stop(running)
        if server is not None:
            server.close()
            await server.wait_closed()

    assert calls == ["served"]


def test_the_environment_the_worker_is_given_holds_no_token(listener):
    """A Supervisor token would let its holder drive the whole Supervisor,
    and the face worker has no use for one.
    """
    module, _ = listener
    os.environ["SUPERVISOR_TOKEN"] = "not-a-real-token"
    try:
        given = module.environment()
    finally:
        del os.environ["SUPERVISOR_TOKEN"]

    assert "SUPERVISOR_TOKEN" not in given
    assert set(given) <= set(module.ENVIRONMENT) | {"PYTHONDONTWRITEBYTECODE"}
