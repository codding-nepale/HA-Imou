"""The add-on's whole job: hold a socket open, and run the integration's
own worker behind it.

**There is no engine here, and no protocol here.** Both live in
``custom_components/imou_vd1_local/``, which this container maps read-only
from Home Assistant's configuration directory and runs from there. A copy
would be a second version, and the day it drifted would be the day the door
and the debug page disagreed about what the camera saw. So the only Python
this image owns is the file you are reading, and all it does is carry bytes.

What it buys is ``onnxruntime``. Home Assistant OS is Alpine, so musl, and
onnxruntime publishes no musllinux wheel and no source distribution; the
integration therefore runs the models in a hand-written numpy graph
interpreter. ``vision/engine.py`` already prefers a session when one can be
opened and falls back to numpy when it cannot, so **nothing about the engine
changes here** -- only ``Engine.backend``. Measured on a developer machine on
26 December 2026, one core, both thread caps at 1: the detector is 19.9x
faster at the 640-wide frame the tap sends, and a 6.5 s take goes from
25.67 s of analysis to 2.50 s. The same measurement is why this is an
**add-on and not a requirement**: 2.50 s did not clear the 2 s bar the plan
set, the remaining 1.35 s is numpy no backend touches, and the models cost
104 MB more open. Refusing this add-on has to stay an ordinary answer.

**Which way round the socket goes, and why it is this way.** When Home
Assistant spawns the worker itself, Home Assistant listens and the worker
connects out to it. Across two containers neither can spawn the other, so
here the add-on listens on a path both containers map and Home Assistant
connects in. The worker still connects out -- to a second socket private to
this container -- and this process pours bytes between the two. It never
reads a header, never decodes a frame and never learns what a verdict is:
the framing is checked at both ends by ``face/protocol.py``, and a third
implementation of it in the middle is exactly the kind of drift the
read-only mapping exists to prevent.

That pour costs one extra copy of every frame through a 1 MiB buffer. A take
at the tap's width is about 66 MB, so it is tens of milliseconds against an
analysis of seconds -- and the buffer is the only memory this process holds,
which matters more: a relay that queued a whole take would put a second copy
of the doorstep in RAM.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import socket
import struct
import sys
from pathlib import Path

#: Home Assistant's own configuration directory, mapped read-only by
#: `config.yaml`'s `homeassistant_config` entry. Read-only because this
#: container has no business writing to the directory that holds somebody's
#: whole instance, and because the worker only ever reads from it.
HA_CONFIG = Path(os.environ.get("VD1_HA_CONFIG", "/homeassistant"))
#: The integration as HACS installed it. Run from here, never copied.
COMPONENT = HA_CONFIG / "custom_components" / "imou_vd1_local"
WORKER = COMPONENT / "face" / "worker.py"
#: Where `vision/fetch.py` puts the verified bundles: under Home Assistant's
#: config directory, inside the domain's own folder. The weights are not in
#: this image -- they are 80.9 MiB, they are checked against a recorded
#: SHA-256 by the integration, and two copies could disagree.
MODELS = HA_CONFIG / "imou_vd1_local" / "models"
#: The handshake both ends of the shared socket use, loaded from the
#: integration by path the way the worker is run from it. Not copied here:
#: two implementations of a handshake drift, and the day they drift this
#: add-on stops being used and nothing says why.
GREETING = COMPONENT / "face" / "greeting.py"
#: The secret that handshake is made of, which Home Assistant writes and
#: this container only ever reads. An add-on that asked for `share` and not
#: for the configuration directory cannot see it at all, and that is the
#: whole of what it buys.
SECRETS = HA_CONFIG / "imou_vd1_local"

#: Where Home Assistant listens, inside the configuration directory this
#: container maps read-only. Through a read-only mount a process may connect
#: to a unix socket and may not unlink one, create a file, or bind its own --
#: so nothing can take Home Assistant's place here, which is the whole reason
#: the rendezvous is not in `/share` any more. This add-on asks for no
#: writable mapping at all.
CALL = HA_CONFIG / "imou_vd1_local" / "face-addon.sock"

#: The worker's own end, inside this container and nowhere else. It exists
#: only while a worker is starting, exactly as the integration's does.
PRIVATE = Path(os.environ.get("VD1_PRIVATE", "/tmp/vd1-face-worker.sock"))

#: The virtual environment the image built: numpy and onnxruntime, and
#: nothing of Home Assistant.
PYTHON = os.environ.get("VD1_PYTHON", "/opt/venv/bin/python3")

#: All of this container's environment the worker is given. The rest holds,
#: among other things, `SUPERVISOR_TOKEN` -- a credential that would let the
#: holder drive the whole Supervisor API, and the face worker has no use for
#: it at all.
#:
#: `client.py` forwards `PYTHONHOME` and `PYTHONPATH` because Home Assistant's
#: interpreter needs them. They are left out here for the opposite reason:
#: the interpreter is a virtual environment that finds its own packages from
#: its own path, and either variable would send it somewhere else.
ENVIRONMENT = ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "TZ")

#: Matches the worker's own stream limit, so a read here is a write there.
CHUNK = 1 << 20

#: From spawn to the worker's connection. The integration allows 30 s from
#: spawn to the worker's first word (`FACE_START_TIMEOUT`); this is the first
#: half of that, and the greeting still has to cross afterwards.
START_TIMEOUT = 20.0

#: How long a worker whose connection has closed is given to leave on its
#: own before it is killed.
#:
#: **Short on purpose, and the reason is the next caller.** One caller is
#: served at a time, so this wait sits in front of whoever connects next, and
#: the integration gives the add-on only `ADDON_TIMEOUT` -- 2 s -- to answer
#: before it gives up and uses its own worker for the next fifteen minutes.
#: A worker whose stream has closed exits in milliseconds (`protocol.Closed`
#: ends its loop); one that does not is busy inside a model on an answer
#: nobody is waiting for any more, holding some 250 MB, and killing it is the
#: right thing rather than the impatient one.
LAST_BREATH = 0.5

#: How long a caller has to prove itself. Three messages of fixed size over
#: a local socket, so this bounds a caller that connects and then says
#: nothing -- which, since one caller is served at a time, would otherwise
#: sit in front of everybody else for as long as it liked.
PROVING = 5.0

#: How long between calls while Home Assistant is not listening. Short
#: enough that an owner turning recognition on does not wait for a doorbell
#: to notice, long enough to cost nothing on a door that never turns it on.
BETWEEN_CALLS = 0.5


def say(words: str) -> None:
    """One line in the add-on's log. The worker's own go there too."""
    print(f"imou vd1 face: {words}", file=sys.stderr, flush=True)


def environment() -> dict[str, str]:
    """What the worker is started with: a short allowlist, and no token."""
    kept = {name: os.environ[name] for name in ENVIRONMENT if name in os.environ}
    # The component is mapped read-only, so the interpreter cannot write the
    # bytecode it would otherwise try to. CPython handles that failure
    # quietly; telling it not to try at all saves a syscall per module and
    # says in one place why there is no __pycache__ in there.
    kept["PYTHONDONTWRITEBYTECODE"] = "1"
    return kept


def _greeting():
    """The integration's own handshake module, loaded by path.

    By path and not by import, because this container has only the standard
    library and the integration is a folder it maps rather than a package it
    installed. The module is written to need nothing else, and a test in the
    integration proves it loads this way.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("vd1_greeting", GREETING)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"{GREETING} is not there")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _proved(link: socket.socket) -> bool:
    """Whether what took this call holds the secret, before anything is said.

    **Before**, and that is the point of where this is called from: a
    stranger costs a closed connection, not four models, 250 MB and a look
    at somebody's doorstep. The secret is read afresh for each exchange, so
    an integration that writes one after this add-on started is answered
    without restarting anything.

    The first byte is waited for with no clock on it, because a call sits
    in Home Assistant's queue until it has a visitor to judge and that may
    be hours. Everything after it has one: a handshake that stops halfway
    is a fault, and a call nobody has taken yet is not.
    """
    loop = asyncio.get_running_loop()
    try:
        first = await _woken(link)
    except (OSError, ConnectionError) as error:
        say(f"the call ended before anything was asked of it: {error}")
        return False
    try:
        greeting = _greeting()
    except Exception as error:  # noqa: BLE001
        say(f"the handshake could not be read from the integration: {error}")
        return False
    try:
        secret = await loop.run_in_executor(
            None, greeting.read_secret, SECRETS / greeting.SECRET_NAME
        )
    except Exception as error:  # noqa: BLE001
        say(
            f"no secret to prove anybody by yet ({error}). Home Assistant "
            "writes it the first time it asks for a worker."
        )
        return False

    waiting = bytearray(first)

    async def read_exactly(how_many: int) -> bytes:
        while len(waiting) < how_many:
            more = await loop.sock_recv(link, how_many - len(waiting))
            if not more:
                break
            waiting.extend(more)
        held = bytes(waiting[:how_many])
        del waiting[:how_many]
        return held

    def write(data: bytes):
        return loop.sock_sendall(link, data)

    try:
        async with asyncio.timeout(PROVING):
            await greeting.answer(read_exactly, write, secret)
    except (greeting.Unproven, TimeoutError) as error:
        say(f"what took this call could not prove it was Home Assistant: {error}")
        return False
    # Nothing is left in `waiting` to hand on, and nothing can be: every
    # read above asks the kernel for exactly the bytes it still needs, so
    # the buffer is empty by construction. A mutation run is what said so
    # -- the check that used to stand here could not fail, and a guard that
    # cannot fail is not a guard.
    return True


def _credentials(link: socket.socket) -> tuple[int, int] | None:
    """The process and the user on the other end, where the kernel will say."""
    if not hasattr(socket, "SO_PEERCRED"):
        return None
    raw = link.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
    )
    pid, uid, _gid = struct.unpack("3i", raw)
    return pid, uid


async def _called() -> socket.socket:
    """A connection to Home Assistant, however long it takes to get one.

    **This end calls and does not listen, and that is a security
    decision.** The socket used to be here, in `/share` -- the only
    directory the Supervisor mounts read-write into both containers. But
    `/share` is the same `/share` for every add-on the owner installed and
    they all run as root, so one of them could unlink that socket, bind its
    own, pass the handshake through to the real engine, and then sit in the
    middle reading every frame of the doorstep and rewriting every verdict.

    Home Assistant's configuration directory is mapped here **read-only**,
    and a read-only mount is exactly the right shape: a process may connect
    to a unix socket through one, and may not unlink a file, create one, or
    bind its own. Measured, not assumed. So Home Assistant listens where
    nothing can take its place, and this end calls.

    Retried quietly, because the ordinary reasons for a refusal are Home
    Assistant still starting, or recognition not turned on yet.
    """
    loop = asyncio.get_running_loop()
    said = False
    while True:
        link = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        link.setblocking(False)
        try:
            await loop.sock_connect(link, str(CALL))
            return link
        except (OSError, ValueError) as error:
            link.close()
            if not said:
                say(f"waiting for Home Assistant to listen at {CALL}: {error}")
                said = True
            await asyncio.sleep(BETWEEN_CALLS)


async def _woken(link: socket.socket) -> bytes:
    """The first byte Home Assistant sends, with no clock on it.

    A call waits in the kernel's queue until Home Assistant has a visitor
    to judge, which may be hours. Only once it speaks does anything here
    get a deadline: a handshake that stops halfway is a fault, and a call
    nobody has taken yet is not.
    """
    first = await asyncio.get_running_loop().sock_recv(link, 1)
    if not first:
        raise ConnectionError("Home Assistant hung up without asking anything")
    return first


def _private() -> socket.socket:
    """The worker's end of the pair, closed to everybody but this process."""
    PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    PRIVATE.unlink(missing_ok=True)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(str(PRIVATE))
        PRIVATE.chmod(0o600)
        listener.listen(1)
        listener.setblocking(False)
    except BaseException:
        listener.close()
        PRIVATE.unlink(missing_ok=True)
        raise
    return listener


async def start() -> tuple[socket.socket, asyncio.subprocess.Process]:
    """A worker, connected and ready to be spoken to.

    The spawn is the integration's own, command for command: the same
    interpreter flag, the same two arguments, the same script. ``-P`` keeps
    the script's own directory off the worker's import path, which matters
    because the component holds a ``select.py`` that is Home Assistant's
    select platform and not the standard library's.

    Its connection is the only one taken, told by the process the kernel
    reports on the other end. Nothing else can reach this socket anyway --
    it is 0600 in a container's own ``/tmp`` -- but the check is what the
    integration does and costs a syscall.
    """
    if not WORKER.is_file():
        raise FileNotFoundError(
            f"{WORKER} is not there: is the Imou (local) integration "
            "installed in this Home Assistant?"
        )
    listener = _private()
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            PYTHON,
            "-P",
            str(WORKER),
            str(PRIVATE),
            str(MODELS),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            # Its stderr is left alone: what the worker says about its own
            # confinement, and about a model it could not score, belongs in
            # this add-on's log where somebody can read it.
            env=environment(),
        )
        link = await _accept_the_worker(listener, process)
    except BaseException:
        if process is not None:
            await _end(process)
        raise
    finally:
        listener.close()
        # Once the worker is connected its name is removed, and nothing is
        # left on the filesystem to find.
        PRIVATE.unlink(missing_ok=True)
    return link, process


async def _accept_the_worker(
    listener: socket.socket, process: asyncio.subprocess.Process
) -> socket.socket:
    """Waits for the worker, or for it to die, whichever comes first.

    Raced against its own death rather than simply waited for, so that a
    worker which could not import numpy says so in a second instead of
    leaving somebody at the door for twenty.
    """
    loop = asyncio.get_running_loop()

    async def arrival() -> socket.socket:
        while True:
            link, _ = await loop.sock_accept(listener)
            found = _credentials(link)
            if found is None or found[0] == process.pid:
                return link
            say(f"a connection from pid {found[0]} was not the worker's")
            link.close()

    coming = asyncio.create_task(arrival())
    dying = asyncio.create_task(process.wait())
    taken: socket.socket | None = None
    try:
        done, _ = await asyncio.wait(
            (coming, dying),
            timeout=START_TIMEOUT,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if coming in done and coming.exception() is None:
            taken = coming.result()
            return taken
        if dying in done:
            raise ConnectionError(f"the worker died at once ({dying.result()})")
        if coming in done:
            raise ConnectionError(f"the worker did not connect: {coming.exception()}")
        raise TimeoutError(f"the worker did not connect within {START_TIMEOUT:g} s")
    finally:
        for task in (coming, dying):
            task.cancel()
        # Gathered, so this function's own cancellation is not confused with
        # theirs and swallowed.
        results = await asyncio.gather(coming, dying, return_exceptions=True)
        # A connection that arrived while this was failing for another
        # reason would otherwise be an open file descriptor nobody holds.
        if isinstance(results[0], socket.socket) and results[0] is not taken:
            with contextlib.suppress(OSError):
                results[0].close()


async def _end(process: asyncio.subprocess.Process) -> None:
    """Lets the worker go, then makes it go, then says how it went.

    **This is what gives the memory back.** The record of 26 December puts a
    worker holding a take's frames at 286 MB under onnxruntime against 157 MB
    on numpy, and an add-on's memory is the owner's memory. So the worker
    lives exactly as long as the connection that needed it.
    """
    if process.returncode is None:
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(LAST_BREATH):
                await process.wait()
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
    code = await process.wait()
    if code < 0:
        try:
            how = signal.Signals(-code).name
        except ValueError:
            how = f"signal {-code}"
        say(f"the worker was killed by {how}")
    elif code:
        say(f"the worker exited with code {code}")


async def _pour(source: socket.socket, sink: socket.socket) -> None:
    """Everything that arrives on one, onto the other, until it ends.

    When the source ends, the sink is told so rather than simply dropped: a
    worker whose stream is shut cleanly returns 0 and exits of its own
    accord, where a worker whose socket vanished prints a broken stream.
    """
    loop = asyncio.get_running_loop()
    while True:
        chunk = await loop.sock_recv(source, CHUNK)
        if not chunk:
            with contextlib.suppress(OSError):
                sink.shutdown(socket.SHUT_WR)
            return
        await loop.sock_sendall(sink, chunk)


async def _relay(one: socket.socket, other: socket.socket) -> None:
    """Both directions at once, until either of them ends."""
    tasks = [
        asyncio.create_task(_pour(one, other)),
        asyncio.create_task(_pour(other, one)),
    ]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            # Raised here so that a broken pipe is logged as itself rather
            # than disappearing into a cancelled task.
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _one(link: socket.socket) -> None:
    """One caller, one worker, from the first byte to the last."""
    try:
        worker, process = await start()
    except (OSError, TimeoutError) as error:
        # Said in the log, and the caller is hung up on. The integration
        # reads that as a refusal with a reason, which is what it does with
        # a worker that would not start when it spawned one itself.
        say(f"no worker for this caller: {error}")
        return
    say(f"a worker is running for this caller (pid {process.pid})")
    try:
        await _relay(link, worker)
    except OSError as error:
        say(f"the exchange ended: {error}")
    finally:
        worker.close()
        await _end(process)


async def serve() -> int:
    """Calls Home Assistant, waits to be wanted, and serves one visitor.

    One call, one session, one worker, and then round again -- so the
    worker lives exactly as long as the exchange that needed it, and an
    idle add-on is the 24.8 MB of this process and nothing else.
    """
    say(f"calling Home Assistant at {CALL}")
    if not WORKER.is_file():
        say(
            f"{WORKER} is not there yet. That is only a fault once somebody "
            "asks: the integration is what installs it."
        )
    try:
        while True:
            link = await _called()
            try:
                found = _credentials(link)
                # Costs a syscall, and says the obvious: whatever is
                # listening inside Home Assistant's own configuration
                # directory runs as the user the Supervisor runs Core as.
                if found is not None and found[1] != os.geteuid():
                    say(f"what answered runs as uid {found[1]}, and was left")
                    continue
                # Nothing says this is Home Assistant and not another add-on
                # that maps the configuration directory. The handshake does.
                if not await _proved(link):
                    continue
                await _one(link)
            # One exchange may not take the service down with it.
            # Cancellation is not an Exception and still stops this, which
            # is the one thing that should.
            except Exception as error:  # noqa: BLE001
                say(f"that exchange ended badly: {type(error).__name__}: {error}")
            finally:
                link.close()
    finally:
        say("stopped")


def main() -> int:
    """Serves until the Supervisor stops this add-on."""
    try:
        asyncio.run(_until_stopped())
    except (OSError, PermissionError) as error:
        say(f"could not listen: {error}")
        return 1
    return 0


async def _until_stopped() -> None:
    """``serve``, with the Supervisor's SIGTERM as its ending.

    Without this the socket would be left behind on a stop, and the next
    start would find a name it had to remove before it could bind. It
    removes it anyway -- but a stop that tidies up after itself is one less
    thing for somebody to wonder about.
    """
    running = asyncio.create_task(serve())
    loop = asyncio.get_running_loop()
    for which in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(which, running.cancel)
    with contextlib.suppress(asyncio.CancelledError):
        await running


if __name__ == "__main__":
    raise SystemExit(main())
