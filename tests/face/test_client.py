"""The face worker's life: started on demand, bounded, and dead when idle."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import pytest_socket

from custom_components.imou_vd1_local.const import (
    DOMAIN,
    FACE_MAX_FRAMES,
    FACE_MAX_TEXT,
    FACE_RUN_DIR,
    FACE_SOCKET,
    MODELS,
    PROVISIONAL_FACE_BARS,
)
from custom_components.imou_vd1_local.face import client, protocol
from custom_components.imou_vd1_local.vision.verdict import Thresholds, Verdict

ROOT = Path(__file__).parents[2]
MODELS_DIR = ROOT / "models"
WORKER = Path(client.__file__).with_name("worker.py")

BARS = Thresholds(**PROVISIONAL_FACE_BARS)
FRAME = np.zeros((72, 128, 3), np.uint8)

# A worker that misbehaves as told: what a real one cannot be made to do.
FAKE = f"""
import asyncio, importlib.util, os, stat, sys
spec = importlib.util.spec_from_file_location(
    "protocol", {str(WORKER.with_name("protocol.py"))!r}
)
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)

mode, seen, path = sys.argv[1], sys.argv[2], sys.argv[3]

VERDICT = dict(
    name="undetermined", score=0.0, why="fine", signals={{}}, words={{}},
    conditions={{}}, frames=0, seconds=0.0,
)

async def main():
    with open(seen, "a") as out:
        out.write("%d %o %o %s\\n" % (
            os.getpid(),
            stat.S_IMODE(os.stat(path).st_mode),
            stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode),
            os.environ.get("SUPERVISOR_TOKEN", "-"),
        ))
    if mode == "never-connects":
        await asyncio.sleep(600)
    if mode == "exits":
        return
    reader, writer = await asyncio.open_unix_connection(path)
    async def send(header):
        writer.write(protocol.pack(header, []))
        await writer.drain()
    await send({{"hello": {{"affinity": "not pinned: no"}}}})
    while True:
        try:
            header, _ = await protocol.unpack(reader)
        except protocol.ProtocolError:
            return
        number = header["id"]
        if header.get("kind") == "scores":
            if mode == "pixels-back":
                import numpy as np
                writer.write(protocol.pack(
                    {{"id": number, "scores": {{"320": [[0.5, 10.0, 3.0]]}}}},
                    [np.zeros((2, 2, 3), np.uint8)],
                ))
                await writer.drain()
                continue
            if mode == "short-scores":
                await send({{"id": number, "scores": {{"320": []}}}})
            elif mode == "other-size":
                await send({{"id": number, "scores": {{"640": [[0.5, 10.0, 3.0]]}}}})
            else:
                await send({{"id": number, "scores": {{
                    str(one): [[0.5, 10.0, 3.0]] for one in header["sizes"]
                }}}})
            continue
        if mode == "stale":
            await send({{"id": number - 1, "verdict": VERDICT}})
        elif mode == "twice":
            await send({{"id": number, "verdict": VERDICT}})
            await send({{"id": number, "verdict": VERDICT}})
        elif mode == "wordy":
            long = "x\\n" * 4000
            await send({{"id": number, "verdict": {{
                **VERDICT, "why": long, "words": {{"pulse": long}},
                "conditions": {{"light": long}},
            }}}})
        elif mode == "huge":
            await send({{"id": number, "verdict": {{
                **VERDICT, "why": "x" * 200000,
            }}}})
        elif mode == "says-onnx":
            await send({{"id": number, "verdict": VERDICT,
                        "engine": "onnxruntime"}})
        elif mode == "odd-engine":
            await send({{"id": number, "verdict": VERDICT,
                        "engine": "guesswork"}})
        elif mode == "garbage":
            await send({{"id": number, "verdict": {{"name": "live"}}}})
        elif mode == "slow":
            await asyncio.sleep(0.3)
            await send({{"id": number, "verdict": VERDICT}})
        else:
            await send({{"id": number, "verdict": VERDICT}})

asyncio.run(main())
"""


@pytest.fixture
def home():
    # Short on purpose: a Unix socket's path has about a hundred bytes.
    made = Path(tempfile.mkdtemp(prefix="vd1-"))
    yield made
    shutil.rmtree(made, ignore_errors=True)


# A stand-in that can be **either side** of the choice: listening where
# the add-on listens, or connecting the way a worker we spawned does. One
# script for both, so that a difference between the two paths would have
# to be a difference in `client.py` -- which is the whole claim Task 11
# makes, there being no second engine to write.
BOTH = f"""
import asyncio, importlib.util, json, os, socket, sys
spec = importlib.util.spec_from_file_location(
    "protocol", {str(WORKER.with_name("protocol.py"))!r}
)
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)

# The real handshake, loaded by path the way the add-on's own listener
# loads it. A stand-in with a handshake of its own would prove nothing.
spec = importlib.util.spec_from_file_location(
    "greeting", {str(WORKER.with_name("greeting.py"))!r}
)
greeting = importlib.util.module_from_spec(spec)
spec.loader.exec_module(greeting)

mode, heard, engine, role, path = sys.argv[1:6]
secrets = sys.argv[6] if len(sys.argv) > 6 else ""

VERDICT = dict(
    name="undetermined", score=0.0, why="fine", signals={{}}, words={{}},
    conditions={{}}, frames=0, seconds=0.0,
)

async def talk(reader, writer):
    async def send(header):
        writer.write(protocol.pack(header, []))
        await writer.drain()
    if mode == "silent":
        await asyncio.sleep(600)
    if role == "listen" and mode == "impostor":
        # Enough bytes to be an answer, and the wrong ones.
        writer.write(bytes(96))
        await writer.drain()
    if role == "listen" and mode != "impostor":
        # Woken first, then the secret -- the order the real listener keeps,
        # and the one that matters: a call waits in the kernel's queue until
        # Home Assistant wants a worker, and Home Assistant writes the secret
        # before it says anything. Reading it on connecting would be reading
        # it before it is written.
        held = bytearray(await reader.readexactly(1))

        async def read_exactly(how_many):
            while len(held) < how_many:
                held.extend(await reader.readexactly(how_many - len(held)))
            taken = bytes(held[:how_many])
            del held[:how_many]
            return taken

        await greeting.answer(
            read_exactly,
            writer.write,
            greeting.read_secret(os.path.join(secrets, greeting.SECRET_NAME)),
        )
    if mode == "dozy":
        await asyncio.sleep(3)
    await send({{"hello": {{"affinity": "0", "core_dumps": "off"}}}})
    while True:
        try:
            header, frames = await protocol.unpack(reader)
        except protocol.ProtocolError:
            return
        number = header.pop("id")
        with open(heard, "a") as out:
            out.write(json.dumps(
                {{"role": role, "frames": len(frames), "header": header}},
                sort_keys=True,
            ) + "\\n")
        if mode == "dies":
            os._exit(1)
        if mode == "slow":
            await asyncio.sleep(30)
        kind = header.get("kind")
        if kind == "scores":
            await send({{"id": number, "scores": {{
                str(one): [[0.5, 10.0, 3.0]] * len(frames)
                for one in header["sizes"]
            }}}})
        elif kind == "boxes":
            await send({{"id": number, "boxes": [[] for one in frames]}})
        else:
            await send({{
                "id": number, "verdict": VERDICT, "engine": engine,
                "seen": {{}},
            }})

async def main():
    # Both roles call now: the worker calls the socket Home Assistant made
    # for it, and the add-on calls the one Home Assistant listens on for
    # add-ons. The difference is which socket, and the handshake.
    if role != "listen":
        reader, writer = await asyncio.open_unix_connection(path)
        await talk(reader, writer)
        return
    calls = []
    # A wedged add-on has called more than once by the time anybody looks:
    # it hangs up on nothing, so every call it ever made is still queued.
    # One of them would make the cost of a wedged add-on look like the cost
    # of a single call, which is the thing being measured.
    wanted = 4 if mode == "silent" else 1
    while len(calls) < wanted:
        try:
            calls.append(await asyncio.open_unix_connection(path))
        except OSError:
            await asyncio.sleep(0.05)
    for reader, writer in calls:
        await talk(reader, writer)

asyncio.run(main())
"""


@pytest.fixture
async def make(home):
    made: list[client.Worker] = []

    def build(
        mode: str | None = None,
        *,
        standin: bool = False,
        engine: str = "onnxruntime",
        **options,
    ) -> client.Worker:
        hass = SimpleNamespace(
            config=SimpleNamespace(path=lambda *parts: str(home.joinpath(*parts))),
            # Where `doorway` leaves the socket it opened at set-up, for a
            # worker to take over.
            data={},
            # The worker reads the add-on's secret off the loop, the way
            # Home Assistant reads any file. The double has to offer that
            # too, or the one thing it stands in for is the thing it hides.
            async_add_executor_job=lambda work, *given: asyncio.get_running_loop(
            ).run_in_executor(None, work, *given),
        )
        # **Never the real one.** Every test but the ones about the choice
        # itself is about a worker of our own, and a developer's machine
        # that happened to have an add-on's socket would quietly run them
        # against something else.
        if "addon" not in options:
            options["addon"] = home / "no-addon" / client.ADDON_SOCKET
            # And since none is coming, nothing waits for one. The wait is
            # for the first look of a door that does have an add-on, and
            # the tests about that pass a path one is calling.
            options.setdefault("call", 0.0)
        if standin:
            script = home / "standin.py"
            script.write_text(BOTH)
            options["command"] = [
                sys.executable, str(script), mode or "fine",
                str(home / "heard"), engine, "connect",
            ]
        elif mode is None:
            options.setdefault("models", MODELS_DIR)
        else:
            script = home / "fake.py"
            script.write_text(FAKE)
            options["command"] = [
                sys.executable,
                str(script),
                mode,
                str(home / "seen"),
            ]
        made.append(client.Worker(hass, **options))
        return made[-1]

    yield build
    for worker in made:
        await worker.close()


@pytest.fixture
def unix_sockets():
    """Lets this file connect to a unix socket at all.

    Home Assistant's test plugin blocks ``socket.connect`` by host, and a
    unix socket has no host, so it blocks the very thing the add-on is
    reached by. Blocked, it raises a ``RuntimeError`` and not an
    ``OSError`` -- worth knowing, since it is what showed that the
    fallback has to catch whatever comes out of that reach rather than a
    chosen few.
    """
    pytest_socket.socket_allow_hosts(["127.0.0.1"], allow_unix_socket=True)
    yield
    pytest_socket.socket_allow_hosts(["127.0.0.1"])


@pytest.fixture
async def addon(home, unix_sockets):
    """An add-on, calling the socket the integration listens on.

    It calls rather than listens, because that is the way round the real
    one works: Home Assistant's configuration directory is mapped into the
    add-on read-only, so nothing in there can bind a socket, and nothing
    can replace the one Home Assistant bound.

    So this returns the path for the worker to *listen* on, and the
    stand-in knocks at it until it is there.
    """
    started: list[asyncio.subprocess.Process] = []

    async def serve(mode: str = "fine", engine: str = "onnxruntime") -> Path:
        script = home / "standin.py"
        script.write_text(BOTH)
        where = home / DOMAIN / client.ADDON_SOCKET
        started.append(
            await asyncio.create_subprocess_exec(
                sys.executable, str(script), mode, str(home / "heard"),
                engine, "listen", str(where), str(home / DOMAIN),
            )
        )
        return where

    yield serve
    for process in started:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()


async def _ask(worker: client.Worker, count: int = 2):
    """The verdict of one run.

    A run answers with a `Sighting` now -- the verdict and what was seen.
    Most of this file is about the worker's life rather than about what it
    saw, so the verdict is unwrapped here and `_seen` is for the rest.
    """
    return (await _seen(worker, count)).verdict


def _seen(worker: client.Worker, count: int = 2):
    frames = [FRAME] * count
    return worker.ask(frames, [at / 10 for at in range(count)], "daylight", BARS)


def _started(home: Path) -> list[list[str]]:
    return [line.split() for line in (home / "seen").read_text().splitlines()]


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _sockets(home: Path) -> list[Path]:
    """Every socket left lying about -- except the one that is meant to be.

    The door listens for the add-on's call for as long as the worker
    exists, so that socket is not litter; it is the thing itself, and
    `close` is what takes it away. A test about that is below.
    """
    return [
        one
        for one in home.rglob("*")
        if one.is_socket() and one.name != client.ADDON_SOCKET
    ]


def _refused(sighting, *words: str) -> None:
    # Every run comes back as a Sighting now; the verdict is inside it,
    # and a refusal carries nothing seen because nothing was.
    verdict = sighting.verdict if hasattr(sighting, "verdict") else sighting
    assert isinstance(verdict, Verdict)
    if hasattr(sighting, "boxes"):
        assert sighting.boxes == () and sighting.vector is None
    assert verdict.name == "undetermined"
    assert verdict.score == 0.0
    assert verdict.conditions["refused"] is True
    for word in words:
        assert word in verdict.why


async def _until(true, seconds: float = 20.0) -> None:
    async with asyncio.timeout(seconds):
        while not true():
            await asyncio.sleep(0.02)


# -- Against the real worker -------------------------------------------------


async def test_a_real_worker_answers_confined_and_behind_home_assistant(make, home):
    worker = make()

    verdict = await _ask(worker)

    assert verdict.name == "undetermined"
    assert verdict.why.endswith("not one of 2 frames carried a single face")
    assert "refused" not in verdict.conditions
    pid = worker.pid
    assert len(os.sched_getaffinity(pid)) == 1
    assert worker.confinement["OPENBLAS_NUM_THREADS"] == "1"
    assert worker.confinement["affinity"].isdigit()
    assert os.getpriority(os.PRIO_PROCESS, pid) > os.getpriority(os.PRIO_PROCESS, 0)
    assert Path(f"/proc/{pid}/oom_score_adj").read_text().strip() == "1000"
    assert _sockets(home) == []


async def test_the_first_ask_starts_the_worker_and_the_second_does_not(make):
    worker = make()
    assert worker.pid is None

    await _ask(worker)
    first = worker.pid
    second = await _ask(worker)

    assert first is not None
    assert worker.pid == first
    assert "refused" not in second.conditions


async def test_it_dies_after_the_idle_window_and_starts_again_when_asked(make):
    worker = make(idle=0.2)
    await _ask(worker)
    first = worker.pid

    await _until(lambda: worker.pid is None and _gone(first))
    verdict = await _ask(worker)

    assert "refused" not in verdict.conditions
    assert worker.pid not in (None, first)


async def test_a_worker_that_dies_mid_request_gives_a_refusal_with_a_reason(make):
    # Review Focus 1
    worker = make()
    await _ask(worker)
    first = worker.pid
    asking = asyncio.create_task(_ask(worker, 40))
    await asyncio.sleep(0.5)
    assert not asking.done()

    os.kill(first, signal.SIGKILL)
    verdict = await asyncio.wait_for(asking, 10)

    _refused(verdict, "died", "SIGKILL")
    assert worker.pid is None
    assert "refused" not in (await _ask(worker)).conditions


async def test_a_worker_that_died_between_two_requests_is_replaced(make):
    worker = make()
    await _ask(worker)
    first = worker.pid
    os.kill(first, signal.SIGKILL)
    await _until(lambda: worker.pid is None)

    verdict = await _ask(worker)

    assert "refused" not in verdict.conditions
    assert worker.pid not in (None, first)


async def test_a_worker_that_never_answers_is_given_up_on_and_killed(make, home):
    worker = make(answer_base=1.0, per_frame=0.0)
    await _ask(worker, 0)
    first = worker.pid
    os.kill(first, signal.SIGSTOP)

    verdict = await asyncio.wait_for(_ask(worker), 10)

    _refused(verdict, "no answer within 1")
    assert _gone(first)
    assert worker.pid is None
    assert _sockets(home) == []


async def test_close_leaves_no_process_and_no_socket_file_behind(make, home):
    worker = make()
    await _ask(worker)
    first = worker.pid

    await worker.close()

    assert _gone(first)
    assert _sockets(home) == []
    _refused(await _ask(worker), "closed")
    assert worker.pid is None


async def test_close_does_not_wait_for_the_request_in_hand(make):
    worker = make()
    await _ask(worker)
    first = worker.pid
    asking = asyncio.create_task(_ask(worker, 40))
    await asyncio.sleep(0.3)

    await asyncio.wait_for(worker.close(), 5)

    _refused(await asking, "closed")
    assert _gone(first)


async def test_a_cancelled_request_takes_its_worker_with_it(make):
    worker = make()
    await _ask(worker)
    first = worker.pid
    asking = asyncio.create_task(_ask(worker, 40))
    await asyncio.sleep(0.3)

    asking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asking

    assert _gone(first)


async def test_models_that_cannot_be_opened_are_a_refusal_naming_it(make, home):
    worker = make(models=home / "nothing")

    verdict = await _ask(worker)
    first = worker.pid

    _refused(verdict, "FileNotFoundError")
    # It could not judge, said so, and is not killed for it.
    assert first is not None
    _refused(await _ask(worker), "FileNotFoundError")
    assert worker.pid == first


async def test_a_worker_whose_parent_forgot_it_kills_itself(home):
    """The budget sent with a request holds even with nobody left to kill."""
    path = str(home / "s")
    connected: asyncio.Future = asyncio.get_running_loop().create_future()
    server = await asyncio.start_unix_server(
        lambda *streams: connected.set_result(streams), path
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-P", str(WORKER), path, str(MODELS_DIR)
    )
    try:
        reader, writer = await asyncio.wait_for(connected, 30)
        await protocol.unpack(reader)
        header = {
            **protocol.request("daylight", BARS),
            "id": 1,
            "budget": 1,
            "times": [at / 10 for at in range(60)],
        }
        writer.write(protocol.pack(header, [FRAME] * 60))

        assert await asyncio.wait_for(process.wait(), 15) == -signal.SIGALRM
        writer.close()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        server.close()


@pytest.mark.parametrize(("sent", "code"), [(b"", 0), (b"\0\0", 1)])
async def test_the_worker_tells_a_disconnect_from_a_truncation(home, sent, code):
    path = str(home / "s")
    connected: asyncio.Future = asyncio.get_running_loop().create_future()
    server = await asyncio.start_unix_server(
        lambda *streams: connected.set_result(streams), path
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-P",
        str(WORKER),
        path,
        str(MODELS_DIR),
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        reader, writer = await asyncio.wait_for(connected, 30)
        await protocol.unpack(reader)
        writer.write(sent)
        writer.close()

        _, errors = await asyncio.wait_for(process.communicate(), 15)

        assert process.returncode == code
        assert bool(errors) is bool(code)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        server.close()


@contextlib.asynccontextmanager
async def _spoken_to(home: Path, models: Path = MODELS_DIR):
    """A real worker with nothing between it and the test, past its hello."""
    path = str(home / "s")
    connected: asyncio.Future = asyncio.get_running_loop().create_future()
    server = await asyncio.start_unix_server(
        lambda *streams: connected.set_result(streams), path
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-P", str(WORKER), path, str(models)
    )
    try:
        reader, writer = await asyncio.wait_for(connected, 30)
        hello, _ = await protocol.unpack(reader)
        yield SimpleNamespace(
            process=process,
            reader=reader,
            writer=writer,
            hello=hello["hello"],
        )
        writer.close()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        server.close()


async def _exchange(worker, frames: list, **more) -> dict:
    header = {
        **protocol.request("daylight", BARS),
        "id": 1,
        "times": [at / 10 for at in range(len(frames))],
        **more,
    }
    worker.writer.write(protocol.pack(header, frames))
    reply, _ = await asyncio.wait_for(protocol.unpack(worker.reader), 30)
    return reply


async def test_a_request_answered_in_time_leaves_no_alarm_behind(home):
    async with _spoken_to(home) as worker:
        # Opens the models, so that the budget below is not spent on that.
        await _exchange(worker, [])

        assert "verdict" in await _exchange(worker, [], budget=1)
        await asyncio.sleep(1.5)

        assert worker.process.returncode is None
        assert "verdict" in await _exchange(worker, [])


def _resident(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise AssertionError("no VmRSS")


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="no /proc")
async def test_an_idle_worker_keeps_none_of_the_last_frames(home):
    # Large enough that the allocator hands each back to the system.
    big = [np.ones((2048, 2730, 3), np.uint8)] * 6
    async with _spoken_to(home, home / "nothing") as worker:
        await _exchange(worker, [])
        before = _resident(worker.process.pid)

        assert "refused" in await _exchange(worker, big)

        await _until(
            lambda: _resident(worker.process.pid) < before + (1 << 25), 5
        )


@pytest.mark.skipif(
    not Path("/proc/self/limits").exists() or os.geteuid() == 0,
    reason="needs /proc, and a user the kernel says no to",
)
async def test_a_crash_of_the_worker_writes_no_core(home):
    async with _spoken_to(home) as worker:
        limits = Path(f"/proc/{worker.process.pid}/limits").read_text()
        core = next(
            line for line in limits.splitlines() if "core file" in line
        )
        assert core.split()[4:6] == ["0", "0"]
        # The limit does not reach a core piped to a handler: not being
        # dumpable does, and shows as its links being closed to its owner.
        with pytest.raises(PermissionError):
            os.readlink(f"/proc/{worker.process.pid}/cwd")
        assert worker.hello["core_dumps"] == "off"
        assert worker.hello["dumpable"] == "off"


# -- Against a worker that misbehaves ----------------------------------------


async def test_the_socket_is_not_world_writable(make, home, monkeypatch):
    monkeypatch.setenv("SUPERVISOR_TOKEN", "secret")
    old = os.umask(0)
    try:
        worker = make("fine")
        await _ask(worker)
    finally:
        os.umask(old)

    _, socket_mode, directory_mode, token = _started(home)[0]
    assert int(socket_mode, 8) == stat.S_IRUSR | stat.S_IWUSR
    assert int(directory_mode, 8) == stat.S_IRWXU
    assert token == "-", "Home Assistant's secrets went to the worker"
    assert _sockets(home) == []


# Connects, says what a worker would, and prints what it then hears.
STRANGER = """
import socket, sys
link = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
link.connect(sys.argv[1])
link.sendall(bytes.fromhex(sys.argv[2]))
print("connected", flush=True)
link.settimeout(30)
try:
    print(repr(link.recv(1)))
except ConnectionResetError:
    print(repr(b""))
"""


@pytest.mark.skipif(
    not hasattr(socket, "SO_PEERCRED"), reason="the kernel does not say who"
)
async def test_only_the_worker_that_was_started_is_taken(make):
    worker = make("fine", answer_base=2.0, per_frame=0.0)
    listen = worker._listen
    strangers: list[subprocess.Popen] = []

    def listen_to_a_stranger_first():
        listener = listen()
        # Another process than the worker gets there before it.
        hello = protocol.pack({"hello": {"affinity": "stranger"}}, [])
        strangers.append(
            subprocess.Popen(
                [sys.executable, "-c", STRANGER, str(worker._path), hello.hex()],
                stdout=subprocess.PIPE,
                text=True,
            )
        )
        assert strangers[0].stdout.readline() == "connected\n"
        return listener

    worker._listen = listen_to_a_stranger_first
    try:
        verdict = await _ask(worker)

        assert verdict.why == "fine"
        assert worker.confinement == {"affinity": "not pinned: no"}
        # Hung up on, with or without its greeting read.
        heard, _ = strangers[0].communicate(timeout=10)
        assert heard == "b''\n"
    finally:
        for stranger in strangers:
            stranger.kill()
            stranger.wait()


async def test_a_socket_left_by_an_earlier_worker_is_no_obstacle(make, home):
    left = home / DOMAIN / FACE_RUN_DIR / FACE_SOCKET
    left.parent.mkdir(parents=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as earlier:
        earlier.bind(str(left))
    assert left.is_socket()

    verdict = await _ask(make("fine"))

    assert verdict.why == "fine"


async def test_a_pin_that_failed_is_reported(make, caplog):
    worker = make("fine")

    await _ask(worker)

    assert worker.confinement == {"affinity": "not pinned: no"}
    assert "not pinned: no" in caplog.text


@pytest.mark.parametrize(
    ("mode", "word"),
    [("never-connects", "start"), ("exits", "exit code 0")],
)
async def test_a_worker_that_never_arrives_is_a_refusal(make, home, mode, word):
    worker = make(mode, start_timeout=1.0)

    verdict = await asyncio.wait_for(_ask(worker), 10)

    _refused(verdict, word)
    assert worker.pid is None
    assert _gone(int(_started(home)[0][0]))
    assert _sockets(home) == []


async def test_a_command_that_cannot_be_run_is_a_refusal(make):
    worker = make("fine")
    worker._command = ["/nonexistent/python"]

    _refused(await _ask(worker), "FileNotFoundError")


@pytest.mark.parametrize("mode", ["stale", "twice"])
async def test_an_answer_to_another_question_is_discarded(make, home, mode):
    worker = make(mode)
    if mode == "twice":
        assert (await _ask(worker)).why == "fine"
    first = worker.pid

    verdict = await _ask(worker)

    _refused(verdict, "another question")
    assert worker.pid is None
    assert first is None or _gone(first)


async def test_the_sentences_of_an_answer_are_cut_to_size(make):
    verdict = await _ask(make("wordy"))

    for text in (verdict.why, verdict.words["pulse"], verdict.conditions["light"]):
        assert len(text) == FACE_MAX_TEXT
        assert "\n" not in text


@pytest.mark.parametrize("mode", ["huge", "garbage"])
async def test_an_answer_that_cannot_be_taken_is_a_refusal(make, mode):
    worker = make(mode)

    verdict = await _ask(worker)

    _refused(verdict)
    assert len(verdict.why) <= FACE_MAX_TEXT
    assert worker.pid is None


async def test_two_callers_at_once_share_one_worker_and_a_third_is_refused(
    make, home
):
    worker = make("slow", idle=0.1)

    one, two, three = await asyncio.gather(_ask(worker), _ask(worker), _ask(worker))

    assert [one.why, two.why] == ["fine", "fine"]
    _refused(three, "busy")
    assert len(_started(home)) == 1


@pytest.mark.parametrize(
    ("frames", "times", "word"),
    [
        ([FRAME] * (FACE_MAX_FRAMES + 1), [0.0] * (FACE_MAX_FRAMES + 1), "frames"),
        ([FRAME], [0.0, 1.0], "times"),
        ([np.zeros((1 << 13, 1 << 13, 3), np.uint8)], [0.0], "bytes"),
    ],
)
async def test_a_request_too_large_or_crooked_starts_nothing(
    make, home, frames, times, word
):
    worker = make("fine")

    _refused(await worker.ask(frames, times, "daylight", BARS), word)

    assert not (home / "seen").exists()


# -- What the worker does with a request -------------------------------------


def _load_worker():
    spec = importlib.util.spec_from_file_location("face_worker_under_test", WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_single_frame_score_is_the_median_over_a_few_kept_frames():
    from custom_components.imou_vd1_local.vision import take, verdict

    face = SimpleNamespace()
    scored: list[int] = []

    class Detector:
        def faces(self, frame):
            return [face]

    # `_seen` describes the last kept frame back, so the stand-in face has
    # to look like one. Landmarks of nothing: this test is about the
    # median, and a vector is only taken when a namer is there to take it.
    face.box = (0, 0, 4, 4)
    face.landmarks = [(0.0, 0.0)] * 5
    # A detection carries one, and at this run's rate the box between two
    # detections is carried, which reads it.
    face.score = 0.9

    class Liveness:
        def score(self, frame, found):
            assert found is face
            scored.append(int(frame[0, 0, 0]))
            return scored[-1] / 100

    given = {}

    def judge(run, single_frame, light, bars):
        given.update(
            run=run,
            single=single_frame,
            light=light,
            bars=bars,
            # The run's own frames, before the named frame is scored on
            # its own account afterwards.
            scored=list(scored),
        )
        return "judged"

    frames = [np.full((8, 8, 3), at, np.uint8) for at in range(21)]
    # Nine a second: the rate this camera falls to when it is busy, at
    # which the detector is asked about every frame. This test is about
    # the median over the frames that were kept, and a run thinning its
    # own detections would be testing that instead.
    times = [at / 9 for at in range(21)]
    header = {**protocol.request("infrared", BARS), "times": times}
    from custom_components.imou_vd1_local.vision.motion import turn_of

    vision = SimpleNamespace(
        Take=take.Take,
        Thresholds=verdict.Thresholds,
        judge=judge,
        turn_of=turn_of,
        landmark_step=0.2,
    )

    verdict, seen = _load_worker().answer(
        vision, (Detector(), Liveness(), object()), header, frames
    )
    assert verdict == "judged"
    # Nothing was seen worth describing: the stub's faces are not Faces.
    assert seen["vector"] is None
    # The level holds from frame 8 on: the frames of the light still
    # settling are not shown to the model.
    assert given["scored"] == [8, 10, 13, 15, 18]
    assert given["single"] == sorted(given["scored"])[2] / 100
    # And once more afterwards, on the frame a name would have come off.
    # Frame 8: the name is decided in the judged frames, which is where
    # the settling gate leaves this run starting, and the named frame is
    # then weighed on its own account after the run.
    assert scored == [*given["scored"], 8]
    assert given["light"] == "infrared"
    assert given["bars"] == BARS
    assert given["run"].times == tuple(times)


async def test_the_worker_does_not_trust_the_budget_it_is_handed(home):
    path = str(home / "s")
    connected: asyncio.Future = asyncio.get_running_loop().create_future()
    server = await asyncio.start_unix_server(
        lambda *streams: connected.set_result(streams), path
    )
    # The real worker, with what it asks of the kernel written down instead.
    spied = f"""
import importlib.util, signal, sys
spec = importlib.util.spec_from_file_location("worker", {str(WORKER)!r})
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
signal.alarm = lambda seconds: print(seconds, flush=True)
raise SystemExit(worker.main(sys.argv[1:]))
"""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-P",
        "-c",
        spied,
        path,
        str(home / "no-models"),
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        reader, writer = await asyncio.wait_for(connected, 30)
        await protocol.unpack(reader)
        writer.write(protocol.pack({"id": 1, "budget": 10**12}, []))
        await asyncio.wait_for(protocol.unpack(reader), 30)
        writer.close()

        printed, _ = await asyncio.wait_for(process.communicate(), 15)

        assert process.returncode == 0
        longest = _load_worker().LONGEST_BUDGET
        assert printed.decode().split() == [str(longest), "0"]
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        server.close()


def test_the_models_the_worker_opens_are_ones_that_are_published():
    worker = _load_worker()

    assert {worker.DETECTOR, *worker.LIVENESS} <= set(MODELS)


# -- Scoring, for a calibration ----------------------------------------------


async def test_a_real_worker_scores_every_frame_at_every_size(make):
    worker = make()

    got = await worker.score([FRAME, FRAME, FRAME], (320, 640))

    assert sorted(got) == [320, 640]
    for rows in got.values():
        assert len(rows) == 3
        # A frame of nothing: found nothing, and says so rather than
        # leaving the sweep a gap to guess at.
        assert all(
            reading.score == 0.0
            and reading.face_px == 0.0
            and reading.eyes_px == 0.0
            for reading in rows
        )


async def test_a_worker_that_sends_pixels_back_is_refused(make):
    # Replies are read with no payload allowed at all. A worker that puts
    # a picture in one is not believed and does not get to keep running.
    worker = make("pixels-back")

    with pytest.raises(client.ScoringFailed):
        await worker.score([FRAME], (320,))

    assert worker.pid is None


async def test_a_request_of_no_known_kind_is_refused_and_the_worker_lives(make):
    worker = make()
    await worker.score([FRAME], (320,))  # brings one up
    pid = worker.pid

    worker._number += 1
    reply, _ = await worker._connection.ask(
        {"kind": "nonsense", "id": worker._number}, [], timeout=30.0
    )

    assert "no such request" in reply["refused"]
    assert worker.pid == pid  # refused, not died of


async def test_a_size_this_worker_does_not_score_is_refused_before_it_is_sent(
    make,
):
    worker = make()

    with pytest.raises(client.ScoringFailed, match="no such input size"):
        await worker.score([FRAME], (224,))

    assert worker.pid is None  # nothing was started to be told no


async def test_the_frame_cap_applies_to_scoring_too(make):
    worker = make()

    with pytest.raises(client.ScoringFailed, match="more than"):
        await worker.score([FRAME] * (FACE_MAX_FRAMES + 1), (320,))

    assert worker.pid is None


async def test_scoring_a_closed_worker_says_so_rather_than_starting_one(make):
    worker = make()
    await worker.close()

    with pytest.raises(client.ScoringFailed, match="closed"):
        await worker.score([FRAME], (320,))


def test_the_worker_scores_only_the_sizes_on_its_own_list():
    # The allowlist is the worker's, not the asker's: a size is a number
    # that reaches a model's input shape.
    module = _load_worker()
    models = (object(), object(), object())

    for asked in ([224], [], "320", [320, 224], [320.0], [-1], [True]):
        with pytest.raises(ValueError, match="not sizes this worker scores"):
            module.score(SimpleNamespace(), models, {"sizes": asked}, [])


def test_the_worker_scores_both_of_its_sizes_when_told_none():
    module = _load_worker()
    seen: list[tuple] = []

    class Detector:
        def __init__(self, found, size):
            seen.append(size)

        def faces(self, frame, threshold):
            assert threshold == module.SCORE_FLOOR
            return []

    out = module.score(
        SimpleNamespace(Detector=Detector), (None, None, object()), {}, [FRAME]
    )

    assert seen == [(320, 320), (640, 640)]
    assert out == {"320": [[0.0, 0.0, 0.0]], "640": [[0.0, 0.0, 0.0]]}


def test_the_worker_sends_back_the_face_as_the_source_frame_has_it():
    module = _load_worker()
    found = SimpleNamespace(
        score=0.8123456,
        box=(10, 20, 180, 290),
        # Right eye, left eye, then the three the distance never uses.
        landmarks=[(40, 60), (40 + 48, 60 + 14), (0, 0), (0, 0), (0, 0)],
    )

    class Detector:
        def __init__(self, found_engine, size):
            pass

        def faces(self, frame, threshold):
            return [found]

    out = module.score(
        SimpleNamespace(Detector=Detector),
        (None, None, object()),
        {"sizes": [320]},
        [FRAME],
    )

    # The larger side of the box, in the pixels of the frame it was found
    # in -- which is what the recogniser would be handed, not what the
    # detector saw at its own input.
    # 48 across and 14 down is a 50-pixel gap, and it cost nothing: the
    # detector had already found both eyes.
    assert out == {"320": [[0.8123, 290.0, 50.0]]}


async def test_an_answer_about_other_sizes_than_those_asked_is_refused(make):
    # Asked about one size and told about another, the sweep afterwards
    # would read an absence as "this size could not separate".
    worker = make("other-size")

    with pytest.raises(client.ScoringFailed, match="told about"):
        await worker.score([FRAME], (320,))

    # An answer that cannot be taken is not one to go on asking after.
    assert worker.pid is None


async def test_an_answer_short_of_a_reading_a_frame_is_refused(make):
    # Fewer readings than frames and every count the sweep makes -- the
    # share seen, the share clear of the scene -- is taken over the wrong
    # denominator, which reads as a cleaner door than the one measured.
    worker = make("short-scores")

    with pytest.raises(client.ScoringFailed, match="every frame"):
        await worker.score([FRAME, FRAME], (320,))

    # An answer that cannot be taken is not one to go on asking after.
    assert worker.pid is None


async def test_an_unknown_kind_is_refused_before_a_single_model_is_opened(
    make, home
):
    # The headline claim of this request type, and the only way to see it
    # from outside: point the worker at models that are not there. A
    # request of no known kind must still be refused in words, because it
    # is turned away before anything is loaded. A real one then fails on
    # the models, which is how we know they were never opened before.
    worker = make(models=home / "no-models-here")
    await worker._start()

    worker._number += 1
    reply, _ = await worker._connection.ask(
        {"kind": "nonsense", "id": worker._number}, [], timeout=30.0
    )
    assert "no such request" in reply["refused"]

    with pytest.raises(client.ScoringFailed) as failed:
        await worker.score([FRAME], (320,))
    assert "no such request" not in str(failed.value)


async def test_a_request_with_no_kind_at_all_is_refused_too(make):
    worker = make()
    await worker._start()

    worker._number += 1
    reply, _ = await worker._connection.ask(
        {"id": worker._number}, [], timeout=30.0
    )

    assert "no such request" in reply["refused"]


# -- the detector a door was measured to need ---------------------------------


def _models(detector):
    """What `open_models` hands back: the detector, liveness, and the
    detector's own engine, which another size is built from."""
    return (detector, object(), object())


def test_a_door_nobody_measured_gets_the_detector_it_came_with():
    module = _load_worker()
    came_with = object()

    assert module._measured(SimpleNamespace(), _models(came_with), {}) is came_with
    assert (
        module._measured(
            SimpleNamespace(), _models(came_with), {"detect": None}
        )
        is came_with
    )
    assert (
        module._measured(
            SimpleNamespace(),
            _models(came_with),
            {"detect": {"threshold": None, "size": None}},
        )
        is came_with
    )


def test_the_worker_detects_at_the_size_the_door_was_measured_at():
    module = _load_worker()
    built: list = []

    class Detector:
        def __init__(self, found, size):
            built.append(size)

        def faces(self, frame, threshold=None):
            return []

    got = module._measured(
        SimpleNamespace(Detector=Detector),
        _models(object()),
        {"detect": {"threshold": None, "size": 320}},
    )

    assert built == [(320, 320)]
    assert isinstance(got, Detector)


def test_the_worker_keeps_faces_down_to_the_threshold_it_was_sent():
    module = _load_worker()
    asked: list = []

    class Detector:
        def faces(self, frame, threshold=None):
            asked.append(threshold)
            return ["a face"]

    held = module._measured(
        SimpleNamespace(),
        _models(Detector()),
        {"detect": {"threshold": 0.465, "size": None}},
    )

    # `Take` asks with no threshold at all; the bar is bound beforehand.
    assert held.faces(FRAME) == ["a face"]
    assert asked == [0.465]


@pytest.mark.parametrize(
    "detect",
    [
        {"size": 224, "threshold": None},
        {"size": 320.0, "threshold": None},
        {"size": True, "threshold": None},
        {"size": -320, "threshold": None},
        {"size": None, "threshold": 1.5},
        {"size": None, "threshold": -0.1},
        {"size": None, "threshold": "half"},
        {"size": None, "threshold": True},
    ],
)
def test_a_measurement_outside_what_this_worker_runs_is_refused(detect):
    module = _load_worker()

    with pytest.raises(ValueError):
        module._measured(SimpleNamespace(), _models(object()), {"detect": detect})


@pytest.mark.parametrize(
    "landmarks", [None, [], [(1, 2)], "eyes", [(1,), (2,)], [(1, 2, 3), (4, 5, 6)]]
)
def test_landmarks_that_are_not_the_five_expected_give_no_spacing(landmarks):
    # A figure derived from a shape nobody checked is worse than none: the
    # distance divides by this, so a wrong one is confidently wrong.
    module = _load_worker()

    assert module._apart(landmarks) == 0.0


# -- identity bound to the run by geometry -----------------------------------
#
# The first version of this bound it by resemblance: the vector at the
# start, the middle and the end had to agree. Run against a real arrival
# it refused every genuine visitor -- a person walking up does not look
# like herself to a recogniser, far and blurry at one end and turned to
# the lock at the other. What a real face does do is move smoothly.


def _face(x, y, side, turn=0.0):
    """One face, with five points that really say which way it looks.

    ``turn`` is the nose's offset along the eye line as a share of the
    gap between the eyes -- the very thing `turn_of` reads -- so a test
    can say "this frame is the turned one" and mean it.
    """
    gap = side / 2.0
    left = x + side / 4.0
    eye = y + side / 3.0
    return SimpleNamespace(
        box=(x, y, side, side),
        landmarks=[
            (left, eye),
            (left + gap, eye),
            (left + gap / 2.0 + turn * gap, eye + gap / 2.0),
            (left + gap / 4.0, eye + gap),
            (left + 3.0 * gap / 4.0, eye + gap),
        ],
    )


def _stretch(faces, crowded=0, times=None, step=0.1, same=False):
    """A settled stretch of a take, as `_one_identity` reads one.

    ``same`` makes every frame the identical picture, which is what a
    stream repeating itself looks like from here.
    """
    if same:
        # One picture sent over and over gives one detection over and
        # over: the box does not creep when the pixels do not.
        faces = [faces[0]] * len(faces)
    return SimpleNamespace(
        # Big enough to hold the boxes below: the face's own pixels are
        # what the check compares, so a frame smaller than its box would
        # be testing nothing.
        frames=[
            np.full((200, 200, 3), 0 if same else at, np.uint8)
            for at in range(len(faces))
        ],
        faces=list(faces),
        crowded=crowded,
        times=times or [at * (step or 0.1) for at in range(len(faces))],
        step=step,
    )


class _Vouched:
    """A liveness model that vouches for whatever frame it is shown.

    The frame a name is read off is scored on its own account now, so a
    test about the geometry has to say something about liveness or it
    would be testing liveness instead. This says yes, and the geometry
    stays what the test turns on.
    """

    def score(self, frame, face):
        return 1.0


_LIVE = _Vouched()


def _engine(seen=None, agree=1.0):
    """A stand-in SFace that records which frame it was given."""
    seen = [] if seen is None else seen

    class Namer:
        def vector(self, frame, face):
            seen.append((int(frame[0, 0, 0]), face.box))
            return np.asarray([1.0, 0.0], dtype=np.float32)

    from custom_components.imou_vd1_local.vision.motion import turn_of

    return (
        SimpleNamespace(
            open_namer=lambda: Namer(),
            similarity=lambda a, b: agree,
            same_picture=lambda one, other: bool(np.array_equal(one, other)),
            turn_of=turn_of,
        ),
        seen,
    )


def _taken(stretch, whole=None):
    """A take whose settled part is ``stretch``, all of it detected.

    Which is what a run looks like whenever the detector was asked about
    every frame -- the ordinary case, and the only one these tests are
    about. ``whole`` is the run before the settling gate took the front
    off it, for the tests that are about that gate; without it the two
    are the same run and nothing widens.
    """
    stretch.detected = stretch
    if whole is None:
        return SimpleNamespace(settled_part=stretch, detected=stretch)
    whole.detected = whole
    return SimpleNamespace(settled_part=stretch, detected=whole)


def _walking_up(count=9):
    """A face growing and drifting as somebody comes closer, smoothly."""
    return [_face(100 - at * 3, 50 - at * 2, 40 + at * 6) for at in range(count)]


def test_a_face_walking_up_gives_an_identity():
    """The case the first version refused.

    Measured over a real arrival, a face agrees with itself to a median
    of 0.36 and at worst to nothing. Any bar on resemblance across a run
    turns away the people who live here.
    """
    module = _load_worker()
    engine, _seen = _engine()

    assert module._one_identity(engine, _stretch(_walking_up()), _LIVE) is not None


def test_the_vector_is_taken_where_the_face_is_largest():
    # The frame a recogniser has the best chance with -- and its
    # neighbour, which is all that is checked against it: this model
    # costs 427 ms a face, so a run of forty would cost nine seconds.
    module = _load_worker()
    engine, seen = _engine()
    faces = _walking_up()

    reads, _vouched, _judged = module._one_identity(engine, _stretch(faces), _LIVE)

    assert [one[0] for one in seen] == [len(faces) - 1, len(faces) - 2]
    assert len(reads) == 2, "the read the swap check already paid for was wasted"


def _reading(vectors):
    """An SFace answering a different vector per frame, and a real cosine.

    ``_stretch`` paints frame ``n`` the colour ``n``, so a namer can say
    which frame it was handed and give that frame's own vector back.
    """
    seen: list[int] = []

    class Namer:
        def vector(self, frame, face):
            at = int(frame[0, 0, 0])
            seen.append(at)
            return np.asarray(vectors[at], dtype=np.float32)

    def similarity(a, b):
        one, other = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return float(
            np.dot(one, other)
            / (np.linalg.norm(one) * np.linalg.norm(other))
        )

    from custom_components.imou_vd1_local.vision.motion import turn_of

    return (
        SimpleNamespace(
            open_namer=lambda: Namer(),
            similarity=similarity,
            same_picture=lambda one, other: bool(np.array_equal(one, other)),
            turn_of=turn_of,
        ),
        seen,
    )


class _Weighing:
    """A liveness model that vouches for every frame but the ones named."""

    def __init__(self, *refuses):
        self._refuses = set(refuses)

    def score(self, frame, face):
        return 0.0 if int(frame[0, 0, 0]) in self._refuses else 1.0


def test_a_name_is_read_off_several_frames_where_the_engine_is_fast():
    """One frame is one sample of something that moves.

    Measured at a real door: 0.4116 off the single largest frame, where
    the same person over the same door's own calibration measured 0.432
    to 0.718. The largest faces are read first, which is where a
    recogniser has its best chance, and every read travels: the two bars
    were measured one read at a time.
    """
    module = _load_worker()
    faces = _walking_up()
    engine, seen = _reading([[1.0, 0.0]] * len(faces))

    reads, _vouched, _judged = module._one_identity(
        engine, _stretch(faces), _LIVE, module.MOST_VECTORS
    )

    # One from each fifth of the run, not five views of one instant:
    # a median over five moments of a walk measures the person, where a
    # median over one moment measures the detector's noise.
    assert sorted(seen) == [0, 2, 4, 7, 8]
    assert len(reads) == 5


def test_a_slow_engine_pays_only_for_the_pair_it_was_going_to_read():
    """SFace is 427 ms a face on one core: five reads are two seconds on
    a run already at 1.2 times real time. Two cost nothing -- the swap
    check had already read them both.
    """
    module = _load_worker()
    faces = _walking_up()
    engine, seen = _reading([[1.0, 0.0]] * len(faces))

    reads, _vouched, _judged = module._one_identity(engine, _stretch(faces), _LIVE)

    assert seen == [8, 7]
    assert len(reads) == 2


def test_the_reply_carries_every_read_and_keeps_the_first_apart():
    """Reads travel; the first one alone is what a face is kept as.

    Offering somebody to be enrolled from this run enrols them from one
    frame, the way a photograph does, and the gallery is measured frame
    by frame. The rest are for scoring and nothing else.
    """
    module = _load_worker()
    faces = _walking_up()
    engine, _asked = _reading([[1.0, 0.0]] * len(faces))

    said = module._seen(
        engine,
        (None, None, SimpleNamespace(backend="onnxruntime")),
        _taken(_stretch(faces)),
        True,
        _LIVE,
    )

    assert len(said["vectors"]) == module.MOST_VECTORS
    assert said["vector"] == said["vectors"][0]


def test_a_name_is_read_across_the_whole_run_and_not_the_settled_part():
    """The settling gate belongs to the pulse, not to the name.

    Measured at one real door: a window of 84 frames, 31 left after the
    gate -- and those 31 are the last two seconds of an approach, which
    is the moment somebody is already turning to the lock. The frames
    that would have carried her were in the window all along.
    """
    module = _load_worker()
    faces = _walking_up(12)
    whole = _stretch(faces)
    settled = _stretch(faces[6:])
    # `_stretch` paints frame n the colour n, so the settled part has to
    # keep the colours of the frames it really is.
    settled.frames = whole.frames[6:]
    settled.times = whole.times[6:]
    engine, seen = _reading([[1.0, 0.0]] * len(faces))

    said = module._seen(
        engine,
        (None, None, SimpleNamespace(backend="onnxruntime")),
        _taken(settled, whole=whole),
        True,
        _LIVE,
    )

    assert min(seen) < 6, "the name was read off the settled part alone"
    assert len(said["vectors"]) == module.MOST_VECTORS
    # And the eye spacings stay where they were: a distance measured
    # over another set of frames is another measurement.
    assert len(said["spacings"]) == len(settled.faces)


def test_a_face_shown_only_while_the_exposure_settled_names_nobody():
    """The attack reading wider opened, and the reason it is shut.

    Hold a photograph of whoever lives here up while the exposure is
    still moving, then show your own living face for the part that gets
    judged. The liveness layer reads the judged part and sees a living
    person. If the name could be decided outside that part, the answer
    would be "it is them, and they were really there" -- about a
    photograph.

    So the name is decided in the judged frames and only confirmed
    outside them: a frame from the unsettled front joins the scoring
    only by resembling the face that was judged, which makes it a
    photograph of whoever is standing there.
    """
    module = _load_worker()
    faces = _walking_up(12)
    whole = _stretch(faces)
    settled = _stretch(faces[6:])
    settled.frames = whole.frames[6:]
    settled.times = whole.times[6:]
    # The front of the run is somebody else entirely; the judged part is
    # the person really standing there.
    vectors = [[0.0, 1.0]] * 6 + [[1.0, 0.0]] * 6
    engine, _seen_ = _reading(vectors)

    said = module._seen(
        engine,
        (None, None, SimpleNamespace(backend="onnxruntime")),
        _taken(settled, whole=whole),
        True,
        _LIVE,
    )

    assert said["at"] in settled.times, "the face in the box was never judged"
    assert all(
        one == pytest.approx([1.0, 0.0], abs=1e-6) for one in said["vectors"]
    ), "a face shown only while the exposure settled was scored as the visitor"


def test_a_hole_is_allowed_at_the_stricter_of_the_two_steps():
    """A hole is counted in frames, so a longer run whose frames are
    further apart would quietly allow a longer hole -- the very gap a
    face can be exchanged in. The stricter of the two steps governs
    both.
    """
    module = _load_worker()
    faces = _walking_up(12)
    # A second between the front of the run and the judged part: no hole
    # at all at the front's own half-second step, and three times too
    # long at the judged part's tenth.
    late = [3.5 + at * 0.1 for at in range(6)]
    whole = _stretch(faces, times=[at * 0.5 for at in range(6)] + late, step=0.5)
    settled = _stretch(faces[6:], times=late, step=0.1)
    settled.frames = whole.frames[6:]
    engine, seen = _reading([[1.0, 0.0]] * len(faces))

    module._seen(
        engine,
        (None, None, SimpleNamespace(backend="onnxruntime")),
        _taken(settled, whole=whole),
        True,
        _LIVE,
    )

    assert min(seen) >= 6, "a hole was stepped over at the looser step"


def test_a_clock_missing_on_either_side_keeps_the_settled_part():
    """A step is missing when the frames repeat or go backwards.

    Reading the longer run on the shorter run's step would be trusting
    a clock that had already said it could not be trusted.
    """
    module = _load_worker()
    faces = _walking_up(12)
    whole = _stretch(faces, step=None)
    settled = _stretch(faces[6:], step=0.1)
    settled.frames = whole.frames[6:]
    settled.times = whole.times[6:]
    engine, seen = _reading([[1.0, 0.0]] * len(faces))

    module._seen(
        engine,
        (None, None, SimpleNamespace(backend="onnxruntime")),
        _taken(settled, whole=whole),
        True,
        _LIVE,
    )

    assert min(seen) >= 6, "a clock that said nothing was read across anyway"


def test_a_gap_that_is_not_forward_keeps_the_settled_part():
    """A gap of nothing is the same picture sent twice and a gap below
    nothing is a clock that went backwards. Neither is a face the
    detector followed from one frame to the next, and both used to read
    as the most continuous a track can look.
    """
    module = _load_worker()
    faces = _walking_up(12)
    late = [0.45 + at * 0.1 for at in range(6)]
    whole = _stretch(faces, times=[at * 0.1 for at in range(6)] + late, step=0.1)
    settled = _stretch(faces[6:], times=late, step=0.1)
    settled.frames = whole.frames[6:]
    engine, seen = _reading([[1.0, 0.0]] * len(faces))

    module._seen(
        engine,
        (None, None, SimpleNamespace(backend="onnxruntime")),
        _taken(settled, whole=whole),
        True,
        _LIVE,
    )

    assert min(seen) >= 6, "a clock that went backwards read as no gap at all"


def test_a_run_the_longer_look_would_break_keeps_the_settled_part():
    """Nobody crowding it, and the track unbroken: the same bindings,
    asked of more frames. Where the longer run breaks, the shorter one
    stands, which is exactly what this did before.
    """
    module = _load_worker()
    faces = _walking_up(12)
    # One frame of the unsettled front where the face is somewhere else
    # entirely -- a track that is not one face.
    faces[2] = _face(500, 400, 60)
    whole = _stretch(faces)
    settled = _stretch(faces[6:])
    settled.frames = whole.frames[6:]
    settled.times = whole.times[6:]
    engine, seen = _reading([[1.0, 0.0]] * len(faces))

    module._seen(
        engine,
        (None, None, SimpleNamespace(backend="onnxruntime")),
        _taken(settled, whole=whole),
        True,
        _LIVE,
    )

    assert min(seen) >= 6, "a broken track was read across anyway"


def test_how_many_frames_a_name_is_read_off_is_the_engine_s_to_afford():
    """Five reads are a tenth of a second under the add-on and two
    seconds on numpy. An engine nobody could name is the slow one.
    """
    module = _load_worker()

    def models(backend):
        return (None, None, SimpleNamespace(backend=backend))

    assert module._most_vectors(models("onnxruntime")) == module.MOST_VECTORS
    assert module._most_vectors(models("numpy")) == 2
    assert module._most_vectors(()) == 2


def test_every_frame_a_name_is_read_from_is_vouched_for_by_itself():
    """The rule the whole layer rests on, applied to all of the reads.

    Reading four more frames while the spoof model's vouch still covered
    one would leave four fifths of an identity attested by nothing.
    """
    module = _load_worker()
    faces = _walking_up()
    engine, seen = _reading([[1.0, 0.0]] * len(faces))

    # Two frames the reads really reach for: the run is cut into five
    # parts and each offers its best look, so these are two of the five.
    reads, vouched, _judged = module._one_identity(
        engine, _stretch(faces), _Weighing(0, 2), module.MOST_VECTORS
    )

    assert vouched is True
    assert 0 not in seen and 2 not in seen, (
        "a frame the spoof model refused was read for a name"
    )
    assert len(reads) == 5, "the run gave up instead of looking further down it"


def test_a_read_that_is_not_the_face_in_the_box_is_not_scored():
    """The box, the landmarks, the instant and the vouch all describe
    one frame. A read of something else must not get a vote on who that
    frame is -- that is two answers about two faces.
    """
    module = _load_worker()
    faces = _walking_up()
    vectors = [[1.0, 0.0]] * len(faces)
    # At right angles to the first read: a cosine of 0, under 0.363.
    vectors[0] = [0.0, 1.0]
    vectors[2] = [0.0, 1.0]
    engine, seen = _reading(vectors)

    reads, _vouched, _judged = module._one_identity(
        engine, _stretch(faces), _LIVE, module.MOST_VECTORS
    )

    assert 0 in seen and 2 in seen, "the frames were never even read"
    assert all(one == pytest.approx([1.0, 0.0], abs=1e-6) for one in reads), (
        "a read of another face was sent to be scored"
    )


def test_a_run_where_every_read_is_refused_still_costs_only_its_budget():
    """Nothing kept is not licence to keep paying.

    A stretch is up to 150 frames and a read is 427 ms on one core: a
    run where frame after frame is refused would otherwise spend a
    minute of a core on an answer nobody is waiting for any more. Two
    reads are already in hand when this starts, so five allows three
    more -- and not one past that, however many are turned away.
    """
    module = _load_worker()
    faces = _walking_up()
    # The neighbour agrees just enough not to be called a swap, and
    # every other frame is somebody else as far as the recogniser is
    # concerned: nothing may be scored, and the budget is still spent.
    vectors = [[0.0, 1.0]] * len(faces)
    vectors[len(faces) - 1] = [1.0, 0.0]
    vectors[len(faces) - 2] = [0.2, 0.9797958971132712]
    engine, seen = _reading(vectors)

    reads, _vouched, _judged = module._one_identity(
        engine, _stretch(faces), _LIVE, module.MOST_VECTORS
    )

    assert reads == [pytest.approx([1.0, 0.0], abs=1e-6)]
    assert len(seen) == module.MOST_VECTORS, (
        f"the run paid for {len(seen)} reads of a budget of {module.MOST_VECTORS}"
    )


def test_only_so_many_frames_are_even_considered():
    """Considering one costs a spoof score: cheap, not free.

    A stretch is up to 150 frames and a spoof score is 30 ms on one
    core, so a run where the model refuses everything would spend four
    and a half seconds saying no. Ten frames looked at is a third of a
    second on numpy and twenty milliseconds under the add-on.
    """
    module = _load_worker()
    faces = _walking_up(24)
    engine, _seen = _reading([[1.0, 0.0]] * len(faces))
    anchor = len(faces) - 1

    class Counting:
        def __init__(self):
            self.asked: list[int] = []

        def score(self, frame, face):
            at = int(frame[0, 0, 0])
            self.asked.append(at)
            return 1.0 if at == anchor else 0.0

    alive = Counting()

    module._one_identity(engine, _stretch(faces), alive, module.MOST_VECTORS)

    # The anchor's own vouch, the read the swap check already paid for,
    # and then the frames considered.
    assert len(alive.asked) <= module.MOST_VECTORS * module.LOOKED_AT + 2, (
        f"{len(alive.asked)} frames were weighed of {len(faces)}"
    )


def test_a_slow_engine_refused_everywhere_reads_nothing_more():
    """Two is the pair the swap check had already paid for, and on the
    slow engine not one recognition past it may be bought.
    """
    module = _load_worker()
    faces = _walking_up()
    vectors = [[0.0, 1.0]] * len(faces)
    vectors[len(faces) - 1] = [1.0, 0.0]
    vectors[len(faces) - 2] = [0.2, 0.9797958971132712]
    engine, seen = _reading(vectors)

    module._one_identity(engine, _stretch(faces), _LIVE)

    assert len(seen) == 2


def test_a_first_frame_nothing_vouched_for_is_read_once_and_no_more():
    """A photograph held up at the door is a warning worth sending, and
    the reply says exactly what it always said: one read, unvouched.
    """
    module = _load_worker()
    faces = _walking_up()
    engine, _seen = _reading([[1.0, 0.0]] * len(faces))

    reads, vouched, _judged = module._one_identity(
        engine, _stretch(faces), _Weighing(len(faces) - 1), module.MOST_VECTORS
    )

    assert vouched is False
    assert len(reads) == 1


def test_a_frame_that_gives_no_read_does_not_cost_the_name():
    """The first read is already in hand, and one unreadable frame is
    not a run that cannot be named.
    """
    module = _load_worker()
    faces = _walking_up()
    engine, _seen = _reading([[1.0, 0.0]] * len(faces))
    namer = engine.open_namer()
    asked: list[int] = []

    class Picky:
        def vector(self, frame, face):
            at = int(frame[0, 0, 0])
            asked.append(at)
            if at == 2:
                raise RuntimeError("that crop lies outside the frame")
            return namer.vector(frame, face)

    engine.open_namer = lambda: Picky()

    reads, _vouched, _judged = module._one_identity(
        engine, _stretch(faces), _LIVE, module.MOST_VECTORS
    )

    assert 2 in asked, "the frame was never even tried"
    assert len(reads) == module.MOST_VECTORS, (
        "one unreadable frame cost the run a read it could have had"
    )
    assert reads[0] == pytest.approx([1.0, 0.0], abs=1e-6)


def test_a_name_is_read_off_the_squarest_face_and_not_the_widest():
    """The owner's own complaint, in a test.

    *"ma photo de référence est prise de face et dans le clip, le visage
    retenu, c'est un moment où elle est de profil"*. At a door the
    largest face is the moment somebody is already turning to the lock,
    and a gallery photograph is square to the camera -- so the biggest
    face was often the worst one to put a name to. A face turned thirty
    degrees shows as much of itself as one thirteen per cent narrower
    held square, and that is the whole rule.
    """
    module = _load_worker()
    faces = _walking_up()
    # The last frame is the widest, and in it the head is turned towards
    # the lock. Everything else about the walk is left alone, so the
    # track is as unbroken as it ever was.
    x, y, side, _tall = faces[-1].box
    faces[-1] = _face(x, y, side, turn=0.40)
    engine, seen = _engine()

    module._one_identity(engine, _stretch(faces), _LIVE)

    assert seen[0][0] == len(faces) - 2, "the name was read off a face in profile"


def test_a_face_put_in_anothers_place_gives_no_identity():
    """The attack this binding exists for.

    Be a living person for the run, hold a photograph of whoever lives
    here up partway through, and the old code answered "it is them, and
    they were really there".
    """
    module = _load_worker()
    faces = _walking_up()
    # One frame where the face is suddenly somewhere else entirely.
    faces[4] = _face(500, 400, 60)

    assert module._one_identity(_engine()[0], _stretch(faces), _LIVE) is None


def test_a_face_that_changes_size_at_a_stroke_gives_no_identity():
    module = _load_worker()
    faces = _walking_up()
    faces[5] = _face(faces[5].box[0], faces[5].box[1], 400)

    assert module._one_identity(_engine()[0], _stretch(faces), _LIVE) is None


def test_a_jump_right_on_the_bar_is_still_one_face():
    # A bar is a bar, not a gap.
    module = _load_worker()
    side = 100
    moved = int(side * module.FURTHEST_JUMP)
    faces = [_face(0, 0, side), _face(moved, 0, side)]

    assert module._one_identity(_engine()[0], _stretch(faces), _LIVE) is not None


def test_a_second_person_in_shot_gives_no_identity():
    # "Whose pulse" is the question the run already refuses on. "Whose
    # name" is the same question, and somebody standing behind is exactly
    # how one face is made to answer for another.
    module = _load_worker()

    assert module._one_identity(_engine()[0], _stretch(_walking_up(), crowded=2), _LIVE) is None


def test_a_frame_that_does_not_resemble_the_one_beside_it_gives_no_name():
    """A face exchanged at the very frame the name is taken from.

    Measured over a real arrival, neighbouring frames agree to a median
    of 0.851 and at worst 0.266. A different person's face scores near
    nothing, which is what this catches.
    """
    module = _load_worker()
    engine, _seen = _engine(agree=module.BESIDE_ITSELF - 0.01)

    assert module._one_identity(engine, _stretch(_walking_up()), _LIVE) is None


def test_a_neighbour_right_on_the_bar_is_still_the_same_face():
    module = _load_worker()
    engine, _seen = _engine(agree=module.BESIDE_ITSELF)

    assert module._one_identity(engine, _stretch(_walking_up()), _LIVE) is not None


def test_a_hole_in_the_track_gives_no_name():
    """Somewhere a face can be exchanged without ever appearing to move.

    A detector blinking once on a hard frame is ordinary; a hole long
    enough to put another face in is not.
    """
    module = _load_worker()
    faces = _walking_up()
    # A hole of exactly as many frames as are tolerated: still one face.
    times = [at * 0.1 for at in range(len(faces))]
    times[5:] = [one + 0.1 * (module.HOLE_FRAMES - 1) for one in times[5:]]

    assert (
        module._one_identity(_engine()[0], _stretch(faces, times=times), _LIVE)
        is not None
    )

    # And one frame longer than that: not.
    times[5:] = [one + 0.1 for one in times[5:]]
    assert module._one_identity(_engine()[0], _stretch(faces, times=times), _LIVE) is None




class _Alive:
    """The single-frame liveness model, saying what the test wants."""

    def __init__(self, score=1.0):
        self._score = score
        self.asked = []

    def score(self, frame, face):
        self.asked.append(int(frame[0, 0, 0]))
        return self._score


def test_the_frame_a_name_is_read_from_must_look_live_by_itself():
    """The gap one pair of frames leaves.

    Checking every frame would be right and costs nine seconds a
    doorbell. Scoring the one frame the name comes off costs 30 ms, and
    says that the picture identity was read from is one the spoof model
    was willing to vouch for.
    """
    module = _load_worker()
    faces = _walking_up()
    alive = _Alive(module.LIVE_ENOUGH - 0.01)

    vector, vouched, _judged = module._one_identity(_engine()[0], _stretch(faces), alive)
    # The name still travels -- it is the one warning an attack gives --
    # but nothing vouches for the frame it came off.
    assert vector is not None and vouched is False
    assert alive.asked == [len(faces) - 1]  # the frame it named from

    vector, vouched, _judged = module._one_identity(
        _engine()[0], _stretch(faces), _Alive(module.LIVE_ENOUGH)
    )
    assert vector is not None and vouched is True


def test_a_liveness_model_that_throws_withholds_the_name():
    module = _load_worker()

    class Broken:
        def score(self, frame, face):
            raise RuntimeError("no model")

    # **No name at all**, which is not what a model that looked and
    # refused gives. One has something to say about this face; the other
    # has nothing to say about anything, and a resident's name published
    # on the strength of a broken model is noise, not a warning.
    assert (
        module._one_identity(_engine()[0], _stretch(_walking_up()), Broken())
        is None
    )


def test_a_stream_sending_one_picture_twice_is_not_checked_against_itself():
    """Otherwise the check passes exactly where it sees least.

    A frame compared with a copy of itself agrees perfectly and proves
    nothing at all.
    """
    module = _load_worker()
    engine, seen = _engine()
    faces = _walking_up()

    # Every frame the same picture: there is nothing to check against.
    assert (
        module._one_identity(engine, _stretch(faces, same=True), _LIVE) is None
    )
    assert seen == []


def test_a_clock_that_says_nothing_withholds_the_name():
    """Closed rather than open.

    Without a step there is no telling a detector blinking from a gap
    long enough to change a face. The cost of closing is a name withheld;
    the cost of opening is a name invented.
    """
    module = _load_worker()

    assert (
        module._one_identity(_engine()[0], _stretch(_walking_up(), step=None), _LIVE)
        is None
    )


def test_the_run_reports_how_far_apart_the_eyes_were_in_every_frame():
    """One number a frame, because one frame is not enough to divide by.

    Measured at this door, a distance read off a single frame is out by
    4.9 % at the median and 72 % at worst; a running median over seven
    frames brings that to 0.1 % and 20 %. The spacings are free -- the
    landmarks were computed to find the face -- so the whole run travels
    and the median is taken where the fit lives.
    """
    module = _load_worker()
    apart = [20.0, 24.0, 30.0]
    faces = [
        SimpleNamespace(
            box=(10, 10, 40, 40),
            landmarks=[(0.0, 0.0), (one, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
        )
        for one in apart
    ]
    take = _taken(
        SimpleNamespace(
            frames=[np.zeros((60, 60, 3), np.uint8) for _ in apart],
            faces=faces,
            times=[0.0, 0.1, 0.2],
            crowded=0,
            step=0.1,
        )
    )

    seen = module._seen(_engine()[0], (), take, judged=False, liveness=_LIVE)

    assert seen["spacings"] == apart


def test_the_reply_says_whether_the_named_frame_was_vouched_for():
    """It travels because the Home Assistant side decides what it means.

    The worker measures; it does not get to quietly call a name certain.
    """
    module = _load_worker()
    take = _taken(_stretch(_walking_up()))

    vouched = module._seen(
        _engine()[0], (), take, judged=True, liveness=_LIVE
    )
    assert vouched["vector"] is not None and vouched["vouched"] is True

    doubted = module._seen(
        _engine()[0], (), take, judged=True,
        liveness=_Alive(module.LIVE_ENOUGH - 0.01),
    )
    # The name still travels; nothing vouches for the frame it came off.
    assert doubted["vector"] is not None and doubted["vouched"] is False


# -- how often the detector is really asked ---------------------------------


def test_a_quick_enough_stream_has_every_second_box_carried():
    """What turns an answer that arrives after the visitor into one
    that arrives before them.

    Measured on the numpy Home Assistant runs: a 6.5 s take at the
    calibrated size costs 7.79 s asking about every frame and 4.92 s
    carrying every second one -- 1.20 times real time against 0.76.
    """
    module = _load_worker()
    quick = [at / 12.6 for at in range(40)]

    assert module._every(quick, 0.2) == 2


def test_a_slow_stream_is_asked_about_every_frame():
    """The two measures that read landmarks see only the detections.

    Thin those past the step they refuse at and the only measure that
    spoke for a living person at this door stops speaking. This camera
    gives 12.6 frames a second and clears it; busy, it gives 9 and does
    not.
    """
    module = _load_worker()
    slow = [at / 9.0 for at in range(40)]

    assert module._every(slow, 0.2) == 1


def test_a_clock_that_says_nothing_asks_about_every_frame():
    module = _load_worker()

    assert module._every([], 0.2) == 1
    assert module._every([1.0], 0.2) == 1
    assert module._every([1.0, 1.0, 1.0], 0.2) == 1
    assert module._every([2.0, 1.0], 0.2) == 1


def test_the_interval_is_taken_from_the_clock_and_not_written_down():
    """A number written down here would be right until the tap slowed."""
    module = _load_worker()
    at_the_bar = [at * 0.1 for at in range(20)]

    assert module._every(at_the_bar, 0.2) == 2
    assert module._every([at * 0.101 for at in range(20)], 0.2) == 1


def test_the_thinning_is_bounded_by_the_strictest_bar_not_the_loosest():
    """Speed is a convenience; the verdict is the product.

    The stirring is *measured* down to 0.2 s between frames, but the
    verdict only lets it vouch for a living person down to `stir_step`,
    0.125. At this camera's 12.6 frames a second, carrying every second
    box puts the detections 0.159 s apart -- measurable, and no longer
    allowed to vouch. Thinning past that would silence the one measure
    that spoke at this door, and nothing would have said so.
    """
    module = _load_worker()
    here = [at / 12.6 for at in range(40)]

    # On the measure's own floor it would be thinned...
    assert module._every(here, 0.2) == 2
    # ...and on the bar the verdict holds it to, it is not.
    assert module._every(here, 0.125) == 1
    # Quick enough for both, and it is.
    assert module._every([at / 20.0 for at in range(40)], 0.125) == 2


def test_only_frames_the_detector_read_are_described():
    """A carried box was never shown to the detector.

    So a second face appearing in one is not counted as a crowd, its
    landmarks are the anchor's moved along rather than a measurement,
    and a name read off it would be a name read off a picture nothing
    ever looked at.
    """
    from custom_components.imou_vd1_local.vision.follow import Carried

    module = _load_worker()
    faces = _walking_up(4)
    stretch = _stretch(faces)
    carried = [
        one
        if at % 2 == 0
        else Carried(
            box=one.box, score=1.0,
            landmarks=np.asarray(one.landmarks, "float32"),
            held=0.9, since=1,
        )
        for at, one in enumerate(stretch.faces)
    ]
    read = SimpleNamespace(
        frames=[stretch.frames[at] for at in (0, 2)],
        faces=[carried[at] for at in (0, 2)],
        times=[stretch.times[at] for at in (0, 2)],
        crowded=0,
        step=0.2,
    )
    # The settling gate took nothing off this run, so the two stretches
    # are the same one and nothing widens.
    take = SimpleNamespace(
        settled_part=SimpleNamespace(detected=read), detected=read
    )

    seen = module._seen(_engine()[0], (), take, judged=False, liveness=_LIVE)

    assert len(seen["spacings"]) == 2
    assert seen["at"] == stretch.times[2]


# -- every face of every frame, for a drawing rather than a verdict ---------


class _Weighs:
    """The two models a look now asks of besides the detector.

    A spoof model that calls everything live, and a namer that answers
    the same short vector for every face: these tests are about the boxes
    and the columns, and a face that could not be weighed or vectored has
    tests of its own below.
    """

    def score(self, part, face):
        return 0.9

    def vector(self, part, face):
        return [0.1, 0.2]


#: Five points of a face square to the camera: two eyes level, the nose
#: midway between them, a mouth under it. The drawing reads which way a
#: face is turned off these, and a stand-in face without them is one the
#: real detector never returns.
_SQUARE = np.array(
    [[0.0, 0.0], [10.0, 0.0], [5.0, 6.0], [2.0, 11.0], [8.0, 11.0]]
)


def _drawing_engine(detector):
    """What `watch` is handed: a detector, the two models, and the
    geometry it reads a turn with."""
    from custom_components.imou_vd1_local.vision.motion import turn_of

    return SimpleNamespace(
        Detector=lambda found, size: detector(),
        open_namer=_Weighs,
        turn_of=turn_of,
    )


def test_a_look_describes_every_face_and_refuses_none():
    """The one-face rule belongs to the verdict, not to a drawing.

    A verdict is about one face -- whose pulse, whose name? -- and a run
    with two people on the landing is refused for it. A debug view's
    whole job is to show what the detector saw, and at this door two or
    three people is what it usually sees.
    """
    module = _load_worker()

    # A detector as one really behaves: it is shown a picture and finds
    # what is in *that* picture, reporting it in that picture's own
    # coordinates. Anything that had to be told where its tile began
    # would be testing the arithmetic against itself.
    class Painted:
        """Finds the white blocks in whatever array it is handed."""

        def faces(self, part, threshold=None):
            lit = part.any(axis=(0, 2))
            seen, at = [], 0
            while at < len(lit):
                if not lit[at]:
                    at += 1
                    continue
                end = at
                while end < len(lit) and lit[end]:
                    end += 1
                rows = np.flatnonzero(part[:, at:end].any(axis=(1, 2)))
                seen.append(
                    SimpleNamespace(
                        box=(at, int(rows[0]), end - at,
                             int(rows[-1] - rows[0] + 1)),
                        score=0.91 if end - at > 28 else 0.77,
                        landmarks=_SQUARE,
                    )
                )
                at = end
            return seen

    engine = _drawing_engine(Painted)
    frames = []
    for _ in range(3):
        frame = np.zeros((100, 400, 3), np.uint8)
        frame[20:60, 10:40] = 255    # one face, 30 wide
        frame[25:61, 120:148] = 255  # another, 28 wide
        frames.append(frame)

    got, vectors = module.watch(engine, (Painted(), _Weighs(), object()), {}, frames)

    assert len(got) == 3
    # One box a face, in spite of the whole frame and both columns each
    # having seen them -- and a life, a turn and a vector each.
    assert got[0] == [[10.0, 20.0, 30.0, 40.0, 0.91, 0.9, 0.0],
                      [120.0, 25.0, 28.0, 36.0, 0.77, 0.9, 0.0]]
    assert vectors[0] == [[0.1, 0.2], [0.1, 0.2]]


def test_a_look_never_describes_more_faces_than_the_reply_may_carry():
    module = _load_worker()

    class Many:
        def faces(self, part, threshold=None):
            # Far apart, so none of them is another one seen twice.
            return [
                SimpleNamespace(box=(at * 40, 0, 10, 10), score=0.8,
                                landmarks=_SQUARE)
                for at in range(module.MOST_FACES + 4)
            ]

    engine = _drawing_engine(Many)
    got, vectors = module.watch(
        engine, (Many(), _Weighs(), object()), {}, [np.zeros((40, 400, 3), np.uint8)]
    )

    assert len(got[0]) == module.MOST_FACES
    # And one vector a kept face, not one a face the detector offered:
    # the protocol refuses a reply where the two disagree.
    assert len(vectors[0]) == module.MOST_FACES


def test_a_score_outside_what_a_score_can_be_is_clamped():
    """The drawing colours by it, and the page shows it as a number."""
    module = _load_worker()

    class Odd:
        def faces(self, part, threshold=None):
            return [SimpleNamespace(box=(1, 1, 2, 2), score=1.4,
                                    landmarks=_SQUARE)]

    engine = _drawing_engine(Odd)
    got, _vectors = module.watch(
        engine, (Odd(), _Weighs(), object()), {}, [np.zeros((8, 8, 3), np.uint8)]
    )

    assert got[0][0][4] == 1.0


async def test_a_replay_is_not_counted_in_the_queue_the_door_uses(home):
    """A page watching a clip must not refuse the verdict it asked for.

    The worker admits a queue one deep. A debug replay asks over and
    over for half a minute, so counted with the rest it would turn away
    the run the same page started -- and a visitor at the door after it.
    """
    from custom_components.imou_vd1_local.face import client

    worker = client.Worker(SimpleNamespace(config=SimpleNamespace(
        path=lambda *parts: str(home.joinpath(*parts))
    )))

    seen = []

    async def spy(frames, detect):
        seen.append(worker.waiting)
        return [[]]

    async def already():
        """A worker in hand: this is about the queue, not about starting."""

    worker._ready = already
    worker._exchange_boxes = spy
    assert worker.waiting == 0

    await worker.watch([np.zeros((8, 8, 3), np.uint8)], None)

    # A replay in flight, and the door's queue is still empty.
    assert seen == [0], f"a replay counted itself into the queue: {seen}"
    assert worker.waiting == 0


def test_a_face_too_small_for_the_whole_frame_is_found_in_a_column():
    """What the columns are for, and the only reason they are worth
    three detections a frame.

    Measured on the owner's own approach: the whole frame alone finds a
    face 8.8 s into the walk, at 27 px across; with two columns, 4.4 s
    in at 9 px -- somebody about three times further down the corridor.
    """
    module = _load_worker()

    class Choosy:
        """A detector that cannot see a face under a fifth of the width."""

        def faces(self, part, threshold=None):
            wide = part.shape[1]
            lit = part.any(axis=(0, 2))
            at = int(np.argmax(lit)) if lit.any() else None
            if at is None:
                return []
            end = at
            while end < len(lit) and lit[end]:
                end += 1
            if (end - at) * 5 < wide:
                return []  # too small a thing in too wide a picture
            rows = np.flatnonzero(part[:, at:end].any(axis=(1, 2)))
            return [
                SimpleNamespace(
                    box=(at, int(rows[0]), end - at, int(rows[-1] - rows[0] + 1)),
                    score=0.8,
                    landmarks=_SQUARE,
                )
            ]

    engine = _drawing_engine(Choosy)
    frame = np.zeros((100, 400, 3), np.uint8)
    frame[20:60, 30:75] = 255  # 45 across: an eighth of 400, a fifth of 222

    got, _vectors = module.watch(engine, (Choosy(), _Weighs(), object()), {}, [frame])

    assert got[0], "the columns found nothing the whole frame missed"
    assert got[0][0][:2] == [30.0, 20.0], "the box came back in the wrong place"


def test_the_columns_cover_the_whole_width_between_them():
    """A face standing in the seam would otherwise be the one it misses."""
    module = _load_worker()
    parts = [(one.shape[1], left) for one, left in module._columns(
        np.zeros((100, 400, 3), np.uint8), 400
    )]

    whole, first, second = parts
    assert whole == (400, 0)
    assert first[1] == 0
    assert second[1] + second[0] == 400
    # And they overlap rather than meeting exactly.
    assert second[1] < first[0]


def test_a_picture_too_narrow_to_divide_is_only_looked_at_whole():
    module = _load_worker()
    parts = list(module._columns(np.zeros((8, 8, 3), np.uint8), 8))

    assert len(parts) == 1


# -- the add-on's worker, and falling back to our own ------------------------


def _stale(home: Path) -> Path:
    """A name left behind by a Home Assistant that is no longer running."""
    where = home / DOMAIN / client.ADDON_SOCKET
    where.parent.mkdir(parents=True, exist_ok=True)
    where.parent.chmod(0o700)
    left = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    left.bind(str(where))
    # Bound and never listened to: the name stays, and connecting to it is
    # refused by the kernel at once. What an add-on that died leaves.
    left.close()
    return where


async def _timed(work) -> float:
    started = asyncio.get_running_loop().time()
    await work
    return asyncio.get_running_loop().time() - started


async def test_the_addons_worker_is_asked_when_there_is_one(make, addon):
    where = await addon()
    worker = make("fine", addon=where)

    verdict = await _ask(worker)

    assert "refused" not in verdict.conditions
    # Only the add-on's stand-in names that engine; the worker we spawn
    # here names none at all. So this is who answered.
    assert verdict.conditions["engine"] == "onnxruntime"
    assert worker.pid is None, "a worker of our own was started as well"


async def test_no_add_on_at_all_is_our_own_worker_and_no_delay(make, home):
    """A door without an add-on waits once, and never again.

    Once, because until it listened there was nothing for an add-on to
    call, so an empty queue proves nothing yet. Never again, because the
    socket stays bound: an add-on installed this afternoon calls it then,
    and every look after this one costs a syscall to find out.
    """
    worker = make(
        "fine", addon=home / "nowhere" / client.ADDON_SOCKET,
        call=0.4, idle=0.05,
    )

    first = await _timed(_ask(worker))
    await _until(lambda: worker.pid is None)
    second = await _timed(_ask(worker))

    assert worker.pid is not None
    assert first >= 0.4, "it did not wait for the add-on even once"
    assert second < 0.3, f"a door with no add-on waited again: {second:.2f} s"


async def test_an_addon_that_is_stopped_falls_back_rather_than_fails(
    make, home, unix_sockets
):
    # The socket file outlives the container that made it.
    worker = make("fine", addon=_stale(home))

    verdict = await _ask(worker)

    assert "refused" not in verdict.conditions
    assert worker.pid is not None


async def test_an_addon_that_answers_and_says_nothing_falls_back(make, addon):
    worker = make("fine", addon=await addon("silent"), attach=1.0)

    verdict = await asyncio.wait_for(_ask(worker), 20)

    assert "refused" not in verdict.conditions
    assert worker.pid is not None


async def test_an_addon_slow_to_greet_is_waited_for_rather_than_given_up(
    make, addon
):
    """A container that is starting is slow once, and must not be written
    off for it.

    The stand-in takes three seconds to say hello, which is the shape of a
    cold start on a Raspberry Pi: page cache empty, an interpreter and a
    runtime to read off an SD card. Giving up on that costs
    `ADDON_RETRY` -- a quarter of an hour of numpy -- so the window is
    `ADDON_TIMEOUT`, and this is the test that says the number is the one
    that was meant.
    """
    where = await addon("dozy")
    worker = make("fine", addon=where)

    verdict = await asyncio.wait_for(_ask(worker), 30)

    assert verdict.conditions["engine"] == "onnxruntime"
    assert worker.pid is None
    assert client.ADDON_TIMEOUT >= 5.0


async def test_an_addon_that_dies_mid_answer_does_not_lose_the_run(
    make, addon
):
    """The failure to avoid: a door going blind because a container died.

    The add-on reads the request and exits without answering. The run is
    asked again of a worker of our own rather than coming back refused.
    """
    where = await addon("dies")
    worker = make("fine", addon=where)

    verdict = await _ask(worker)

    assert "refused" not in verdict.conditions
    assert worker.pid is not None
    # Ours, which names no engine. The add-on's word is not borrowed for
    # an answer it did not give.
    assert "engine" not in verdict.conditions


async def test_an_addon_that_went_wrong_is_not_waited_for_at_every_ring(
    make, addon
):
    """A wedged add-on must cost its wait once, not once a doorbell.

    It calls, as a working one does, and then says nothing at all.
    """
    worker = make(
        "fine", addon=await addon("silent"), attach=1.0, retry=300.0, idle=0.05
    )

    first = await _timed(_ask(worker))
    # The worker we fell back to is reaped, so the next run chooses again.
    await _until(lambda: worker.pid is None)
    second = await _timed(_ask(worker))

    assert first >= 1.0
    assert second < 0.5, f"it waited for the add-on again: {second:.2f} s"


async def test_an_addon_installed_later_is_used_without_a_restart(
    make, addon, home
):
    """A door that gains an add-on uses it at its next quiet moment.

    The choice is made whenever there is no worker in hand, and a worker
    is let go of after `FACE_IDLE_TIMEOUT` of silence -- so an add-on
    installed at noon is judging by the first visit after a minute's
    quiet, with nothing restarted.
    """
    worker = make(
        "fine", addon=home / DOMAIN / client.ADDON_SOCKET, call=0.2, idle=0.05
    )
    first = await _ask(worker)
    assert worker.pid is not None and "engine" not in first.conditions

    await addon()
    # The real one calls every `BETWEEN_CALLS`, so a door that has just
    # gained an add-on waits that long for its first call and no longer.
    await asyncio.sleep(0.5)
    await _until(lambda: worker.pid is None)
    second = await _ask(worker)

    assert second.conditions["engine"] == "onnxruntime"
    assert worker.pid is None


async def test_a_name_left_by_a_home_assistant_that_is_gone_is_replaced(
    make, home, addon
):
    """A socket file outlives the process that bound it.

    Home Assistant does not always get to tidy up -- a power cut, a kill
    -9 -- and the name it left would make the next start unable to bind.
    So a name nothing is answering behind is removed and bound afresh, and
    the add-on's calls are taken as usual.
    """
    left = _stale(home)
    where = await addon()
    assert where == left

    worker = make("fine", addon=where)
    verdict = await _ask(worker)

    assert verdict.conditions["engine"] == "onnxruntime"
    assert worker.pid is None


async def test_the_socket_the_add_on_calls_is_closed_to_other_users(
    make, home
):
    """0600, and set rather than asked for, because the umask has a say.

    It is not what keeps another add-on out -- the read-only mapping and
    the handshake are -- but there is no reason to let another *user* on
    the machine reach the engine either.
    """
    import stat as stat_module

    where = home / DOMAIN / client.ADDON_SOCKET
    worker = make("fine", addon=where, call=0.0)
    await _ask(worker)

    assert where.is_socket()
    assert stat_module.S_IMODE(where.stat().st_mode) == 0o600


async def test_the_worker_takes_over_the_socket_opened_at_set_up(
    make, home, addon
):
    """The call the add-on made while Home Assistant was starting is kept.

    The socket is opened at set-up by `doorway`, which loads nothing of
    the engine, and the add-on calls it straight away. A worker that bound
    a second socket here would throw that call away -- the stand-in calls
    once and does not call again -- so a verdict from the add-on is the
    proof that the one already open was taken over, queue and all.
    """
    from custom_components.imou_vd1_local.face import doorway

    where = home / DOMAIN / client.ADDON_SOCKET
    worker = make("fine", addon=where, call=0.0)
    doorway.wait(worker._hass, where)
    assert where.is_socket(), "set-up did not open the socket"

    await addon()
    # The add-on's call lands while nothing but the door is listening.
    await asyncio.sleep(0.3)
    verdict = await _ask(worker)

    assert verdict.conditions["engine"] == "onnxruntime"
    assert worker.pid is None
    assert doorway.DATA not in worker._hass.data, "the socket was not taken over"


async def test_a_name_another_door_is_answering_behind_is_left_alone(
    make, home, caplog, unix_sockets
):
    """One path, one listener, and the second door says so.

    Two peepholes in one Home Assistant share the name the add-on calls,
    and the add-on serves one caller at a time anyway. The second takes a
    worker of its own -- which is what it would have had before any of
    this existed -- rather than unbinding the first and leaving it deaf.
    """
    first = make("fine", addon=home / DOMAIN / client.ADDON_SOCKET, call=0.1)
    await _ask(first)
    second = make("fine", addon=home / DOMAIN / client.ADDON_SOCKET, call=0.1)

    verdict = await _ask(second)

    assert "refused" not in verdict.conditions
    assert second.pid is not None, "the second door took the first one's socket"
    assert any("cannot be waited for" in one.message for one in caplog.records)


async def test_closing_does_not_wait_for_the_addons_answer(make, addon):
    """Unloading the integration must not wait out a container's timeout.

    There is no process of the add-on's to kill from here, so what ends
    the exchange in hand is our own end of the socket. Without that,
    `close` would hold until the request's own budget ran out -- minutes,
    on a take of a hundred frames.
    """
    where = await addon("slow")
    worker = make("fine", addon=where)
    asking = asyncio.create_task(_ask(worker, 4))
    await asyncio.sleep(0.5)
    assert not asking.done()

    await asyncio.wait_for(worker.close(), 5)

    _refused(await asking, "closed")


async def test_both_backends_are_asked_the_very_same_questions(
    make, addon, home
):
    """The claim this task rests on: there is no second engine to write.

    The add-on is this same worker on an image where onnxruntime can be
    imported. If that is true then the requests must be identical, kind
    for kind and field for field -- and a behaviour one path has and the
    other lacks is a failure here rather than a surprise at the door.
    """
    where = await addon()
    theirs = make("fine", addon=where)
    ours = make(standin=True)

    for worker in (theirs, ours):
        await _seen(worker, 3)
        await worker.score([FRAME], (320, 640))
        await worker.watch([FRAME, FRAME], {"threshold": 0.4, "size": 640})

    assert theirs.pid is None and ours.pid is not None
    rows = [
        json.loads(line)
        for line in (home / "heard").read_text().splitlines()
    ]
    listened = [row for row in rows if row["role"] == "listen"]
    connected = [row for row in rows if row["role"] == "connect"]
    assert len(listened) == 3
    assert [dict(one, role="") for one in listened] == [
        dict(one, role="") for one in connected
    ]


async def test_something_that_cannot_prove_itself_is_shown_no_picture(
    make, addon, home, caplog
):
    """The reason the handshake exists, from this side of the socket.

    `/share` is mounted read-write into every add-on that asks for it, and
    all of them run as root, so another add-on can take this socket's name
    and answer where the face add-on would. What answers is handed the
    frames of somebody's doorstep and its reply becomes a verdict about
    who is standing at the door.

    So: nothing of the run reaches it -- `heard` is what the stand-in
    writes when it is given a request, and it stays empty -- a worker of
    our own answers instead, and the log says plainly what happened rather
    than calling it a container having a bad day.
    """
    where = await addon("impostor")
    worker = make("fine", addon=where)

    seen = await _ask(worker)

    assert not (home / "heard").exists(), (home / "heard").read_text()
    assert worker.pid is not None
    assert seen.name, "the visitor was still judged, by our own worker"
    assert "is not the add-on" in caplog.text


async def test_an_impostor_is_not_asked_again_at_every_doorbell(
    make, addon, home
):
    """And it costs its wait once, like any add-on that did not work.

    Otherwise taking the socket's name would be a way to slow every
    arrival down for as long as somebody cared to hold it.
    """
    where = await addon("impostor")
    worker = make("fine", addon=where, idle=0.05, retry=300.0)
    await _ask(worker)
    await _until(lambda: worker.pid is None)

    again = await _timed(_ask(worker))

    assert again < 0.5, f"it tried the impostor again: {again:.2f} s"
    assert not (home / "heard").exists()


# -- which engine judged it --------------------------------------------------

#: Whether this interpreter could run the fast engine at all. It cannot
#: here and is not meant to: the record of 26 December measured
#: onnxruntime at 19.9x the detector's numpy speed in a venv under /tmp,
#: and said in the same breath that it is not in this repository's `.venv`
#: and cannot be -- Python 3.15, and Home Assistant OS is musl, for which
#: onnxruntime publishes no wheel. That is the whole reason the add-on
#: exists, and the reason these tests name the engine rather than assume
#: one.
ONNX = importlib.util.find_spec("onnxruntime") is not None


async def test_the_greeting_says_which_engine_the_worker_expects(make):
    """Before a visitor has been judged, before a model has been opened.

    What Home Assistant has attached itself to is worth knowing at once:
    an add-on that fell back to numpy is an add-on doing nothing, and
    waiting for a doorbell to find that out is waiting for the one moment
    it matters.
    """
    worker = make()
    await _ask(worker)

    assert worker.confinement["engine"] == ("onnxruntime" if ONNX else "numpy")


@pytest.mark.parametrize(
    ("installed", "beside", "expected"),
    [
        (True, True, "onnxruntime"),
        # Importable, but the bundle has no model.onnx beside it: this is
        # what `Engine.open` would find, and it would take numpy.
        (True, False, "numpy"),
        (False, True, "numpy"),
        (False, False, "numpy"),
    ],
)
def test_what_the_worker_expects_is_what_engine_open_consults(
    tmp_path, monkeypatch, installed, beside, expected
):
    module = _load_worker()
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: object() if installed else None
    )
    onnx = tmp_path / "model.onnx"
    if beside:
        onnx.write_bytes(b"not really a model, and never read")

    assert module._expects(onnx) == expected


def test_a_spec_lookup_that_throws_leaves_the_worker_on_numpy(
    tmp_path, monkeypatch
):
    # It reads the filesystem and runs other people's import hooks.
    module = _load_worker()

    def cross(name):
        raise ImportError("a hook of somebody else's")

    monkeypatch.setattr(importlib.util, "find_spec", cross)

    assert module._expects(tmp_path / "model.onnx") == "numpy"


async def test_a_real_worker_says_which_engine_judged_the_run(make):
    """The verdict names the engine, beside the bars it was judged by.

    A verdict from a slower engine on fewer frames is not the same
    evidence and must not look the same, so the engine rides where
    ``measured`` rides: on the run's own conditions, which is what
    reaches the bus.
    """
    worker = make()

    verdict = await _ask(worker)

    assert verdict.conditions["engine"] == ("onnxruntime" if ONNX else "numpy")
    assert "measured" in verdict.conditions


async def test_the_engine_reported_is_the_one_the_worker_named(make):
    # The add-on is the same worker on an image where onnxruntime can be
    # imported, so this is the only way to see that word from a machine
    # that cannot install it.
    verdict = await _ask(make("says-onnx"))

    assert verdict.conditions["engine"] == "onnxruntime"


async def test_a_worker_that_names_no_engine_is_not_called_numpy(make):
    # Absent is unknown. Writing "numpy" over a worker that said nothing
    # would make a guess indistinguishable from a measurement.
    verdict = await _ask(make("fine"))

    assert "engine" not in verdict.conditions
    assert "refused" not in verdict.conditions


async def test_an_engine_nobody_runs_refuses_the_whole_verdict(make):
    # Checked like every other field of a reply: a worker claiming to have
    # judged on something nobody here runs is a worker whose account of
    # the evidence cannot be taken.
    _refused(await _seen(make("odd-engine")), "not an engine")


def test_the_liveness_bar_is_one_number_said_twice():
    """`worker.LIVE_ENOUGH` and `const.FACE_LIVE_ENOUGH` are the same bar.

    The worker runs as a script outside the package -- ``-P``, no parent
    on its import path -- so it cannot import the constant, and the
    integration cannot import the worker without pulling numpy into Home
    Assistant. So the number is written twice, and this is what holds the
    two together: parted, a face the engine vouched for would be drawn on
    the page as a fake.
    """
    from custom_components.imou_vd1_local.const import FACE_LIVE_ENOUGH

    assert _load_worker().LIVE_ENOUGH == FACE_LIVE_ENOUGH


async def test_a_look_at_more_frames_than_can_be_answered_is_refused(make):
    """Said plainly, rather than discovered as a reply too big to read.

    A look carries a vector a face now, so its answer has a size: past
    `FACE_MOST_WATCHED` frames the worker's reply would pass the cap on
    what Home Assistant will read from it, and the exchange would fail
    for a reason nobody could work out from the log.
    """
    from custom_components.imou_vd1_local.const import FACE_MOST_WATCHED

    worker = make("fine")

    with pytest.raises(client.ScoringFailed, match="frames to look at"):
        await worker.watch([FRAME] * (FACE_MOST_WATCHED + 1))

    assert worker.pid is None, "a worker was started for a look it refused"


def test_a_look_at_an_empty_doorstep_loads_no_namer():
    """SFace is 104 MB open, and a live view left on an empty landing
    must not be the thing that loads it.
    """
    module = _load_worker()
    opened = []

    class Nothing:
        def faces(self, part, threshold=None):
            return []

    def open_namer():
        opened.append(True)
        return _Weighs()

    engine = SimpleNamespace(
        Detector=lambda found, size: Nothing(), open_namer=open_namer
    )
    got, vectors = module.watch(
        engine, (Nothing(), _Weighs(), object()), {},
        [np.zeros((40, 400, 3), np.uint8)],
    )

    assert got == [[]] and vectors == [[]]
    assert opened == [], "SFace was opened for a doorstep with nobody on it"
