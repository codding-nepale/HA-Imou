"""Frames for the face engine: decoded while somebody looks, and not after."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_components.imou_vd1_local.const import FACE_TAP_WIDTH
from custom_components.imou_vd1_local.face import frames
from custom_components.imou_vd1_local.local_stream import QUEUE_MAX, VD1Stream

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")

# One frame of 4 x 2 pixels, as a stand-in for ffmpeg says it and writes it.
SMALL = 4 * 2 * 3


def fake(body: str) -> tuple[str, ...]:
    """A command in ffmpeg's place, doing what a real one cannot be told to."""
    script = f"""
import sys, time
def frame(n, pts, size={SMALL}):
    sys.stderr.write(
        "[Parsed_showinfo_2 @ 0x1] n: %d pts: %s pts_time:0 fmt:bgr24 "
        "s:4x2 i:P iskey:1\\n" % (n, pts)
    )
    sys.stderr.flush()
    sys.stdout.buffer.write(bytes([n]) * size)
    sys.stdout.buffer.flush()
{body}
"""
    return (sys.executable, "-c", script)


class Source:
    """A stream that hands out ``chunks``, then ends or carries on, as live."""

    def __init__(self, chunks=(), *, ends=False, refuses=None, slow=0.0):
        self.chunks, self.ends, self.refuses = list(chunks), ends, refuses
        self.slow = slow
        self.asked: list[bool] = []
        self.open = 0

    async def subscribe(self, keepalive: bool = True):
        self.asked.append(keepalive)
        if self.refuses:
            raise self.refuses
        self.open += 1
        try:
            for chunk in self.chunks:
                await asyncio.sleep(self.slow)
                yield chunk
            while not self.ends:
                await asyncio.sleep(0.01)
                yield b""
        finally:
            self.open -= 1


@pytest.fixture
def spawned(monkeypatch):
    """Every process the tap starts."""
    made: list[asyncio.subprocess.Process] = []
    real = asyncio.create_subprocess_exec

    async def spy(*args, **kwargs):
        made.append(await real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(frames.asyncio, "create_subprocess_exec", spy)
    return made


def gone(process: asyncio.subprocess.Process) -> bool:
    if process.returncode is None:
        return False
    try:
        os.kill(process.pid, 0)
    except ProcessLookupError:
        return True
    return False


def clip(tmp_path: Path, seconds: float = 6) -> list[bytes]:
    """Red, as the pipeline would send it: MPEG-TS at ten a second."""
    path = tmp_path / "clip.ts"
    subprocess.run(
        [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", "color=c=red:s=1280x720:r=10", "-t", str(seconds),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-g", "10", "-f", "mpegts", str(path),
        ],
        check=True,
    )
    data = path.read_bytes()
    return [data[at : at + 1880] for at in range(0, len(data), 1880)]


@needs_ffmpeg
async def test_the_tap_decodes_only_while_it_is_open_and_exits_after(
    tmp_path, spawned
):
    source = Source(clip(tmp_path))
    tap = frames.Tap(source)
    assert not spawned and source.open == 0

    got, _ = await tap.take(1.0)

    assert got
    assert len(spawned) == 1 and gone(spawned[0])
    assert source.open == 0
    # Recognition may wake the peephole, and holds it while it takes.
    assert source.asked == [True]


@needs_ffmpeg
async def test_the_frames_come_out_at_the_working_width_and_colour_order(
    tmp_path,
):
    got, times = await frames.Tap(Source(clip(tmp_path))).take(2.0)

    assert got[0].shape == (360, FACE_TAP_WIDTH, 3)
    # Blue first: red is the last channel.
    blue, green, red = (int(got[-1][180, 320, channel]) for channel in range(3))
    assert red > 200 and blue < 60 and green < 60
    assert len(times) == len(got)
    # The camera's clock, not the reader's: ten a second however fast they came.
    assert times[0] == 0.0
    steps = [late - early for early, late in zip(times, times[1:])]
    assert steps == pytest.approx([0.1] * len(steps), abs=1e-3)
    assert 2.0 <= times[-1] < 2.2
    # Nothing can rewrite what was handed over.
    assert not any(one.flags.writeable for one in got)


async def test_a_slow_reader_drops_frames_and_never_blocks_the_broadcast(
    spawned, monkeypatch
):
    loop = asyncio.get_running_loop()
    stream = VD1Stream(loop, None, None, None, 0.01, lambda: True)
    out = asyncio.StreamReader()
    process = SimpleNamespace(stdout=out)
    # A pipeline already producing, so that no subscriber starts one.
    stream._ffmpeg = process
    stream._streaming = True
    monkeypatch.setattr(stream, "_reset", lambda proc: asyncio.sleep(0))
    seen: list[int] = []

    async def watch():
        async for chunk in stream.subscribe():
            seen.append(len(chunk))

    viewer = loop.create_task(watch())
    # A decoder that reads nothing at all.
    tap = frames.Tap(
        stream, command=fake("time.sleep(60)"), start_timeout=3.0
    )
    taking = loop.create_task(tap.take(1.0))
    while len(stream._subscribers) < 2:
        await asyncio.sleep(0.01)
    fan_out = loop.create_task(stream._fan_out(process))

    deepest = 0
    for _ in range(3 * QUEUE_MAX):
        out.feed_data(b"x" * 32768)
        await asyncio.sleep(0.001)
        deepest = max(deepest, *(q.qsize() for q in stream._subscribers))
    out.feed_eof()
    async with asyncio.timeout(1):
        await fan_out
        await viewer
    # The tap is still stalled, and the viewer has had every byte.
    assert not taking.done()
    assert sum(seen) == 3 * QUEUE_MAX * 32768
    assert deepest == QUEUE_MAX

    assert await taking == ([], [])
    assert gone(spawned[0])
    stream._ffmpeg = None
    await stream.async_shutdown()


def test_the_pipeline_s_own_command_line_is_unchanged(monkeypatch):
    base = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning",
        "-fflags", "+genpts+igndts",
        "-analyzeduration", "1000000", "-probesize", "500000",
    ]
    tail = ["-an", "-f", "mpegts", "-muxdelay", "0.1", "pipe:1"]
    assert VD1Stream._ffmpeg_args("copy", "1920:1080") == [
        *base, "-f", "dhav", "-i", "pipe:0", "-c:v", "copy", *tail,
    ]
    monkeypatch.setattr(os.path, "exists", lambda path: False)
    assert VD1Stream._ffmpeg_args("h264", None) == [
        *base, "-f", "dhav", "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
        "-crf", "23", "-g", "10", *tail,
    ]


async def test_a_partial_frame_at_the_end_of_the_pipe_is_discarded():
    command = fake("frame(1, 0); frame(2, 100000, 7)")
    got, times = await frames.Tap(Source([b"ts"]), command=command).take(5.0)

    assert [one.tobytes() for one in got] == [bytes([1]) * SMALL]
    assert times == [0.0]


async def test_what_the_stream_says_of_itself_is_not_taken_for_a_frame():
    boast = (
        "    title : [Parsed_showinfo_2 @ 0x1] n: 0 pts: 9 s:4000x4000 i:P\n"
    )
    command = fake(f"sys.stderr.write({boast!r}); frame(1, 0)")
    got, _ = await frames.Tap(Source([b"ts"]), command=command).take(5.0)

    assert [one.shape for one in got] == [(2, 4, 3)]


async def test_ffmpeg_dying_mid_take_gives_back_what_arrived_and_says_so(
    caplog, spawned
):
    command = fake(
        "frame(1, 0); frame(2, 100000); "
        "sys.stderr.write('it broke\\n'); sys.exit(3)"
    )
    source = Source([b"ts"])
    with caplog.at_level(logging.WARNING):
        got, times = await frames.Tap(source, command=command).take(5.0)

    assert len(got) == 2 and times == pytest.approx([0.0, 0.1])
    assert "exit code 3" in caplog.text and "it broke" in caplog.text
    assert gone(spawned[0])
    assert source.open == 0


async def test_a_stream_that_ends_gives_back_what_arrived(caplog):
    command = fake("frame(1, 0); sys.stdin.buffer.read()")
    with caplog.at_level(logging.WARNING):
        got, _ = await frames.Tap(
            Source([b"ts"], ends=True), command=command
        ).take(5.0)

    assert len(got) == 1
    assert "the stream ended" in caplog.text


async def test_a_stream_that_will_not_open_says_why(spawned):
    source = Source(refuses=RuntimeError("wake-up rate limit reached"))
    command = fake("sys.stdin.buffer.read(); sys.exit(1)")

    with pytest.raises(RuntimeError, match="rate limit"):
        await frames.Tap(source, command=command).take(1.0)

    assert gone(spawned[0])


@pytest.mark.parametrize(
    "body",
    [
        "time.sleep(60)",
        "frame(1, 0); time.sleep(60)",
        # A clock that goes back never spans what was asked.
        "frame(1, 500000); frame(2, 0); time.sleep(60)",
    ],
)
async def test_a_take_that_gets_no_further_is_given_up(body, spawned, caplog):
    source = Source([b"ts"])
    tap = frames.Tap(
        source, command=fake(body), start_timeout=1.0, slack=0.2
    )
    async with asyncio.timeout(5):
        got, times = await tap.take(0.3)

    assert len(got) == len(times) == body.count("frame(")
    assert "in time" in caplog.text
    assert gone(spawned[0])
    assert source.open == 0


@pytest.mark.parametrize("limit", ["FACE_MAX_FRAMES", "FACE_MAX_BYTES"])
async def test_a_take_stops_at_what_the_worker_accepts(monkeypatch, limit):
    monkeypatch.setattr(
        frames, limit, 3 if limit == "FACE_MAX_FRAMES" else 3 * SMALL + 1
    )
    command = fake("[frame(n, n * 1000) for n in range(9)]; time.sleep(60)")
    async with asyncio.timeout(5):
        got, _ = await frames.Tap(Source([b"ts"]), command=command).take(60.0)

    assert len(got) == 3


async def test_a_cancelled_take_leaves_no_ffmpeg_and_no_viewer(spawned):
    source = Source([b"x" * 65536] * 1000)
    tap = frames.Tap(source, command=fake("time.sleep(60)"))
    taking = asyncio.create_task(tap.take(1.0))
    while source.open == 0:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)
    taking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await taking

    assert gone(spawned[0])
    assert source.open == 0


async def test_giving_up_during_the_wake_up_leaves_no_viewer_behind(
    monkeypatch, spawned
):
    """A subscription cancelled while the pipeline starts stays registered.

    ``subscribe`` only undoes its registration on an ``Exception``, so a tap
    that cancelled it there would hold the peephole awake for good.
    """
    loop = asyncio.get_running_loop()
    stream = VD1Stream(loop, None, None, None, 0.01, lambda: True)
    started = asyncio.Event()

    async def start():
        await asyncio.sleep(0.3)
        started.set()
        for queue in stream._subscribers:
            queue.put_nowait(b"ts")

    monkeypatch.setattr(stream, "_start", start)
    tap = frames.Tap(stream, command=fake("time.sleep(60)"))
    taking = loop.create_task(tap.take(1.0))
    while not stream._viewers:
        await asyncio.sleep(0.01)
    taking.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await taking
    assert gone(spawned[0])

    async with asyncio.timeout(2):
        await started.wait()
        while stream._subscribers:
            await asyncio.sleep(0.01)
    assert not stream._viewers
    await stream.async_shutdown()


@pytest.mark.parametrize(
    "body, end",
    [
        # The stream ends: ``subscribe`` gives its place back from inside.
        ("time.sleep(60)", True),
        # ffmpeg dies: the tap closes the subscription itself.
        ("sys.exit(3)", False),
    ],
    ids=["the stream ends", "ffmpeg dies"],
)
async def test_a_take_ending_while_the_viewer_is_leaving_lets_it_leave(
    body, end, spawned
):
    loop = asyncio.get_running_loop()
    stream = VD1Stream(loop, None, None, None, 0.01, lambda: True)
    stream._ffmpeg = SimpleNamespace()
    command = fake(f"sys.stdin.buffer.read(2); {body}")
    tap = frames.Tap(stream, command=command, start_timeout=0.5)
    taking = loop.create_task(tap.take(1.0))
    while not stream._viewers:
        await asyncio.sleep(0.01)
    queue = next(iter(stream._viewers))
    # As while a pipeline is being stopped, which can last five seconds.
    async with stream._lock:
        queue.put_nowait(b"ts")
        if end:
            queue.put_nowait(None)
        async with asyncio.timeout(5):
            await taking
        if not end:
            # The live stream's next chunk, at which the tap leaves.
            queue.put_nowait(b"ts")
            await asyncio.sleep(0.05)

    async with asyncio.timeout(2):
        while stream._subscribers:
            await asyncio.sleep(0.01)
    assert not stream._viewers
    assert gone(spawned[0])
    stream._ffmpeg = None
    await stream.async_shutdown()


async def test_a_frame_without_a_time_is_dropped_and_shifts_no_other(caplog):
    command = fake(
        "frame(1, 0); frame(2, 'NOPTS'); frame(3, 200000); frame(4, 300000); "
        "sys.stdin.buffer.read()"
    )
    with caplog.at_level(logging.WARNING):
        got, times = await frames.Tap(
            Source([b"ts"], ends=True), command=command
        ).take(5.0)

    assert [one[0, 0, 0] for one in got] == [1, 3, 4]
    assert times == pytest.approx([0.0, 0.2, 0.3])
    assert "1 without a time" in caplog.text


async def test_a_frame_line_that_cannot_be_read_ends_the_take(caplog):
    """Its bytes are in the pipe, so every later time would be one out."""
    command = fake(
        "frame(1, 0); "
        "sys.stderr.write('[Parsed_showinfo_2 @ 0x1] n: 1 pts: ? s:4x2\\n'); "
        f"sys.stdout.buffer.write(bytes({SMALL})); "
        "frame(3, 200000); time.sleep(60)"
    )
    async with asyncio.timeout(5):
        got, times = await frames.Tap(Source([b"ts"]), command=command).take(5.0)

    assert len(got) == 1 and times == [0.0]
    assert "could not be read" in caplog.text


async def test_the_wall_time_a_take_cost_is_logged(caplog):
    command = fake("time.sleep(0.3); frame(1, 0); frame(2, 2000000)")
    with caplog.at_level(logging.DEBUG, logger=frames.__name__):
        await frames.Tap(Source([b"ts"]), command=command).take(2.0)

    said = caplog.text
    first = float(re.search(r"first frame after ([\d.]+) s", said)[1])
    total = float(re.search(r"2 frames in ([\d.]+) s", said)[1])
    assert 0.3 <= first <= total


class Uncomplaining:
    """An ffmpeg's stdin that takes everything, its ffmpeg dead or alive.

    A write to a pipe whose reader has gone raises in the end, and the feeder
    leaves on that too. This takes that way out from it, so that only what it
    was told can end it.
    """

    def __init__(self, pipe: asyncio.StreamWriter) -> None:
        self.pipe = pipe
        self.written = 0

    def write(self, data: bytes) -> None:
        self.written += 1

    async def drain(self) -> None:
        await asyncio.sleep(0)

    def close(self) -> None:
        self.pipe.close()


async def test_a_take_that_ends_tells_its_feeder_to_leave_a_live_stream(
    monkeypatch,
):
    real = asyncio.create_subprocess_exec
    pipes: list[Uncomplaining] = []

    async def spawn(*args, **kwargs):
        process = await real(*args, **kwargs)
        process.stdin = Uncomplaining(process.stdin)
        pipes.append(process.stdin)
        return process

    monkeypatch.setattr(frames.asyncio, "create_subprocess_exec", spawn)
    # It never ends and never stops sending.
    source = Source()
    command = fake("time.sleep(0.2); frame(1, 0); time.sleep(60)")
    got, _ = await frames.Tap(source, command=command).take(0.0)

    assert len(got) == 1
    # It was being fed, so there was a feeder to tell.
    assert pipes[0].written > 0
    async with asyncio.timeout(2):
        while source.open:
            await asyncio.sleep(0.01)
    # And nothing more goes to a take that is over.
    written = pipes[0].written
    await asyncio.sleep(0.05)
    assert pipes[0].written == written


async def test_the_live_tap_refuses_one_absurd_frame(monkeypatch):
    """A run is unbounded there; a single frame is not.

    The size comes off ffmpeg's own output, and a stream claiming an
    extreme shape -- 640 by six million, which `scale=640:-2` will
    happily produce -- would be one allocation of gigabytes.
    """
    from custom_components.imou_vd1_local.const import FACE_MAX_BYTES
    from custom_components.imou_vd1_local.face import frames as module

    read: list = []

    class Stdout:
        async def readexactly(self, size):
            read.append(size)
            raise AssertionError("it read an absurd frame")

    class Process:
        returncode = 0
        stdout = Stdout()
        stdin = SimpleNamespace(close=lambda: None, write=lambda _b: None)
        stderr = None

        async def communicate(self):
            return b"", b""

        async def wait(self):
            return 0

        def kill(self):
            pass

    async def started(*argv, **kwargs):
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", started)

    tap = module.Tap(SimpleNamespace(subscribe=lambda **_k: _nothing()))

    async def _listen(process, said, tail):
        said.put_nowait((1, 640, FACE_MAX_BYTES))  # 640 by far too many
        said.put_nowait(None)

    monkeypatch.setattr(module.Tap, "_listen", staticmethod(_listen))
    monkeypatch.setattr(module.Tap, "_feed", staticmethod(_say_nothing))
    monkeypatch.setattr(module.Tap, "_let_go", _let_nothing_go)

    got = [one async for one in tap.live()]

    assert got == [] and read == []


async def _nothing():
    if False:
        yield b""


async def _say_nothing(chunks, stdin, over):
    return False


async def _let_nothing_go(self, process, feeder, listener, over):
    return None
