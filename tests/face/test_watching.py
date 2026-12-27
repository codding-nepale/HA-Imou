"""Replaying a clip with every face boxed, without waiting for the engine.

The point of these is the thing that is easy to get wrong: the detector
is slower than the video, and the video must play anyway.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from custom_components.imou_vd1_local.face import watching


def _clip(tmp_path: Path, seconds: float = 2.0, rate: int = 10) -> Path:
    made = tmp_path / "made-here.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi",
            "-i", f"testsrc=size=320x180:rate={rate}:duration={seconds}",
            "-pix_fmt", "yuv420p", str(made),
        ],
        check=True,
    )
    return made


class _Hass:
    """Only the two things a replay asks of Home Assistant."""

    def __init__(self) -> None:
        self.tasks: list = []

    def async_create_background_task(self, coro, name):
        task = asyncio.get_running_loop().create_task(coro, name=name)
        self.tasks.append(task)
        return task

    async def async_add_executor_job(self, call, *args):
        return call(*args)


class _Slow:
    """A worker that takes longer than the video does, as the real one may."""

    def __init__(self, delay: float = 0.05, boxes=None) -> None:
        self.delay = delay
        self.asked = 0
        self.boxes = [[10.0, 20.0, 30.0, 40.0, 0.9]] if boxes is None else boxes

    async def watch(self, frames, detect=None):
        self.asked += 1
        await asyncio.sleep(self.delay)
        return [list(self.boxes)]


def test_the_command_tells_ffmpeg_to_invent_no_frames():
    """A rawvideo output duplicates frames to reach a constant rate.

    This camera's clips declare twenty a second and hold about ten, so
    without this the replay would draw the same picture twice and show a
    face that did not move.
    """
    argv = watching.command(Path("/clips/one.mp4"), 640)

    assert argv[argv.index("-fps_mode") + 1] == "passthrough"
    assert "scale=640:-2" in " ".join(argv)
    assert "fps=" not in " ".join(argv)


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe is not here")
async def test_the_frame_size_is_asked_for_and_not_worked_out(tmp_path):
    """Five pictures of one height are also one picture of five times it."""
    assert await watching.shape_of(_clip(tmp_path), 640) == (640, 360)


async def test_a_file_that_is_not_a_clip_says_so(tmp_path):
    not_a_clip = tmp_path / "notes.mp4"
    not_a_clip.write_text("this is not a recording")

    with pytest.raises(watching.WatchError, match="did not say what size"):
        await watching.shape_of(not_a_clip)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_every_frame_of_the_clip_comes_back_in_order(tmp_path):
    got = [one async for one in watching.frames_of(_clip(tmp_path), 320)]

    assert 18 <= len(got) <= 21
    assert all(one.shape == (180, 320, 3) for one in got)
    # Read-only: they are handed to the worker, which reads as it sends.
    assert all(not one.flags.writeable for one in got)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_the_video_plays_even_though_the_detector_cannot_keep_up(tmp_path):
    """The whole design, in one assertion.

    Twenty frames and a detector taking a twentieth of a second each: in
    step, that is a second of stuttering. Here every frame goes out, and
    the detector is asked far fewer times than there are frames --
    because it is always given the newest one rather than a backlog.
    """
    hass, worker = _Hass(), _Slow(delay=0.05)

    out = [
        one async for one in watching.over(hass, worker, _clip(tmp_path), width=320)
    ]

    assert 18 <= len(out) <= 21, "a frame was dropped"
    assert all(one.startswith(b"\xff\xd8") for one in out), "not all JPEG"
    assert 0 < worker.asked < len(out), (
        f"asked {worker.asked} times for {len(out)} frames"
    )


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_a_worker_that_cannot_look_still_leaves_a_video(tmp_path):
    """The page shows what the engine managed. It is still a video."""

    class Broken:
        async def watch(self, frames, detect=None):
            raise RuntimeError("the models are gone")

    hass = _Hass()
    out = [
        one async for one in watching.over(hass, Broken(), _clip(tmp_path), width=320)
    ]

    assert 18 <= len(out) <= 21
    assert all(one.startswith(b"\xff\xd8") for one in out)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_the_looking_stops_when_the_replay_does(tmp_path):
    hass, worker = _Hass(), _Slow(delay=0.01)

    async for _ in watching.over(hass, worker, _clip(tmp_path), width=320):
        pass
    await asyncio.sleep(0)

    assert all(task.cancelled() or task.done() for task in hass.tasks)


def test_what_was_found_is_drawn_where_it_was_found():
    frame = np.zeros((100, 200, 3), np.uint8)

    got = watching.drawn(frame, [[20.0, 30.0, 40.0, 40.0, 0.9]])

    assert got is not frame
    # The box's top edge, in white because nothing was said about it.
    assert got[30, 25].any()
    assert not got[80, 150].any()


def test_a_frame_nothing_was_found_in_is_left_alone():
    frame = np.full((8, 8, 3), 5, np.uint8)

    assert watching.drawn(frame, []) is frame


def test_each_box_can_be_given_its_own_words():
    frame = np.zeros((120, 240, 3), np.uint8)

    got = watching.drawn(
        frame,
        [[20.0, 40.0, 40.0, 40.0, 0.9], [140.0, 40.0, 40.0, 40.0, 0.4]],
        said=lambda row: [(f"{row[4]:.2f}", (0, 220, 0))],
    )

    # Something written above each box.
    assert got[:40, :100].any() and got[:40, 120:].any()


def test_a_frame_is_encoded_as_a_picture_a_browser_shows():
    got = watching.encode(np.zeros((16, 16, 3), np.uint8))

    assert got.startswith(b"\xff\xd8") and got.endswith(b"\xff\xd9")


async def test_the_detector_is_not_asked_again_about_a_frame_it_has_seen():
    """The whole reason this is not a queue.

    A queue would have the detector work through a backlog it can never
    catch up with, and every box it drew would be older than the one
    before. Given nothing new, it waits.
    """
    worker, state = _Slow(delay=0.0), watching.Latest()
    looker = asyncio.get_running_loop().create_task(
        watching.looking(worker, state, None)
    )
    state.saw(np.zeros((8, 8, 3), np.uint8))
    for _ in range(40):
        await asyncio.sleep(0)
    await asyncio.sleep(0.05)
    state.over()
    looker.cancel()

    assert worker.asked == 1, f"asked {worker.asked} times about one frame"


async def test_a_look_that_failed_does_not_end_the_looking():
    """One bad answer is not a reason to stop looking for the rest.

    A model that stumbles once would otherwise leave every later frame
    unboxed, and the page would look exactly as it does when nothing is
    there -- which is the fault this whole change exists to fix.
    """

    class Once:
        def __init__(self) -> None:
            self.asked = 0

        async def watch(self, frames, detect=None):
            self.asked += 1
            if self.asked == 1:
                raise RuntimeError("not this time")
            return [[[1.0, 2.0, 3.0, 4.0, 0.9]]]

    worker, state = Once(), watching.Latest()
    looker = asyncio.get_running_loop().create_task(
        watching.looking(worker, state, None)
    )
    state.saw(np.zeros((8, 8, 3), np.uint8))
    await asyncio.sleep(0.05)
    state.saw(np.ones((8, 8, 3), np.uint8))
    await asyncio.sleep(0.8)
    state.over()
    looker.cancel()

    assert worker.asked >= 2 and state.boxes, "the looking stopped at the first fault"


async def test_a_clip_that_would_decode_to_a_giant_frame_is_refused(monkeypatch):
    """The source is bounded; what it would decode to is what costs.

    One pixel wide and eight thousand tall, scaled to the tap's width,
    is a frame of gigabytes -- from a file of nothing.
    """

    async def says(*argv, **kwargs):
        class Thin:
            returncode = 0

            async def communicate(self):
                return b"1x8192\n", b""

            def kill(self):
                pass

            async def wait(self):
                return 0

        return Thin()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", says)

    with pytest.raises(watching.WatchError, match="would decode to"):
        await watching.shape_of(Path("/clips/one.mp4"), 640)


async def test_the_replay_never_kills_the_worker_the_door_uses(tmp_path):
    """The fault this guards against is not a slow video; it is a dead door.

    The client answers **any** exception out of an exchange by stopping
    the worker process, cancellation included -- and the worker is the
    one a visitor's own run uses. A replay that ended by cancelling a
    look in flight made the next doorbell wait for four models to load.
    """
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not here")

    class Watcher:
        """A worker that notices if it is cancelled mid-look."""

        def __init__(self) -> None:
            self.cancelled = False
            self.finished = 0

        async def watch(self, frames, detect=None):
            try:
                await asyncio.sleep(0.15)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            self.finished += 1
            return [[[1.0, 2.0, 3.0, 4.0, 0.9]]]

    worker = Watcher()
    async for _ in watching.over(_Hass(), worker, _clip(tmp_path), width=320):
        pass

    assert worker.finished, "it never managed a look at all"
    assert not worker.cancelled, "a look was cancelled, which kills the worker"


async def test_the_door_is_not_made_to_wait_behind_a_debug_view():
    """A view must never be the reason a visitor's own run queues."""

    class Busy:
        waiting = 1
        asked = 0

        async def watch(self, frames, detect=None):
            Busy.asked += 1
            return [[]]

    state = watching.Latest()
    looker = asyncio.get_running_loop().create_task(
        watching.looking(Busy(), state, None)
    )
    state.saw(np.zeros((8, 8, 3), np.uint8))
    await asyncio.sleep(0.05)
    state.over()
    looker.cancel()

    assert Busy.asked == 0, "it asked while somebody else was queued"
