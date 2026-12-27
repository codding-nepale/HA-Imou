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
        self.boxes = [[10.0, 20.0, 30.0, 40.0, 0.9, 0.9]] if boxes is None else boxes

    async def watch(self, frames, detect=None):
        self.asked += 1
        await asyncio.sleep(self.delay)
        return [list(self.boxes)], [[[] for _ in self.boxes]]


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
async def test_the_frame_size_and_the_clips_own_rate_are_asked_for(tmp_path):
    """Five pictures of one height are also one picture of five times it.

    And the rate matters as much: played at the encoder's speed instead
    of the clip's, a half-minute goes past in seven seconds -- measured,
    sixty-four frames a second -- which nobody can read and which leaves
    the detector a couple of dozen frames out of five hundred.
    """
    wide, tall, rate = await watching.shape_of(_clip(tmp_path, rate=10), 640)

    assert (wide, tall) == (640, 360)
    assert rate == pytest.approx(10.0, abs=0.01)


async def test_a_clip_that_will_not_say_its_rate_is_played_at_a_supposed_one(
    monkeypatch,
):
    async def says(*argv, **kwargs):
        class Mute:
            returncode = 0

            async def communicate(self):
                return b"640x360x0/0\n", b""

            def kill(self):
                pass

            async def wait(self):
                return 0

        return Mute()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", says)

    assert (await watching.shape_of(Path("/clips/one.mp4")))[2] == (
        watching.SUPPOSED
    )


async def test_a_file_that_is_not_a_clip_says_so(tmp_path):
    not_a_clip = tmp_path / "notes.mp4"
    not_a_clip.write_text("this is not a recording")

    with pytest.raises(watching.WatchError, match="did not say what size"):
        await watching.shape_of(not_a_clip)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_every_frame_comes_back_in_order_with_its_own_time(tmp_path):
    """**Read, never worked out.** No declared rate is true here: these
    clips say twenty a second, ffprobe averages fifteen, and about
    eleven and a half come out. Only the frames' own clock is true, and
    it is true frame by frame.
    """
    got = [one async for one in watching.frames_of(_clip(tmp_path), 320)]

    assert 18 <= len(got) <= 21
    frames = [frame for frame, _when in got]
    assert all(one.shape == (180, 320, 3) for one in frames)
    # Read-only: they are handed to the worker, which reads as it sends.
    assert all(not one.flags.writeable for one in frames)

    when = [one for _frame, one in got if one is not None]
    assert len(when) >= len(got) - 2, "most frames should carry a time"
    assert when == sorted(when)
    # A tenth of a second apart, which is what the clip was made at --
    # and not what any header of it says.
    steps = [after - before for before, after in zip(when, when[1:])]
    assert max(steps) == pytest.approx(0.1, abs=0.01)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_the_video_plays_even_though_the_detector_cannot_keep_up(tmp_path):
    """The whole design, in one assertion.

    Twenty frames and a detector taking a twentieth of a second each: in
    step, that is a second of stuttering. Here every frame goes out, and
    the detector is asked far fewer times than there are frames --
    because it is always given the newest one rather than a backlog.
    """
    hass, worker = _Hass(), _Slow(delay=0.3)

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
            return [[[1.0, 2.0, 3.0, 4.0, 0.9, 0.9]]], [[[]]]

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
            return [[]], [[]]

    state = watching.Latest()
    looker = asyncio.get_running_loop().create_task(
        watching.looking(Busy(), state, None)
    )
    state.saw(np.zeros((8, 8, 3), np.uint8))
    await asyncio.sleep(0.05)
    state.over()
    looker.cancel()

    assert Busy.asked == 0, "it asked while somebody else was queued"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_the_clip_plays_at_its_own_speed_and_not_the_encoders(tmp_path):
    """Measured on his own door: sixty-four frames a second for a clip
    holding about fifteen. Unreadable, and the detector saw almost
    nothing of it."""
    import time

    hass, worker = _Hass(), _Slow(delay=0.0)
    made = _clip(tmp_path, seconds=1.0, rate=10)

    began = time.monotonic()
    out = [one async for one in watching.over(hass, worker, made, width=320)]
    took = time.monotonic() - began

    assert 9 <= len(out) <= 11
    # A second of video takes about a second, not a twentieth of one.
    assert 0.8 <= took <= 1.6, f"{len(out)} frames in {took:.2f} s"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_boxes_older_than_the_hold_are_not_drawn(tmp_path, monkeypatch):
    """Somebody who walked out of shot leaves no box hanging behind them.

    A view that kept the last boxes for ever would draw a rectangle on
    an empty corridor for the rest of the clip, which is worse than
    drawing nothing: it says the detector sees somebody who is gone.
    """
    made = _clip(tmp_path, seconds=1.0, rate=10)
    big = [[10.0, 20.0, 100.0, 60.0, 0.9]]
    hass = _Hass()

    kept = [
        one
        async for one in watching.over(
            hass, _Slow(delay=0.0, boxes=big), made, width=320
        )
    ]

    # The very same boxes, so the only difference between the two runs
    # is whether they were still fresh enough to draw.
    monkeypatch.setattr(watching, "HOLD", -1.0)
    none = [
        one
        async for one in watching.over(
            hass, _Slow(delay=0.0, boxes=big), made, width=320
        )
    ]

    # The same frames, drawn and undrawn: the drawn ones are not the
    # same bytes, and there is at least one of each.
    assert kept and none
    assert kept[-1] != none[-1], "the boxes were drawn either way"


async def test_the_engine_rests_as_long_as_it_looked():
    """Asked without pause, detection holds a core solid.

    The decode, the drawing, the encoding and Home Assistant itself all
    run on the same machine, so a view that spends a whole core looking
    makes the video it is drawing on **skip frames** -- the one thing a
    replay must not do. Half a core keeps the boxes fresh and leaves the
    other half to show them.
    """
    import time

    class Timed:
        def __init__(self) -> None:
            self.at: list = []

        async def watch(self, frames, detect=None):
            self.at.append(time.monotonic())
            await asyncio.sleep(0.1)
            return [[]], [[]]

    worker, state = Timed(), watching.Latest()
    looker = asyncio.get_running_loop().create_task(
        watching.looking(worker, state, None)
    )
    feeder_done = False

    async def feed():
        nonlocal feeder_done
        for _ in range(60):
            state.saw(np.zeros((8, 8, 3), np.uint8))
            await asyncio.sleep(0.01)
        feeder_done = True

    await feed()
    state.over()
    looker.cancel()

    assert feeder_done and len(worker.at) >= 2
    apart = [after - before for before, after in zip(worker.at, worker.at[1:])]
    # A tenth of a second of looking, a tenth of resting: twice the look,
    # not back to back.
    assert min(apart) >= 0.18, f"looks {apart} apart -- no rest between them"


# -- the live view, and when it stops -----------------------------------------


def test_a_live_view_never_stops_before_its_minimum():
    """A view that stopped the moment a sensor cleared would cut off at
    the very second somebody reaches the door."""
    assert watching._over(watching.AT_LEAST - 1, 999.0) is False
    assert watching._over(0.0, None) is False


def test_a_live_view_stops_once_nothing_has_moved():
    assert watching._over(watching.AT_LEAST + 1, watching.QUIET + 1) is True


def test_a_live_view_keeps_going_while_something_moves():
    """A visitor reading a label or finding their keys must not cut
    their own view off."""
    assert watching._over(watching.AT_LEAST + 100, 0.0) is False
    assert watching._over(watching.AT_LEAST + 100, watching.QUIET - 1) is False


def test_a_view_that_knows_of_no_motion_runs_its_minimum_and_stops():
    """The quiet answer on a battery device."""
    assert watching._over(watching.AT_LEAST + 1, None) is True


class _Door:
    """A tap that hands over frames and says when it was read."""

    def __init__(self, count: int = 8) -> None:
        self.count = count
        self.closed = False

    async def live(self):
        try:
            for at in range(self.count):
                yield np.full((8, 8, 3), at, np.uint8), at / 12.0
                await asyncio.sleep(0.005)
        finally:
            self.closed = True


async def test_the_live_view_draws_what_the_door_sees(monkeypatch):
    monkeypatch.setattr(watching, "AT_LEAST", 0.0)
    hass, worker, tap = _Hass(), _Slow(delay=0.0), _Door(count=6)

    out = [
        one
        async for one in watching.at_the_door(
            hass, worker, tap, lambda: 999.0
        )
    ]

    # It stopped at the first frame past its minimum with nothing moving.
    assert len(out) == 1
    assert out[0].startswith(b"\xff\xd8")
    assert tap.closed, "the tap was left open"


async def test_the_live_view_runs_on_while_motion_lasts(monkeypatch):
    monkeypatch.setattr(watching, "AT_LEAST", 0.0)
    hass, worker, tap = _Hass(), _Slow(delay=0.0), _Door(count=6)

    out = [
        one
        async for one in watching.at_the_door(hass, worker, tap, lambda: 0.0)
    ]

    assert len(out) == 6, "it stopped while something was still moving"


async def test_a_live_view_stops_when_the_peephole_goes_back_to_sleep(monkeypatch):
    """Always-on video can be turned off while somebody is watching.

    Asked only at the start, this would hold a battery peephole awake
    for five minutes after the switch.
    """
    monkeypatch.setattr(watching, "AT_LEAST", 999.0)
    hass, worker, tap = _Hass(), _Slow(delay=0.0), _Door(count=6)
    awake = [True, True, False, False, False, False]

    out = [
        one
        async for one in watching.at_the_door(
            hass, worker, tap, lambda: 0.0, still_awake=lambda: awake.pop(0)
        )
    ]

    assert len(out) == 3, "it went on after the peephole went to sleep"
    assert tap.closed


async def test_a_live_view_that_is_not_told_runs_on(monkeypatch):
    """Nothing to ask is not the same as an answer of no."""
    monkeypatch.setattr(watching, "AT_LEAST", 999.0)
    hass, worker, tap = _Hass(), _Slow(delay=0.0), _Door(count=4)

    out = [
        one
        async for one in watching.at_the_door(hass, worker, tap, lambda: 0.0)
    ]

    assert len(out) == 4
