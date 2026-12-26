"""Frames out of a clip, in the shape the engine already reads.

A real ffmpeg runs in one test, against a clip made here. The rest are
about the bytes that come back and what is refused -- a clip cut off
mid-write is a real thing to find on a disk.
"""

from __future__ import annotations

import asyncio
import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from custom_components.imou_vd1_local.const import FACE_TAP_WIDTH
from custom_components.imou_vd1_local.face import replay

WIDE, TALL = FACE_TAP_WIDTH, 8
BLOCK = WIDE * TALL * 3


def bytes_of(count: int) -> bytes:
    return b"".join(bytes([at % 256]) * BLOCK for at in range(count))


def test_the_frames_come_back_in_the_shape_the_engine_reads():
    frames, _times = replay.split(bytes_of(3), (WIDE, TALL), most=3, seconds=6.0)

    assert [one.shape for one in frames] == [(TALL, WIDE, 3)] * 3
    assert all(one.dtype == np.uint8 for one in frames)
    # Read-only, like a take's: these are handed to the worker, which
    # reads them as it sends them.
    assert all(not one.flags.writeable for one in frames)


def test_the_times_are_the_clips_own_and_spread_over_it():
    """An interval invented here would be an invented pulse.

    The temporal measures read the gap between frames; handing them a
    made-up one would hand them a made-up heartbeat.
    """
    _frames, times = replay.split(bytes_of(4), (WIDE, TALL), most=4, seconds=8.0)

    assert times == [0.0, 2.0, 4.0, 6.0]


def test_a_clip_that_gave_nothing_says_so():
    with pytest.raises(replay.ReplayError, match="held no pictures"):
        replay.split(b"", (WIDE, TALL), most=3, seconds=6.0)


def test_bytes_that_are_not_whole_pictures_are_refused():
    # A clip cut off mid-write, or a decode that died halfway.
    with pytest.raises(replay.ReplayError, match="not a shape"):
        replay.split(bytes_of(2)[:-7], (WIDE, TALL), most=3, seconds=6.0)


def test_more_pictures_than_were_asked_for_are_refused():
    with pytest.raises(replay.ReplayError, match="not a shape"):
        replay.split(bytes_of(5), (WIDE, TALL), most=3, seconds=6.0)


async def test_no_frames_asked_for_is_refused_before_ffmpeg_is_started():
    with pytest.raises(replay.ReplayError, match="no frames"):
        await replay.frames_of(Path("/nowhere.mp4"), most=0)


def test_the_frames_are_spread_over_the_clip_not_taken_from_its_start():
    """The first second of a recording is usually an empty corridor.

    Somebody arrives in the middle of one as often as at its beginning,
    so the rate asked of ffmpeg has to cover the whole of it.
    """
    said = replay.command(Path("/a.mp4"), most=12, seconds=30.0)
    filters = [one for one in said if "fps=" in one]

    assert filters, said
    # Twelve frames over thirty seconds is 0.4 a second, not the clip's own.
    assert "fps=0.400000" in filters[0]
    assert said[said.index("-frames:v") + 1] == "12"


def test_a_clip_of_no_length_still_gets_a_rate_that_can_be_asked_for():
    said = replay.command(Path("/a.mp4"), most=12, seconds=0.0)

    assert "fps=12.000000" in [one for one in said if "fps=" in one][0]


def test_how_the_frames_were_spread_is_said_in_words():
    assert replay.spread([]) == "one picture"
    assert replay.spread([0.0]) == "one picture"
    assert "3 pictures" in replay.spread([0.0, 2.0, 4.0])
    assert "4.0 s" in replay.spread([0.0, 2.0, 4.0])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_a_real_clip_is_read_by_a_real_ffmpeg(tmp_path):
    clip = tmp_path / "made-here.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=4",
            "-pix_fmt", "yuv420p", str(clip),
        ],
        check=True,
    )

    frames, times = await replay.frames_of(clip, most=6, seconds=4.0)

    assert 1 <= len(frames) <= 6
    assert frames[0].shape[1] == FACE_TAP_WIDTH
    assert times[0] == 0.0 and times == sorted(times)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_a_file_that_is_not_video_says_why(tmp_path):
    not_a_clip = tmp_path / "notes.mp4"
    not_a_clip.write_text("this is not a recording")

    with pytest.raises(replay.ReplayError, match="could not be read"):
        await replay.frames_of(not_a_clip, most=4, seconds=4.0)


async def test_a_decode_that_will_not_end_is_killed(monkeypatch):
    """A bound on a fault, not on the work.

    Without it a clip ffmpeg cannot finish would hold a websocket open for
    as long as Home Assistant runs.
    """

    class Forever:
        returncode = None
        killed = False

        async def communicate(self):
            await asyncio.sleep(3600)

        def kill(self):
            Forever.killed = True

        async def wait(self):
            return 0

    async def never(*args, **options):
        return Forever()

    monkeypatch.setattr(replay, "TIMEOUT", 0.05)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", never)

    with pytest.raises(replay.ReplayError, match="too long"):
        await replay.frames_of(Path("/a.mp4"), most=4, seconds=4.0)

    assert Forever.killed


# -- the size is asked for, never worked out ---------------------------------


def test_the_size_is_taken_from_what_ffmpeg_said_it_made():
    said = b"[Parsed_showinfo_1 @ 0x1] n: 0 pts: 0 ... s:640x360 fmt:bgr24\n"

    assert replay._said_size(said) == (640, 360)


def test_a_clip_that_said_nothing_about_its_size_is_refused():
    """Never inferred from the byte count, and this is why.

    That arithmetic has more than one answer -- five pictures of one
    height are also one picture of five times it -- and the wrong answer
    is not an error. It is a picture of nothing, which the engine then
    studies in earnest and reports a verdict on.
    """
    with pytest.raises(replay.ReplayError, match="did not say what size"):
        replay._said_size(b"some other complaint entirely")


@pytest.mark.parametrize(
    "said",
    [
        b"s:320x180 ",  # not the width that was asked for
        b"s:640x0 ",
        b"s:640x99999 ",
    ],
)
def test_a_size_that_is_not_what_was_asked_for_is_refused(said):
    with pytest.raises(replay.ReplayError, match="pictures are"):
        replay._said_size(said)


# -- one frame, at full size, from the moment a name was read off it ---------


def test_the_still_is_asked_for_at_the_moment_the_name_came_from():
    """The seek is before the input, and one frame comes back.

    ``-ss`` in front of ``-i`` seeks by keyframe before decoding, which
    is what makes a still out of a half-hour recording cost no more than
    a still out of a four-second one.
    """
    argv = replay.still_command(Path("/clips/arrival.mp4"), 12.5)

    assert argv[:1] == ("ffmpeg",)
    assert "-ss" in argv and argv.index("-ss") < argv.index("-i")
    assert argv[argv.index("-ss") + 1] == "12.500"
    assert argv[argv.index("-frames:v") + 1] == "1"
    # No scale filter at all: the point of this frame is the pixels the
    # engine's own copy threw away.
    assert "-vf" not in argv
    assert "mjpeg" in argv


@pytest.mark.parametrize("when", [-0.5, float("nan"), float("inf"), 1e9, "soon"])
def test_a_moment_that_is_not_a_moment_is_refused(when):
    with pytest.raises(replay.ReplayError, match="not a moment"):
        replay.still_command(Path("/clips/arrival.mp4"), when)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_a_real_still_comes_back_as_a_picture(tmp_path):
    clip = tmp_path / "made-here.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10:duration=4",
            "-pix_fmt", "yuv420p", str(clip),
        ],
        check=True,
    )

    data = await replay.still_at(clip, 2.0)

    # A JPEG, at the clip's own size and not the tap's narrow copy.
    assert data[:2] == b"\xff\xd8"
    from PIL import Image

    assert Image.open(io.BytesIO(data)).size == (640, 360)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not here")
async def test_a_still_from_a_file_that_is_not_video_says_why(tmp_path):
    not_a_clip = tmp_path / "notes.mp4"
    not_a_clip.write_text("this is not a recording")

    with pytest.raises(replay.ReplayError, match="could not be read"):
        await replay.still_at(not_a_clip, 1.0)


async def test_a_still_larger_than_the_cap_is_refused(monkeypatch):
    """A bound on what comes back, not a guess about what should.

    Whatever ffmpeg is pointed at, what it hands back is read into memory
    in one piece, so the size of that piece is this side's business.
    """

    async def huge(*argv, **kwargs):
        class Big:
            returncode = 0

            async def communicate(self):
                return b"\xff\xd8" + b"0" * (replay.BIGGEST_STILL + 1), b""

            def kill(self):
                pass

            async def wait(self):
                return 0

        return Big()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", huge)

    with pytest.raises(replay.ReplayError, match="too large"):
        await replay.still_at(Path("/clips/arrival.mp4"), 1.0)


async def test_a_still_that_is_not_a_picture_is_refused(monkeypatch):
    async def rubbish(*argv, **kwargs):
        class Odd:
            returncode = 0

            async def communicate(self):
                return b"not a jpeg at all", b""

            def kill(self):
                pass

            async def wait(self):
                return 0

        return Odd()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", rubbish)

    with pytest.raises(replay.ReplayError, match="no picture"):
        await replay.still_at(Path("/clips/arrival.mp4"), 1.0)
