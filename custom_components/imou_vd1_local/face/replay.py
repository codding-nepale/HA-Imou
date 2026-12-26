"""Frames out of a clip already recorded, for running the recogniser again.

The same engine, on a file instead of on the live stream. It exists so
that the whole chain -- detection, liveness, who it was -- can be tried
against a recording in which somebody known walks up, and the answer read
off without anybody standing at the door.

**What a recording costs the answer, and it is not what you would
guess.** Decoding a clip and handing the frames over is not the same as
filming a screen: the micro-motion and the parallax of a real person
survive the recording, and the moiré detector finds no screen because
there is none. What a recording really damages is the **pulse** -- H.264
chroma subsampling and quantisation flatten exactly the tiny colour
changes rPPG is read from. So a clip can come back "undetermined" where
the live run said "live", and that is a caveat to show beside the answer
rather than a reason to withhold it.

Frames are spread over the whole clip rather than taken from its start: a
visitor arrives in the middle of a recording as often as at its
beginning, and the first second of one is usually an empty corridor.

The frames come back in the shape ``Tap.take`` gives -- same width, same
order, read-only -- so that the engine reads a file and a doorstep the
same way, and a difference in the answer is a difference in the picture
rather than in the plumbing.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Sequence

import numpy as np

from ..const import FACE_TAP_WIDTH

_LOGGER = logging.getLogger(__name__)

#: How long the decode is given before it is killed. A clip is minutes at
#: most and this reads it at its own pace, so this bounds a fault rather
#: than the work.
TIMEOUT = 120.0

#: The longest span the frames are spread over. Past it they are spread
#: over this instead -- a floor under how far apart they may be, not a
#: refusal of the clip.
LONGEST = 3600.0

#: The tallest picture this will read back, as a sanity bound on what
#: ffmpeg says it produced.
TALLEST = 4320

#: The most a single full-size still may weigh. It is read into memory in
#: one piece, so the bound belongs on this side rather than in a hope
#: about what ffmpeg will produce. Eight megabytes is several times what
#: a 2880-wide JPEG of a corridor comes to.
BIGGEST_STILL = 8 << 20

#: How long one still is given. Seeking by keyframe and decoding a single
#: frame is a fraction of a second even on a long recording; this is here
#: for the decode that never ends, not for the one that is slow.
STILL_TIMEOUT = 30.0

#: How ffmpeg's ``showinfo`` states the size of a frame it passed on. The
#: size is **read from this** and never worked out from how many bytes
#: came back: that arithmetic has more than one answer -- five pictures of
#: one height are also one picture of five times it -- and the wrong
#: answer is not an error, it is a picture of nothing that the engine then
#: studies in earnest.
_SIZE = re.compile(rb"\bs:(\d+)x(\d+)\b")


class ReplayError(Exception):
    """Why a clip gave no frames, in words to show somebody."""


def command(path: Path, most: int, seconds: float) -> tuple[str, ...]:
    """ffmpeg, told to hand back ``most`` frames spread over the clip.

    An ``fps`` filter rather than a seek per frame: one pass over the
    file, which is both faster and the only thing that works on a clip
    whose duration cannot be relied upon.
    """
    rate = max(most / max(seconds, 1.0), 0.01)
    return (
        "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info",
        "-i", str(path), "-an",
        "-vf", f"fps={rate:.6f},scale={FACE_TAP_WIDTH}:-2,showinfo",
        "-frames:v", str(most),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    )


#: How ffmpeg's ``showinfo`` states when a frame it passed on was taken.
#: Read rather than worked out, because a window is whatever the file
#: holds: unlike a spread, this side did not choose the rate, and an
#: interval invented here would be an invented heartbeat.
_WHEN = re.compile(rb"\bpts_time:(-?[0-9]+(?:\.[0-9]+)?)")


def window_command(
    path: Path, start: float, seconds: float, most: int
) -> tuple[str, ...]:
    """ffmpeg, told to hand back ``seconds`` of the clip **as it is**.

    **Why a window and not a spread.** Spreading frames over a recording
    puts them further apart than the measures can read: the pulse
    refuses past an eighth of a second and the landmark measures past a
    fifth, while 48 frames over a 30 s clip are six tenths of a second
    apart. Every temporal measure then refuses by construction, and the
    tool built to show what the liveness layer makes of a face shows
    nothing of it at all.

    So: no ``fps`` filter. The clip's own frames, scaled to the width
    the engine reads at and no more, from ``start`` for ``seconds``,
    with ``most`` as the ceiling on how many come back.
    """
    if not isinstance(start, (int, float)) or isinstance(start, bool):
        raise ReplayError("that is not a moment in a clip")
    start = float(start)
    if not 0.0 <= start <= LONGEST or start != start:
        raise ReplayError("that is not a moment in a clip")
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        raise ReplayError("that is not a length of clip")
    seconds = float(seconds)
    if not 0.0 < seconds <= LONGEST or seconds != seconds:
        raise ReplayError("that is not a length of clip")
    return (
        "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info",
        "-ss", f"{start:.3f}",
        "-i", str(path), "-an",
        "-t", f"{seconds:.3f}",
        # **Without this ffmpeg invents frames.** A rawvideo output runs
        # at a constant rate, and where the file's own rate is lower --
        # this camera's clips say twenty a second and hold about ten --
        # the muxer duplicates frames to fill the gap. Measured on a real
        # clip: 150 pictures out of 87, `dup=64` in ffmpeg's own last
        # line. They are poison here twice over: a duplicate carries no
        # new time, so the pictures and the times stop lining up and the
        # read is refused outright; and were it not refused, a measure
        # reading how a face stirs between frames would be handed a face
        # that did not move because the frame did not change.
        "-fps_mode", "passthrough",
        "-vf", f"scale={FACE_TAP_WIDTH}:-2,showinfo",
        "-frames:v", str(max(1, int(most))),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    )


def said_times(complaint: bytes) -> list[float]:
    """When each frame was taken, as ffmpeg said it, in the clip's clock."""
    found = [float(one) for one in _WHEN.findall(complaint)]
    if not found:
        raise ReplayError("the clip did not say when its pictures were taken")
    return found


async def window_of(
    path: Path, start: float, seconds: float, most: int = 150
) -> tuple[list[np.ndarray], list[float]]:
    """``seconds`` of the clip from ``start``, at the clip's own rate.

    The times are the clip's own, read from what ffmpeg says it passed
    on rather than worked out from a rate this side chose -- because
    this side did not choose one.
    """
    process = await asyncio.create_subprocess_exec(
        *window_command(path, start, seconds, most),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(TIMEOUT):
            raw, complaint = await process.communicate()
    except TimeoutError as error:
        process.kill()
        await process.wait()
        raise ReplayError("the clip took too long to read") from error
    if process.returncode:
        said = complaint.decode(errors="replace").strip().splitlines()
        raise ReplayError(
            "the clip could not be read: "
            f"{said[-1][:200] if said else 'no reason given'}"
        )
    width, height = _said_size(complaint)
    # Seeking before the input shifts the output's clock to zero, so what
    # ffmpeg reports is time **within the window**. Put back where it came
    # from, because the one thing an absolute time is for is going back to
    # the file for that frame again. The intervals, which is all the
    # measures read, are the same either way.
    times = [start + one for one in said_times(complaint)]
    # Split against the ceiling that was asked for, not against how many
    # times came back: letting the count of times cap the pictures would
    # hide the one case that matters below behind a different refusal.
    frames, _invented = split(raw, (width, height), max(1, int(most)), 1.0)
    # `showinfo` sits in the filter graph and logs a frame as it passes,
    # while `-frames:v` cuts the output after it: the last one or two can
    # be announced and never arrive. Announced and missing is ordinary;
    # **arrived and undated is not**, because then a frame would be
    # measured against a time belonging to another.
    if len(times) < len(frames):
        raise ReplayError(
            f"the clip gave {len(frames)} pictures and {len(times)} times"
        )
    return frames, times[: len(frames)]


def still_command(path: Path, when: float) -> tuple[str, ...]:
    """ffmpeg, told to hand back the single frame at ``when`` as a JPEG.

    **At the clip's own size**, which is the whole point of asking for it:
    the engine reads a clip at the tap's width, where the face at this
    door measures 22 to 97 px, and a face is not kept as a sample of
    anybody below 112. The pixels to enrol from were in the file all
    along; this is the one frame of them that is worth going back for.

    ``-ss`` goes **before** ``-i``, so ffmpeg seeks by keyframe rather
    than decoding its way to the moment. The cost of a still out of a
    half-hour recording is then the same as out of a four-second one --
    and the frame can land on the keyframe before ``when`` rather than on
    ``when`` exactly, which for a face walking up a corridor is a
    fortieth of a second's difference and not a different person.
    """
    if not isinstance(when, (int, float)) or isinstance(when, bool):
        raise ReplayError("that is not a moment in a clip")
    when = float(when)
    if not 0.0 <= when <= LONGEST or when != when:
        raise ReplayError("that is not a moment in a clip")
    return (
        "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error",
        "-ss", f"{when:.3f}",
        "-i", str(path), "-an",
        "-frames:v", "1",
        "-c:v", "mjpeg", "-q:v", "2",
        "-f", "image2pipe", "pipe:1",
    )


async def still_at(path: Path, when: float) -> bytes:
    """The frame at ``when``, full size, as JPEG bytes.

    Bytes and not an array on purpose: what this is for is to be handed
    to the same gate a file uploaded from a phone goes through, and that
    gate takes bytes. One path in, one set of checks, one answer about
    whether a face is good enough to be kept as somebody's.

    Raises ``ReplayError`` for everything, including a reply that is not
    a picture: ffmpeg returning 0 and writing rubbish is a thing that
    happens with a clip cut off mid-write.
    """
    process = await asyncio.create_subprocess_exec(
        *still_command(path, when),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(STILL_TIMEOUT):
            raw, complaint = await process.communicate()
    except TimeoutError as error:
        process.kill()
        await process.wait()
        raise ReplayError("the clip took too long to read") from error
    if process.returncode:
        said = complaint.decode(errors="replace").strip().splitlines()
        raise ReplayError(
            "the clip could not be read: "
            f"{said[-1][:200] if said else 'no reason given'}"
        )
    if len(raw) > BIGGEST_STILL:
        raise ReplayError("the frame is too large to read")
    # Only that it is a JPEG at all. What it is a picture *of*, and
    # whether it may be decoded at that size, is the gate's business and
    # is asked a second time there -- this is the cheap half.
    if not raw.startswith(b"\xff\xd8"):
        raise ReplayError("the clip gave back no picture at that moment")
    return raw


async def frames_of(
    path: Path, most: int, seconds: float = 30.0, width: int = FACE_TAP_WIDTH
) -> tuple[list[np.ndarray], list[float]]:
    """``most`` frames spread over the clip at ``path``, and their times.

    The times are the clip's own, in seconds from its start, because the
    temporal measures read the interval between frames: an interval
    invented here would be an invented pulse.

    Raises ``ReplayError`` where the file cannot be read as video. That is
    not a fault of this software -- a clip half-written by a recording
    that was cut off is a real thing to find on a disk.
    """
    if most < 1:
        raise ReplayError("no frames were asked for")
    process = await asyncio.create_subprocess_exec(
        *command(path, most, min(max(seconds, 1.0), LONGEST)),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(TIMEOUT):
            raw, complaint = await process.communicate()
    except TimeoutError as error:
        process.kill()
        await process.wait()
        raise ReplayError("the clip took too long to read") from error
    if process.returncode:
        said = complaint.decode(errors="replace").strip().splitlines()
        raise ReplayError(
            f"the clip could not be read: {said[-1][:200] if said else 'no reason given'}"
        )
    return split(raw, _said_size(complaint), most, seconds)


def _said_size(complaint: bytes) -> tuple[int, int]:
    """The size ffmpeg said it passed on, or ``ReplayError``.

    Asked for rather than inferred. The width is checked too, even though
    this is the one that asked for it: a filter graph that quietly did
    something else is exactly the case this is here to catch.
    """
    found = _SIZE.search(complaint)
    if found is None:
        raise ReplayError("the clip did not say what size its pictures are")
    width, height = int(found.group(1)), int(found.group(2))
    if width != FACE_TAP_WIDTH or not 1 <= height <= TALLEST:
        raise ReplayError(f"the clip's pictures are {width}x{height}")
    return width, height


def split(
    raw: bytes, size: tuple[int, int], most: int, seconds: float
) -> tuple[list[np.ndarray], list[float]]:
    """Raw BGR bytes into frames of ``size``, with a time for each.

    ``size`` is what ffmpeg said it produced, not what these bytes could
    be read as. Bytes that do not divide into whole pictures of that size
    are a decode cut off partway, and are refused rather than rounded
    down to the part that fits.
    """
    width, height = size
    if not raw:
        raise ReplayError("the clip held no pictures")
    block = width * height * 3
    if len(raw) % block or not 1 <= len(raw) // block <= most:
        raise ReplayError("the clip's pictures are not a shape this can read")
    count = len(raw) // block
    frames = []
    for at in range(count):
        frame = np.frombuffer(
            raw, np.uint8, count=block, offset=at * block
        ).reshape(height, width, 3)
        frame.flags.writeable = False
        frames.append(frame)
    step = max(seconds, 1.0) / max(count, 1)
    return frames, [at * step for at in range(count)]


def spread(times: Sequence[float]) -> str:
    """One sentence on how far apart the frames were, for the page."""
    if len(times) < 2:
        return "one picture"
    return (
        f"{len(times)} pictures, {times[-1] - times[0]:.1f} s apart end to end"
    )
