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

#: The tallest picture this will read back. A bound on the search below,
#: so that bytes of the wrong length cannot make it look for ever.
TALLEST = 4320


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
        "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error",
        "-i", str(path), "-an",
        "-vf", f"fps={rate:.6f},scale={FACE_TAP_WIDTH}:-2",
        "-frames:v", str(most),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    )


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
    return split(raw, width, most, seconds)


def split(
    raw: bytes, width: int, most: int, seconds: float
) -> tuple[list[np.ndarray], list[float]]:
    """Raw BGR bytes into frames, with a time for each.

    The height is worked out from how many bytes came back rather than
    assumed: ``scale=W:-2`` keeps the clip's own shape, and a peephole is
    not obliged to be sixteen by nine.
    """
    if not raw:
        raise ReplayError("the clip held no pictures")
    row = width * 3
    for height in range(1, TALLEST + 1):
        block = row * height
        if len(raw) % block == 0 and 1 <= len(raw) // block <= most:
            break
    else:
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
