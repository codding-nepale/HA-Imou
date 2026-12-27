"""What the engine saw, drawn where it saw it: the owner's debug picture.

A box round each face. Where there is one, the word of the verdict, its score,
how old the pictures it was judged from are, and the name where somebody was
recognised. Where there are several, nothing says which was judged, so none
is given a word or a name: the boxes are plain and only the age is written.

**The picture and the engine do not share a coordinate system.** The tap hands
the engine frames 640 wide, the still is up to 2880, and a face's box is in the
pixels of the frame it was found in. So ``scale`` is said by the caller and
never read off the two sizes: a box in the wrong place looks like a detection
and not like a bug.

It draws on a copy and keeps none. numpy only, so the letters are here: a
five by seven alphabet, capitals only, accents dropped. Importing this brings
in numpy, so whoever does should wait until the feature is wanted.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..vision.verdict import LIVE, SPOOF, UNDETERMINED, Verdict

if TYPE_CHECKING:
    from ..vision.detect import Face

# Blue first, as the whole of ``vision`` counts.
COLOURS = {
    LIVE: (0, 220, 0),
    SPOOF: (0, 0, 255),
    UNDETERMINED: (0, 180, 255),
}
_PLATE = (20, 20, 20)
# The name, and whatever is said of no face in particular.
_NAME = (255, 255, 255)
_LONGEST_NAME = 24

# Seven rows of five dots a letter, the left dot the highest bit.
_FONT = {
    character: tuple(int(row, 32) for row in rows)
    for character, rows in {
        " ": "0000000", "A": "EHHVHHH", "B": "UHHUHHU", "C": "EHGGGHE",
        "D": "SIHHHIS", "E": "VGGUGGV", "F": "VGGUGGG", "G": "EHGNHHF",
        "H": "HHHVHHH", "I": "E44444E", "J": "72222IC", "K": "HIKOKIH",
        "L": "GGGGGGV", "M": "HRLLHHH", "N": "HHPLJHH", "O": "EHHHHHE",
        "P": "UHHUGGG", "Q": "EHHHLID", "R": "UHHUKIH", "S": "FGGE11U",
        "T": "V444444", "U": "HHHHHHE", "V": "HHHHHA4", "W": "HHHLLLA",
        "X": "HHA4AHH", "Y": "HHHA444", "Z": "V1248GV", "0": "EHJLPHE",
        "1": "4C4444E", "2": "EH1248V", "3": "V24214E", "4": "26AIV22",
        "5": "VGU11HE", "6": "68GUHHE", "7": "V124888", "8": "EHHEHHE",
        "9": "EHHF12C", ".": "00000CC", "-": "000V000", "'": "4480000",
        "?": "EH12404", "_": "000000V",
    }.items()
}


def draw(
    picture: np.ndarray,
    faces: Sequence[Face],
    verdict: Verdict,
    name: str | None,
    scale: float,
    *,
    age: float | None = None,
) -> np.ndarray:
    """A copy of ``picture`` with each face boxed and the verdict written.

    ``picture`` is ``(height, width, 3)`` ``uint8``, blue first. ``faces`` are
    in the pixels of the frames the engine was given, and ``scale`` is how
    many pixels of ``picture`` one of those is. ``age`` is how many seconds
    ago the frames were taken.

    A verdict is about one face. For it and the name to be written, pass the
    face that was judged and no other.
    """
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"the scale must be a positive number, not {scale!r}")
    drawn = picture.copy()
    if not faces:
        return drawn
    height, width = drawn.shape[:2]
    line = max(2, width // 480)
    judged = len(faces) == 1
    colour = COLOURS[verdict.name] if judged else _NAME
    since = "" if age is None else f"-{round(max(0.0, age))}S"
    boxes = []
    for face in faces:
        x, y, wide, tall = (round(one * scale) for one in face.box)
        boxes.append((x, y, x + wide, y + tall))
        _fill(drawn, x, y, x + wide, y + line, colour)
        _fill(drawn, x, y + tall - line, x + wide, y + tall, colour)
        _fill(drawn, x, y, x + line, y + tall, colour)
        _fill(drawn, x + wide - line, y, x + wide, y + tall, colour)

    if not judged:
        if since:
            _label(drawn, [(since, _NAME)], 0, 0)
        return drawn
    left, top, right, bottom = boxes[0]
    if right <= 0 or bottom <= 0 or left >= width or top >= height:
        return drawn  # no face to be seen, so nothing to write beside it
    said = f"{verdict.name} {verdict.score:.2f} {since}".rstrip()
    lines = [(_plain(said), colour)]
    if name:
        lines.append((_plain(name)[:_LONGEST_NAME], _NAME))
    _label(drawn, lines, left, top)
    return drawn


def draw_each(
    picture: np.ndarray,
    marked: Sequence[tuple[Face, Sequence[tuple[str, tuple[int, int, int]]]]],
    scale: float,
) -> np.ndarray:
    """A copy of ``picture`` with **every** face boxed and labelled.

    ``draw`` beside this writes a name only where exactly one face was
    found, because a verdict is about one face and a verdict written over
    a landing with three people on it would be a verdict about which of
    them? That rule belongs to the verdict. It does not belong to a debug
    view, whose whole job is to show what the engine saw -- and at this
    door the ordinary case is two or three people, which was the one case
    the page said nothing about at all.

    Each face comes with its own lines and their colours, so one may be
    green and named while the next is red and unnamed. A face with no
    lines is boxed in white and left alone.
    """
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"the scale must be a positive number, not {scale!r}")
    drawn = picture.copy()
    if not marked:
        return drawn
    height, width = drawn.shape[:2]
    line = max(2, width // 480)
    for face, lines in marked:
        colour = lines[0][1] if lines else _NAME
        x, y, wide, tall = (round(one * scale) for one in face.box)
        _fill(drawn, x, y, x + wide, y + line, colour)
        _fill(drawn, x, y + tall - line, x + wide, y + tall, colour)
        _fill(drawn, x, y, x + line, y + tall, colour)
        _fill(drawn, x + wide - line, y, x + wide, y + tall, colour)
        if not lines:
            continue
        if x + wide <= 0 or y + tall <= 0 or x >= width or y >= height:
            continue  # no box to be seen, so nothing to write beside it
        _label(
            drawn,
            [(_plain(text)[:_LONGEST_NAME], shade) for text, shade in lines],
            x,
            y,
        )
    return drawn


def _label(
    drawn: np.ndarray,
    lines: list[tuple[str, tuple[int, int, int]]],
    left: int,
    top: int,
) -> None:
    """``lines`` on a dark plate, over the box, and always inside the picture."""
    height, width = drawn.shape[:2]
    dot = max(2, width // 400)
    # A character is five dots and one of space; a line, seven and two.
    wide = max(len(text) for text, _ in lines) * 6 * dot + dot
    tall = len(lines) * 9 * dot + dot
    x = max(0, min(left, width - wide))
    # Above the face, or just inside the box where there is no room above.
    y = top - tall if top >= tall else max(0, min(top, height - tall))
    _fill(drawn, x, y, x + wide, y + tall, _PLATE)
    for row, (text, colour) in enumerate(lines):
        for column, character in enumerate(text):
            _write(
                drawn,
                _FONT.get(character, _FONT["?"]),
                x + dot + column * 6 * dot,
                y + 2 * dot + row * 9 * dot,
                dot,
                colour,
            )


def _write(
    drawn: np.ndarray,
    rows: tuple[int, ...],
    x: int,
    y: int,
    dot: int,
    colour: tuple[int, int, int],
) -> None:
    for down, bits in enumerate(rows):
        for along in range(5):
            if bits >> (4 - along) & 1:
                at_x, at_y = x + along * dot, y + down * dot
                _fill(drawn, at_x, at_y, at_x + dot, at_y + dot, colour)


def _fill(
    drawn: np.ndarray,
    left: int,
    top: int,
    right: int,
    bottom: int,
    colour: tuple[int, int, int],
) -> None:
    """A rectangle, cut to the picture.

    Cut here, every one: numpy reads a negative index from the far edge, and
    would paint the other side of the picture.
    """
    drawn[max(0, top) : max(0, bottom), max(0, left) : max(0, right)] = colour


def _plain(text: str) -> str:
    """``text`` in the capitals this alphabet has: an accent is left off."""
    return "".join(
        one
        for one in unicodedata.normalize("NFKD", text).upper()
        if not unicodedata.combining(one)
    )
