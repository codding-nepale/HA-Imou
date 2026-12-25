"""Stand-ins for the five frames the owner's own door viewer used to supply.

Run it, and it writes ``tests/vision/fixtures/scenes/``::

    python tools/make_scenes.py            # write the five scenes
    python tools/make_scenes.py --check    # write them and re-measure them

The frames it replaces were photographs of the inside of the building the
owner lives in. They are not in this repository and will not be. They are
still the better evidence and the tests still prefer them: point
``VD1_CORRIDOR_FRAMES`` at a directory holding them and every test that reads
a corridor frame reads those instead.

What these have to carry
------------------------

Three defects that seven hundred made-up tests had passed were found by
measuring real frames, and all three were in merged, reviewed code. A
stand-in that does not carry what found them is decoration:

* ``conditions.py`` read the fully lit corridor as infrared -- 0.0311 against
  a bar of 0.040 -- while reading the blown and the near-black frames as
  daylight. White walls carry little colour and a warm veil carries a lot, so
  the ordering came out inverted. These scenes are therefore painted out of
  **things that differ from one another**: two wall paints, a red door, a
  green meter box, brass, a tiled floor, a figure in a coat. Never one tint
  laid over a gradient. A tint over a gradient is a *cast*, which
  ``own_colour`` divides out by design, and two tests in this repository were
  written that way and passed for the wrong reason until somebody noticed.
* ``exposure.py`` crushed the shadows: on ``veiled-with-figure`` the tenth
  percentile fell from 95.7 to 32.0 while the contrast rose, so two numbers
  of three improved and the picture got worse. These carry the arithmetic
  that found it -- a **coloured veil over a scene with a blown doorway in
  it**: light added, the range squashed, the top of the scale already spent.
* Both layers read **zero grain** on the camera's own JPEG snapshots, because
  the encoder takes pixel-to-pixel noise away outright. So the two snapshots
  here go through a **real JPEG encode** and the three stills do not.

What was matched
----------------

The table the constants in ``_STILLS`` and ``_SNAPSHOTS`` were fitted
against, measured on the owner's own frames::

    frame                   mean    p1   >=254    std  own_colour  grain
    dark-walls-blown-end    99.9  29.7   7.83%   64.9      0.0750   0.49
    veiled-with-figure     154.2  77.7  13.28%   56.0      0.1319   0.49
    heavy-veil             190.1 112.7  19.90%   42.7      0.0472   0.74
    lit-by-the-timed-light 100.9  13.7   2.89%   63.8      0.0733   0.00
    night-blue-light        24.5  10.3   0.70%   25.4      0.0692   0.00

and alongside those the per-channel veil ``exposure.look`` reads off them
(blue first, in counts), and ``flat``, the share of the picture carrying no
difference at all between neighbours, which is what says whether the grain
could be read at all::

    frame                        floor            flat
    dark-walls-blown-end    30, 23, 29           0.214
    veiled-with-figure      68, 74, 79           0.144
    heavy-veil              89, 109, 125         0.115
    lit-by-the-timed-light   3,  7, 10           0.845
    night-blue-light        13,  2,  9           0.956

``--check`` prints what these scenes really reach against that table, and
writes it into ``made-here.json`` beside them. Where a stand-in misses, the
tests assert the stand-in's own number and not the owner's: the measured
numbers live in ``tests/vision/frames.py``, one record per set of frames.

What these do not carry, and what it costs
------------------------------------------

* *The owner's optics.* The real frames come through a door viewer's fisheye;
  this is a plain one-point perspective. No test reads the distortion, but a
  reader should not take these for pictures of a peephole.
* *A real face.* ``veiled-with-figure`` has a figure in it -- a shape, a
  coat, a face-coloured oval -- and nothing a face detector would find. No
  test here asks it to; the detector's own fixtures are elsewhere. The figure
  is there because its coat is what carries that frame's colour.
* *This camera's own still encoder.* Its quantisation tables are a property
  of the device rather than of the owner's corridor, and
  ``tests/vision/test_screen.py`` reads them out of whatever snapshot it is
  given. Read out of these they are Pillow's at ``SNAPSHOT_QUALITY``, which
  is of the same harshness -- it takes a plate of two counts of grain down to
  a quarter of a count, as the camera's own does -- but it is not the same
  table.
* *The sensor's row pattern.* The real night frame carries a ripple every two
  and a third pixels, which is what ``screen.py``'s reading in counts was
  added to catch, and which made ninety-one crops of a dark corridor read as
  a panel at 0.65 with nothing in front of the lens. This night frame is
  smooth instead, and its crops are refused for carrying too little in the
  band -- the same verdict from the same guard, on a frame that would not
  have needed it. Read that test as proving the guard fires, not as proving
  it was necessary; what proved that is on the owner's machine.
* *The clock in the corner.* It is drawn here -- seven-segment figures on a
  black band -- rather than burnt in by the camera. It reads as a grid, at
  0.83 against the real frame's 0.73, which is the stated limit it exists
  to keep asserted, but the strokes are a stand-in's.
* *The three stills are not crops of the snapshot.* The owner's were; these
  are painted at the size his crops were, with the same corridor and a tile
  pitch chosen for that size.
* *Three readings miss by enough to say out loud.* The settled snapshot is
  55% flat where his is 85%, so it is refused for the same reason by a
  narrower margin; it keeps 5.8% of its channel values at the top of the
  scale where his keeps 2.9%; and the night frame's darkest hundredth sits
  at 5 counts where his sits at 10. Each is recorded as what it is in
  ``tests/vision/frames.py`` and asserted there, not rounded towards his.

The constants below were fitted by measuring and adjusting, not derived.
Change the painting and they want fitting again -- ``--check`` says by how
much.
"""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENES = HERE.parent / "tests" / "vision" / "fixtures" / "scenes"

# The size the three stills are kept at, which is the size of the crops the
# owner's own frames were, and the size the camera really sends.
STILL = (512, 523)
SENT = (1620, 2880)

# The quality the two snapshots are encoded at. Chosen so that what survives
# a re-encode through the tables Pillow writes matches what survived the
# camera's own: an ordinary beat of seven per cent comes through, a faint one
# of two and a half per cent does not, and a plate of grain is flattened.
SNAPSHOT_QUALITY = 72


# ---------------------------------------------------------------------------
# The corridor
# ---------------------------------------------------------------------------

# Where the far doorway sits in the picture, and how big it is, as shares of
# the frame. Everything else follows from it: the four surfaces are the
# trapezoids between this rectangle's corners and the picture's.
VX, VY = 0.47, 0.40
HALF_X, HALF_Y = 0.115, 0.145

END, LEFT, RIGHT, FLOOR, CEILING = 0, 1, 2, 3, 4

# How wide a floor tile is across the corridor, against how long it is along
# it. One, near enough: square tiles.
ACROSS = 0.383

# The glazed panel in the door at the end, as shares of the far rectangle.
GLASS_WIDE, GLASS_TOP, GLASS_LOW = 0.66, 0.92, 0.18

# Paints, blue first, as reflectances. The whole point of this list is that
# no two of them are the same colour: a scene whose colour is one cast over
# all of it is what ``own_colour`` is built to call colourless.
PAINT = {
    "left wall": (0.40, 0.47, 0.56),
    "right wall": (0.52, 0.53, 0.47),
    "ceiling": (0.74, 0.75, 0.74),
    "far door": (0.30, 0.34, 0.40),
    "glass": (0.82, 0.84, 0.86),
    "door": (0.13, 0.17, 0.44),
    "door frame": (0.70, 0.74, 0.78),
    "meter box": (0.22, 0.44, 0.21),
    "brass": (0.16, 0.50, 0.72),
    "notice": (0.78, 0.80, 0.80),
    "skirting": (0.26, 0.27, 0.30),
    "tile": (0.38, 0.41, 0.46),
    "other tile": (0.50, 0.50, 0.48),
    "grout": (0.28, 0.30, 0.32),
    "mat": (0.20, 0.33, 0.24),
    "coat": (0.12, 0.16, 0.60),
    "trousers": (0.40, 0.25, 0.17),
    "skin": (0.42, 0.55, 0.74),
    "hair": (0.12, 0.14, 0.18),
    "bag": (0.62, 0.46, 0.20),
}


def _blow_up(small: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """``small`` stretched to ``shape``, bilinearly, without scipy."""
    high, wide = shape
    rows, cols = small.shape
    down = (np.arange(high) + 0.5) * rows / high - 0.5
    across = (np.arange(wide) + 0.5) * cols / wide - 0.5
    top = np.clip(np.floor(down).astype(int), 0, rows - 1)
    bottom = np.clip(top + 1, 0, rows - 1)
    left = np.clip(np.floor(across).astype(int), 0, cols - 1)
    right = np.clip(left + 1, 0, cols - 1)
    fy = (down - top)[:, None]
    fx = (across - left)[None, :]
    upper = small[top][:, left] * (1 - fx) + small[top][:, right] * fx
    lower = small[bottom][:, left] * (1 - fx) + small[bottom][:, right] * fx
    return (upper * (1 - fy) + lower * fy).astype(np.float32)


def _mottle(
    rng: np.random.Generator,
    shape: tuple[int, int],
    coarsest: int,
    octaves: int = 6,
    falloff: float = 0.58,
) -> np.ndarray:
    """Multi-scale noise with no scale of its own: plaster, not sensor grain.

    Each octave is drawn coarse and stretched, so what comes out is smooth
    between pixels where a sensor's noise is not. That difference is the
    whole reason the grain of these scenes can be set by hand afterwards.
    """
    out = np.zeros(shape, np.float32)
    amplitude, total, side = 1.0, 0.0, coarsest
    for _ in range(octaves):
        rough = rng.normal(
            0.0, 1.0, (max(2, shape[0] // side), max(2, shape[1] // side))
        )
        out += amplitude * _blow_up(rough, shape)
        total += amplitude
        amplitude *= falloff
        side = max(1, side // 2)
    return out / total


@dataclass(frozen=True)
class Ground:
    """The picture's geometry: which surface each pixel is, and where on it."""

    x: np.ndarray
    y: np.ndarray
    region: np.ndarray
    depth: np.ndarray
    high: np.ndarray
    across: np.ndarray


def _ground(height: int, width: int) -> Ground:
    """One-point perspective: four trapezoids around a far rectangle.

    ``depth`` runs from 1 at the far doorway to near 0 at the picture's edge,
    which is the nearest the corridor comes. ``high`` is where a pixel sits
    on a side wall, from -1 at the ceiling to +1 at the floor, and ``across``
    the same thing over the floor and the ceiling. They are what lets a door
    be hung on a wall in perspective instead of pasted on as a rectangle.
    """
    y = (np.arange(height) + 0.5)[:, None] / height + np.zeros((1, width))
    x = (np.arange(width) + 0.5)[None, :] / width + np.zeros((height, 1))
    u = (x - VX) / HALF_X
    v = (y - VY) / HALF_Y
    far = np.maximum(np.abs(u), np.abs(v))
    sideways = np.abs(u) >= np.abs(v)

    region = np.full((height, width), END, np.int8)
    region = np.where((far > 1) & sideways & (u < 0), LEFT, region)
    region = np.where((far > 1) & sideways & (u >= 0), RIGHT, region)
    region = np.where((far > 1) & ~sideways & (v > 0), FLOOR, region)
    region = np.where((far > 1) & ~sideways & (v <= 0), CEILING, region)

    held = np.maximum(far, 1e-6)
    return Ground(
        x=x,
        y=y,
        region=region,
        depth=np.clip(1.0 / held, 0.0, 1.0),
        high=np.clip(v / np.maximum(np.abs(u), 1e-6), -1.0, 1.0),
        across=np.clip(u / np.maximum(np.abs(v), 1e-6), -1.0, 1.0),
    )


def _surfaces(
    ground: Ground, tile_pitch: float
) -> tuple[np.ndarray, np.ndarray]:
    """What each pixel is made of, as a reflectance, blue first, and where
    the surface is rough.

    The left wall is left plain on purpose: ``test_conditions`` takes a crop
    of it as its example of a scene with no colour of its own, and
    ``test_screen`` reads it as a wall with nothing regular in it. Everything
    with a colour is hung on the right wall, laid on the floor, or standing
    in the corridor.

    The second array is which pixels are bare plaster. Only those carry the
    fine texture, because only those have any: a painted door, a glazed
    panel, a tiled floor and a ceiling are smooth, and the frame has to be
    mostly smooth or the camera's own snapshot could not read zero grain
    while a crop of its wall still carries detail in the band. That is both
    of the real measurements at once and they only fit together if the
    roughness is in the plaster and nowhere else.
    """
    height, width = ground.region.shape
    colour = np.zeros((height, width, 3), np.float32)
    # Bare plaster, and only the near half of it: past that the lens does not
    # resolve the texture any more than it resolves the tiles, and a frame
    # whose every surface carried texture could not read zero grain.
    rough = (ground.region == LEFT) * np.clip(
        (ROUGH_REACH - ground.depth) / 0.10, 0.0, 1.0
    )

    def lay(where: np.ndarray, name: str) -> None:
        colour[where] = np.asarray(PAINT[name], np.float32)

    lay(ground.region == END, "far door")
    lay(ground.region == LEFT, "left wall")
    lay(ground.region == RIGHT, "right wall")
    lay(ground.region == CEILING, "ceiling")
    lay(ground.region == FLOOR, "tile")

    # The corridor ends in a door with a glazed panel in it, and the panel is
    # what is blown. It matters that it is a part of the far end and not the
    # whole of it: how much of it stops at the top of the scale is then the
    # exposure's answer, and the settled snapshot loses 2.9% of its channel
    # values there where the frame taken mid-catch-up loses 19.9%.
    glass = (
        (ground.region == END)
        & (np.abs((ground.x - VX) / HALF_X) < GLASS_WIDE)
        & ((ground.y - VY) / HALF_Y > -GLASS_TOP)
        & ((ground.y - VY) / HALF_Y < GLASS_LOW)
    )
    colour[glass] = np.asarray(PAINT["glass"], np.float32)

    # -- the floor, laid in tiles -------------------------------------------
    # The pitch follows the perspective but gently, so that a crop of it is a
    # grating and not a chirp: ``test_screen`` reads a face-sized crop of this
    # floor and asks it to peak somewhere, which a pitch running away from
    # itself across the crop would not.
    rows = ground.y[:, 0]
    pitch = tile_pitch * (0.78 + 0.52 * np.clip((rows - VY) / (1.0 - VY), 0, 2))
    down = np.cumsum(1.0 / np.maximum(pitch, 1.0))[:, None] + np.zeros((1, width))
    # Across the corridor the lines really do converge on the doorway, since
    # that costs nothing: a crop of them is a grating whichever way it is
    # read only because both directions are near enough regular in it.
    sideways = (
        ground.across * ground.depth * (width / max(tile_pitch, 1.0)) * ACROSS
    )
    grout = (
        np.minimum(np.abs((down % 1.0) - 0.5), np.abs((sideways % 1.0) - 0.5))
        < 0.10
    )
    checker = ((np.floor(down) + np.floor(sideways)) % 2) == 0
    tiles = np.where(
        checker[:, :, None],
        np.asarray(PAINT["tile"], np.float32),
        np.asarray(PAINT["other tile"], np.float32),
    )
    tiles = np.where(
        grout[:, :, None], np.asarray(PAINT["grout"], np.float32), tiles
    )
    # The pattern fades out with distance, because at the far end of the
    # corridor the tiles are finer than the lens resolves and the doorway's
    # own glare is washing over them anyway. Without it the floor just under
    # the horizon aliases into a grid, and ``test_screen`` reads a crop there
    # and asks a wall to carry none.
    seen = np.clip((TILES_REACH - ground.depth) / 0.13, 0.0, 1.0)[:, :, None]
    tiles = tiles * seen + np.asarray(PAINT["tile"], np.float32) * (1 - seen)
    colour = np.where((ground.region == FLOOR)[:, :, None], tiles, colour)

    # -- what is hung on the right wall, in the wall's own coordinates -------
    def on_wall(
        side: int, near: float, far: float, top: float, bottom: float, name: str
    ) -> None:
        where = (
            (ground.region == side)
            & (ground.depth >= near)
            & (ground.depth < far)
            & (ground.high >= top)
            & (ground.high < bottom)
        )
        colour[where] = np.asarray(PAINT[name], np.float32)
        rough[where] = 0.0

    on_wall(RIGHT, 0.30, 0.64, -0.78, 1.00, "door frame")
    on_wall(RIGHT, 0.325, 0.615, -0.70, 1.00, "door")
    on_wall(RIGHT, 0.40, 0.50, 0.02, 0.14, "brass")
    on_wall(RIGHT, 0.355, 0.455, -0.50, -0.34, "notice")
    on_wall(RIGHT, 0.70, 0.86, -0.62, -0.10, "meter box")
    # Skirting where either wall meets the floor.
    on_wall(RIGHT, 0.0, 1.0, 0.93, 1.00, "skirting")
    on_wall(LEFT, 0.0, 1.0, 0.93, 1.00, "skirting")

    # -- and on the floor ----------------------------------------------------
    mat = (
        (ground.region == FLOOR)
        & (ground.depth < 0.33)
        & (np.abs(ground.across + 0.25) < 0.45)
    )
    colour[mat] = np.asarray(PAINT["mat"], np.float32)
    return colour, rough


def _figure(
    ground: Ground, colour: np.ndarray, rough: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Somebody standing in the corridor, which is where that frame's colour is.

    Not a face: nothing here would survive a detector, and nothing asks it
    to. What it is for is the coat, which is the only strongly coloured thing
    in the picture big enough to move the tenth of the frame ``own_colour``
    reads.
    """
    x, y = ground.x, ground.y
    colour, rough = colour.copy(), rough.copy()
    middle, half = 0.645, 0.090
    body = (np.abs(x - middle) < half) & (y > 0.430) & (y < 0.96)
    colour[body] = np.asarray(PAINT["coat"], np.float32)
    legs = (np.abs(x - middle) < half * 0.72) & (y >= 0.77) & (y < 0.96)
    colour[legs] = np.asarray(PAINT["trousers"], np.float32)
    head = (((x - middle) / 0.050) ** 2 + ((y - 0.368) / 0.078) ** 2) < 1.0
    colour[head] = np.asarray(PAINT["skin"], np.float32)
    colour[head & (y < 0.347)] = np.asarray(PAINT["hair"], np.float32)
    bag = (np.abs(x - (middle + half + 0.044)) < 0.044) & (y > 0.56) & (y < 0.73)
    colour[bag] = np.asarray(PAINT["bag"], np.float32)
    rough[body | head | bag] = 0.0
    return colour, rough


def _timed_light(ground: Ground, floor_light: float, reach: float,
                 power: float, halo: float, blaze: float) -> np.ndarray:
    """The corridor's own light: brightest at the far doorway, falling away.

    The doorway is the thing this whole layer exists for -- it is already at
    the top of the scale when the frame arrives and no correction brings it
    back -- so it is painted as light rather than as paint, and the spill
    around it is what gives the walls near it their mid-tones.
    """
    lit = floor_light + reach * ground.depth ** power
    lit = lit * (
        1.0
        - 0.30
        * (((ground.x - 0.5) * 2) ** 2 + ((ground.y - 0.5) * 2) ** 2)
        / 2.0
    )
    # A peephole's own vignette, which is heavy: it is what puts the near
    # corners of the owner's frames within a few counts of black, and a floor
    # of three counts out of 255 cannot be reached without it.
    away = np.sqrt(
        ((ground.x - 0.5) * 2) ** 2 + ((ground.y - 0.5) * 2) ** 2
    ) / np.sqrt(2.0)
    lit = lit * np.clip(1.0 - VIGNETTE * away ** 2.4, 0.03, 1.0)
    # What comes through the glazed panel, and what spills off it on to the
    # walls either side. The panel is a ramp rather than a flat blaze, so
    # that an exposure can clip part of it and not all of it.
    pane = np.clip(
        0.35 + 1.45 * (0.5 - (ground.y - VY) / (2.2 * HALF_Y)), 0.0, 2.0
    )
    inside = (
        (np.abs((ground.x - VX) / HALF_X) < GLASS_WIDE)
        & ((ground.y - VY) / HALF_Y > -GLASS_TOP)
        & ((ground.y - VY) / HALF_Y < GLASS_LOW)
    )
    gap = np.sqrt(
        np.maximum(np.abs((ground.x - VX) / HALF_X) - GLASS_WIDE, 0.0) ** 2
        + np.maximum(
            np.abs((ground.y - VY) / HALF_Y + 0.37) - 0.55, 0.0
        ) ** 2
    )
    spill = np.exp(-(gap / halo) ** 1.2)
    return lit + blaze * pane * np.where(inside, 1.0, spill)


def _night_light(ground: Ground, lamp: float, ambient: float) -> np.ndarray:
    """The corridor with its timed light off and one keypad burning blue.

    Blue first, so this one returns three channels. One lamp is the only
    light there is, so every surface is lit by its colour -- and that is a
    *cast*, which ``own_colour`` divides out by design. What is left after it
    does is the corridor's own paints, which is why this frame reads as
    daylight at 0.069 of colour of its own while its average colour reads
    0.111, the two numbers the wrong way round that the first defect was.
    """
    x, y = ground.x, ground.y
    away = np.sqrt(((x - KEYPAD_AT[0]) / 0.21) ** 2
                   + ((y - KEYPAD_AT[1]) / 0.26) ** 2)
    glow = np.exp(-(away ** 1.5))
    corner = np.sqrt(
        ((x - 0.5) * 2) ** 2 + ((y - 0.5) * 2) ** 2
    ) / np.sqrt(2.0)
    base = ambient * (0.35 + 0.65 * ground.depth ** 1.6)
    lit = (base + lamp * glow) * np.clip(
        1.0 - VIGNETTE * corner ** 2.4, 0.0, 1.0
    )
    return np.stack([lit, lit * KEYPAD_GREEN, lit * KEYPAD_RED], axis=2)


def _keypad(ground: Ground) -> np.ndarray:
    """The lit face of the keypad itself, in counts, added rather than reflected.

    A lamp's own face is not a surface being lit and must not be multiplied
    by a reflectance. It is here because it is what stops the blue channel at
    the top of the scale while the other two stay far below it, and that is
    what makes this frame refuse a stretch on what it would gain: there is no
    room left at the top to stretch into. The owner's own night frame refuses
    for the same reason and reads the same ceilings.
    """
    away = np.sqrt(
        ((ground.x - KEYPAD_AT[0]) / HARD_X) ** 2
        + ((ground.y - KEYPAD_AT[1]) / HARD_Y) ** 2
    )
    face = HARD_W * np.exp(-(away ** 2.4))
    return np.stack([face, face * KEYPAD_GREEN, face * KEYPAD_RED], axis=2)


def _denoise(frame: np.ndarray, radius: int) -> np.ndarray:
    """``frame`` through a camera's own noise reduction: a box blur, twice.

    What it is standing in for is why the owner's night frame reads zero
    grain and 95.6% flat -- the camera smooths a dark picture before its
    encoder ever sees it, and the noise a stretch would magnify has gone
    somewhere a three-by-three mask cannot find it.
    """
    if radius < 1:
        return frame
    out = frame.astype(np.float32)
    for _ in range(2):
        for axis in (0, 1):
            padded = np.pad(
                out, [(radius, radius) if a == axis else (0, 0)
                      for a in range(out.ndim)], mode="edge",
            )
            summed = np.cumsum(padded, axis=axis)
            summed = np.concatenate(
                [np.zeros_like(np.take(summed, [0], axis=axis)), summed],
                axis=axis,
            )
            width = 2 * radius + 1
            upper = np.take(summed, np.arange(width, summed.shape[axis]), axis=axis)
            lower = np.take(summed, np.arange(0, summed.shape[axis] - width), axis=axis)
            out = (upper - lower) / width
    return out


def _stamp(frame: np.ndarray, rows: int) -> np.ndarray:
    """The date the camera burns into its own corner, white on black.

    It is here because it is the one place in either of the owner's full-size
    frames that reads as a grid -- 0.73, on a night frame with nothing in
    front of the lens -- and a stand-in that quietly lost it would leave that
    stated limit untested. Drawn, not photographed: seven-segment figures on
    a black band, which is what this camera paints.
    """
    height, width = frame.shape[:2]
    if height < rows * 2:
        return frame
    frame = frame.copy()
    high = rows
    wide = int(round(width * STAMP_WIDE))
    left = int(round(width * STAMP_LEFT))
    top = int(round(height * STAMP_TOP))
    frame[top:top + high, left:left + wide] = 6.0

    digits = "2026-12-25 18:04:37"
    cell = wide / len(digits)
    stroke = max(1.0, cell * STAMP_STROKE)
    glyph = {
        "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
        "5": "afgcd", "6": "afgcde", "7": "abc", "8": "abcdefg", "9": "afgbcd",
        "-": "g", ":": "", " ": "",
    }
    for index, mark in enumerate(digits):
        x0 = left + index * cell + cell * 0.18
        x1 = left + (index + 1) * cell - cell * 0.18
        y0 = top + high * 0.18
        y1 = top + high * 0.82
        ym = (y0 + y1) / 2
        bars = {
            "a": (x0, x1, y0, y0 + stroke),
            "b": (x1 - stroke, x1, y0, ym),
            "c": (x1 - stroke, x1, ym, y1),
            "d": (x0, x1, y1 - stroke, y1),
            "e": (x0, x0 + stroke, ym, y1),
            "f": (x0, x0 + stroke, y0, ym),
            "g": (x0, x1, ym - stroke / 2, ym + stroke / 2),
        }
        if mark == ":":
            for at in (0.36, 0.64):
                cy = y0 + (y1 - y0) * at
                frame[int(cy):int(cy + stroke * 1.4),
                      int(x0 + cell * 0.22):int(x0 + cell * 0.22 + stroke * 1.4)] = 248.0
            continue
        for part in glyph.get(mark, ""):
            bx0, bx1, by0, by1 = bars[part]
            frame[int(by0):int(by1) + 1, int(bx0):int(bx1) + 1] = 248.0
    return frame


# ---------------------------------------------------------------------------
# The sensor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Look:
    """How one moment of the corridor was exposed, and what veil it carried.

    ``gain`` and ``tone`` are the camera's own exposure, the second a power
    on the scale. ``veil`` is the light the glass adds, per channel and blue
    first, which is what ``exposure.py`` exists to take back off; ``keep`` is
    how much of the scale is left for the picture once that light is in it.
    ``paint`` scales every colour away from grey, which is the one knob that
    moves ``own_colour`` without moving the brightness. ``grain`` is the
    sensor's noise in counts, and it is nought on anything that goes out
    through a JPEG, because the encoder takes it away.
    """

    gain: float
    tone: float
    keep: float
    veil: tuple[float, float, float]
    paint: float
    grain: float


def _expose(scene: np.ndarray, look: Look, seed: int) -> np.ndarray:
    """A painted corridor as a sensor behind a veiled glass would send it."""
    value = np.maximum(scene, 0.0) * look.gain
    value = 255.0 * np.power(value / 255.0, look.tone)
    grey = value.mean(axis=2, keepdims=True)
    value = grey + look.paint * (value - grey)
    value = value * look.keep + np.asarray(look.veil, np.float32)
    if look.grain:
        value = value + np.random.default_rng(seed).normal(
            0.0, look.grain, value.shape
        )
    return np.clip(value, 0, 255).astype(np.uint8)


def _jpeg(frame: np.ndarray, quality: int) -> bytes:
    from PIL import Image

    held = io.BytesIO()
    Image.fromarray(frame[:, :, ::-1]).save(
        held, "JPEG", quality=quality, subsampling="4:2:0", optimize=True
    )
    return held.getvalue()


# ---------------------------------------------------------------------------
# The five frames
# ---------------------------------------------------------------------------

# How the corridor's own light falls, fitted against the brightness
# distribution of the owner's three stills: how dark the near end is, how
# much the far end adds, how fast it climbs, how far the doorway spills, and
# how hard the doorway burns.
LIGHT = dict(floor_light=0.050, reach=1.7975, power=0.7951, halo=0.8451,
             blaze=0.100)

# How hard the peephole's own optics darken the corners of the picture. It is
# a door viewer: the corners really are within a few counts of black, and
# without that the darkest hundredth of the settled snapshot cannot be got
# down to the 13.7 counts the owner's own reads.
VIGNETTE = 0.9311

# How much the paint varies over a surface, as a share of its own level: one
# figure for the brightness and one for the colour. The second is why a crop
# of nothing but painted wall measures 0.02 of colour of its own rather than
# nothing -- real paint is not one number, and a wall that were one number
# would make the hardest case this measure has disappear.
TEXTURE = 0.090
MOTTLE = 0.082
# How fine the texture is, as a share of the frame. The band ``screen.py``
# reads is a ripple every two to seven pixels, so this has to reach down
# there -- and the JPEG the snapshots go out through is what then takes the
# finest of it away, which is why those two read no grain and still carry
# detail a face crop can be read from.
FINEST = 1 / 20

# And a second texture, at the scale ``screen.py`` reads: a ripple every
# three to seven pixels. It is here because without it a crop of a wall
# carries nothing in that band and the measure refuses it -- which would pass
# the test that asks a wall to show no screen while saying nothing at all.
# The owner's walls carry 1.7 counts there after his camera's own encoder.
FINE = 0.14
FINE_SCALE = 3
FINE_OCTAVES = 1
# How far down the corridor the plaster is still resolved.
ROUGH_REACH = 0.55
# And the floor tiles, which have to stop short of the crops ``test_screen``
# takes above the floor line -- it asks a wall to carry nothing regular, and
# a crop that caught the far floor would catch a grid.
TILES_REACH = 0.58

# How many pixels a floor tile is across, which is set per size rather than
# scaled between them: the snapshot's floor has to be the regular pattern
# ``test_screen`` reads at the pitch it reads it at, and the same pitch in a
# frame a fifth as wide would alias into noise.
FLOOR_PITCH_SENT = 8.0
FLOOR_PITCH_STILL = 14.0

# Where the camera burns its clock, as shares of the frame, and how thick a
# figure's strokes are against the width of its cell. ``test_screen`` reads a
# face-sized crop of the top right corner and asks it to read as a grid, so
# the stamp has to fall inside that crop and its strokes inside the band.
STAMP_LEFT, STAMP_WIDE, STAMP_TOP, STAMP_STROKE = 0.700, 0.165, 0.045, 0.16

# How far the camera's own noise reduction reaches, in pixels, on a picture
# this dark. It is why the night frame reads no grain at all and why ninety
# crops of it carry too little in the band to be read: the camera smoothed it
# before its JPEG smoothed it again.
NIGHT_SMOOTH = 2

# The night keypad's strength and what little light the corridor keeps when
# its timed light is off.
NIGHT_LAMP = 1.08
NIGHT_AMBIENT = 0.42
# How much green and red the keypad's blue lamp carries with it.
KEYPAD_GREEN, KEYPAD_RED = 0.30, 0.45
# The lit face of the keypad itself: small, and bright enough to stop the
# blue channel at the top of the scale while the other two stay far below
# it. That is what makes this frame refuse a stretch on what it would gain
# rather than on anything else -- there is no room left at the top to
# stretch into, and the owner's own night frame refuses for the same reason.
HARD_W, HARD_X, HARD_Y = 420.0, 0.050, 0.068
# Where on the right-hand door the keypad is, as a share of the frame.
KEYPAD_AT = (0.745, 0.455)


def _corridor(
    height: int,
    width: int,
    *,
    figure: bool = False,
    tile_pitch: float = FLOOR_PITCH_STILL,
    seed: int = 3,
) -> np.ndarray:
    """One painted corridor under its own timed light, blue first, in counts."""
    rng = np.random.default_rng(seed)
    ground = _ground(height, width)
    colour, rough = _surfaces(ground, tile_pitch)
    if figure:
        colour, rough = _figure(ground, colour, rough)
    shape = (height, width)
    coarsest = max(2, int(min(height, width) * FINEST))
    uneven = (
        1.0
        + TEXTURE * _mottle(rng, shape, coarsest)
        + rough * FINE * _mottle(rng, shape, FINE_SCALE, octaves=FINE_OCTAVES)
    )
    # Each channel mottled on its own: a surface whose three channels varied
    # together would be a grey texture under a cast, and a cast divides out.
    tint = np.stack(
        [1.0 + MOTTLE * _mottle(rng, shape, coarsest * 2) for _ in range(3)],
        axis=2,
    )
    lit = _timed_light(ground, **LIGHT)
    return (colour * tint * (lit * uneven)[:, :, None] * 255.0).astype(np.float32)


def _night(height: int, width: int, *, seed: int = 5) -> np.ndarray:
    """The same corridor with the timed light off and one keypad burning."""
    rng = np.random.default_rng(seed)
    ground = _ground(height, width)
    colour, rough = _surfaces(ground, tile_pitch=FLOOR_PITCH_SENT)
    shape = (height, width)
    coarsest = max(2, int(min(height, width) * FINEST))
    uneven = (
        1.0
        + TEXTURE * _mottle(rng, shape, coarsest)
        + rough * FINE * _mottle(rng, shape, FINE_SCALE, octaves=FINE_OCTAVES)
    )
    tint = np.stack(
        [1.0 + MOTTLE * _mottle(rng, shape, coarsest * 2) for _ in range(3)],
        axis=2,
    )
    lit = _night_light(ground, lamp=NIGHT_LAMP, ambient=NIGHT_AMBIENT)
    out = colour * tint * lit * uneven[:, :, None] * 255.0 + _keypad(ground)
    return out.astype(np.float32)


# The exposures, fitted one frame at a time against the table in the module
# docstring. ``keep`` and ``veil`` together are the veil: the first is how
# much of the scale the picture has left, the second the light the glass put
# there, which is coloured and so is read per channel.
_STILLS = {
    "dark-walls-blown-end": Look(
        gain=1.0573, tone=1.2357, keep=1.0000,
        veil=(29.93, 19.12, 28.32), paint=0.6303, grain=0.20),
    "veiled-with-figure": Look(
        gain=1.7181, tone=0.9480, keep=0.6804,
        veil=(52.21, 64.92, 70.01), paint=0.5485, grain=0.20),
    "heavy-veil": Look(
        gain=2.3329, tone=0.5724, keep=0.5993,
        veil=(45.61, 73.34, 96.84), paint=0.0500, grain=0.45),
}

_SNAPSHOTS = {
    "lit-by-the-timed-light": Look(
        gain=1.2170, tone=0.9332, keep=1.0000,
        veil=(0.0, 0.0, 0.11), paint=0.4409, grain=0.0),
    "night-blue-light": Look(
        gain=1.0000, tone=1.0000, keep=1.0000,
        veil=(5.0, 1.0, 4.0), paint=1.0000, grain=0.0),
}

NAMES = (
    "dark-walls-blown-end",
    "veiled-with-figure",
    "heavy-veil",
    "lit-by-the-timed-light",
    "night-blue-light",
)


def build(name: str) -> tuple[np.ndarray, str]:
    """One stand-in, and the suffix it is kept under."""
    if name in _STILLS:
        height, width = STILL
        scene = _corridor(
            height, width, figure=name == "veiled-with-figure",
            seed=11 if name == "veiled-with-figure" else 3,
        )
        return _expose(scene, _STILLS[name], seed=7), ".png"
    height, width = SENT
    if name == "lit-by-the-timed-light":
        scene = _corridor(height, width, tile_pitch=FLOOR_PITCH_SENT, seed=3)
    else:
        scene = _denoise(_night(height, width), NIGHT_SMOOTH)
        scene = _stamp(scene, rows=int(round(height * 0.052)))
    return _expose(scene, _SNAPSHOTS[name], seed=9), ".jpg"


# ---------------------------------------------------------------------------
# Writing them out, and saying what they came to
# ---------------------------------------------------------------------------

# What the owner's own frames measured, which is what these were fitted
# against. Kept here so that ``--check`` can say how far each one missed.
OWNERS_OWN = {
    "dark-walls-blown-end": dict(
        mean=99.92, black=29.67, blown=0.07828, contrast=64.89,
        own_colour=0.0750, grain=0.49, flat=0.214,
        floor=(30.0, 23.0, 29.0)),
    "veiled-with-figure": dict(
        mean=154.25, black=77.67, blown=0.13280, contrast=55.96,
        own_colour=0.1319, grain=0.49, flat=0.144,
        floor=(68.0, 74.0, 79.0)),
    "heavy-veil": dict(
        mean=190.10, black=112.67, blown=0.19898, contrast=42.65,
        own_colour=0.0472, grain=0.74, flat=0.115,
        floor=(89.0, 109.0, 125.0)),
    "lit-by-the-timed-light": dict(
        mean=100.92, black=13.67, blown=0.02888, contrast=63.84,
        own_colour=0.0733, grain=0.00, flat=0.845,
        floor=(3.0, 7.0, 10.0)),
    "night-blue-light": dict(
        mean=24.50, black=10.33, blown=0.00696, contrast=25.36,
        own_colour=0.0692, grain=0.00, flat=0.956,
        floor=(13.0, 2.0, 9.0)),
}


def measured(frame: np.ndarray) -> dict:
    """The same readings the table in this docstring was written from."""
    import sys

    sys.path.insert(0, str(HERE.parent))
    from custom_components.imou_vd1_local.vision.conditions import (  # noqa: E402
        chroma,
        own_colour,
    )
    from custom_components.imou_vd1_local.vision.exposure import look  # noqa: E402

    grey = frame.astype(np.float64).mean(axis=2)
    reading = look(frame)
    return dict(
        shape=list(frame.shape),
        mean=round(float(grey.mean()), 3),
        black=round(float(np.percentile(grey, 1)), 3),
        blown=round(float((frame >= 254).mean()), 5),
        contrast=round(float(grey.std()), 3),
        own_colour=round(float(own_colour(frame)), 5),
        chroma=round(float(chroma(frame)), 5),
        grain=round(float(reading.grain), 4),
        flat=round(float(reading.flat), 4),
        floor=[round(level, 1) for level in reading.floor],
        ceiling=[round(level, 1) for level in reading.ceiling],
        light=reading.light,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true",
        help="re-measure what was written and print it against the owner's",
    )
    parser.add_argument("--into", type=Path, default=SCENES)
    args = parser.parse_args(argv)

    from PIL import Image

    args.into.mkdir(parents=True, exist_ok=True)
    record: dict[str, dict] = {}
    for name in NAMES:
        frame, suffix = build(name)
        path = args.into / f"{name}{suffix}"
        if suffix == ".jpg":
            path.write_bytes(_jpeg(frame, SNAPSHOT_QUALITY))
            frame = np.ascontiguousarray(
                np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1]
            )
        else:
            Image.fromarray(frame[:, :, ::-1]).save(path, optimize=True)
        record[name] = measured(frame)
        print(f"wrote {path.name} ({path.stat().st_size / 1024:.0f} kB)")

    (args.into / "made-here.json").write_text(
        json.dumps(
            {
                "made by": "tools/make_scenes.py",
                "why": (
                    "Stand-ins for frames of the owner's own corridor, which "
                    "are not in this repository. Point VD1_CORRIDOR_FRAMES at "
                    "the real ones to use those instead."
                ),
                "light": LIGHT,
                "texture": TEXTURE,
                "mottle": MOTTLE,
                "quality": SNAPSHOT_QUALITY,
                "measured": record,
            },
            indent=1,
        )
        + "\n"
    )

    if args.check:
        print()
        for name in NAMES:
            got, want = record[name], OWNERS_OWN[name]
            print(name)
            for key in ("mean", "black", "blown", "contrast", "own_colour",
                        "grain", "flat"):
                here, there = got[key], want[key]
                print(f"  {key:11s} {here:>9.4f}   owner {there:>9.4f}"
                      f"   off by {here - there:+.4f}")
            print(f"  {'floor':11s} {got['floor']}   owner {list(want['floor'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
