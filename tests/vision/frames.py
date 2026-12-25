"""The corridor frames the vision tests measure, and what each set of them reads.

Five frames from the owner's own door viewer were the evidence here, and they
found three defects that seven hundred made-up tests had passed -- an
inverted reading of the light, a correction that crushed the shadows while
two numbers of three improved, and a grain of zero on the camera's own
snapshots. They were also pictures of the inside of the building he lives in,
on a public repository, so they are gone from it.

What is committed in their place is five stand-ins at ``fixtures/scenes``,
painted by ``tools/make_scenes.py``, which says in its own docstring how they
were made and what they could not be made to carry. They are the default.

**The owner's own frames are still the better evidence and the tests still
prefer them.** Point ``VD1_CORRIDOR_FRAMES`` at a directory holding them and
every test that reads a corridor frame reads those instead::

    VD1_CORRIDOR_FRAMES=/path/to/the/real/frames pytest

Both have to pass, so no number taken off a frame may be written into a test.
A frame's mean, its veil, its grain and what the correction does to it are
properties of *that frame*: they are kept here, one record per set, and the
tests read them from ``MEASURED``. Which record applies is decided by the
frames themselves -- a set the generator wrote carries a ``made-here.json``
beside it and anything else is taken to be the owner's own -- so pointing the
variable at a third camera's frames fails loudly rather than quietly
asserting another camera's numbers about them.

Every number in both records was measured by running the measure over the
frames, never chosen: ``tools/make_scenes.py --check`` prints the stand-ins'
against the owner's.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# The stand-ins, which are what a fresh clone has.
STAND_INS = Path(__file__).parent / "fixtures" / "scenes"
CORRIDOR = Path(os.environ.get("VD1_CORRIDOR_FRAMES") or STAND_INS)
# The owner's own, when they are on this machine and he has said where.
OWN_FRAMES = "VD1_CORRIDOR_FRAMES"

# The three kept whole, as the camera's own pixels, and the two kept as the
# JPEG the device sent -- the smoothing that JPEG did is half of what several
# of these tests are about, so they are never re-encoded or stored lossless.
STILLS = ("dark-walls-blown-end", "veiled-with-figure", "heavy-veil")
SNAPSHOTS = ("lit-by-the-timed-light", "night-blue-light")
NAMES = STILLS + SNAPSHOTS
SUFFIX = {name: ".png" for name in STILLS} | {
    name: ".jpg" for name in SNAPSHOTS
}

MADE_HERE = (CORRIDOR / "made-here.json").is_file()


def path(name: str) -> Path:
    """Where one frame is, with its own suffix."""
    return CORRIDOR / f"{name}{SUFFIX[name]}"


def present() -> bool:
    """Whether the whole set is here. A fresh clone has the stand-ins."""
    return all(path(name).is_file() for name in NAMES)


_loaded: dict[str, np.ndarray] = {}


def load(name: str) -> np.ndarray:
    """One frame, in the channel order the rest of vision uses: blue first.

    Kept once: the two snapshots are 2880 by 1620 and the files that read
    them would otherwise hold fourteen megabytes of the same pixels each.
    """
    if name not in _loaded:
        from PIL import Image

        rgb = np.asarray(Image.open(path(name)).convert("RGB"))
        frame = np.ascontiguousarray(rgb[:, :, ::-1])
        frame.flags.writeable = False
        _loaded[name] = frame
    return _loaded[name]


# ---------------------------------------------------------------------------
# What each set measures
# ---------------------------------------------------------------------------
#
# ``mean``, ``black``, ``blown``, ``grey_blown`` and ``contrast`` are the
# brightness, the darkest hundredth, the share of channel values and of grey
# values stopped at the top of the scale, and the standard deviation.
# ``own_colour``, ``chroma``, ``grain``, ``flat`` and ``floor`` are what
# ``conditions`` and ``exposure`` read off the frame.
#
# The rest are what the layers under test do to it, and they are here for the
# same reason: they are facts about this frame and not about any frame.
# ``contrast_after`` and ``black_after`` are the contrast and the black point
# once the veil is off; ``shadows`` is the tenth percentile before,
# ``shadows_after`` with the curve that puts the mid-tones back and
# ``shadows_straight`` with the straight line that crushed them -- the three
# numbers that found the second defect. ``dark_third`` and its two
# companions are the darkest third of the picture as the camera sent it,
# after the veil came off, and after the local lift.

OWNERS_OWN = {
    "dark-walls-blown-end": dict(
        mean=99.92, black=29.67, blown=0.07828, grey_blown=0.05933,
        contrast=64.89, own_colour=0.075, chroma=0.0519, grain=0.49,
        flat=0.214, floor=(30.0, 23.0, 29.0),
        contrast_after=69.96, black_after=5.67,
        shadows=41.67, shadows_after=26.67, shadows_straight=16.0,
        dark_third=47.56, dark_third_stretched=34.34, dark_third_lifted=38.89,
    ),
    "veiled-with-figure": dict(
        mean=154.25, black=77.67, blown=0.1328, grey_blown=0.12955,
        contrast=55.96, own_colour=0.1319, chroma=0.0775, grain=0.49,
        flat=0.144, floor=(67.0, 73.0, 79.0),
        contrast_after=66.38, black_after=24.67,
        shadows=95.67, shadows_after=69.33, shadows_straight=32.0,
        dark_third=101.05, dark_third_stretched=76.99, dark_third_lifted=88.87,
    ),
    "heavy-veil": dict(
        mean=190.1, black=112.67, blown=0.19898, grey_blown=0.14983,
        contrast=42.65, own_colour=0.0472, chroma=0.1284, grain=0.74,
        flat=0.115, floor=(89.0, 109.0, 125.0),
        contrast_after=54.91, black_after=42.0,
        shadows=136.67, shadows_after=110.67, shadows_straight=51.33,
        dark_third=144.22, dark_third_stretched=120.4, dark_third_lifted=133.16,
    ),
    "lit-by-the-timed-light": dict(
        mean=100.92, black=13.67, blown=0.02888, grey_blown=0.03476,
        contrast=63.84, own_colour=0.0733, chroma=0.0311, grain=0.0,
        flat=0.845, floor=(3.0, 7.0, 10.0),
    ),
    "night-blue-light": dict(
        mean=24.5, black=10.33, blown=0.00696, grey_blown=0.001,
        contrast=25.36, own_colour=0.0692, chroma=0.111, grain=0.0,
        flat=0.956, floor=(13.0, 2.0, 9.0),
    ),
}

THE_STAND_INS = {
    "dark-walls-blown-end": dict(
        mean=99.45, black=31.0, blown=0.0521, grey_blown=0.04853,
        contrast=62.05, own_colour=0.1028, chroma=0.0571, grain=0.49,
        flat=0.128, floor=(32.0, 22.0, 31.0),
        contrast_after=68.13, black_after=7.0,
        shadows=41.67, shadows_after=25.33, shadows_straight=15.0,
        dark_third=46.38, dark_third_stretched=31.93, dark_third_lifted=36.04,
    ),
    "veiled-with-figure": dict(
        mean=155.59, black=77.0, blown=0.12442, grey_blown=0.08375,
        contrast=54.56, own_colour=0.1289, chroma=0.0929, grain=0.49,
        flat=0.123, floor=(62.0, 75.0, 80.0),
        contrast_after=64.97, black_after=25.0,
        shadows=95.0, shadows_after=68.33, shadows_straight=32.0,
        dark_third=101.3, dark_third_stretched=77.6, dark_third_lifted=88.1,
    ),
    "heavy-veil": dict(
        mean=190.17, black=113.0, blown=0.17341, grey_blown=0.08128,
        contrast=41.84, own_colour=0.0543, chroma=0.1341, grain=0.74,
        flat=0.095, floor=(80.0, 107.0, 131.0),
        contrast_after=52.99, black_after=51.33,
        shadows=138.67, shadows_after=115.33, shadows_straight=57.0,
        dark_third=144.74, dark_third_stretched=123.35, dark_third_lifted=133.63,
    ),
    "lit-by-the-timed-light": dict(
        mean=106.33, black=16.0, blown=0.0575, grey_blown=0.05395,
        contrast=67.54, own_colour=0.0809, chroma=0.0346, grain=0.0,
        flat=0.549, floor=(11.0, 11.0, 11.0),
    ),
    "night-blue-light": dict(
        mean=27.66, black=5.33, blown=0.00273, grey_blown=0.00033,
        contrast=26.76, own_colour=0.0604, chroma=0.1019, grain=0.0,
        flat=0.908, floor=(7.0, 0.0, 4.0),
    ),
}

MEASURED = THE_STAND_INS if MADE_HERE else OWNERS_OWN

# ---------------------------------------------------------------------------
# And what the bench as a whole comes to
# ---------------------------------------------------------------------------
#
# Three readings that belong to the set of frames rather than to one of them,
# and that are limits of the layers under test rather than bars anybody
# chose. ``drift_holds`` is the most a cast may drift across the frame and
# still be divided out -- past ``drift_breaks`` an infrared frame would read
# as daylight, which is the dangerous way round and is pinned here rather
# than left to be found later. ``wall_contrast_gain`` and
# ``wall_detail_gain`` are what the correction buys on a strip of veiled wall
# with no blown doorway in it. ``base_settles_at`` is the coarsest base the
# local lift's answer has stopped moving by, in pixels of the longest side:
# the module ships 200, and the point of sweeping from here up is that the
# constant is not a knob.

OWNERS_BENCH = dict(
    drift_holds=0.095,
    drift_breaks=0.1,
    wall_contrast_gain=1.724,
    wall_detail_gain=1.896,
    base_settles_at=100,
)

THE_STAND_INS_BENCH = dict(
    drift_holds=0.105,
    drift_breaks=0.11,
    wall_contrast_gain=1.363,
    wall_detail_gain=1.318,
    base_settles_at=150,
)

BENCH = THE_STAND_INS_BENCH if MADE_HERE else OWNERS_BENCH
