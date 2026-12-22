"""What recording may keep on the disk, and what goes first.

Clips live at ``<root>/AAAA-MM-JJ/HH-MM-SS.mp4``. Two bounds apply and the
one that bites first wins: an age (``keep_days``) and a total size
(``keep_gigabytes``). The oldest go first, and a clip the user marked "keep"
is spared by both bounds.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from homeassistant.util import dt as dt_util

_LOGGER = logging.getLogger(__name__)

_GIGABYTE = 1024**3

# A clip being written is ``<name>.mp4.tmp``. Home Assistant stopped in the
# middle of one leaves that file behind for good: it is listed nowhere, it
# counts towards neither bound, and it can be the size of a whole clip -- on
# a disk whose filling takes Home Assistant down with it. Past the longest a
# clip may run it cannot be one in flight any more, so it is an orphan.
# ``ORPHAN_AFTER`` is ``recorder.MAX_CLIP_SECONDS``, which is not imported
# because that module imports this one; a test holds the two together.
TEMPORARY_SUFFIX = ".mp4.tmp"
ORPHAN_AFTER = timedelta(seconds=3600)


@dataclass(frozen=True)
class Clip:
    name: str  # relative to the root, e.g. "2026-12-20/12-04-11.mp4"
    path: Path
    when: datetime
    size: int


def clips(root: Path) -> list[Clip]:
    """Every clip under ``root``, dated by its path (not its mtime)."""
    found: list[Clip] = []
    if not root.is_dir():
        return found
    for day in root.iterdir():
        if day.is_symlink() or not day.is_dir():
            continue
        for path in day.iterdir():
            if path.suffix != ".mp4" or not path.is_file():
                continue
            when = _dated(day.name, path.stem)
            if when is None:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            found.append(Clip(f"{day.name}/{path.name}", path, when, size))
    found.sort(key=lambda c: c.when)
    return found


def _dated(day: str, stem: str) -> datetime | None:
    """The local time a clip's path carries, or None if it carries none.

    Clip names are written on Home Assistant's local clock, so they are read
    back on it and stay comparable with ``dt_util.now()``.
    """
    try:
        return datetime.strptime(f"{day} {stem}", "%Y-%m-%d %H-%M-%S").replace(
            tzinfo=dt_util.DEFAULT_TIME_ZONE
        )
    except ValueError:
        return None


def orphans(root: Path, now: datetime) -> list[Path]:
    """The leftovers of clips that were never finished being written."""
    found: list[Path] = []
    if not root.is_dir():
        return found
    for day in root.iterdir():
        if day.is_symlink() or not day.is_dir():
            continue
        for path in day.iterdir():
            if not path.name.endswith(TEMPORARY_SUFFIX) or not path.is_file():
                continue
            when = _dated(day.name, path.name[: -len(TEMPORARY_SUFFIX)])
            # A clip in flight owns its temporary file, and the one being
            # written right now must come through this untouched.
            if when is None or now - when < ORPHAN_AFTER:
                continue
            found.append(path)
    return found


def doomed(
    found: list[Clip],
    kept: set[str],
    keep_days: int,
    keep_gigabytes: int,
    now: datetime,
) -> list[Clip]:
    """The clips to delete, oldest first. Kept clips are never among them."""
    cutoff = now - timedelta(days=keep_days)
    ordered = sorted(found, key=lambda c: c.when)

    doomed_clips = [c for c in ordered if c.when < cutoff and c.name not in kept]
    gone = {c.name for c in doomed_clips}

    # Kept clips still occupy the disk, so they count towards the size bound.
    total = sum(c.size for c in ordered if c.name not in gone)
    limit = keep_gigabytes * _GIGABYTE
    for clip in ordered:
        if total <= limit:
            break
        if clip.name in gone or clip.name in kept:
            continue
        doomed_clips.append(clip)
        gone.add(clip.name)
        total -= clip.size

    return sorted(doomed_clips, key=lambda c: c.when)


def _sweep(root: Path, kept: set[str], keep_days: int, keep_gigabytes: int) -> int:
    now = dt_util.now()
    condemned = [c.path for c in doomed(clips(root), kept, keep_days, keep_gigabytes, now)]
    # Orphans are swept whatever the bounds say: no bound can reach a file
    # that nothing counts, and nothing keeps half a clip.
    condemned += orphans(root, now)
    removed = 0
    for path in condemned:
        try:
            path.unlink()
        except OSError as err:
            _LOGGER.warning("Could not delete %s: %s", path, err)
            continue
        removed += 1
        try:
            path.parent.rmdir()  # only succeeds once the day is empty
        except OSError:
            pass
    return removed


async def async_sweep(
    hass, root: Path, kept: set[str], keep_days: int, keep_gigabytes: int
) -> int:
    """Delete what the bounds condemn, and any orphan left half-written;
    returns how many files went."""
    return await hass.async_add_executor_job(
        _sweep, root, kept, keep_days, keep_gigabytes
    )
