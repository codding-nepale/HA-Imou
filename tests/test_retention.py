"""Retention: what recording may keep on the disk, and what goes first."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from homeassistant.util import dt as dt_util

from custom_components.imou_vd1_local.recorder import MAX_CLIP_SECONDS
from custom_components.imou_vd1_local.retention import (
    ORPHAN_AFTER,
    TEMPORARY_SUFFIX,
    Clip,
    async_sweep,
    clips,
    doomed,
    orphans,
)

NOW = datetime(2026, 12, 20, 12, 0, 0, tzinfo=dt_util.UTC)
GB = 1024**3


@pytest.fixture(autouse=True)
def utc_clock():
    """Pin Home Assistant's zone so the fixed NOW above is the local time."""
    previous = dt_util.DEFAULT_TIME_ZONE
    dt_util.set_default_time_zone(dt_util.UTC)
    yield
    dt_util.set_default_time_zone(previous)


def make(root: Path, when: datetime, size: int = 10) -> str:
    """A clip of the declared size, costing no disk space.

    The size bound is counted in gigabytes, so these fixtures claim two to
    four of them each. Writing that many real bytes fills the developer's
    disk; truncating leaves a sparse file instead, and retention only ever
    reads ``stat().st_size``, never the content.
    """
    name = f"{when:%Y-%m-%d}/{when:%H-%M-%S}.mp4"
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(size)
    return name


def names(found) -> set[str]:
    return {c.name for c in found}


def test_clips_reads_the_date_from_the_path(tmp_path):
    name = make(
        tmp_path,
        datetime(2026, 12, 20, 12, 4, 11, tzinfo=dt_util.UTC),
        size=123,
    )
    (tmp_path / "2026-12-20" / "notes.txt").write_text("ignore me")
    (tmp_path / "stray.mp4").write_bytes(b"x")
    (tmp_path / "2026-12-20" / "bad-name.mp4").write_bytes(b"x")

    [clip] = clips(tmp_path)

    assert clip.name == name == "2026-12-20/12-04-11.mp4"
    assert clip.path == tmp_path / name
    assert clip.when == datetime(
        2026, 12, 20, 12, 4, 11, tzinfo=dt_util.UTC
    )
    assert clip.size == 123


def test_clips_of_a_missing_root_is_empty(tmp_path):
    assert clips(tmp_path / "nope") == []


def test_doomed_drops_what_is_older_than_the_day_bound(tmp_path):
    old = make(tmp_path, NOW - timedelta(days=14, seconds=1))
    edge = make(tmp_path, NOW - timedelta(days=14))
    new = make(tmp_path, NOW - timedelta(days=1))

    gone = doomed(clips(tmp_path), set(), 14, 5, NOW)

    assert names(gone) == {old}
    assert edge not in names(gone) and new not in names(gone)


def test_doomed_drops_the_oldest_until_under_the_size_bound(tmp_path):
    a = make(tmp_path, NOW - timedelta(days=3), size=2 * GB)
    b = make(tmp_path, NOW - timedelta(days=2), size=2 * GB)
    c = make(tmp_path, NOW - timedelta(days=1), size=2 * GB)

    gone = doomed(clips(tmp_path), set(), 14, 5, NOW)

    # 6 GB > 5 GB: the oldest alone brings it to 4 GB.
    assert names(gone) == {a}
    assert {b, c}.isdisjoint(names(gone))


def test_doomed_size_bound_keeps_going_until_it_fits(tmp_path):
    a = make(tmp_path, NOW - timedelta(days=3), size=3 * GB)
    b = make(tmp_path, NOW - timedelta(days=2), size=3 * GB)
    c = make(tmp_path, NOW - timedelta(days=1), size=3 * GB)

    gone = doomed(clips(tmp_path), set(), 14, 5, NOW)

    assert names(gone) == {a, b}
    assert c not in names(gone)


def test_doomed_never_drops_a_kept_clip_whatever_the_bounds(tmp_path):
    ancient = make(tmp_path, NOW - timedelta(days=100), size=3 * GB)
    older = make(tmp_path, NOW - timedelta(days=3), size=3 * GB)
    newer = make(tmp_path, NOW - timedelta(days=1), size=1 * GB)

    gone = doomed(clips(tmp_path), {ancient}, 14, 5, NOW)

    # The kept one is spared by age and by size; the size bound then
    # reaches for the oldest clip that is not kept. Dropping it brings the
    # 7 GB down to 4 GB, so the newest is left alone.
    assert ancient not in names(gone)
    assert names(gone) == {older}
    assert newer not in names(gone)


def test_doomed_is_empty_when_both_bounds_are_satisfied(tmp_path):
    make(tmp_path, NOW - timedelta(days=13), size=2 * GB)
    make(tmp_path, NOW - timedelta(days=1), size=2 * GB)

    assert doomed(clips(tmp_path), set(), 14, 5, NOW) == []


def test_doomed_does_not_count_the_age_victims_twice(tmp_path):
    old = make(tmp_path, NOW - timedelta(days=20), size=4 * GB)
    keep_me = make(tmp_path, NOW - timedelta(days=2), size=4 * GB)

    gone = doomed(clips(tmp_path), set(), 14, 5, NOW)

    assert names(gone) == {old}
    assert keep_me not in names(gone)


async def test_sweep_removes_an_emptied_day_directory(hass, tmp_path):
    old = make(tmp_path, NOW - timedelta(days=30))
    fresh = make(tmp_path, dt_util.now() - timedelta(hours=1))
    kept = make(tmp_path, NOW - timedelta(days=40))

    removed = await async_sweep(hass, tmp_path, {kept}, 14, 5)

    assert removed == 1
    assert not (tmp_path / old).exists()
    assert not (tmp_path / old).parent.exists()
    assert (tmp_path / kept).exists()
    assert (tmp_path / fresh).exists()


async def test_sweep_leaves_a_day_directory_that_still_holds_a_clip(hass, tmp_path):
    old_day = NOW - timedelta(days=30)
    gone = make(tmp_path, old_day)
    stays = make(tmp_path, old_day + timedelta(seconds=5))

    # Only the first one is condemned; the second is kept, so the day
    # directory is not empty when rmdir is attempted.
    removed = await async_sweep(hass, tmp_path, {stays}, 14, 5)

    assert removed == 1
    assert not (tmp_path / gone).exists()
    assert (tmp_path / stays).exists()
    assert (tmp_path / stays).parent.is_dir()


def test_doomed_terminates_when_kept_clips_alone_exceed_the_size_bound(tmp_path):
    a = make(tmp_path, NOW - timedelta(days=3), size=4 * GB)
    b = make(tmp_path, NOW - timedelta(days=2), size=4 * GB)

    assert doomed(clips(tmp_path), {a, b}, 14, 5, NOW) == []


@pytest.fixture
def kiritimati():
    """Home Assistant configured far from the process clock (UTC+14)."""
    dt_util.set_default_time_zone(ZoneInfo("Pacific/Kiritimati"))
    return dt_util.DEFAULT_TIME_ZONE


def test_clip_dates_are_read_in_home_assistants_timezone(tmp_path, kiritimati):
    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=kiritimati)
    just_inside = make(tmp_path, now - timedelta(days=14) + timedelta(minutes=1))
    just_outside = make(tmp_path, now - timedelta(days=14) - timedelta(minutes=1))

    gone = doomed(clips(tmp_path), set(), 14, 5, now)

    # A 14 hour skew between the zones would flip both of these.
    assert names(gone) == {just_outside}
    assert just_inside not in names(gone)


async def test_sweep_uses_the_same_clock_the_clips_are_named_by(
    hass, tmp_path, kiritimati
):
    old = make(tmp_path, dt_util.now() - timedelta(days=14, minutes=1))
    recent = make(tmp_path, dt_util.now() - timedelta(days=14) + timedelta(minutes=5))

    assert await async_sweep(hass, tmp_path, set(), 14, 5) == 1
    assert not (tmp_path / old).exists()
    assert (tmp_path / recent).exists()


async def test_sweep_never_follows_a_day_symlink_out_of_the_root(hass, tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    victim = outside / "12-00-00.mp4"
    victim.write_bytes(b"precious")
    (root / "2026-01-01").symlink_to(outside, target_is_directory=True)

    assert clips(root) == []
    assert await async_sweep(hass, root, set(), 14, 5) == 0
    assert victim.read_bytes() == b"precious"


# -- les restes d'un clip jamais terminé ---------------------------------------


def half_written(root: Path, when: datetime, size: int = 10) -> Path:
    """Le fichier qu'un clip en cours d'écriture laisse derrière lui.

    The suffix is written out rather than taken from the module: a helper
    that renames itself along with the constant would let every test below
    pass while the sweep looked for something else entirely.
    """
    path = root / f"{when:%Y-%m-%d}" / f"{when:%H-%M-%S}.mp4.tmp"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(size)
    return path


def test_a_leftover_is_neither_a_clip_nor_counted(tmp_path):
    # This is the whole danger: five gigabytes that nothing lists, nothing
    # counts towards either bound, and nothing would ever delete.
    left = half_written(tmp_path, NOW - timedelta(days=2), 5 * GB)
    assert clips(tmp_path) == []
    assert left.exists()


async def test_a_leftover_older_than_any_clip_could_be_is_swept(hass, tmp_path):
    left = half_written(tmp_path, dt_util.now() - timedelta(hours=1, minutes=1))
    assert await async_sweep(hass, tmp_path, set(), 14, 5) == 1
    assert not left.exists()


async def test_the_clip_being_written_right_now_is_left_alone(hass, tmp_path):
    # Younger than the longest a clip may run, so it may still be one in
    # flight -- and deleting the file a recording is writing to is worse
    # than keeping a leftover an hour longer.
    live = half_written(tmp_path, dt_util.now() - timedelta(minutes=1))
    assert await async_sweep(hass, tmp_path, set(), 14, 5) == 0
    assert live.exists()


async def test_a_leftover_is_swept_whatever_the_bounds_say(hass, tmp_path):
    # No age and no size can reach a file that nothing counts, so the bounds
    # are not what decides it: a half-written clip is nobody's.
    left = half_written(tmp_path, dt_util.now() - timedelta(hours=2))
    assert await async_sweep(hass, tmp_path, set(), 36500, 1_000_000) == 1
    assert not left.exists()


def test_a_leftover_that_carries_no_date_is_not_touched(tmp_path):
    # Not ours to judge: the name says nothing about when it was written.
    path = tmp_path / "2026-12-20" / "whenever.mp4.tmp"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"?")
    assert orphans(tmp_path, dt_util.now()) == []


def test_the_leftover_bound_is_the_longest_a_clip_may_run():
    # Written out in retention.py rather than imported, because recorder.py
    # imports this module; the two may not drift apart.
    assert ORPHAN_AFTER.total_seconds() == MAX_CLIP_SECONDS == 3600


def test_a_leftover_is_recognised_by_the_whole_of_its_suffix():
    # Not ".tmp": the date is read back out of what is left when the suffix
    # comes off, so half a suffix leaves ".mp4" stuck to the time and every
    # leftover stops being recognised as one.
    assert TEMPORARY_SUFFIX == ".mp4.tmp"


def test_the_size_bound_is_counted_in_binary_gigabytes():
    # 1000-based gigabytes would make the limit 7% smaller and delete clips
    # the user was promised room for.
    when = NOW - timedelta(hours=1)
    found = [
        Clip("2026-12-20/11-00-00.mp4", Path("a"), when, GB),
        Clip("2026-12-20/11-30-00.mp4", Path("b"), when + timedelta(minutes=30), 1),
    ]
    assert doomed(found, set(), 14, 1, NOW) == [found[0]]
    assert doomed(found[:1], set(), 14, 1, NOW) == []
