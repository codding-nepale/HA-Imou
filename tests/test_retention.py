"""Retention: what recording may keep on the disk, and what goes first."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from custom_components.imou_vd1_local.retention import (
    async_sweep,
    clips,
    doomed,
)

NOW = datetime(2026, 12, 20, 12, 0, 0)
GB = 1024**3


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
    name = make(tmp_path, datetime(2026, 12, 20, 12, 4, 11), size=123)
    (tmp_path / "2026-12-20" / "notes.txt").write_text("ignore me")
    (tmp_path / "stray.mp4").write_bytes(b"x")
    (tmp_path / "2026-12-20" / "bad-name.mp4").write_bytes(b"x")

    [clip] = clips(tmp_path)

    assert clip.name == name == "2026-12-20/12-04-11.mp4"
    assert clip.path == tmp_path / name
    assert clip.when == datetime(2026, 12, 20, 12, 4, 11)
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
    fresh = make(tmp_path, datetime.now() - timedelta(hours=1))
    kept = make(tmp_path, NOW - timedelta(days=40))

    removed = await async_sweep(hass, tmp_path, {kept}, 14, 5)

    assert removed == 1
    assert not (tmp_path / old).exists()
    assert not (tmp_path / old).parent.exists()
    assert (tmp_path / kept).exists()
    assert (tmp_path / fresh).exists()


async def test_sweep_leaves_a_day_directory_that_still_holds_a_clip(hass, tmp_path):
    day = datetime.now() - timedelta(hours=1)
    stay = make(tmp_path, day.replace(microsecond=0))
    other = make(tmp_path, day.replace(microsecond=0) - timedelta(seconds=5))

    assert await async_sweep(hass, tmp_path, set(), 14, 5) == 0
    assert (tmp_path / stay).exists() and (tmp_path / other).exists()
