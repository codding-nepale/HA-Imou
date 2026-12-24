"""The people this household knows by face, and the photographs behind them.

**Where the faces live.** Under Home Assistant's own configuration
directory, at ``<config>/imou_vd1_local/faces/<person id>/``, one JPEG and
one thumbnail per photograph, and the identity vectors beside the names in
``.storage``. Not under ``media``: anything there is browsable and servable
to every user of this instance, and a face is not a holiday snap. **Nothing
here is sent anywhere.** No upload, no cloud, no third party -- the pixels
arrive from the owner's own browser, are measured, and stay on this machine
until the owner deletes them.

**Why the picture is kept and not only the vector.** Two reasons, both
practical. A vector belongs to one version of one model: when the model
changes, every vector is worthless, and keeping the photographs means the
household can be enrolled again automatically instead of being asked for new
ones. And nobody can be asked to confirm deleting a face they cannot see.

**A name is never a path.** The directory and both files are named from an
id generated here; the name the user typed is for display and for nothing
else. This is a public integration and somebody will type ``../``.

**Deleting deletes.** Removing a photograph unlinks the file and drops the
vector. Removing a person takes the whole directory -- including a file left
behind by a write that was interrupted, which would otherwise be somebody's
face on the disk under a person who no longer exists.
"""

from __future__ import annotations

import asyncio
import copy
import io
import logging
import os
import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import DOMAIN

_LOGGER = logging.getLogger(__name__)

PEOPLE_STORE_KEY = f"{DOMAIN}_people"
PEOPLE_STORE_VERSION = 1
FACES_SUBDIR = "faces"

# A display name, and nothing is sized by it but a line on a page.
MAX_NAME = 64
# Bounds, so that a loop or a bored administrator cannot fill the disk. A
# household is people, not a crowd; twenty photographs of one person is
# already far more than the handful the design asks for.
MAX_PEOPLE = 50
MAX_PHOTOS = 20
# What is kept, and what the page is shown.
PHOTO_QUALITY = 92
THUMB_SIDE = 192
THUMB_QUALITY = 80
# Ours and nobody else's: the owner of Home Assistant, not every user of the
# machine it runs on.
_DIR_MODE = 0o700
_FILE_MODE = 0o600

_ID = re.compile("[0-9a-f]{32}")
# What a character may not be in a name: control, format (which is where
# right-to-left overrides live), surrogate, private use, unassigned.
_FORBIDDEN = {"Cc", "Cf", "Cs", "Co", "Cn"}


def is_id(value: Any) -> bool:
    """Whether ``value`` is one of the ids this module generates."""
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def new_id() -> str:
    return uuid4().hex


def clean_name(name: Any) -> str:
    """The name as it will be shown, or ``ValueError`` saying what is wrong.

    Only what cannot be displayed is refused. A name is somebody's name: it
    may carry any script, any apostrophe and any accent, and it is never
    joined to a path, put into a shell or written as markup.
    """
    if not isinstance(name, str):
        raise ValueError("name_blank")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("name_blank")
    if len(cleaned) > MAX_NAME:
        raise ValueError("name_too_long")
    if any(unicodedata.category(letter) in _FORBIDDEN for letter in cleaned):
        raise ValueError("name_unprintable")
    return cleaned


class PeopleStore:
    """Who is enrolled, their photographs and their vectors.

    Global to the instance, not per peephole: a household has people, and
    the signal says which camera saw them.
    """

    def __init__(self, hass: HomeAssistant) -> None:
        self._hass = hass
        # `private` is what keeps the file at 0600 instead of 0644: this one
        # holds the identity vectors of everybody in the household, and a
        # settings file's permissions are not the right ones for it.
        # `atomic_writes` because it is the only record of who may be
        # recognised -- a half-written one after a power cut loses the
        # household, not a setting.
        self._store: Store[dict[str, Any]] = Store(
            hass,
            PEOPLE_STORE_VERSION,
            PEOPLE_STORE_KEY,
            private=True,
            atomic_writes=True,
        )
        self._people: dict[str, dict[str, Any]] = {}
        # Every change to who is enrolled is taken one at a time. Each of
        # them reads the dict, awaits the disk, then writes the dict back,
        # and anything at all can happen across that await: the commonest
        # pair is a photograph being written while the person it belongs to
        # is being deleted, which leaves a face on the disk **after** the
        # household was told it was gone. Serialising them is the whole
        # answer, and the cost is that two enrolments queue -- which they
        # would anyway, since they share one set of models.
        self._writing = asyncio.Lock()

    # -- reading ---------------------------------------------------------------

    async def async_load(self) -> None:
        data = await self._store.async_load()
        people = data.get("people") if isinstance(data, Mapping) else None
        # Whether we know who is enrolled -- which is **not** the same as
        # knowing that nobody is. A file that is missing, truncated by a
        # power cut, left behind by a failed migration or restored a version
        # behind all read as "no people", and the sweep below would answer
        # that by deleting every photograph of every enrolled person. So the
        # reading of the record is kept apart from its contents, and nothing
        # is erased on the strength of a record that was never understood.
        known = isinstance(people, Mapping)
        kept: dict[str, dict[str, Any]] = {}
        # Ids that were in the record and could not be used. Their folders
        # are left alone too: dropping an entry we cannot parse is not the
        # same as being told that person is gone.
        unparsed: set[str] = set()
        if known:
            for person_id, person in people.items():
                # An id that is not one cannot have come from here, and would
                # be joined to a path later: it is dropped rather than carried.
                if not is_id(person_id):
                    continue
                if isinstance(person, dict) and isinstance(person.get("photos"), list):
                    kept[person_id] = person
                else:
                    unparsed.add(person_id)
        self._people = kept

        if not known:
            # Said out loud rather than swallowed: on an installation that has
            # faces on the disk this is the difference between "nobody is
            # enrolled yet" and "the list of who is enrolled did not survive".
            # Only how many, never whose.
            standing = await self._hass.async_add_executor_job(self._count_folders)
            if standing:
                _LOGGER.error(
                    "the record of who is enrolled could not be read, and %s "
                    "folder(s) of photographs are on the disk: they have been "
                    "left untouched rather than swept, and nothing will be "
                    "recognised until the record is restored",
                    standing,
                )
            return

        if data is not None:
            # Written again on purpose, and not redundant: a file written
            # before `private` was asked for keeps the permissions it was
            # created with, because the mode is settled at creation and
            # never revisited. One save after loading is what tightens an
            # installation that ran an earlier build. It also persists the
            # dropping above, so a bad id is gone rather than dropped afresh
            # at every start.
            await self._save()
        await self._hass.async_add_executor_job(self._sweep, frozenset(unparsed))

    def root(self) -> Path:
        return Path(self._hass.config.path(DOMAIN, FACES_SUBDIR))

    def directory(self, person_id: str) -> Path:
        """Where one person's photographs live. Raises on anything but an id."""
        if not is_id(person_id):
            raise ValueError("not_an_id")
        return self.root() / person_id

    def people(self) -> list[dict[str, Any]]:
        """Everybody, in the order a page should show them, without vectors.

        A vector is biometric data and the browser has no use for one, so it
        does not leave this module.
        """
        ordered = sorted(
            self._people.values(),
            key=lambda person: (person["name"].casefold(), person["id"]),
        )
        return [_public(person) for person in ordered]

    def person(self, person_id: Any) -> dict[str, Any] | None:
        if not is_id(person_id):
            return None
        person = self._people.get(person_id)
        return None if person is None else _public(person)

    def vectors(self, person_id: Any) -> list[np.ndarray]:
        """What is stored of this person's identity, for the gate to compare."""
        if not is_id(person_id):
            return []
        person = self._people.get(person_id)
        if person is None:
            return []
        return [
            np.asarray(photo["embedding"], dtype=np.float32)
            for photo in person["photos"]
            if photo.get("embedding")
        ]

    def thumbnails(self, person_id: Any) -> dict[str, bytes]:
        """The small picture of each photograph, read from the disk.

        Synchronous and on the disk: hand it to an executor. A thumbnail
        that is not there -- or is a link to somewhere else, which nothing
        here writes -- is simply absent rather than an error on the page.
        """
        if not is_id(person_id):
            return {}
        person = self._people.get(person_id)
        if person is None:
            return {}
        folder = self.root() / person_id
        found: dict[str, bytes] = {}
        for photo in person["photos"]:
            path = folder / _thumb_name(photo["id"])
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                found[photo["id"]] = path.read_bytes()
            except OSError:
                continue
        return found

    # -- writing ---------------------------------------------------------------

    async def async_add_person(self, name: str) -> dict[str, Any]:
        cleaned = clean_name(name)
        async with self._writing:
            if len(self._people) >= MAX_PEOPLE:
                raise ValueError("too_many_people")
            person = {
                "id": new_id(),
                "name": cleaned,
                "added": dt_util.utcnow().isoformat(),
                "photos": [],
            }
            self._people[person["id"]] = person
            await self._save()
            return _public(person)

    async def async_remove_person(self, person_id: Any) -> bool:
        """Take the person, their photographs and their vectors. Everything.

        The folder goes last and under the lock, so a photograph whose write
        was in flight cannot land in it afterwards: the write holds the same
        lock, and by the time it gets it the person is gone and it refuses.
        """
        if not is_id(person_id):
            return False
        async with self._writing:
            if self._people.pop(person_id, None) is None:
                return False
            await self._save()
            await self._hass.async_add_executor_job(
                _erase_folder, self.root() / person_id
            )
            return True

    async def async_add_photo(
        self,
        person_id: Any,
        image: np.ndarray,
        measured: dict[str, Any],
        embedding: np.ndarray,
    ) -> dict[str, Any]:
        """Keep one photograph of ``person_id``: the picture and the vector.

        Held under the lock from the check to the save, because the check
        and the save sit either side of a write to the disk. Without it, a
        photograph can be written for somebody who was deleted while it was
        being written, and stay on the disk after the household was told
        every trace of them was gone.
        """
        if not is_id(person_id):
            raise ValueError("not_an_id")
        async with self._writing:
            person = self._people.get(person_id)
            if person is None:
                raise KeyError(person_id)
            if len(person["photos"]) >= MAX_PHOTOS:
                raise ValueError("too_many_photos")
            photo_id = new_id()
            await self._hass.async_add_executor_job(
                _write_photo, self.root() / person_id, photo_id, image
            )
            photo = {
                "id": photo_id,
                "added": dt_util.utcnow().isoformat(),
                "measured": copy.deepcopy(measured),
                "embedding": [float(each) for each in np.asarray(embedding).ravel()],
            }
            person["photos"].append(photo)
            try:
                await self._save()
            except Exception:
                # The file is written and the record is not: take the file back
                # rather than leave a face nothing points at.
                person["photos"].remove(photo)
                await self._hass.async_add_executor_job(
                    _erase_photo, self.root() / person_id, photo_id
                )
                raise
            return _public_photo(photo)

    async def async_remove_photo(self, person_id: Any, photo_id: Any) -> bool:
        if not is_id(person_id) or not is_id(photo_id):
            return False
        async with self._writing:
            person = self._people.get(person_id)
            if person is None:
                return False
            kept = [photo for photo in person["photos"] if photo["id"] != photo_id]
            if len(kept) == len(person["photos"]):
                return False
            person["photos"] = kept
            await self._save()
            await self._hass.async_add_executor_job(
                _erase_photo, self.root() / person_id, photo_id
            )
            return True

    async def _save(self) -> None:
        await self._store.async_save({"people": self._people})

    # -- the disk --------------------------------------------------------------

    def _count_folders(self) -> int:
        """How many folders of photographs are standing, and nothing else.

        Used only to say how much is at stake when the record could not be
        read. A count, never a name and never an id.
        """
        try:
            return sum(1 for path in self.root().iterdir() if is_id(path.name))
        except OSError:
            return 0

    def _sweep(self, unparsed: frozenset[str] = frozenset()) -> None:
        """Take any folder named for somebody who is no longer enrolled.

        The other half of an interrupted removal: the record went and the
        pictures stayed. Only folders wearing one of our own ids are touched;
        whatever else is down there belongs to somebody else.

        **Only ever called with a record that was read and understood.** This
        cannot itself tell "nobody is enrolled" from "I could not find out
        who is enrolled", and answering the second by deleting everybody's
        photographs is the worse of the two mistakes by a long way --
        irreversibly so, since the pictures are the only thing a new model
        could be re-enrolled from. ``async_load`` makes that distinction and
        does not call this unless it came out on the right side of it.
        ``unparsed`` carries the ids that were in the record and could not be
        used: their folders are not ours to take either.
        """
        root = self.root()
        try:
            found = list(root.iterdir())
        except OSError:
            return
        for path in found:
            if not is_id(path.name):
                continue
            if path.name in self._people or path.name in unparsed:
                continue
            if path.is_symlink() or not path.is_dir():
                continue
            _erase_folder(path)


def _public(person: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": person["id"],
        "name": person["name"],
        "added": person.get("added"),
        "photos": [_public_photo(photo) for photo in person["photos"]],
    }


def _public_photo(photo: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": photo["id"],
        "added": photo.get("added"),
        "measured": copy.deepcopy(photo.get("measured") or {}),
    }


def _thumb_name(photo_id: str) -> str:
    return f"{photo_id}-small.jpg"


def _write_photo(folder: Path, photo_id: str, image: np.ndarray) -> None:
    """The photograph and its thumbnail, as JPEG, readable by nobody else.

    Re-encoded from the pixels rather than copied: whatever else the file
    that arrived carried -- a second format behind the first, where the
    picture was taken, on what -- does not reach the disk.
    """
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    for part in (folder, folder.parent):
        try:
            part.chmod(_DIR_MODE)
        except OSError:
            pass
    picture = Image.fromarray(np.ascontiguousarray(image[..., ::-1]))
    full = folder / f"{photo_id}.jpg"
    small = folder / _thumb_name(photo_id)
    try:
        _write(full, _encode(picture, None, PHOTO_QUALITY))
        _write(small, _encode(picture, THUMB_SIDE, THUMB_QUALITY))
    except Exception:
        _erase_photo(folder, photo_id)
        raise


def _encode(picture: Any, side: int | None, quality: int) -> bytes:
    from PIL import Image

    if side is not None and max(picture.size) > side:
        fit = side / max(picture.size)
        picture = picture.resize(
            (max(1, round(picture.width * fit)), max(1, round(picture.height * fit))),
            Image.LANCZOS,
        )
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def _write(path: Path, data: bytes) -> None:
    """One face, written so that it is never readable by anybody else.

    Both halves are needed and neither is redundant. ``os.open`` settles the
    mode as the file is **created**, so a face is never on the disk
    world-readable for even the instant between writing it and tightening
    it; but a mode given to ``os.open`` is ignored when the file already
    exists, which it does whenever an earlier write was interrupted, so the
    ``chmod`` is what tightens that one. Delete either and there is a window
    or a stale file where somebody's face can be read by every account on
    the machine.
    """
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, _FILE_MODE)
    try:
        # Once this returns, the file object owns the descriptor and closing
        # it twice would close whatever has been given the number since.
        opened = os.fdopen(handle, "wb")
    except BaseException:
        os.close(handle)
        raise
    with opened:
        opened.write(data)
    try:
        path.chmod(_FILE_MODE)
    except OSError:
        pass


def _erase_photo(folder: Path, photo_id: str) -> None:
    for name in (f"{photo_id}.jpg", _thumb_name(photo_id)):
        path = folder / name
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _erase_folder(folder: Path) -> None:
    """Everything in it, and then it.

    Every plain file goes, not only the ones that were written down: a photo
    whose record never landed is still somebody's face. Links are unlinked,
    never followed -- nothing here writes one, and following one would delete
    whatever it points at.

    That holds for the folder handed in as much as for what is found inside
    it. ``_sweep`` checks the entries it walks before it calls this, but
    removing a person calls it on a path built from an id, and a link
    wearing that name would otherwise be walked into and its target
    emptied -- which is the one thing the rest of this docstring promises
    does not happen.
    """
    if folder.is_symlink():
        try:
            folder.unlink()
        except OSError:
            pass
        return
    try:
        found = list(folder.iterdir())
    except OSError:
        return
    for path in found:
        try:
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                _erase_folder(path)
        except OSError:
            pass
    try:
        folder.rmdir()
    except OSError:
        pass
