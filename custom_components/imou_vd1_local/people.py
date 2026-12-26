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


#: Where the one store of this instance is kept. People belong to a
#: household rather than to a peephole: a house has people, and whichever
#: camera saw them says so separately.
PEOPLE_DATA = f"{DOMAIN}_people_store"


async def async_store(hass: HomeAssistant) -> "PeopleStore":
    """The instance's people store, loaded once.

    One place, shared by the page that enrols somebody and the run that
    compares a face against them -- two copies would be two answers to
    "who lives here", and the one asked would be whichever got there
    first.
    """
    import asyncio

    data = hass.data.setdefault(PEOPLE_DATA, {"lock": asyncio.Lock(), "store": None})
    async with data["lock"]:
        if data["store"] is None:
            store = PeopleStore(hass)
            await store.async_load()
            data["store"] = store
        return data["store"]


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
        # Entries the record carried that this cannot use. Held so that every
        # save writes them back untouched, and so the sweep goes on sparing
        # their folders at every later load and not only the one that found
        # them.
        self._unparsed: dict[str, Any] = {}
        # Whether the record was understood. False means this does not know
        # who is enrolled, which is not the same as knowing that nobody is,
        # and nothing may be written until it does -- see ``async_load``.
        self._readable = True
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
        # Entries that were in the record and could not be used, kept whole
        # rather than as a list of ids. Their folders are spared -- failing
        # to read an entry is not being told that person is gone -- and they
        # are written back by every save, so they are still here, and still
        # spared, at the next load. Dropped instead, they would be absent
        # from the next record, absent from `unparsed`, and swept: the
        # protection would last exactly one restart.
        unparsed: dict[str, Any] = {}
        if known:
            for person_id, person in people.items():
                # An id that is not one cannot have come from here, and would
                # be joined to a path later: it is dropped rather than
                # carried. It cannot name a folder the sweep would take
                # either, since the sweep only looks at ids.
                if not is_id(person_id):
                    continue
                if _usable(person_id, person):
                    kept[person_id] = person
                else:
                    unparsed[person_id] = person
        self._people = kept
        self._unparsed = unparsed

        if not known:
            # A record that was not understood. The one case that is not a
            # fault is a genuinely new installation: no record at all and
            # nothing on the disk to lose. Anything else -- a record that is
            # there and unreadable, or no record while folders are standing
            # -- is an installation that is broken rather than empty, and
            # the difference matters because the obvious thing to do with an
            # empty-looking list is to start adding to it, and the first
            # save would then hand the sweep everybody else's folders.
            standing = await self._hass.async_add_executor_job(self._count_folders)
            self._readable = data is None and not standing
            if not self._readable:
                # Said out loud, and only ever how many: no id, no name.
                _LOGGER.error(
                    "the record of who is enrolled could not be read, and %s "
                    "folder(s) of photographs are on the disk: nothing has "
                    "been swept and nothing can be added until the record is "
                    "put back, because saving over it would make those "
                    "folders look abandoned",
                    standing,
                )
            return

        self._readable = True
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

    @property
    def readable(self) -> bool:
        """Whether the record of who is enrolled was understood at load.

        False means this does not know who is enrolled. Nothing is swept and
        nothing may be written while it is false, and because nothing is
        written the bad record stays where it is -- so the next load reaches
        the same answer, instead of the protection quietly expiring once
        somebody adds a person to a list that only looks empty.
        """
        return self._readable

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
        """What is stored of this person's identity, for the gate to compare.

        Anything that is not a finite row of numbers is left out rather than
        handed on. These come off a disk, and one entry of the wrong shape
        would otherwise raise in the middle of an enrolment -- or, worse, be
        compared against and quietly answer the wrong thing.
        """
        if not is_id(person_id):
            return []
        person = self._people.get(person_id)
        if person is None:
            return []
        found: list[np.ndarray] = []
        for photo in person["photos"]:
            raw = photo.get("embedding")
            if not raw:
                continue
            try:
                vector = np.asarray(raw, dtype=np.float32)
            except (TypeError, ValueError):
                continue
            if vector.ndim == 1 and vector.size and np.isfinite(vector).all():
                found.append(vector)
        return found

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
            # Refused before anything is built, not caught at the save: the
            # list only looks empty, and adding to it is what would make the
            # sweep take everybody else.
            if not self._readable:
                raise ValueError("record_unreadable")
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

        An entry the record described too badly to use can be removed here
        too. Its folder is spared at every load precisely because nobody
        asked for it to go; somebody deciding it is rubbish and saying so is
        the other case, and it is the only one that should take it.
        """
        if not is_id(person_id):
            return False
        async with self._writing:
            known = self._people.pop(person_id, None) is not None
            broken = self._unparsed.pop(person_id, None) is not None
            if not known and not broken:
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
            # Before the picture is written, so a refusal costs no file.
            if not self._readable:
                raise ValueError("record_unreadable")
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
        """Write the record back: what was understood, and what was not.

        The unparsed entries go back exactly as they came, because this is
        the only thing that makes sparing their folders last. The refusal
        is here rather than only at the callers so that no later one can
        get round it: saving while the record is unreadable writes a tidy
        little file naming only whoever was added since, and every folder
        that file does not mention is swept at the next load.
        """
        if not self._readable:
            raise ValueError("record_unreadable")
        await self._store.async_save(
            {"people": {**self._unparsed, **self._people}}
        )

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


def _usable(person_id: str, person: Any) -> bool:
    """Whether an entry can be listed, sorted and served without failing.

    Everything checked here is something the rest of this module would
    otherwise reach for and not find: the list is sorted on ``name``, so a
    name that is not a string stops the page dead; ``photos`` is walked and
    each photograph's id is joined to a path. A record is a file on a disk
    and files come back wrong, so an entry that would break those is set
    aside rather than trusted -- and set aside is not deleted.
    """
    if not isinstance(person, dict) or person.get("id") != person_id:
        return False
    if not isinstance(person.get("name"), str):
        return False
    photos = person.get("photos")
    if not isinstance(photos, list):
        return False
    return all(
        isinstance(photo, dict) and is_id(photo.get("id")) for photo in photos
    )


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
