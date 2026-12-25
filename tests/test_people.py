"""The people the household knows by face, and the photographs behind them.

Two things are being defended here. The first is that a name the user typed
never becomes a path: this is a public integration and somebody will type
``../``. The second is that removing removes -- the pixels leave the disk and
the vector leaves the store, because a face kept after it was deleted is the
worst thing this feature could do.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import stat
import time

import numpy as np
import pytest

from custom_components.imou_vd1_local import people as people_module
from custom_components.imou_vd1_local.people import (
    MAX_NAME,
    MAX_PEOPLE,
    MAX_PHOTOS,
    PEOPLE_STORE_KEY,
    PeopleStore,
    is_id,
)

VECTOR = np.zeros(128, dtype=np.float32)
VECTOR[0] = 1.0
MEASURED = {"size": {"value": 240.0, "bar": 112.0}}


@pytest.fixture(autouse=True)
def _faces_on_a_disk_of_their_own(hass, tmp_path):
    """Write the pictures where the test can leave them.

    Home Assistant's test configuration directory lives inside the installed
    package, and these tests write real files: pointed there they would
    outlive the run, inside somebody's site-packages, and the next run would
    find them.
    """
    hass.config.config_dir = str(tmp_path)
    return tmp_path


def _picture(value: int = 160) -> np.ndarray:
    """A small plain frame standing in for a photograph that passed the gate."""
    rows = np.linspace(40, value, 240, dtype=np.float32)
    frame = np.repeat(rows[:, None], 200, axis=1)
    return np.stack([frame, frame, frame], axis=2).astype(np.uint8)


async def _store(hass) -> PeopleStore:
    store = PeopleStore(hass)
    await store.async_load()
    return store


async def _with_a_photo(hass):
    store = await _store(hass)
    person = await store.async_add_person("Raphaël")
    photo = await store.async_add_photo(
        person["id"], _picture(), MEASURED, VECTOR
    )
    return store, person, photo


# -- who may read what is written ----------------------------------------------


async def test_what_is_written_down_is_written_for_this_account_alone(hass):
    """The vectors of everybody in the household, at 0600 and not 0644.

    Home Assistant's own default is a world-readable settings file, which is
    right for a clip length and wrong for biometric data. Read off the store
    itself, since the writing is Home Assistant's to do and the asking is
    ours.
    """
    store = await _store(hass)
    assert store._store._private is True
    assert store._store._atomic_writes is True


async def test_a_store_written_before_that_was_asked_for_is_written_again(
    hass, hass_storage
):
    """Permissions are settled when a file is created and never revisited.

    An installation that ran an earlier build has a world-readable file full
    of faces, and nothing would ever tighten it: so loading one that exists
    writes it once.
    """
    good = "a" * 32
    hass_storage[PEOPLE_STORE_KEY] = {
        "version": 1,
        "minor_version": 1,
        "key": PEOPLE_STORE_KEY,
        "data": {
            "people": {
                good: {"id": good, "name": "Raphaël", "added": None, "photos": []},
                "../elsewhere": {"id": "../elsewhere", "name": "x", "photos": []},
            }
        },
    }
    store = await _store(hass)
    written = hass_storage[PEOPLE_STORE_KEY]["data"]["people"]
    assert set(written) == {good}
    assert store.people()[0]["name"] == "Raphaël"


async def test_nothing_is_written_for_an_installation_that_has_no_people(
    hass, hass_storage
):
    """The twin: no file, nothing to tighten, nothing written."""
    await _store(hass)
    assert PEOPLE_STORE_KEY not in hass_storage


async def test_a_photograph_on_the_disk_is_readable_by_nobody_else(hass):
    """The picture is as personal as the vector, and heavier.

    A thumbnail is a picture of somebody's face. It has no business being
    readable by everything that can read the configuration directory.
    """
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE(folder.parent.stat().st_mode) == 0o700
    for name in (f"{photo['id']}.jpg", f"{photo['id']}-small.jpg"):
        assert stat.S_IMODE((folder / name).stat().st_mode) == 0o600, name


@pytest.mark.parametrize("umask", [0o000, 0o002, 0o022, 0o077])
async def test_a_face_is_written_at_0600_whatever_the_account_lets_through(
    hass, umask
):
    """Swept across the umask, because that is the parameter it turns on.

    A umask only ever takes permissions away, so the one account that would
    be caught asserting at a single value is the strict one -- which is the
    value a developer's shell happens to have. On a machine whose umask lets
    everything through, a face written without being told a mode is written
    for every account on it.
    """
    was = os.umask(umask)
    try:
        store, person, photo = await _with_a_photo(hass)
    finally:
        os.umask(was)
    folder = store.directory(person["id"])
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    for name in (f"{photo['id']}.jpg", f"{photo['id']}-small.jpg"):
        assert stat.S_IMODE((folder / name).stat().st_mode) == 0o600, name


@pytest.mark.parametrize("left_at", [0o644, 0o666, 0o604])
def test_a_face_written_over_one_an_interrupted_write_left_is_tightened(
    tmp_path, left_at
):
    """The half `os.open` cannot do, swept across what was left behind.

    A mode handed to ``os.open`` is ignored when the file is already there,
    and it is already there whenever an earlier write was interrupted. So
    the open settles a new file and the chmod settles an old one: neither is
    redundant, and a reader who deletes either opens a window or leaves a
    readable face.
    """
    path = tmp_path / "leftover.jpg"
    path.write_bytes(b"half a face")
    path.chmod(left_at)
    people_module._write(path, b"\xff\xd8\xff a whole one")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert path.read_bytes().endswith(b"a whole one")


# -- people --------------------------------------------------------------------


async def test_a_new_store_knows_nobody(hass):
    store = await _store(hass)
    assert store.people() == []


async def test_a_person_is_added_under_an_id_nobody_typed(hass):
    store = await _store(hass)
    person = await store.async_add_person("Raphaël")
    assert is_id(person["id"])
    assert person["name"] == "Raphaël"
    assert person["photos"] == []
    assert store.people() == [person]


async def test_a_person_survives_a_reload(hass):
    store = await _store(hass)
    person = await store.async_add_person("Raphaël")
    again = await _store(hass)
    assert [p["id"] for p in again.people()] == [person["id"]]
    assert again.people()[0]["name"] == "Raphaël"


async def test_two_people_may_share_a_name_and_never_an_id(hass):
    """Households have two Alexes. Ids are what tell them apart."""
    store = await _store(hass)
    first = await store.async_add_person("Alex")
    second = await store.async_add_person("Alex")
    assert first["id"] != second["id"]
    assert len(store.people()) == 2


@pytest.mark.parametrize(
    "name",
    ["", " ", "\t\n ", "x" * (MAX_NAME + 1), "y" * 400, "a\x00b", "a\x07b", "a\u202eb"],
)
async def test_a_name_that_is_not_a_name_is_refused(hass, name):
    store = await _store(hass)
    with pytest.raises(ValueError):
        await store.async_add_person(name)
    assert store.people() == []


@pytest.mark.parametrize("name", ["Raphaël", "李雷", "Anne-Marie", "  Jo  ", "O'Neill"])
async def test_a_name_people_really_have_is_kept(hass, name):
    store = await _store(hass)
    person = await store.async_add_person(name)
    assert person["name"] == name.strip()


async def test_the_number_of_people_is_bounded(hass):
    store = await _store(hass)
    for index in range(MAX_PEOPLE):
        await store.async_add_person(f"P{index}")
    with pytest.raises(ValueError):
        await store.async_add_person("one too many")
    assert len(store.people()) == MAX_PEOPLE


# -- photographs ---------------------------------------------------------------


async def test_a_photograph_is_written_under_the_person_and_read_back(hass):
    store, person, photo = await _with_a_photo(hass)
    assert is_id(photo["id"])
    assert photo["measured"] == MEASURED
    folder = store.directory(person["id"])
    assert (folder / f"{photo['id']}.jpg").is_file()
    assert (folder / f"{photo['id']}-small.jpg").is_file()
    kept = store.people()[0]["photos"]
    assert [p["id"] for p in kept] == [photo["id"]]


async def test_the_photograph_and_its_vector_both_survive_a_reload(hass):
    """Both are kept: the vector recognises, the picture re-enrols.

    Keeping the picture is what lets everybody be enrolled again, by
    themselves, when the model changes -- without asking the whole household
    for new photographs.
    """
    store, person, photo = await _with_a_photo(hass)
    again = await _store(hass)
    assert (again.directory(person["id"]) / f"{photo['id']}.jpg").is_file()
    vectors = again.vectors(person["id"])
    assert len(vectors) == 1
    assert vectors[0].dtype == np.float32
    assert np.allclose(vectors[0], VECTOR)


async def test_no_vector_ever_leaves_the_store_with_the_list(hass):
    """The browser has no use for a vector, and it is biometric data."""
    store, person, photo = await _with_a_photo(hass)
    listed = json.dumps(store.people())
    assert "embedding" not in listed
    assert all("embedding" not in p for p in store.people()[0]["photos"])


@pytest.mark.parametrize(
    "name",
    [
        "../../../etc/passwd",
        "..",
        "a/b",
        "a\\b",
        "~root",
        ".hidden",
        "Robert'); DROP TABLE",
        "<script>alert(1)</script>",
    ],
)
async def test_a_name_never_reaches_the_disk(hass, tmp_path, name):
    """Whatever is typed, the path is built from the generated id alone."""
    store = await _store(hass)
    person = await store.async_add_person(name.strip() or "x")
    photo = await store.async_add_photo(person["id"], _picture(), MEASURED, VECTOR)
    folder = store.directory(person["id"])
    assert folder.name == person["id"]
    assert folder.resolve().is_relative_to(store.root().resolve())
    written = sorted(path.name for path in folder.iterdir())
    assert written == sorted([f"{photo['id']}.jpg", f"{photo['id']}-small.jpg"])


async def test_the_photographs_of_one_person_are_bounded(hass):
    store = await _store(hass)
    person = await store.async_add_person("Raphaël")
    for _ in range(MAX_PHOTOS):
        await store.async_add_photo(person["id"], _picture(), MEASURED, VECTOR)
    with pytest.raises(ValueError):
        await store.async_add_photo(person["id"], _picture(), MEASURED, VECTOR)
    assert len(store.people()[0]["photos"]) == MAX_PHOTOS


async def test_a_photograph_for_nobody_is_refused(hass):
    store = await _store(hass)
    with pytest.raises(KeyError):
        await store.async_add_photo(
            "0" * 32, _picture(), MEASURED, VECTOR
        )


@pytest.mark.parametrize(
    "person_id",
    ["", "..", "../other", "0" * 31, "0" * 33, "G" * 32, "0" * 16 + "/" + "0" * 15,
     "ABCDEF01234567890123456789012345", "0.0", "/etc", "0" * 32 + "\n"],
)
async def test_an_id_that_is_not_an_id_is_refused_wherever_one_is_taken(
    hass, person_id
):
    """Every door that takes an id, swept with the same bad ones.

    One of these checked in one place and not the next is how a traversal
    gets in: the refusal has to be the same at every door.
    """
    store, person, photo = await _with_a_photo(hass)
    assert is_id(person_id) is False
    assert store.person(person_id) is None
    assert store.vectors(person_id) == []
    with pytest.raises(ValueError):
        store.directory(person_id)
    with pytest.raises((ValueError, KeyError)):
        await store.async_add_photo(person_id, _picture(), MEASURED, VECTOR)
    assert await store.async_remove_person(person_id) is False
    assert await store.async_remove_photo(person_id, photo["id"]) is False
    assert await store.async_remove_photo(person["id"], person_id) is False
    # And nothing of the real person was touched on the way past.
    assert (store.directory(person["id"]) / f"{photo['id']}.jpg").is_file()
    assert len(store.people()) == 1


# -- removing really removes ---------------------------------------------------


async def test_removing_a_photograph_takes_the_file_and_the_vector(hass):
    store, person, photo = await _with_a_photo(hass)
    other = await store.async_add_photo(person["id"], _picture(200), MEASURED, VECTOR)
    folder = store.directory(person["id"])

    assert await store.async_remove_photo(person["id"], photo["id"]) is True

    assert not (folder / f"{photo['id']}.jpg").exists()
    assert not (folder / f"{photo['id']}-small.jpg").exists()
    assert (folder / f"{other['id']}.jpg").is_file()
    assert [p["id"] for p in store.people()[0]["photos"]] == [other["id"]]
    assert len(store.vectors(person["id"])) == 1
    again = await _store(hass)
    assert [p["id"] for p in again.people()[0]["photos"]] == [other["id"]]


async def test_removing_a_photograph_twice_says_so_the_second_time(hass):
    store, person, photo = await _with_a_photo(hass)
    assert await store.async_remove_photo(person["id"], photo["id"]) is True
    assert await store.async_remove_photo(person["id"], photo["id"]) is False


async def test_removing_a_person_removes_the_pictures_and_the_vectors(hass):
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    pixels = (folder / f"{photo['id']}.jpg").read_bytes()
    assert len(pixels) > 100

    assert await store.async_remove_person(person["id"]) is True

    assert not folder.exists()
    assert store.people() == []
    assert store.person(person["id"]) is None
    assert store.vectors(person["id"]) == []
    again = await _store(hass)
    assert again.people() == []
    # Not merely hidden from the list: nothing of that face is left under the
    # whole faces folder, and nothing of it is left in what was written down.
    assert not any(store.root().rglob("*.jpg"))
    written = json.dumps(await store._store.async_load())
    assert photo["id"] not in written and person["id"] not in written


async def test_removing_a_person_takes_what_a_half_written_photograph_left(hass):
    """A crash between the file and the record leaves an orphan.

    Deleting only the files the store knows about would leave somebody's
    face on the disk for ever, under a person who no longer exists.
    """
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    orphan = folder / "deadbeefdeadbeefdeadbeefdeadbeef.jpg"
    orphan.write_bytes(b"a face nobody recorded")

    assert await store.async_remove_person(person["id"]) is True
    assert not orphan.exists()
    assert not folder.exists()


async def test_removing_somebody_who_is_already_gone_says_so(hass):
    store, person, _ = await _with_a_photo(hass)
    assert await store.async_remove_person(person["id"]) is True
    assert await store.async_remove_person(person["id"]) is False


async def test_a_folder_no_person_owns_is_swept_up_at_the_next_load(hass):
    """The other half of the same crash: the record went, the folder stayed."""
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    stranger = store.root() / ("c" * 32)
    stranger.mkdir(parents=True)
    (stranger / "face.jpg").write_bytes(b"somebody nobody knows")

    again = await _store(hass)

    assert not stranger.exists()
    assert folder.is_dir()  # and the person who is still known is untouched
    assert (folder / f"{photo['id']}.jpg").is_file()


@pytest.mark.parametrize(
    "stored",
    [
        None,  # no file at all
        {},  # a file with nothing in it
        {"people": None},
        {"people": []},  # a list, not a mapping
        {"people": "nobody"},
        {"nothing": "here"},  # a mapping, but not one of ours
        [],  # the whole record is not a mapping
        "not a record",
    ],
)
async def test_a_record_that_cannot_be_read_never_erases_anybodys_photographs(
    hass, hass_storage, caplog, stored
):
    """The guard whose own blindness would be the way through it.

    The sweep cannot tell "nobody is enrolled" from "I could not find out
    who is enrolled", and a file that is missing, truncated by a power cut,
    left by a failed migration or restored a version behind reads as the
    first. Answering that by deleting every photograph of every enrolled
    person is the one mistake here that cannot be undone, because the
    pictures are the only thing a new model could be re-enrolled from.

    Swept across the ways a record can fail rather than asserted at one of
    them: each of these is a real way for a store to come back wrong.
    """
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    faces = sorted(path.name for path in folder.iterdir())
    assert faces

    if stored is None:
        hass_storage.pop(PEOPLE_STORE_KEY, None)
    else:
        hass_storage[PEOPLE_STORE_KEY] = {
            "version": 1, "minor_version": 1,
            "key": PEOPLE_STORE_KEY, "data": stored,
        }

    again = PeopleStore(hass)
    with caplog.at_level("ERROR"):
        await again.async_load()

    # Nothing was taken, and nothing was invented either.
    assert folder.is_dir()
    assert sorted(path.name for path in folder.iterdir()) == faces
    assert again.people() == []
    # And it was said out loud, because an installation with faces on the
    # disk and no record is broken, not empty.
    said = [
        record.getMessage()
        for record in caplog.records
        if record.name == "custom_components.imou_vd1_local.people"
    ]
    assert any("could not be read" in line for line in said), said
    # How many, never whose: no id and no name in anything this module said.
    assert not any(person["id"] in line or "Raphaël" in line for line in said)


async def test_an_unreadable_record_refuses_writes_instead_of_looking_empty(
    hass, hass_storage
):
    """The protection must not last exactly one restart.

    With the record unreadable the list is empty, and an empty list invites
    the one action that destroys the data: add somebody, and the save writes
    a tidy record naming only them, so the next load sweeps every folder
    that record does not mention. Nothing is written at all until the record
    is back, which is also what keeps the bad record on the disk for the
    next load to reach the same conclusion about.
    """
    store, person, photo = await _with_a_photo(hass)
    hass_storage[PEOPLE_STORE_KEY]["data"] = {"people": "nobody"}

    again = PeopleStore(hass)
    await again.async_load()

    assert again.readable is False
    assert again.people() == []
    for attempt in (
        again.async_add_person("Someone"),
        again.async_add_photo(person["id"], _picture(), MEASURED, VECTOR),
    ):
        with pytest.raises(ValueError, match="record_unreadable"):
            await attempt
    # And the record on the disk was not overwritten by any of that.
    assert hass_storage[PEOPLE_STORE_KEY]["data"] == {"people": "nobody"}
    assert (store.directory(person["id"]) / f"{photo['id']}.jpg").is_file()


async def test_no_save_at_all_is_possible_while_the_record_is_unreadable(
    hass, hass_storage
):
    """The invariant behind the refusals, tested where it actually lives.

    The two callers that add check first, so they would refuse even without
    this; it is here so that a caller added later cannot get round it by
    not knowing to check. One save over an unreadable record is all it
    takes: the file then names only whoever was added since, and every
    folder it does not mention is swept at the next load.
    """
    store, person, photo = await _with_a_photo(hass)
    before = copy.deepcopy(hass_storage[PEOPLE_STORE_KEY]["data"])
    store._readable = False

    with pytest.raises(ValueError, match="record_unreadable"):
        await store._save()

    assert hass_storage[PEOPLE_STORE_KEY]["data"] == before


async def test_an_unreadable_record_still_refuses_after_a_restart(hass, hass_storage):
    """Load, try to write, load again -- the fault lived in the second load."""
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    hass_storage[PEOPLE_STORE_KEY]["data"] = {"people": None}

    first = PeopleStore(hass)
    await first.async_load()
    with pytest.raises(ValueError):
        await first.async_add_person("Someone")

    second = PeopleStore(hass)
    await second.async_load()

    assert second.readable is False
    assert second.people() == []
    assert (folder / f"{photo['id']}.jpg").is_file()


async def test_an_entry_too_broken_to_use_is_still_spared_after_a_restart(
    hass, hass_storage
):
    """The same timer, on the other guard.

    An unparsable entry is spared by the load that finds it. Dropped from
    the next save it would be absent from the next record, absent from the
    set of entries to spare, and swept -- so it is written back exactly as
    it came, and a second and third load spare it again.
    """
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    broken = {"id": person["id"], "name": 7, "photos": []}  # a name nothing can sort
    hass_storage[PEOPLE_STORE_KEY]["data"] = {"people": {person["id"]: broken}}

    for _ in range(3):
        again = PeopleStore(hass)
        await again.async_load()
        # Adding somebody is what used to arm it: the new record would name
        # only them, and the folder above would look abandoned.
        await again.async_add_person("Somebody New")
        assert folder.is_dir(), "the broken entry's folder was swept"
        assert (folder / f"{photo['id']}.jpg").is_file()

    # Still in the record, untouched, after all that saving.
    assert hass_storage[PEOPLE_STORE_KEY]["data"]["people"][person["id"]] == broken


async def test_an_entry_too_broken_to_use_can_still_be_deleted_on_purpose(
    hass, hass_storage
):
    """Spared is not undeletable. Silent deletion is the fault, not deletion."""
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    hass_storage[PEOPLE_STORE_KEY]["data"] = {
        "people": {person["id"]: {"id": person["id"], "name": 7, "photos": []}}
    }
    again = await _store(hass)
    assert again.people() == []

    assert await again.async_remove_person(person["id"]) is True

    assert not folder.exists()
    assert person["id"] not in hass_storage[PEOPLE_STORE_KEY]["data"]["people"]


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "Raphaël", "photos": []},  # no id
        {"id": "f" * 32, "name": "Raphaël", "photos": []},  # an id that is not the key
        {"id": "ID", "name": 7, "photos": []},  # a name nothing can sort
        {"id": "ID", "name": "Raphaël", "photos": {}},  # photos not a list
        {"id": "ID", "name": "Raphaël", "photos": ["not a photo"]},
        {"id": "ID", "name": "Raphaël", "photos": [{"id": "../x"}]},
        {"id": "ID", "name": "Raphaël", "photos": [{"added": None}]},  # no photo id
    ],
)
async def test_an_entry_that_would_break_the_page_is_set_aside_not_served(
    hass, hass_storage, entry
):
    """Swept across the ways one entry can be wrong.

    Each of these is something the rest of the module reaches for and would
    not find: the list is sorted on the name, and every photograph's id is
    joined to a path. Listing them is what has to not fail.
    """
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    entry = {
        key: (person["id"] if value == "ID" else value)
        for key, value in entry.items()
    }
    hass_storage[PEOPLE_STORE_KEY]["data"] = {"people": {person["id"]: entry}}

    again = await _store(hass)

    assert again.people() == []  # not served, and no exception getting there
    assert again.person(person["id"]) is None
    assert again.vectors(person["id"]) == []
    assert folder.is_dir()  # and not deleted on the strength of it


async def test_a_vector_the_record_mangled_is_left_out_rather_than_raising(hass):
    """One row of the wrong shape must not stop an enrolment."""
    store, person, photo = await _with_a_photo(hass)
    store._people[person["id"]]["photos"][0]["embedding"] = "not a vector"
    assert store.vectors(person["id"]) == []
    store._people[person["id"]]["photos"][0]["embedding"] = [1.0, float("nan")]
    assert store.vectors(person["id"]) == []


async def test_an_installation_with_no_faces_at_all_says_nothing(hass, caplog):
    """The twin: no record and no folders is a new install, not a fault."""
    with caplog.at_level("ERROR"):
        store = PeopleStore(hass)
        await store.async_load()
    assert store.people() == []
    assert not [
        record
        for record in caplog.records
        if record.name == "custom_components.imou_vd1_local.people"
    ]


async def test_a_person_the_record_describes_badly_keeps_their_photographs(hass):
    """Dropped because unparsable is not the same as told they are gone.

    The entry cannot be used, so the person does not appear; but the folder
    is somebody's face, and a record we failed to read is no authority to
    delete it.
    """
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    kept = sorted(path.name for path in folder.iterdir())
    store._people[person["id"]] = {"id": person["id"], "name": "Raphaël"}  # no photos
    await store._save()

    again = await _store(hass)

    assert again.people() == []  # it could not be used
    assert sorted(path.name for path in folder.iterdir()) == kept  # and it stands


async def test_a_photograph_written_while_the_person_is_removed_does_not_survive(
    hass, monkeypatch
):
    """Biometric data must not outlive its own deletion.

    Adding reads the person, awaits a write to the disk, then records it;
    removing empties the folder. Unless the two are held apart, the write
    can land *after* the folder was emptied, and that face stays on the disk
    under a person the household was told every trace of was gone.

    The write is made slow on purpose rather than left to chance: handed to
    the same executor, a quick write simply happens to finish first and the
    race never shows. A slow one makes the damaging order the one that
    happens, so this fails for real when the two are not serialised.
    """
    store, person, photo = await _with_a_photo(hass)
    folder = store.directory(person["id"])
    real = people_module._write_photo

    def slowly(folder_path, photo_id, image):
        time.sleep(0.25)
        real(folder_path, photo_id, image)

    monkeypatch.setattr(people_module, "_write_photo", slowly)

    adding = asyncio.create_task(
        store.async_add_photo(person["id"], _picture(210), MEASURED, VECTOR)
    )
    await asyncio.sleep(0)  # let the add reach its write
    removing = asyncio.create_task(store.async_remove_person(person["id"]))
    done = await asyncio.gather(adding, removing, return_exceptions=True)

    assert done[1] is True  # the removal happened
    assert store.people() == []
    assert store.vectors(person["id"]) == []
    # Whichever order they ran in, nothing of that face is on the disk.
    assert not folder.exists(), sorted(path.name for path in folder.iterdir())
    assert not any(store.root().rglob("*.jpg"))


async def test_a_person_whose_folder_is_a_link_is_unlinked_and_never_walked(
    hass, tmp_path
):
    """The promise the module makes about links, kept at the top level too.

    The entries inside a folder were already checked; the folder itself was
    not, and removing a person is the one caller that hands in a path built
    from an id rather than one it just walked. Walking a link there empties
    whatever it points at.
    """
    store = await _store(hass)
    person = await store.async_add_person("Raphaël")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep.txt").write_bytes(b"not ours to delete")
    folder = store.directory(person["id"])
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(elsewhere)

    assert await store.async_remove_person(person["id"]) is True

    assert not folder.is_symlink()  # the link itself is gone
    assert elsewhere.is_dir()  # and what it pointed at is untouched
    assert (elsewhere / "keep.txt").read_bytes() == b"not ours to delete"


async def test_a_folder_that_is_not_ours_is_left_alone(hass):
    """The sweep knows our own naming, and keeps its hands off everything else."""
    store = await _store(hass)
    theirs = store.root() / "notes"
    theirs.mkdir(parents=True)
    (theirs / "keep.txt").write_bytes(b"not ours")
    await _store(hass)
    assert (theirs / "keep.txt").is_file()


# -- the thumbnails the page shows ---------------------------------------------


async def test_a_thumbnail_is_small_and_is_a_picture(hass):
    store, person, photo = await _with_a_photo(hass)
    small = store.thumbnails(person["id"])
    assert set(small) == {photo["id"]}
    assert small[photo["id"]].startswith(b"\xff\xd8\xff")  # a JPEG
    full = (store.directory(person["id"]) / f"{photo['id']}.jpg").read_bytes()
    assert len(small[photo["id"]]) < len(full)


async def test_a_thumbnail_that_was_deleted_under_us_is_simply_absent(hass):
    """The page must not fall over because a file went missing."""
    store, person, photo = await _with_a_photo(hass)
    (store.directory(person["id"]) / f"{photo['id']}-small.jpg").unlink()
    assert store.thumbnails(person["id"]) == {}


async def test_a_thumbnail_is_never_followed_out_of_the_folder(hass, tmp_path):
    store, person, photo = await _with_a_photo(hass)
    secret = tmp_path / "secret.jpg"
    secret.write_bytes(b"\xff\xd8\xff not for the page")
    small = store.directory(person["id"]) / f"{photo['id']}-small.jpg"
    small.unlink()
    small.symlink_to(secret)
    assert store.thumbnails(person["id"]) == {}
    assert secret.read_bytes().endswith(b"not for the page")
