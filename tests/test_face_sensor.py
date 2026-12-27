"""The last thing the recogniser made of somebody at the door.

Task 23 put the answer on the bus and stopped there. A bus event is gone
the moment it is fired: it can be acted on, and it cannot be looked at.
This is the entity that can -- what the engine last said, and why.

Wired directly rather than through a platform, like the distance sensor
beside it: what is pinned here is what it says and when it says it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from homeassistant.const import EntityCategory

from homeassistant.helpers.dispatcher import async_dispatcher_send

from custom_components.imou_vd1_local.const import (
    FACE_EVENT,
    FACE_PRIVATE,
    FACE_SIGNAL,
)
from custom_components.imou_vd1_local.sensor import FROM_CONDITIONS, VD1FaceSensor

ENTRY_ID = "entry-1"
WHERE = "sensor.vd1_last_sighting"


def _sensor(hass):
    coordinator = SimpleNamespace(
        device_id="DEV1",
        data=SimpleNamespace(device_name="Door", model="VD1", swversion="1"),
        last_update_success=True,
        async_add_listener=lambda *_a, **_k: (lambda: None),
    )
    made = VD1FaceSensor(coordinator, ENTRY_ID)
    made.hass = hass
    made.entity_id = WHERE
    made.wrote = []
    made.async_write_ha_state = lambda: made.wrote.append(made.native_value)
    return made


async def _said(hass, entry_id: str = ENTRY_ID, **data):
    """One run, handed to the entities the way the trigger hands it.

    In process, never through the bus: the recorder listens to the whole
    bus, and a run carries who was at the door.
    """
    async_dispatcher_send(
        hass, f"{FACE_SIGNAL}_{entry_id}", {"entry_id": entry_id, **data}
    )
    await hass.async_block_till_done()


async def test_the_sensor_is_unknown_before_anything_has_been_seen(hass):
    made = _sensor(hass)
    await made.async_added_to_hass()

    assert made.native_value is None
    assert made.extra_state_attributes == {}
    assert made.entity_category is EntityCategory.DIAGNOSTIC


async def test_the_sensor_shows_the_last_sighting_and_why(hass):
    made = _sensor(hass)
    await made.async_added_to_hass()

    await _said(
        hass,
        name="spoof",
        why="the face showed a panel's grid",
        score=0.81,
        frames=44,
        seconds=7.7,
        signals={"moire": 0.9},
        words={"moire": "a screen's grid, plainly"},
        conditions={
            "outcome": "known_spoof",
            "person": None,
            "maybe_person": "p1",
            "certain": False,
            "resembles": 0.78,
            "face_px": 61,
        },
    )

    assert made.native_value == "spoof"
    said = made.extra_state_attributes
    assert said["why"] == "the face showed a panel's grid"
    assert said["score"] == 0.81
    assert said["frames"] == 44
    assert said["words"] == {"moire": "a screen's grid, plainly"}
    # The two fields a household reads first, and they are not the same
    # question: who it resembled, and whether that is a fact to act on.
    assert said["outcome"] == "known_spoof"
    assert said["maybe_person"] == "p1"
    assert said["certain"] is False
    assert made.wrote == ["spoof"]


async def test_another_door_is_another_sensor(hass):
    made = _sensor(hass)
    await made.async_added_to_hass()

    await _said(hass, entry_id="somebody-elses-door", name="live")

    assert made.native_value is None and made.wrote == []


@pytest.mark.parametrize("name", ["live", "spoof", "undetermined"])
async def test_the_three_answers_the_engine_can_give(hass, name):
    made = _sensor(hass)
    await made.async_added_to_hass()

    await _said(hass, name=name)

    assert made.native_value == name


async def test_an_answer_the_engine_cannot_give_is_not_shown_as_one(hass):
    """The bus is a public place: anything at all may be fired on it.

    A state this does not recognise, shown as though the engine had said
    it, would be a lie wearing the engine's clothes -- and the thing
    reading it is a household deciding whether to open a door.
    """
    made = _sensor(hass)
    await made.async_added_to_hass()

    await _said(hass, name="definitely-maman", score=1.0)

    assert made.native_value is None and made.wrote == []


async def test_a_run_with_nothing_to_say_leaves_the_last_one_alone(hass):
    made = _sensor(hass)
    await made.async_added_to_hass()

    await _said(hass, name="live", why="a pulse")
    await _said(hass, name="not-a-verdict", why="")

    assert made.native_value == "live"
    assert made.extra_state_attributes["why"] == "a pulse"


async def test_what_it_says_is_only_ever_what_arrived(hass):
    """Typed and bounded, because the bus is not a trusted source.

    Numbers that are not numbers, words that are not words, and a
    `conditions` that is not a mapping are all things anybody on this
    instance may fire. None of them become attributes.
    """
    made = _sensor(hass)
    await made.async_added_to_hass()

    await _said(
        hass,
        name="live",
        why=["not", "a", "sentence"],
        score="high",
        frames=None,
        words="not a mapping",
        conditions=["neither"],
    )

    said = made.extra_state_attributes
    assert made.native_value == "live"
    assert "why" not in said and "score" not in said
    assert "frames" not in said and "words" not in said
    assert "outcome" not in said


async def test_nothing_enormous_is_kept_for_as_long_as_the_history(hass):
    """An attribute is written to the recorder's database.

    A sentence of a megabyte, or a mapping of ten thousand entries, fired
    by anybody on this instance, would be kept for as long as the owner
    keeps their history. The verdict beside it still stands: what is
    refused is the field, never the answer.
    """
    made = _sensor(hass)
    await made.async_added_to_hass()

    await _said(
        hass,
        name="live",
        why="x" * 50_000,
        words={f"k{at}": "a" for at in range(5_000)},
        signals={"moire": "x" * 50_000},
        conditions={"outcome": "stranger_live"},
    )

    said = made.extra_state_attributes
    assert made.native_value == "live"
    assert "why" not in said and "words" not in said and "signals" not in said
    # And what was ordinary came through.
    assert said["outcome"] == "stranger_live"


async def test_the_sensor_says_which_engine_judged_the_last_sighting(hass):
    """A sighting is worth what the engine that reached it was worth.

    The detector is 19.9 times faster under onnxruntime than under
    numpy on this camera's own frames, so the two can afford different
    numbers of frames in the same seconds. Somebody reading a sighting
    an hour later must be able to see which judged it rather than infer
    it from the frame count.
    """
    made = _sensor(hass)
    await made.async_added_to_hass()

    await _said(hass, name="live", conditions={"engine": "onnxruntime"})

    assert made.extra_state_attributes["engine"] == "onnxruntime"


def test_which_engine_judged_it_is_history_and_travels_on_the_bus():
    # Not who was at the door: which machine looked. The event the
    # trigger fires is the run's conditions less FACE_PRIVATE, so
    # staying off that list is what puts this on the bus and in the
    # recorder's database, where it belongs -- a spoof rate is only
    # readable against the engine that measured it.
    assert "engine" not in FACE_PRIVATE


def test_who_was_at_the_door_is_not_written_to_the_database():
    """The state is history worth keeping. Who it was is not.

    A row per sighting saying which person is a record of a household's
    comings and goings, kept for as long as the owner keeps their
    history and readable by every account on this instance. It stays on
    the entity, where the page and an automation read it now, and goes
    no further.
    """
    assert {"person", "maybe_person", "certain", "resembles"} <= (
        VD1FaceSensor._unrecorded_attributes
    )
    # And the verdict itself is recorded: how often this door reads a
    # spoof is exactly the history worth having.
    assert "why" not in VD1FaceSensor._unrecorded_attributes
    # One list, so the entity and the bus cannot come to disagree about
    # what counts as who.
    assert VD1FaceSensor._unrecorded_attributes is FACE_PRIVATE
