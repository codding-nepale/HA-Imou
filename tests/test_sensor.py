"""The distance sensor, and the three times it says nothing.

A figure to the centimetre out of a fisheye and an assumed skull is a figure
nobody measured, so most of what is pinned here is silence: no fit at this
door, nobody at it, or a reading that is not a reading.

Home Assistant converts the unit itself. Nothing in this file -- and nothing
in the entity -- knows what feet are.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from homeassistant.components.sensor import SensorDeviceClass
from homeassistant.const import EntityCategory, UnitOfLength

from custom_components.imou_vd1_local.const import FACE_EVENT
from custom_components.imou_vd1_local.sensor import VD1DistanceSensor

ENTRY_ID = "entry-1"
WHERE = "sensor.vd1_face_distance"

#: A door that was measured: the eyes 60 px apart at one metre.
FIT = {"focal_px": 60.0, "residual": 0.02, "points": 2}


class _Store:
    """The settings as the store hands them over, fit and all."""

    def __init__(self, fit) -> None:
        self.fit = fit

    def settings(self, entry_id):
        return {"face_distance_fit": self.fit if entry_id == ENTRY_ID else None}


def _sensor(hass, fit=FIT):
    """The entity, wired to a stood-in coordinator and store.

    Its state write is counted rather than performed: an entity that has
    not been through a platform cannot put a state on the bus, and what is
    being pinned here is what it says and when it says it.
    """
    coordinator = SimpleNamespace(
        device_id="DEV1",
        data=SimpleNamespace(device_name="Door", model="VD1", swversion="1"),
        last_update_success=True,
        async_add_listener=lambda *_a, **_k: (lambda: None),
    )
    made = VD1DistanceSensor(coordinator, _Store(fit), ENTRY_ID)
    made.hass = hass
    made.entity_id = WHERE
    made.wrote = []
    made.async_write_ha_state = lambda: made.wrote.append(made.native_value)
    return made


async def _arrived(hass, conditions, entry_id=ENTRY_ID):
    hass.bus.async_fire(
        FACE_EVENT, {"entry_id": entry_id, "name": "live", "conditions": conditions}
    )
    await hass.async_block_till_done()


def test_the_sensor_says_metres_and_lets_home_assistant_convert(hass):
    """Device class and unit, and no unit toggle of our own.

    An instance set to US customary shows feet because Home Assistant
    converts a distance it was told the unit of; a second, worse copy of
    that conversion is exactly what this must not grow.
    """
    made = _sensor(hass)

    assert made.device_class is SensorDeviceClass.DISTANCE
    assert made.native_unit_of_measurement == UnitOfLength.METERS
    assert made.suggested_display_precision == 1
    assert made.entity_category is EntityCategory.DIAGNOSTIC


async def test_the_sensor_is_unavailable_until_the_distance_has_been_fitted(hass):
    made = _sensor(hass, fit=None)
    await made.async_added_to_hass()

    assert made.available is False

    # And a measured one, over the same wiring, is there.
    made._store.fit = FIT
    assert made.available is True


async def test_an_unfitted_door_is_unavailable_even_after_a_run(hass):
    """No fit, no number -- whatever arrives on the bus.

    The bus carries what the run measured; whether this door has ever been
    put to a tape measure is a separate question, and it is the one that
    decides whether a figure means anything.
    """
    made = _sensor(hass, fit=None)
    await made.async_added_to_hass()

    await _arrived(hass, {"metres": 2.1})

    assert made.available is False


async def test_the_sensor_is_unknown_rather_than_stale_when_nobody_is_there(hass):
    made = _sensor(hass)
    await made.async_added_to_hass()
    await _arrived(hass, {"metres": 2.1})
    assert made.native_value == 2.1

    # A run that judged nobody says nothing about how far away they were.
    await _arrived(hass, {"refused": True, "measured": False})

    assert made.native_value is None
    # And Home Assistant was told, rather than left showing the old figure.
    assert made.wrote == [2.1, None]


async def test_a_run_at_another_door_is_not_this_ones_reading(hass):
    made = _sensor(hass)
    await made.async_added_to_hass()
    await _arrived(hass, {"metres": 2.1})

    await _arrived(hass, {"metres": 0.4}, entry_id="entry-2")

    assert made.native_value == 2.1


async def test_a_figure_to_the_centimetre_is_not_published_to_the_centimetre(hass):
    """One decimal at the source, not only in the rendering.

    A fisheye and an assumed skull do not know a visitor's distance to the
    centimetre, and a state of 2.3456 asserts that they do to every
    template and every graph that reads it.
    """
    made = _sensor(hass)
    await made.async_added_to_hass()

    await _arrived(hass, {"metres": 2.3456789})

    assert made.native_value == 2.3


@pytest.mark.parametrize(
    "metres",
    [None, "near", True, float("nan"), float("inf"), -1.0, 0.0, 1e9, [2.0]],
)
async def test_nothing_on_the_bus_can_make_this_say_what_is_not_a_distance(
    hass, metres
):
    made = _sensor(hass)
    await made.async_added_to_hass()
    await _arrived(hass, {"metres": 2.1})

    await _arrived(hass, {"metres": metres})

    assert made.native_value is None


async def test_a_run_with_nothing_said_about_distance_clears_the_last_one(hass):
    made = _sensor(hass)
    await made.async_added_to_hass()
    await _arrived(hass, {"metres": 2.1})

    await _arrived(hass, {})

    assert made.native_value is None


async def test_the_sensor_stops_listening_when_it_goes(hass):
    made = _sensor(hass)
    await made.async_added_to_hass()
    await _arrived(hass, {"metres": 2.1})

    await made.async_remove()
    await _arrived(hass, {"metres": 0.4})

    assert made.native_value == 2.1
