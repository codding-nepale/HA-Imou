"""Sensors: everything the official device model exposes (battery, status,
storage…), kept live, plus two local diagnostics -- wake-ups per hour, and
how far away whoever the recogniser looked at was standing."""

from __future__ import annotations

import logging
from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import PERCENTAGE, EntityCategory, UnitOfLength
from homeassistant.core import Event, HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from . import VD1Runtime
from .const import (
    CONF_FACE_DISTANCE_FIT,
    DOMAIN,
    FACE_EVENT,
    FACE_FURTHEST_STAND,
    FACE_PRIVATE,
    FACE_SIGNAL,
    NAMED_CAPABILITIES,
)
from homeassistant.helpers.dispatcher import async_dispatcher_connect

from .coordinator import STATE, VD1Coordinator
from .entity import VD1Entity
from .recorder import async_recorder_for
from .store import VD1Store

_LOGGER = logging.getLogger(__name__)

# Sensors that are better rendered as diagnostics than headline state.
DIAGNOSTIC_KEYS = {"storage", "online", "wifi", "diagnostics"}


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    runtime: VD1Runtime = hass.data[DOMAIN][entry.entry_id]
    coordinator = runtime.coordinator
    device = coordinator.data
    recorder = await async_recorder_for(hass, runtime, entry.entry_id)

    entities: list[SensorEntity] = [VD1WakeSensor(coordinator)]
    # The two the recogniser feeds exist only where the recogniser can.
    # Without a Supervisor there is no add-on and, by the owner's ruling, no
    # face recognition at all -- and an entity nothing will ever give a value
    # to is a name a dashboard can be pointed at and an automation can wait
    # on for ever. Asked of the store, which is where that one question is
    # answered for the whole integration.
    if recorder.store.faces_possible:
        entities += [
            # Always made, never always available: whether this door has ever
            # been measured for distance can change while Home Assistant runs,
            # and an entity that appears and disappears with a setting is one
            # whose history is full of holes.
            VD1DistanceSensor(coordinator, recorder.store, entry.entry_id),
            VD1FaceSensor(coordinator, entry.entry_id),
        ]
    if device is not None:
        for key in sorted(device.sensors):
            # Skip sensors the device does not actually report (no value).
            if (device.sensors.get(key) or {}).get(STATE) is None:
                continue
            entities.append(VD1Sensor(coordinator, key))
    async_add_entities(entities)


class VD1Sensor(VD1Entity, SensorEntity):
    """One sensor from the official device model (device.sensors[key])."""

    def __init__(self, coordinator: VD1Coordinator, key: str) -> None:
        super().__init__(coordinator)
        self._key = key
        self._attr_unique_id = f"{coordinator.device_id}_{key}"
        self._attr_translation_key = key
        # A name set here would win over the translation, so it is
        # only the fallback for a capability we have no words for.
        if key not in NAMED_CAPABILITIES:
            self._attr_name = key.replace("_", " ").title()
        if key == "battery":
            self._attr_device_class = SensorDeviceClass.BATTERY
            self._attr_native_unit_of_measurement = PERCENTAGE
            self._attr_state_class = SensorStateClass.MEASUREMENT
            self._attr_name = None  # use device class name
        elif any(k in key for k in DIAGNOSTIC_KEYS):
            self._attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self):
        device = self.coordinator.data
        if device is None:
            return None
        entry = device.sensors.get(self._key) or {}
        return entry.get(STATE)


class VD1DistanceSensor(VD1Entity, SensorEntity):
    """How far away the person the recogniser last looked at was standing.

    **It is free.** The detector returns five landmarks with every face it
    finds, so the gap between the two eyes is already computed by the time
    anything else looks at the frame; this divides a fitted number by it.
    No second model runs, and no frame is read twice.

    **It is unavailable until somebody has measured this door**, because
    there is nothing honest to divide by until then. A peephole is a
    fisheye -- a VD1 sees about 160 degrees -- so no pinhole focal length
    is right, and nobody's eyes are the average either: adults run roughly
    55 to 72 mm apart, which is 13 % before the lens is considered. The
    wizard folds the two into one number measured at the door, and that
    number is a property of this installation rather than of optics.

    **One decimal, and nothing at all rather than a guess.** A figure to
    the centimetre out of a fisheye and an assumed skull is a figure nobody
    measured. Where the fit does not reach -- nobody there, too few frames
    with a face, a face out at the edge where the lens bends worst -- the
    answer is unknown, and never the last one that was true.

    **The unit is Home Assistant's business.** It is told metres and the
    device class, and it shows feet to an instance set to US customary; the
    owner can override the unit on this one entity from its settings
    dialog. A unit toggle here would be a second, worse copy of that.
    """

    _attr_translation_key = "face_distance"
    _attr_device_class = SensorDeviceClass.DISTANCE
    _attr_native_unit_of_measurement = UnitOfLength.METERS
    _attr_suggested_display_precision = 1
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(
        self, coordinator: VD1Coordinator, store: VD1Store, entry_id: str
    ) -> None:
        super().__init__(coordinator)
        self._store = store
        self._entry_id = entry_id
        self._metres: float | None = None
        self._attr_unique_id = f"{coordinator.device_id}_face_distance"

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        # The run's own conditions, off the bus the recogniser already
        # publishes to. Reading the run rather than measuring again is what
        # keeps this entity from ever disagreeing with the verdict beside it.
        self.async_on_remove(
            self.hass.bus.async_listen(FACE_EVENT, self._face_said)
        )

    @property
    def available(self) -> bool:
        return super().available and self._fit() is not None

    @property
    def native_value(self) -> float | None:
        return self._metres

    def _fit(self) -> Any:
        """What this door was measured at, or ``None`` if it never was."""
        return self._store.settings(self._entry_id).get(CONF_FACE_DISTANCE_FIT)

    @callback
    def _face_said(self, event: Event) -> None:
        if event.data.get("entry_id") != self._entry_id:
            return
        self._metres = _metres_of((event.data.get("conditions") or {}).get("metres"))
        self.async_write_ha_state()


def _metres_of(said: Any) -> float | None:
    """One reading off the bus, rounded, or ``None`` if it is not one.

    Rounded **here** and not only in the rendering: a state of 2.3456 is an
    assertion to the centimetre, made to every template and every graph
    that reads it, by a fisheye and an assumed skull that cannot support it.

    Bounded, because the bus is a public place: anything at all may be
    fired on it, and a sensor that would rather say nothing than guess is
    not the place to start believing whatever arrives.
    """
    # The exact type, not ``isinstance``: ``True`` is an ``int`` to
    # ``isinstance`` and would come out as a metre.
    if type(said) not in (int, float):
        return None
    said = float(said)
    if not 0.0 < said <= FACE_FURTHEST_STAND:
        return None
    return round(said, 1)


#: The three things the engine is able to conclude. Anything else that
#: arrives on the bus under this event is not one of its answers, and is
#: not shown as though it were: the bus is a public place, and the thing
#: reading this is a household deciding whether to open a door.
VERDICTS = ("live", "spoof", "undetermined")

#: What is carried across from a run, and the type each has to be. The
#: bus is not a trusted source -- anything at all may be fired on it --
#: so a field that did not arrive as what it claims simply is not shown.
FROM_RUN: dict[str, type | tuple[type, ...]] = {
    "why": str,
    "score": (int, float),
    "frames": int,
    "seconds": (int, float),
    "signals": dict,
    "words": dict,
}

#: The longest sentence kept from a run, and the most entries kept from
#: one of its mappings. **Attributes are written to the recorder's
#: database**, so whatever lands here is kept for as long as the owner
#: keeps their history -- and the bus is a public place. The engine's own
#: `why` is already truncated to 500 characters where it is made, and it
#: measures five things; these are above both and finite.
LONGEST_WORD = 500
MOST_WORDS = 16

#: And the same from the run's conditions, which is where naming rides.
FROM_CONDITIONS: dict[str, type | tuple[type, ...]] = {
    "outcome": str,
    "person": str,
    "maybe_person": str,
    "certain": bool,
    "resembles": (int, float),
    "face_px": int,
    "metres": (int, float),
    # Which engine reached this verdict -- "numpy" or "onnxruntime". A
    # sighting is worth what the engine that judged it was worth: the
    # detector is 19.9 times faster under onnxruntime on this camera's own
    # frames (docs/superpowers/records/2026-12-26-onnx-against-numpy.md),
    # so the two afford different numbers of frames in the same seconds.
    # Somebody reading a sighting an hour later has to be able to see
    # which, rather than infer it from a frame count -- and it is also the
    # only way to tell from Home Assistant whether the add-on is doing
    # anything at all. Absent stays absent: the worker says, or nobody does.
    "engine": str,
}


class VD1FaceSensor(VD1Entity, SensorEntity):
    """What the recogniser last made of somebody at the door, and why.

    The verdict is already fired on the bus, where an automation can act
    on it. **An event is gone the moment it is fired**: it cannot be
    looked at, graphed, or asked about an hour later by somebody who
    heard the doorbell and was out. This is the entity that can.

    Diagnostic, and deliberately not a control: nothing here opens
    anything. The state is the engine's own word -- live, spoof or
    undetermined -- and the reasons are the attributes, including who the
    face resembled and whether that resemblance is a fact to act on.
    Those are two different questions, and this keeps them two.
    """

    #: **Who was at the door is not written to the database.** The state
    #: -- live, spoof, undetermined -- is history worth keeping, and so
    #: is how often this door reads a spoof. A row per sighting saying
    #: *which person* is a record of a household's comings and goings,
    #: kept for as long as the owner keeps their history and readable by
    #: every account on this instance. It stays on the entity, where the
    #: page and an automation can read it now, and goes no further.
    #:
    #: The identifiers are opaque either way: the bus carries the id a
    #: person was given here, never their name.
    _unrecorded_attributes = FACE_PRIVATE

    _attr_translation_key = "face_last"
    _attr_icon = "mdi:face-recognition"
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_device_class = SensorDeviceClass.ENUM
    _attr_options = list(VERDICTS)

    def __init__(self, coordinator: VD1Coordinator, entry_id: str) -> None:
        super().__init__(coordinator)
        self._entry_id = entry_id
        self._said: str | None = None
        self._why: dict[str, Any] = {}
        self._attr_unique_id = f"{coordinator.device_id}_face_last"

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        # The dispatcher and not the bus: the run reaches this entity
        # whole, including who it was, without that passing through the
        # place the recorder writes down.
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass, f"{FACE_SIGNAL}_{self._entry_id}", self._face_said
            )
        )

    @property
    def native_value(self) -> str | None:
        return self._said

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        return dict(self._why)

    @callback
    def _face_said(self, data: dict[str, Any]) -> None:
        if data.get("entry_id") != self._entry_id:
            return
        name = data.get("name")
        # A run that did not reach one of the three answers leaves the last
        # one standing. Showing "nothing" for it would lose the sighting
        # somebody is looking for, and showing the word itself would put a
        # stranger's text where the engine's answer goes.
        if name not in VERDICTS:
            return
        said: dict[str, Any] = {}
        conditions = data.get("conditions")
        for where, wanted in (
            (data, FROM_RUN),
            (conditions if isinstance(conditions, dict) else {}, FROM_CONDITIONS),
        ):
            for key, kind in wanted.items():
                value = where.get(key)
                # `type(...) is` rather than `isinstance`: True is an int,
                # and `certain: True` arriving as a score is the kind of
                # confusion this exists to refuse.
                if value is None or not (
                    type(value) is kind
                    if isinstance(kind, type)
                    else type(value) in kind
                ):
                    continue
                kept = _bounded(value)
                if kept is not None:
                    said[key] = kept
        self._said, self._why = name, said
        self.async_write_ha_state()


def _bounded(value: Any) -> Any | None:
    """``value`` if it is small enough to keep for ever, else nothing.

    An attribute is written to the recorder's database and kept for as
    long as the owner keeps their history. A sentence of a megabyte, or a
    mapping of ten thousand entries, fired by anybody on this instance,
    would be kept exactly that long.
    """
    if type(value) is str:
        return value if len(value) <= LONGEST_WORD else None
    if type(value) is dict:
        if len(value) > MOST_WORDS:
            return None
        for key, inside in value.items():
            if type(key) is not str or len(key) > LONGEST_WORD:
                return None
            if type(inside) not in (str, int, float, bool):
                return None
            if type(inside) is str and len(inside) > LONGEST_WORD:
                return None
        return dict(value)
    return value


class VD1WakeSensor(VD1Entity, SensorEntity):
    """Diagnostic: wake-ups over the rolling hour (local counter)."""

    _attr_translation_key = "wakes_last_hour"
    _attr_icon = "mdi:sleep-off"
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, coordinator: VD1Coordinator) -> None:
        super().__init__(coordinator)
        self._attr_unique_id = f"{coordinator.device_id}_wakes_last_hour"

    @property
    def native_value(self) -> int:
        return self.coordinator.wakes_last_hour
