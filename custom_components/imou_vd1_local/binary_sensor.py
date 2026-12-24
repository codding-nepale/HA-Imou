"""Binary sensor: motion, from the cloud push. It clears itself after a
while, since nothing tells us when the movement stopped."""

from __future__ import annotations

import logging

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_call_later

from . import VD1Runtime
from .const import DOMAIN, POWER_MODE_AOV, POWER_MODE_DATA, SIGNAL_POWER_MODE
from .entity import VD1Entity
from .push import SIGNAL_MOTION, SIGNAL_MOTION_CLEAR, _signal

_LOGGER = logging.getLogger(__name__)
# Only ever a fallback. A capability device says when the doorway emptied
# and that word is taken as soon as it arrives; this stands in for the
# older wording, which announces a presence and never its end.
MOTION_CLEAR_SECONDS = 20


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    runtime: VD1Runtime = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([VD1Motion(runtime, entry.entry_id)])


class VD1Motion(VD1Entity, BinarySensorEntity):
    _attr_translation_key = "motion"
    _attr_device_class = BinarySensorDeviceClass.MOTION

    def __init__(self, runtime: VD1Runtime, entry_id: str) -> None:
        super().__init__(runtime.coordinator)
        self._entry_id = entry_id
        self._attr_unique_id = f"{runtime.coordinator.device_id}_motion"
        self._attr_is_on = False
        self._cancel_clear = None

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                _signal(SIGNAL_MOTION, self.coordinator.device_id),
                self._on_motion,
            )
        )
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                _signal(SIGNAL_MOTION_CLEAR, self.coordinator.device_id),
                self._on_clear,
            )
        )
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                _signal(SIGNAL_POWER_MODE, self.coordinator.device_id),
                self._on_power_mode,
            )
        )

    @property
    def available(self) -> bool:
        """Unavailable while the peephole is not watching the door.

        Outside always-on video a VD1 sleeps: it analyses nothing and reports
        nothing, so nothing can ever set this sensor. Left available it would
        sit at "Clear" for ever, which reads as "nobody came" when the truth
        is that nobody looked -- and an automation written against it would
        quietly never fire. Unavailable says the difference.

        The entity is not removed. Deleting it would break every automation
        and dashboard that names it the moment someone saves battery for a
        week, and Home Assistant already has a word for a thing that exists
        but cannot answer.

        While the mode is unknown -- nothing read yet, or a device that will
        not say -- the sensor stays available. Hiding it on ignorance would
        be the same mistake in the other direction.
        """
        if not super().available:
            return False
        mode = (self.hass.data.get(POWER_MODE_DATA) or {}).get(self._entry_id)
        return mode is None or mode == POWER_MODE_AOV

    @callback
    def _on_power_mode(self) -> None:
        self.async_write_ha_state()

    @callback
    def _on_motion(self, payload: dict) -> None:
        self._attr_is_on = True
        self.async_write_ha_state()
        if self._cancel_clear:
            self._cancel_clear()
        self._cancel_clear = async_call_later(
            self.hass, MOTION_CLEAR_SECONDS, self._clear
        )

    @callback
    def _on_clear(self, payload: dict) -> None:
        """The device said the doorway emptied. Believe it, and drop the
        fallback timer that was only ever a guess at this moment."""
        if self._cancel_clear:
            self._cancel_clear()
        self._clear(None)

    @callback
    def _clear(self, _now) -> None:
        self._attr_is_on = False
        self._cancel_clear = None
        self.async_write_ha_state()
