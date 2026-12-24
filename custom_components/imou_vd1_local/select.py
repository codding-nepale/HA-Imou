"""Selects: multi-choice settings from the official model (device.selects)."""

from __future__ import annotations

import logging

from homeassistant.components.select import SelectEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from . import VD1Runtime
from .const import DOMAIN, NAMED_CAPABILITIES
from .coordinator import STATE
from .entity import VD1Entity

_LOGGER = logging.getLogger(__name__)
OPTIONS = "options"

# Where a select's chosen value really lives. The library writes it under
# `current_option` and never under `state`: the two places it sets it are
# both that key, one for a device answering with a raw value and one for a
# device answering with a name. Reading `state`, as the switches and the
# sensors rightly do, found nothing here for as long as this entity has
# existed -- wide dynamic range sat at "unknown" on a peephole that was
# awake and answering, with nothing in the log to say why. `state` is still
# read after it, because a shape this code does not own may yet use it, and
# a second silent gap would be no improvement on the first.
CURRENT_OPTION = "current_option"


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    runtime: VD1Runtime = hass.data[DOMAIN][entry.entry_id]
    device = runtime.coordinator.data
    if device is None:
        return
    async_add_entities(
        VD1Select(runtime, key)
        for key in sorted(device.selects)
        if (device.selects.get(key) or {}).get(OPTIONS)
    )


class VD1Select(VD1Entity, SelectEntity):
    _attr_entity_category = EntityCategory.CONFIG

    def __init__(self, runtime: VD1Runtime, key: str) -> None:
        super().__init__(runtime.coordinator)
        self._runtime = runtime
        self._key = key
        self._attr_unique_id = f"{runtime.coordinator.device_id}_{key}"
        self._attr_translation_key = key
        # A name set here would win over the translation, so it is
        # only the fallback for a capability we have no words for.
        if key not in NAMED_CAPABILITIES:
            self._attr_name = key.replace("_", " ").title()

    @property
    def options(self) -> list[str]:
        device = self.coordinator.data
        if device is None:
            return []
        entry = device.selects.get(self._key) or {}
        return [str(o) for o in (entry.get(OPTIONS) or [])]

    @property
    def current_option(self) -> str | None:
        device = self.coordinator.data
        if device is None:
            return None
        entry = device.selects.get(self._key) or {}
        chosen = entry.get(CURRENT_OPTION)
        if chosen is None:
            chosen = entry.get(STATE)
        return None if chosen is None else str(chosen)

    async def async_select_option(self, option: str) -> None:
        device = self.coordinator.data
        if device is None:
            return
        await self._runtime.cloud.ha_manager.async_select_option(
            device, self._key, option
        )
        await self.coordinator.async_request_refresh()
