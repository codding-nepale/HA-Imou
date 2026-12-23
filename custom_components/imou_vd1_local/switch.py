"""Switches: the device settings the official model exposes (device.switches)."""

from __future__ import annotations

import logging

from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from homeassistant.exceptions import HomeAssistantError

from . import VD1Runtime
from .const import DOMAIN, NAMED_CAPABILITIES, POWER_MODE_AOV
from .coordinator import STATE
from .entity import VD1Entity
from .recorder import async_recorder_for
from .store import VD1Store

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    runtime: VD1Runtime = hass.data[DOMAIN][entry.entry_id]
    device = runtime.coordinator.data
    if device is None:
        return
    entities: list[SwitchEntity] = [
        VD1Switch(runtime, key)
        for key in sorted(device.switches)
        if (device.switches.get(key) or {}).get(STATE) is not None
    ]
    # Offered only where the device says it has the property. A peephole
    # that cannot be put into always-on video gets no switch at all,
    # rather than one that refuses every press.
    device_id = runtime.coordinator.device_id
    if await runtime.cloud.async_supports_power_mode(device_id):
        recorder = await async_recorder_for(hass, runtime, entry.entry_id)
        entities.append(VD1AovSwitch(runtime, recorder.store, entry.entry_id))
    async_add_entities(entities)


class VD1Switch(VD1Entity, SwitchEntity):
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
    def is_on(self) -> bool | None:
        device = self.coordinator.data
        if device is None:
            return None
        entry = device.switches.get(self._key) or {}
        state = entry.get(STATE)
        if isinstance(state, bool):
            return state
        if isinstance(state, (int, str)):
            return str(state) in ("1", "true", "True", "on")
        return None

    async def _set(self, enable: bool) -> None:
        device = self.coordinator.data
        if device is None:
            return
        await self._runtime.cloud.ha_manager.async_switch_operation(
            device, self._key, enable
        )
        await self.coordinator.async_request_refresh()

    async def async_turn_on(self, **kwargs) -> None:
        await self._set(True)

    async def async_turn_off(self, **kwargs) -> None:
        await self._set(False)


class VD1AovSwitch(VD1Entity, SwitchEntity):
    """Always-on video: whether the peephole watches the door at all.

    Left in a saving mode a battery peephole sleeps -- it analyses
    nothing, reports nothing, and the motion sensor here never moves,
    however the automations are written. This is the one setting that
    decides it, and until now it could only be reached from the Imou
    app. It is dear: weeks of battery rather than months.

    Switching it off puts back **the mode the device was in**, kept in
    the store, rather than a value chosen here. Imou's table has nine,
    and nothing says which one the owner had wanted.
    """

    _attr_entity_category = EntityCategory.CONFIG
    _attr_translation_key = "aov"
    # Not polled. Reading the mode is a cloud call against a quota this
    # account has already been refused once, and the state only ever
    # moves because this switch or the Imou app moved it. It is read
    # when the entity arrives and after every write of our own.
    _attr_should_poll = False

    def __init__(self, runtime: VD1Runtime, store: VD1Store, entry_id: str) -> None:
        super().__init__(runtime.coordinator)
        self._runtime = runtime
        self._store = store
        self._entry_id = entry_id
        self._attr_unique_id = f"{runtime.coordinator.device_id}_aov"
        self._mode: int | None = None

    @property
    def is_on(self) -> bool | None:
        if self._mode is None:
            return None
        return self._mode == POWER_MODE_AOV

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        await self._read()

    async def _read(self) -> None:
        """Ask the cloud what mode the device is in, and remember any mode
        that is not always-on video: that is what switching off restores."""
        device_id = self.coordinator.device_id
        try:
            self._mode = await self._runtime.cloud.async_power_mode(device_id)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: the power mode could not be read: %s", exc)
            return
        if self._mode is not None and self._mode != POWER_MODE_AOV:
            await self._store.async_remember_mode(self._entry_id, self._mode)
        self.async_write_ha_state()

    async def _write(self, mode: int) -> None:
        """Set the mode, waking the peephole once if it was asleep.

        A sleeping device answers "offline" rather than obeying, and a
        peephole is asleep nearly all of the time -- so the first refusal
        is not an error to report, it is the expected one. The wake is
        spent only then, never on a device that was already listening.
        """
        device_id = self.coordinator.device_id
        cloud = self._runtime.cloud
        try:
            await cloud.async_set_power_mode(device_id, mode)
        except Exception as first:  # noqa: BLE001
            _LOGGER.debug("VD1: first attempt at the power mode: %s", first)
            try:
                await cloud.async_wake(device_id)
                await cloud.async_set_power_mode(device_id, mode)
            except Exception as second:  # noqa: BLE001
                raise HomeAssistantError(
                    f"the peephole would not take the change: {second}"
                ) from second
        await self._read()

    async def async_turn_on(self, **kwargs) -> None:
        await self._write(POWER_MODE_AOV)

    async def async_turn_off(self, **kwargs) -> None:
        before = self._store.mode_before_aov(self._entry_id)
        if before is None:
            raise HomeAssistantError(
                "this peephole has only ever been seen watching, so there is "
                "no earlier setting to put back. Choose the mode you want in "
                "the Imou app once; after that this switch can return to it"
            )
        await self._write(before)
