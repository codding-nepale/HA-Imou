"""Switches: the device settings the official model exposes (device.switches)."""

from __future__ import annotations

import logging

from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_call_later

from homeassistant.exceptions import HomeAssistantError

from homeassistant.helpers.dispatcher import (
    async_dispatcher_connect,
    async_dispatcher_send,
)

from . import VD1Runtime
from .api import PowerShape
from .const import (
    DOMAIN,
    NAMED_CAPABILITIES,
    PERSUADE_WITH,
    POWER_MODE_AOV,
    POWER_MODE_DATA,
    POWER_MODE_NAMES,
    PROP_POWER_AUTOSAVE,
    PROP_POWER_MODE,
    SERVICE_POWER_SUPPLY,
    SIGNAL_POWER_MODE,
    SIGNAL_SUPPLY_CHANGED,
    SUPPLY_ON_BATTERY,
)
from .coordinator import STATE
from .entity import VD1Entity
from .push import _signal
from .recorder import async_recorder_for
from .store import VD1Store

_LOGGER = logging.getLogger(__name__)
# How long the peephole is given to actually change mode before we go and
# check. A battery device has to be woken, hear the order and apply it;
# asking in the same breath only ever gets the old answer back.
CONFIRM_SECONDS = 45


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
    shape = await runtime.cloud.async_power_shape(device_id)
    if POWER_MODE_AOV in shape.levers.get(PROP_POWER_MODE, set()):
        recorder = await async_recorder_for(hass, runtime, entry.entry_id)
        entities.append(
            VD1AovSwitch(runtime, recorder.store, entry.entry_id, shape)
        )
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
    # Set once the entity is on its way out: see ``_publish``.
    _gone = False

    def __init__(
        self,
        runtime: VD1Runtime,
        store: VD1Store,
        entry_id: str,
        shape: PowerShape,
    ) -> None:
        super().__init__(runtime.coordinator)
        self._runtime = runtime
        self._store = store
        self._entry_id = entry_id
        self._levers = {k: set(v) for k, v in shape.levers.items()}
        self._services = frozenset(shape.services)
        self._accepted = self._levers.get(PROP_POWER_MODE, set())
        self._attr_unique_id = f"{runtime.coordinator.device_id}_aov"
        self._mode: int | None = None
        self._confirming = None

    async def async_will_remove_from_hass(self) -> None:
        if self._confirming:
            self._confirming()
            self._confirming = None
        # Nobody will read the mode from here on, so the last one read must
        # not go on being believed: face recognition runs on its word.
        self._gone = True
        self.hass.data.get(POWER_MODE_DATA, {}).pop(self._entry_id, None)
        async_dispatcher_send(
            self.hass, _signal(SIGNAL_POWER_MODE, self.coordinator.device_id)
        )
        await super().async_will_remove_from_hass()

    @property
    def is_on(self) -> bool | None:
        if self._mode is None:
            return None
        return self._mode == POWER_MODE_AOV

    async def async_added_to_hass(self) -> None:
        # A renamed entity_id removes this very object and adds it back.
        self._gone = False
        await super().async_added_to_hass()
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                _signal(SIGNAL_SUPPLY_CHANGED, self.coordinator.device_id),
                self._on_supply_changed,
            )
        )
        await self._read()

    @callback
    def _on_supply_changed(self) -> None:
        """The device says its supply moved: go and ask what mode it is in.

        Not read on a timer, and still not: the cloud call this costs is
        against a quota this account has been refused on once already. This
        is the device itself saying the answer changed, which is the one
        moment worth spending it -- and it goes through the same wait as
        every other change here, so a burst of them collapses into one read
        rather than one apiece.

        No limiter beyond that wait, deliberately. A forged push could ask
        for a read every forty-five seconds, but it takes the webhook id to
        send one at all, and whoever has that can already forge motion --
        which records clips and wakes the peephole, and costs the owner his
        battery rather than a quota. A floor here would not take that away;
        it would only make this miss a real second supply change, which is
        the very staleness it exists to end.
        """
        self._wait_and_look()

    async def _read(self) -> None:
        """Ask the cloud what mode the device is in, and remember any mode
        that is not always-on video: that is what switching off restores.

        An answer that says nothing leaves what we had. Overwriting a
        known mode with "unknown" is how this switch used to fall back to
        off a moment after being turned on.
        """
        device_id = self.coordinator.device_id
        try:
            mode = await self._runtime.cloud.async_power_mode(device_id)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: the power mode could not be read: %s", exc)
            return
        if mode is None:
            _LOGGER.debug("VD1: the cloud answered without a power mode")
            return
        self._mode = mode
        if mode != POWER_MODE_AOV:
            await self._store.async_remember_mode(self._entry_id, mode)
        self._publish()
        self.async_write_ha_state()

    def _publish(self) -> None:
        """Leave the mode where the motion sensor can see it, and say so.

        Outside always-on video the peephole watches nothing, so motion is
        not "clear" -- it is unmeasured, and the sensor says so rather than
        reporting a quiet doorway it never looked at.
        """
        if self._gone:
            return  # a read that was in flight when the entity was removed
        self.hass.data.setdefault(POWER_MODE_DATA, {})[self._entry_id] = self._mode
        async_dispatcher_send(
            self.hass, _signal(SIGNAL_POWER_MODE, self.coordinator.device_id)
        )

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
        # Show it at once. Reading it back in the same breath was the bug:
        # the cloud takes the order, the device applies it in its own time,
        # and a read a fraction of a second later still answers with the
        # old mode -- so the switch sprang back the instant it was pressed.
        self._mode = mode
        self._publish()
        self.async_write_ha_state()
        # Ask again once the device has had time, and say so if it did not
        # do what it was told. Optimism that is never checked is a lie.
        self._wait_and_look()

    async def _confirm(self, _now) -> None:
        self._confirming = None
        await self._read()

    def _wait_and_look(self) -> None:
        """Ask again once the device has had time, whatever was changed.

        A battery peephole has to be woken, hear the order and apply it;
        asking in the same breath only ever gets the old answer back.
        Optimism that is never checked is a lie.
        """
        if self._confirming:
            self._confirming()
        self._confirming = async_call_later(
            self.hass, CONFIRM_SECONDS, self._confirm
        )

    async def async_turn_on(self, **kwargs) -> None:
        # One release moved `saveThreshold` and `autoSave` to try to make
        # the peephole save power by itself. It did not work and is gone,
        # but anyone who pressed the switch while running it has those two
        # settings still moved, and this is the only thing that puts them
        # back. It does nothing when there is nothing remembered.
        await self._restore_levers()
        await self._write(POWER_MODE_AOV)

    async def async_turn_off(self, **kwargs) -> None:
        """Leave always-on video, where the device has a way out.

        Two have been found and one of them works. The mode is a setting:
        put it back to the one the peephole was in, where it still accepts
        that value. The supply is an action -- `power.mode.switch` -- and
        a device living on an adapter is only allowed always-on video, so
        telling it that it is back on its battery reopens the choice.

        A VD1 has neither. It accepts the single value 10 in its mode and
        declares no action at all in the power domain, and a third attempt
        -- making its own condition for saving power true, by putting
        `saveThreshold` above the charge with `autoSave` on -- was
        accepted by the cloud on the real device and changed nothing: the
        mode still read 10 forty-five seconds later, and after that. It is
        not attempted any more. Imou's own integration offers no control
        over this either, on any device: its capability map has the
        battery level and nothing else of the power domain.

        So where there is no way out, this says so rather than writing
        settings that do nothing. A switch that quietly fails is worse
        than one that refuses out loud.
        """
        before = self._store.mode_before_aov(self._entry_id)
        if before is not None and before in self._accepted:
            await self._write(before)
            return

        if SERVICE_POWER_SUPPLY in self._services:
            await self._switch_supply()
            return

        raise HomeAssistantError(self._why_it_cannot_stop(before))

    async def _pull(self, name: str, value: int) -> None:
        """Write one of the power settings, waking the peephole as needed."""
        device_id = self.coordinator.device_id
        cloud = self._runtime.cloud
        try:
            await cloud.async_set_property(device_id, name, value)
        except Exception as first:  # noqa: BLE001
            _LOGGER.debug("VD1: first attempt at %s: %s", name, first)
            try:
                await cloud.async_wake(device_id)
                await cloud.async_set_property(device_id, name, value)
            except Exception as second:  # noqa: BLE001
                raise HomeAssistantError(
                    f"the peephole would not take {name}: {second}"
                ) from second

    async def _restore_levers(self) -> None:
        """Put back the power settings the one release that moved them took.

        Kept for its sake alone: nothing here moves them any more. A
        device with nothing remembered is not written to at all.
        """
        kept = self._store.levers_before_aov(self._entry_id)
        if not kept:
            return
        for name in PERSUADE_WITH:
            if name in kept:
                await self._pull(name, kept[name])
        await self._store.async_remember_levers(self._entry_id, None)

    async def _switch_supply(self) -> None:
        """Put the peephole back on its battery, waking it if it is asleep.

        The device answers with the mode it chose. That answer is taken
        over anything this side might prefer: the point of asking was to
        stop guessing.
        """
        device_id = self.coordinator.device_id
        cloud = self._runtime.cloud
        try:
            result = await cloud.async_switch_supply(device_id, SUPPLY_ON_BATTERY)
        except Exception as first:  # noqa: BLE001
            _LOGGER.debug("VD1: first attempt at the supply switch: %s", first)
            try:
                await cloud.async_wake(device_id)
                result = await cloud.async_switch_supply(device_id, SUPPLY_ON_BATTERY)
            except Exception as second:  # noqa: BLE001
                raise HomeAssistantError(
                    f"the peephole would not switch supply: {second}"
                ) from second

        if result.refused:
            raise HomeAssistantError(
                "the peephole refused to come off adapter power, so it stays "
                "in always-on video. Unplug it, or change the mode in the "
                "Imou app; this switch will follow."
            )
        if result.mode is None:
            # It took the order without saying where it landed. Rather
            # than decide on its behalf, go and ask.
            _LOGGER.debug("VD1: supply switched, no mode named in the answer")
            await self._read()
        else:
            self._mode = result.mode
            _LOGGER.debug(
                "VD1: left always-on video for %s (mode %s)",
                POWER_MODE_NAMES.get(result.mode, "an unnamed mode"),
                result.mode,
            )
            if result.mode != POWER_MODE_AOV:
                await self._store.async_remember_mode(self._entry_id, result.mode)
            self._publish()
            self.async_write_ha_state()
        # Checked again once the device has had its time, like every other
        # change here. Optimism that is never checked is a lie.
        self._wait_and_look()

    def _why_it_cannot_stop(self, before: int | None) -> str:
        """Say what the device offers, not merely that it refused.

        Both halves get named -- the settings and the actions -- because
        the half that went unmentioned was the half with the answer in it.
        """
        declared = ", ".join(sorted(self._levers)) or "nothing writable"
        does = ", ".join(sorted(self._services)) or "no action at all"
        if before is None and self._accepted <= {POWER_MODE_AOV}:
            return (
                "this peephole cannot be taken out of always-on video from "
                "here. It accepts one value in its power mode -- always-on "
                "video -- and declares no action to switch its supply. "
                "Letting it save power instead was tried on a real one: the "
                "cloud accepted the settings and the mode did not move. "
                "Imou's own integration offers no control over this either. "
                "The switch still shows the mode, which the device does "
                "change by itself. "
                f"It declares the settings {declared}, and offers {does}."
            )
        takes = ", ".join(str(m) for m in sorted(self._accepted)) or "none"
        return (
            f"the peephole was in mode {before} before and no longer accepts "
            f"it -- it takes {takes} -- and offers no action to switch its "
            f"supply. Change the mode in the Imou app; this switch will "
            f"follow. It declares the settings {declared}, and offers {does}."
        )
