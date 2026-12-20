"""Boutons : préparer le direct, réveiller maintenant, redémarrer."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

from homeassistant.components.button import (
    ButtonDeviceClass,
    ButtonEntity,
    ButtonEntityDescription,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from . import VD1Runtime
from .const import DOMAIN, PREPARE_GRACE
from .entity import VD1Entity

# Marker the dashboard add-on looks for, so it can find this button without
# anyone having to spell out an entity id anywhere. See frontend/prepare.js.
ATTR_PREPARES = "prepares_the_live_view"


@dataclass(frozen=True, kw_only=True)
class VD1ButtonDescription(ButtonEntityDescription):
    press: Callable[[VD1Runtime], Coroutine[Any, Any, Any]]
    # Published as a state attribute, so the browser can recognise the button.
    marks: str | None = None


async def _prepare(runtime: VD1Runtime) -> None:
    """Bring the live view up now, and hold it ready for a short while.

    The press returns at once: the warm-up runs on its own, the thumbnail
    shows how far along it is, and the peephole goes back to sleep by itself
    if nobody comes to watch.
    """
    await runtime.stream.async_prewarm(timeout=0.0, grace=PREPARE_GRACE)


BUTTONS: tuple[VD1ButtonDescription, ...] = (
    VD1ButtonDescription(
        key="prepare",
        translation_key="prepare",
        icon="mdi:motion-play",
        press=_prepare,
        marks=ATTR_PREPARES,
    ),
    VD1ButtonDescription(
        key="wake",
        translation_key="wake",
        icon="mdi:sleep-off",
        press=lambda r: r.coordinator.async_wake(),
    ),
    VD1ButtonDescription(
        key="reboot",
        device_class=ButtonDeviceClass.RESTART,
        entity_category=EntityCategory.CONFIG,
        press=lambda r: r.cloud.async_reboot(r.coordinator.device_id),
    ),
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    runtime: VD1Runtime = hass.data[DOMAIN][entry.entry_id]
    async_add_entities(VD1Button(runtime, desc) for desc in BUTTONS)


class VD1Button(VD1Entity, ButtonEntity):
    entity_description: VD1ButtonDescription

    def __init__(
        self, runtime: VD1Runtime, description: VD1ButtonDescription
    ) -> None:
        super().__init__(runtime.coordinator)
        self._runtime = runtime
        self.entity_description = description
        self._attr_unique_id = f"{runtime.coordinator.device_id}_{description.key}"
        if description.marks:
            # A plain flag rather than an entity id to configure: whatever the
            # button ends up being called, the browser finds it by this.
            self._attr_extra_state_attributes = {description.marks: True}

    async def async_press(self) -> None:
        await self.entity_description.press(self._runtime)
