"""Magasin des reglages d'enregistrement, a part des options de l'entree.

Ecrire un reglage ici ne touche pas a la config entry : l'integration n'est
donc pas rechargee.
"""

from __future__ import annotations

from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store

from .const import (
    DEFAULT_CLIP_SECONDS,
    DEFAULT_KEEP_DAYS,
    DEFAULT_KEEP_GIGABYTES,
    DEFAULT_SEGMENT_SECONDS,
    STORE_KEY,
    STORE_VERSION,
)

DEFAULT_SETTINGS: dict[str, Any] = {
    "enabled": False,
    "trigger_entity": None,
    "trigger_to": None,
    "skip_entity": None,
    "skip_when": None,
    "clip_seconds": DEFAULT_CLIP_SECONDS,
    "continuous": False,
    "segment_seconds": DEFAULT_SEGMENT_SECONDS,
    "hold_ready": False,
    "keep_days": DEFAULT_KEEP_DAYS,
    "keep_gigabytes": DEFAULT_KEEP_GIGABYTES,
}


class VD1Store:
    """Reglages et marques « a garder », par entree de configuration."""

    def __init__(self, hass: HomeAssistant) -> None:
        self._store: Store[dict[str, Any]] = Store(hass, STORE_VERSION, STORE_KEY)
        self._settings: dict[str, dict[str, Any]] = {}
        self._kept: dict[str, list[str]] = {}

    async def async_load(self) -> None:
        data = await self._store.async_load() or {}
        self._settings = data.get("settings", {})
        self._kept = data.get("kept", {})

    def settings(self, entry_id: str) -> dict[str, Any]:
        return {**DEFAULT_SETTINGS, **self._settings.get(entry_id, {})}

    async def async_set(
        self, entry_id: str, changes: dict[str, Any]
    ) -> dict[str, Any]:
        unknown = changes.keys() - DEFAULT_SETTINGS.keys()
        if unknown:
            raise ValueError(f"unknown setting(s): {', '.join(sorted(unknown))}")
        self._settings[entry_id] = {**self._settings.get(entry_id, {}), **changes}
        await self._save()
        return self.settings(entry_id)

    def kept(self, entry_id: str) -> set[str]:
        return set(self._kept.get(entry_id, []))

    async def async_keep(self, entry_id: str, name: str, keep: bool) -> None:
        names = self.kept(entry_id)
        if keep:
            names.add(name)
        else:
            names.discard(name)
        self._kept[entry_id] = sorted(names)
        await self._save()

    async def _save(self) -> None:
        await self._store.async_save(
            {"settings": self._settings, "kept": self._kept}
        )
