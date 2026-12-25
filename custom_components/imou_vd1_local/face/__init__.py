"""The face feature's one entry: ``look``, and ``async_release`` for unload.

**This file imports nothing but the standard library.** The worker's side
loads ``face.protocol`` as a package of its own, with no Home Assistant and
nothing above ``face``, and this runs first. So the work is in ``asking.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

    from ..vision.verdict import Verdict


async def look(hass: HomeAssistant, entry: ConfigEntry) -> Verdict:
    """What the peephole of ``entry`` sees of whoever stands there, if anyone.

    Only in always-on video. Always a ``Verdict``: ``asking.look`` says how.
    """
    from . import asking

    return await asking.look(hass, entry)


async def async_release(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Lets go of what the feature holds for ``entry``, before its stream."""
    from . import asking

    await asking.async_release(hass, entry)
