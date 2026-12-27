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


def async_wait_for_the_addon(hass: HomeAssistant) -> None:
    """Open the socket the face add-on calls, at set-up.

    ``doorway`` is the standard library and nothing else, on purpose: the
    add-on has to be able to call while Home Assistant is starting, and an
    installation that never recognises a face must still never load the
    engine. The worker takes this socket over when one is first wanted.

    Imported inside the function for the reason at the top of this file.
    """
    from pathlib import Path

    from ..const import DOMAIN, FACE_ADDON_SOCKET
    from . import doorway

    doorway.wait(hass, Path(hass.config.path(DOMAIN, FACE_ADDON_SOCKET)))


async def async_release(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Lets go of what the feature holds for ``entry``, before its stream."""
    import sys

    from . import asking

    await asking.async_release(hass, entry)
    # And the socket nothing ever took over. A worker that took it closes
    # it itself; this is the door that waited and was never needed.
    from ..const import DOMAIN as _DOMAIN

    if not hass.data.get(_DOMAIN):
        from . import doorway

        doorway.close(hass)
    # A measurement half taken belongs to the peephole that was being
    # measured. Left behind, the far phase of a calibration could be weighed
    # against a near phase taken before a reload -- two different runs, told
    # apart by nothing.
    #
    # Reached through `sys.modules` rather than imported: a Home Assistant
    # whose owner never calibrated should not load numpy on the way out.
    wizard = sys.modules.get(f"{__name__}.wizard")
    if wizard is not None:
        wizard.forget(hass, entry.entry_id)
    # And the faces being looked at. A page open on a sighting when the
    # door is unloaded is a page nobody is going to name anybody from:
    # what is left is a picture of a doorstep in memory, for nothing.
    sightings = sys.modules.get(f"{__name__}.sightings")
    if sightings is not None:
        sightings.forget(hass, entry.entry_id)
