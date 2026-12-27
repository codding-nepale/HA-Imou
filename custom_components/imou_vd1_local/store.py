"""Where the recording settings live, apart from the entry's options.

Writing a setting here does not touch the config entry, so the integration
is not reloaded.
"""

from __future__ import annotations

from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store

from .const import (
    DEFAULT_CLIP_SECONDS,
    DEFAULT_KEEP_DAYS,
    DEFAULT_FACE_CERTAIN,
    DEFAULT_FACE_DOUBT,
    DEFAULT_KEEP_GIGABYTES,
    DEFAULT_SEGMENT_SECONDS,
    STORE_KEY,
    STORE_VERSION,
)
from .supervisor import faces_possible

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
    # Face recognition. Nothing reads these yet -- the engine is in, the
    # thing that would run it is not -- but they are written down now so
    # that a setting chosen today survives the release that starts using it.
    "face_enabled": False,
    "face_certain": DEFAULT_FACE_CERTAIN,
    "face_doubt": DEFAULT_FACE_DOUBT,
    "face_accept_undetermined": False,
    # Draws what the recogniser saw straight onto the picture -- a box per
    # face, the verdict, the name if there is one. For working out why a
    # face is missed or mistaken, which no number in a log explains as well.
    "face_debug": False,
    # What the detector was measured to need at *this* door. `None` means
    # the model's own, which is 0.9 because that is what OpenCV ships for
    # a benchmark of frontal portraits -- at one real door it found the
    # face on 19 frames of 140 where 0.5 found it on 82, with no false
    # alarm at all. A number belonging to a doorway cannot be shipped in a
    # file, so it is measured where the software runs.
    "face_detect_threshold": None,
    # The detector's input size, 320 or 640. `None` means the bundle's own.
    # 320 costs a quarter of 640 and hands the recogniser the same face,
    # because the crop is taken from the full-size frame.
    "face_detect_size": None,
    # What the measurement saw, so that the page can show *why* the two
    # above are what they are. **Never written by the page**: a number
    # somebody typed must not be able to wear the evidence of a measured
    # one, so setting either of the above by hand clears this.
    "face_detect_calibration": None,
    # And the same for the two bars above: what the naming calibration
    # measured, so the page can show why they are what they are. **Never
    # written by the page** either, for the same reason -- setting a bar
    # by hand clears it.
    "face_naming_calibration": None,
    # How many pixels apart this household's eyes are at one metre through
    # this peephole's lens, fitted at the door from two stands the owner put
    # a tape measure to. `None` means nobody has, and then the distance
    # sensor is not offered at all: a peephole is a fisheye and nobody's eyes
    # are the average, so neither number can be shipped in a file. **Never
    # written by the page** either -- the wizard is the one writer.
    "face_distance_fit": None,
    # Lifts the veil a corridor light lays over the picture. Off by default
    # because it is not free: measured at a third more processor time for
    # the assistant's encoder and over two thirds more for the live one,
    # which on a small machine is the difference between keeping up and not.
    "steady_light": False,
}


#: Every setting face recognition owns, by the prefix they all carry. The
#: prefix is the rule rather than a list, so a face setting added later is
#: covered the day it is written rather than the day somebody remembers this.
FACE_SETTINGS = frozenset(
    key for key in DEFAULT_SETTINGS if key.startswith("face_")
)


class VD1Store:
    """Settings and "keep" marks, one set per config entry."""

    def __init__(self, hass: HomeAssistant) -> None:
        self._hass = hass
        self._store: Store[dict[str, Any]] = Store(hass, STORE_VERSION, STORE_KEY)
        self._settings: dict[str, dict[str, Any]] = {}
        self._kept: dict[str, list[str]] = {}
        self._modes: dict[str, int] = {}
        self._levers: dict[str, dict[str, int]] = {}

    async def async_load(self) -> None:
        data = await self._store.async_load() or {}
        self._settings = data.get("settings", {})
        self._kept = data.get("kept", {})
        # Absent from anything written before this existed, and a missing
        # bucket is simply an empty one: no migration to pay for.
        self._modes = data.get("modes", {})
        self._levers = data.get("levers", {})

    @property
    def faces_possible(self) -> bool:
        """Whether this installation can have face recognition at all.

        Asked here so that nothing else has to: the settings are what the
        page draws, what the trigger reads before looking at a visitor, and
        what the entities are made from.
        """
        return faces_possible(self._hass)

    def _offered(self) -> dict[str, Any]:
        """The settings this installation has, and their defaults.

        Without a Supervisor there is no add-on, no ``onnxruntime``, and by
        the owner's ruling no face recognition -- so the face settings are
        not in the table at all. Absent, not present and refusing: a page
        cannot draw what it is not given, and ``settings.get("face_enabled")``
        is then the `False` that stops the trigger from ever looking.
        """
        if self.faces_possible:
            return DEFAULT_SETTINGS
        return {
            key: value
            for key, value in DEFAULT_SETTINGS.items()
            if key not in FACE_SETTINGS
        }

    def settings(self, entry_id: str) -> dict[str, Any]:
        # Filtered through the table rather than merged over it: a face
        # setting written on an installation that had a Supervisor stays on
        # the disk and comes back if one returns, but it is not handed out
        # here while there is none.
        offered = self._offered()
        kept = self._settings.get(entry_id, {})
        return {
            **offered,
            **{key: value for key, value in kept.items() if key in offered},
        }

    async def async_set(
        self, entry_id: str, changes: dict[str, Any]
    ) -> dict[str, Any]:
        unknown = changes.keys() - self._offered().keys()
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

    def mode_before_aov(self, entry_id: str) -> int | None:
        """How the device was spending its battery before we changed it.

        Remembered because turning always-on video off has to give the device
        back what it was, and not a value chosen here: Imou's table holds nine
        of them, and nothing says which one the owner had wanted.
        """
        return self._modes.get(entry_id)

    async def async_remember_mode(self, entry_id: str, mode: int | None) -> None:
        if mode is None:
            self._modes.pop(entry_id, None)
        else:
            self._modes[entry_id] = int(mode)
        await self._save()

    def levers_before_aov(self, entry_id: str) -> dict[str, int]:
        """The power settings as they stood before we moved them.

        A peephole that will not be told its mode has to be persuaded into
        one instead, by moving the settings that decide when it saves
        power. Those settings are the owner's, not ours: what they were is
        written down first, so that turning always-on video back on puts
        them back rather than leaving our values behind for good.
        """
        return dict(self._levers.get(entry_id) or {})

    async def async_remember_levers(
        self, entry_id: str, levers: dict[str, int] | None
    ) -> None:
        if not levers:
            self._levers.pop(entry_id, None)
        else:
            self._levers[entry_id] = {str(k): int(v) for k, v in levers.items()}
        await self._save()

    async def _save(self) -> None:
        await self._store.async_save(
            {
                "settings": self._settings,
                "kept": self._kept,
                "modes": self._modes,
                "levers": self._levers,
            }
        )
