"""The sidebar panel, and the websocket commands its page speaks through.

Clip names are paths relative to the camera's folder and double as the keys
of the keep-marks. Every command that takes one resolves it against that
folder first and refuses anything that does not stay inside it: this code
deletes files.
"""

from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import voluptuous as vol
from homeassistant.components import frontend, websocket_api
from homeassistant.components.http import StaticPathConfig
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.util import dt as dt_util

from .const import DOMAIN
from .push import SIGNAL_MOTION, _signal
from .recorder import MAX_CLIP_SECONDS, async_recorder_for
from .retention import clips

PANEL_URL_PATH = "imou_vd1_recordings"
PANEL_MODULE_PATH = "/imou_vd1_local/panel.js"
# Bumped by hand whenever panel.js changes, like prepare.js's version, so a
# browser that cached the previous page fetches the new one.
PANEL_VERSION = "3"
PANEL_REGISTERED = f"{DOMAIN}_panel"
MOTION_DATA = f"{DOMAIN}_last_motion"
SWEEP_EVERY = timedelta(hours=1)

# <day>/<time>.mp4, exactly what the recorder writes. Anything else is not
# one of our clips, whatever else it may be.
_CLIP_NAME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}/[0-9]{2}-[0-9]{2}-[0-9]{2}\.mp4")

_BOOLEANS = (
    "enabled",
    "continuous",
    "hold_ready",
    "face_enabled",
    "face_accept_undetermined",
    "face_debug",
    "steady_light",
)
_BOUNDS = {
    "clip_seconds": (1, MAX_CLIP_SECONDS),
    "segment_seconds": (1, MAX_CLIP_SECONDS),
    "keep_days": (1, 36500),
    "keep_gigabytes": (1, 1_000_000),
    "face_certain": (1, 100),
    "face_doubt": (1, 100),
}


# -- the panel -----------------------------------------------------------------


async def async_register_panel(hass: HomeAssistant) -> None:
    """Add the sidebar entry and the commands, once for the whole instance."""
    if hass.data.get(PANEL_REGISTERED):
        return
    hass.data[PANEL_REGISTERED] = True
    websocket_api.async_register_command(hass, ws_entries)
    websocket_api.async_register_command(hass, ws_settings_get)
    websocket_api.async_register_command(hass, ws_settings_set)
    websocket_api.async_register_command(hass, ws_clips)
    websocket_api.async_register_command(hass, ws_clips_keep)
    websocket_api.async_register_command(hass, ws_clips_delete)
    websocket_api.async_register_command(hass, ws_status)
    # The flag goes up before the first await and comes back down if any of
    # this fails. Up first, because a second entry setting up at the same
    # moment would otherwise register the panel twice and Home Assistant
    # refuses that outright. Down on failure, because the setup fails with
    # it and Home Assistant retries: a flag left standing would make the
    # retry succeed with no page, no panel.js and nothing said.
    try:
        await hass.http.async_register_static_paths(
            [
                StaticPathConfig(
                    PANEL_MODULE_PATH,
                    str(Path(__file__).parent / "frontend" / "panel.js"),
                    cache_headers=False,
                )
            ]
        )
        frontend.async_register_built_in_panel(
            hass,
            component_name="custom",
            sidebar_title="Imou",
            sidebar_icon="mdi:cctv",
            frontend_url_path=PANEL_URL_PATH,
            config={
                "_panel_custom": {
                    "name": "imou-vd1-panel",
                    "module_url": f"{PANEL_MODULE_PATH}?v={PANEL_VERSION}",
                    "embed_iframe": False,
                    "trust_external": False,
                }
            },
            require_admin=False,
        )
    except Exception:
        hass.data[PANEL_REGISTERED] = False
        raise


# -- last motion ---------------------------------------------------------------


def note_motion(hass: HomeAssistant, entry_id: str) -> None:
    hass.data.setdefault(MOTION_DATA, {})[entry_id] = dt_util.now().isoformat()


def async_track_motion(hass: HomeAssistant, entry, runtime):
    """Remember when the peephole last saw movement; returns the unsubscribe."""

    @callback
    def _on_motion(payload: dict) -> None:
        note_motion(hass, entry.entry_id)

    return async_dispatcher_connect(
        hass, _signal(SIGNAL_MOTION, runtime.coordinator.device_id), _on_motion
    )


# -- the hourly sweep ----------------------------------------------------------


def async_track_sweep(hass: HomeAssistant, entry, runtime):
    """Apply the retention bounds every hour; returns the cancel function.

    The recorder also sweeps after each clip, but a camera that records
    nothing for a while would otherwise never be tidied.
    """
    from homeassistant.helpers.event import async_track_time_interval

    async def _tick(_now) -> None:
        recorder = await async_recorder_for(hass, runtime, entry.entry_id)
        await recorder.async_sweep()

    return async_track_time_interval(hass, _tick, SWEEP_EVERY)


# -- helpers -------------------------------------------------------------------


async def _recorder(hass: HomeAssistant, connection, msg):
    """The recorder of the entry the message names, or None after an error."""
    runtime = hass.data.get(DOMAIN, {}).get(msg["entry_id"])
    if runtime is None:
        connection.send_error(msg["id"], websocket_api.ERR_NOT_FOUND, "unknown entry")
        return None
    return await async_recorder_for(hass, runtime, msg["entry_id"])


def _well_formed(name: str) -> bool:
    return bool(_CLIP_NAME.fullmatch(name))


def _inside(root: Path, path: Path) -> bool:
    """Whether ``path`` is a plain file under ``root``, symlinks followed."""
    return (
        not path.parent.is_symlink()
        and not path.is_symlink()
        and path.resolve().is_relative_to(root.resolve())
    )


def _clip_exists(root: Path, name: str) -> bool:
    path = root / name
    return _inside(root, path) and path.is_file()


def _delete_clip(root: Path, name: str) -> bool:
    """Remove one clip; False if it was no longer there."""
    path = root / name
    if not _inside(root, path) or not path.is_file():
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    try:
        path.parent.rmdir()  # only succeeds once the day is empty
    except OSError:
        pass
    return True


def _invalid(settings: dict[str, Any]) -> str | None:
    for key, value in settings.items():
        if key in _BOOLEANS:
            if not isinstance(value, bool):
                return f"{key} must be true or false"
        elif key in _BOUNDS:
            low, high = _BOUNDS[key]
            if isinstance(value, bool) or not isinstance(value, int):
                return f"{key} must be a whole number"
            if not low <= value <= high:
                return f"{key} must be between {low} and {high}"
        elif value is not None and not isinstance(value, str):
            return f"{key} must be text"
    return None


def _contradicts(settings: dict[str, Any]) -> str | None:
    """What no single setting can be wrong about on its own.

    The band between the two face thresholds is the whole reason there are
    two. Equal ones leave no band at all, and a doubt above certain turns it
    inside out: a face would be asked about *because* it matched well.
    Neither arrangement raises anything afterwards -- it simply stops
    asking, or asks about the wrong people -- so it has to be refused here.

    Judged on the settings as they will stand, not on the ones sent: a page
    sends only what was touched, and a doubt of 90 is perfectly reasonable
    until you read it beside a certain of 75.
    """
    doubt, certain = settings.get("face_doubt"), settings.get("face_certain")
    if isinstance(doubt, int) and isinstance(certain, int) and doubt >= certain:
        return (
            f"face_doubt ({doubt}) must be below face_certain ({certain}), "
            "or there is no band left to ask about"
        )
    return None


def _camera_of(hass: HomeAssistant, entry_id: str) -> str | None:
    for entity in er.async_entries_for_config_entry(er.async_get(hass), entry_id):
        # A disabled entity has no state at all, so naming it here would get
        # past the page's "there is no camera" guard and hand the live view
        # nothing to play.
        if entity.domain == "camera" and entity.disabled_by is None:
            return entity.entity_id
    return None


def _url(hass: HomeAssistant, root: Path, name: str) -> str:
    media = Path(hass.config.media_dirs["local"])
    return "/media/local/" + quote(f"{root.relative_to(media).as_posix()}/{name}")


# -- the commands --------------------------------------------------------------


@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/entries"})
@callback
def ws_entries(hass: HomeAssistant, connection, msg) -> None:
    found = []
    for entry_id, runtime in hass.data.get(DOMAIN, {}).items():
        entry = hass.config_entries.async_get_entry(entry_id)
        if entry is None:
            continue
        data = runtime.coordinator.data
        found.append(
            {
                "entry_id": entry_id,
                "title": entry.title,
                "camera": _camera_of(hass, entry_id),
                "has_battery": bool(data and "battery" in data.sensors),
            }
        )
    connection.send_result(msg["id"], found)


@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/settings/get", vol.Required("entry_id"): str}
)
@websocket_api.async_response
async def ws_settings_get(hass: HomeAssistant, connection, msg) -> None:
    recorder = await _recorder(hass, connection, msg)
    if recorder is not None:
        connection.send_result(msg["id"], recorder.store.settings(msg["entry_id"]))


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/settings/set",
        vol.Required("entry_id"): str,
        vol.Required("changes"): dict,
    }
)
@websocket_api.async_response
async def ws_settings_set(hass: HomeAssistant, connection, msg) -> None:
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    problem = _invalid(msg["changes"])
    if problem is None:
        # Against the settings as they will stand once this is written, not
        # against the handful the page happened to send.
        problem = _contradicts(
            {**recorder.store.settings(msg["entry_id"]), **msg["changes"]}
        )
    if problem is None:
        try:
            result = await recorder.store.async_set(msg["entry_id"], msg["changes"])
        except ValueError as err:
            problem = str(err)
    if problem is not None:
        connection.send_error(msg["id"], websocket_api.ERR_INVALID_FORMAT, problem)
        return
    connection.send_result(msg["id"], result)


@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/clips", vol.Required("entry_id"): str}
)
@websocket_api.async_response
async def ws_clips(hass: HomeAssistant, connection, msg) -> None:
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    root = recorder.root()
    found = await hass.async_add_executor_job(clips, root)
    kept = recorder.store.kept(msg["entry_id"])
    connection.send_result(
        msg["id"],
        [
            {
                "name": c.name,
                "when": c.when.isoformat(),
                "size": c.size,
                "kept": c.name in kept,
                "url": _url(hass, root, c.name),
            }
            for c in reversed(found)
        ],
    )


# A keep-mark exempts a clip from both retention bounds: who may pin clips
# decides what may fill the disk, so it is an admin's call.
@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/clips/keep",
        vol.Required("entry_id"): str,
        vol.Required("name"): str,
        vol.Required("keep"): bool,
    }
)
@websocket_api.async_response
async def ws_clips_keep(hass: HomeAssistant, connection, msg) -> None:
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    name = msg["name"]
    if not _well_formed(name):
        connection.send_error(
            msg["id"], websocket_api.ERR_INVALID_FORMAT, "not a clip name"
        )
        return
    # Letting go of a mark needs no file: the clip may be long gone.
    if msg["keep"] and not await hass.async_add_executor_job(
        _clip_exists, recorder.root(), name
    ):
        connection.send_error(msg["id"], websocket_api.ERR_NOT_FOUND, "no such clip")
        return
    await recorder.store.async_keep(msg["entry_id"], name, msg["keep"])
    connection.send_result(msg["id"])


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/clips/delete",
        vol.Required("entry_id"): str,
        vol.Required("name"): str,
    }
)
@websocket_api.async_response
async def ws_clips_delete(hass: HomeAssistant, connection, msg) -> None:
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    name = msg["name"]
    if not _well_formed(name):
        connection.send_error(
            msg["id"], websocket_api.ERR_INVALID_FORMAT, "not a clip name"
        )
        return
    if not await hass.async_add_executor_job(_delete_clip, recorder.root(), name):
        connection.send_error(msg["id"], websocket_api.ERR_NOT_FOUND, "no such clip")
        return
    await recorder.store.async_keep(msg["entry_id"], name, False)
    connection.send_result(msg["id"])


@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/status", vol.Required("entry_id"): str}
)
@websocket_api.async_response
async def ws_status(hass: HomeAssistant, connection, msg) -> None:
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    connection.send_result(
        msg["id"],
        {
            **recorder.status(),
            "last_motion": hass.data.get(MOTION_DATA, {}).get(msg["entry_id"]),
        },
    )
