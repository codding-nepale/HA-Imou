"""The sidebar panel, and the websocket commands its page speaks through.

Clip names are paths relative to the camera's folder and double as the keys
of the keep-marks. Every command that takes one resolves it against that
folder first and refuses anything that does not stay inside it: this code
deletes files.

The face commands are the other half, and they carry biometric data: who is
enrolled, their photographs and the vectors taken from them. All of them are
an administrator's, listing included -- who lives here is as much a secret
as their faces. A person and a photograph are named by ids generated in
``people.py``; nothing a user typed is ever joined to a path, and every
command that takes an id refuses anything that is not one. ``people.py``
says where the faces live and why they never leave this machine.

Nothing heavy is imported here. ``people`` and ``portrait`` pull in numpy and
Pillow, and the page is a page: they are imported inside the handlers that
need them, so an instance that never opens the faces tab never loads them.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import importlib
import logging
import re
import time
from datetime import timedelta
from functools import partial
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

from .const import (
    CONF_FACE_CALIBRATION,
    CONF_FACE_NAMING_CALIBRATION,
    CONF_FACE_DISTANCE_FIT,
    CONF_FACE_DEBUG,
    CONF_FACE_SIZE,
    CONF_FACE_THRESHOLD,
    DOMAIN,
    FACE_ADDON_REPOSITORY,
    FACE_NAME_HOLD,
    FACE_NAME_OVERLAP,
    FACE_SCORE_SIZES,
    FACE_THRESHOLD_FLOOR,
)
from .supervisor import faces_possible
from .push import SIGNAL_MOTION, _signal
from .recorder import MAX_CLIP_SECONDS, async_recorder_for
from .retention import clips

_LOGGER = logging.getLogger(__name__)

PANEL_URL_PATH = "imou_vd1_recordings"
PANEL_MODULE_PATH = "/imou_vd1_local/panel.js"
# Bumped by hand whenever panel.js changes, like prepare.js's version, so a
# browser that cached the previous page fetches the new one.
PANEL_VERSION = "20"
PANEL_REGISTERED = f"{DOMAIN}_panel"
MOTION_DATA = f"{DOMAIN}_last_motion"
SWEEP_EVERY = timedelta(hours=1)

#: How long a signed replay URL is good for. Long enough to open
#: a clip and watch it twice, short enough that one copied out of
#: a browser's history is no use by the time anybody finds it.
WATCH_MINUTES = 10

# <day>/<time>.mp4, exactly what the recorder writes. Anything else is not
# one of our clips, whatever else it may be.
_CLIP_NAME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}/[0-9]{2}-[0-9]{2}-[0-9]{2}\.mp4")

# Where the people store and the models are kept for the instance.
# Kept here as it was, because tests and this module both name it;
# the store itself now lives in `people`, which is the one place
# that loads it.
from .people import PEOPLE_DATA  # noqa: E402
FACE_MODELS_DATA = f"{DOMAIN}_face_models"
# The two models the gate needs. Liveness is not among them: a file is a
# photograph by definition, and asking a single-frame model whether a
# photograph is a photograph can only end one way. Standing at the door is
# what makes that check mean anything, and the page says so.
FACE_MODEL_NAMES = ("yunet", "sface")
_BUNDLE_FILES = ("graph.json", "weights.npz")
# What a photograph may be, in the characters it arrives as. Home Assistant's
# websocket drops a message over four megabytes and closes the connection, so
# the bound is set below that and said in words instead. The page shrinks a
# picture before sending it, which is where an ordinary phone photograph
# loses most of this.
MAX_IMAGE_BASE64 = 3 * 1024 * 1024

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
    websocket_api.async_register_command(hass, ws_people)
    websocket_api.async_register_command(hass, ws_people_add)
    websocket_api.async_register_command(hass, ws_people_remove)
    websocket_api.async_register_command(hass, ws_people_photo_add)
    websocket_api.async_register_command(hass, ws_people_photo_remove)
    websocket_api.async_register_command(hass, ws_calibrate_phase)
    websocket_api.async_register_command(hass, ws_calibrate_accept)
    websocket_api.async_register_command(hass, ws_calibrate_naming)
    websocket_api.async_register_command(hass, ws_calibrate_naming_accept)
    websocket_api.async_register_command(hass, ws_calibrate_distance)
    websocket_api.async_register_command(hass, ws_calibrate_distance_forget)
    websocket_api.async_register_command(hass, ws_face_try)
    websocket_api.async_register_command(hass, ws_face_watch)
    websocket_api.async_register_command(hass, ws_addon)
    websocket_api.async_register_command(hass, ws_addon_install)
    websocket_api.async_register_command(
        hass, ws_people_photo_from_sighting
    )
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
        if key in (CONF_FACE_CALIBRATION, CONF_FACE_NAMING_CALIBRATION):
            # Written by the measurement and by nothing else. A number
            # somebody typed must never be able to wear the evidence of a
            # measured one, and the surest way is that the page cannot
            # write that evidence at all.
            return f"{key} is written by a calibration, not by the page"
        if key == CONF_FACE_SIZE:
            # `type(...) is int`, not `isinstance`, and not membership on
            # its own: 320.0 equals 320 and True equals 1, so either would
            # pass a plain `in` and reach a model's input shape as a float
            # or a boolean.
            if value is not None and (
                type(value) is not int or value not in FACE_SCORE_SIZES
            ):
                return f"{key} must be one of {list(FACE_SCORE_SIZES)}, or nothing"
        elif key == CONF_FACE_THRESHOLD:
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not FACE_THRESHOLD_FLOOR <= value <= 1.0
            ):
                return (
                    f"{key} must be a number between {FACE_THRESHOLD_FLOOR} "
                    "and 1, or nothing"
                )
        elif key in _BOOLEANS:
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
        # Nor a diagnostic one: the face debug camera is not for watching.
        if (
            entity.domain == "camera"
            and entity.disabled_by is None
            and entity.entity_category is None
        ):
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
                # Whether this installation can have face recognition at
                # all. It travels here because the listing is the first
                # thing the page is told, and because on an installation
                # with no Supervisor the settings carry no face key for the
                # page to read an answer off.
                "faces": faces_possible(hass),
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
        connection.send_result(
            msg["id"],
            _readable_by(
                recorder.store.settings(msg["entry_id"]),
                bool(getattr(connection.user, "is_admin", False)),
            ),
        )


def _readable_by(settings: dict[str, Any], admin: bool) -> dict[str, Any]:
    """The settings, with the measurement of a household's eyes kept back.

    **Everyone of the house may read this page** -- it is registered with
    no admin requirement, because whoever is in the house is entitled to
    see who is at the door. The settings therefore reach every account on
    this instance, including a child's, a guest's and a scoped token's.

    The distance fit is the one thing in them that measures a *person*
    rather than a door: two eye spacings in pixels at two distances the
    owner typed. The pair gives their eyes' separation up to the lens
    constant, and the lens constant is in the same record. What the page
    needs of it is **when it was measured**, so that is what everybody
    else gets.
    """
    fit = settings.get(CONF_FACE_DISTANCE_FIT)
    if admin or not isinstance(fit, dict):
        return settings
    return {**settings, CONF_FACE_DISTANCE_FIT: {"at": fit.get("at")}}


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
        debug = recorder.store.settings(msg["entry_id"])[CONF_FACE_DEBUG]
        changes = dict(msg["changes"])
        # Set by hand, so it is no longer measured. The evidence goes with
        # the number it was evidence for: a threshold somebody typed must
        # not keep showing "mesuré le 26/12 à votre porte" underneath it.
        if CONF_FACE_THRESHOLD in changes or CONF_FACE_SIZE in changes:
            changes[CONF_FACE_CALIBRATION] = None
        # The same rule for the two naming bars, and for the same reason.
        if {"face_certain", "face_doubt"} & changes.keys():
            changes[CONF_FACE_NAMING_CALIBRATION] = None
        try:
            result = await recorder.store.async_set(msg["entry_id"], changes)
        except ValueError as err:
            problem = str(err)
    if problem is not None:
        connection.send_error(msg["id"], websocket_api.ERR_INVALID_FORMAT, problem)
        return
    connection.send_result(msg["id"], result)
    # The one setting that adds or removes an entity, which takes a reload.
    # Only when its value changes: a reload cuts the live view.
    if result[CONF_FACE_DEBUG] != debug:
        hass.config_entries.async_schedule_reload(msg["entry_id"])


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


# -- the people, and the photographs behind them -------------------------------


async def _people(hass: HomeAssistant):
    """The instance's people store, loaded once.

    People are global to the instance and not to a peephole: a household has
    people, and the signal says which camera saw them.
    """
    from .people import async_store

    return await async_store(hass)


async def _face_models(hass: HomeAssistant):
    """The models the gate needs, or ``None`` and why there are none.

    Opened for each enrolment and not kept: weights resident in Home
    Assistant while nobody is enrolling is exactly what the design forbids,
    and it also means two enrolments at once never share one model between
    two threads. What that costs has not been measured, because nothing is
    published under the model URLs yet to measure it with.
    """
    shelf = hass.data.get(FACE_MODELS_DATA)
    if shelf is not None and "models" in shelf:
        return shelf["models"], shelf.get("why")
    return await hass.async_add_executor_job(
        _open_models, Path(hass.config.path(DOMAIN, "models"))
    )


def _open_models(root: Path):
    """Open the two bundles under ``root``. Synchronous and heavy."""
    from .portrait import Models
    from .vision.detect import Detector
    from .vision.embed import Embedder
    from .vision.engine import Engine
    from .vision.wrapper import size as bundle_size

    for name in FACE_MODEL_NAMES:
        folder = root / name
        if not all((folder / each).is_file() for each in _BUNDLE_FILES):
            return None, "no_models"
    try:
        found = Engine.open(root / "yunet")
        detector = Detector(found, bundle_size(found))
        embedder = Embedder(Engine.open(root / "sface"))
    # Engine.open wraps nothing: a damaged bundle raises whatever reading it
    # raised. Whatever it was, the page is told the models cannot be used
    # rather than shown a traceback.
    except Exception:
        _LOGGER.warning(
            "the face models are installed but cannot be opened", exc_info=True
        )
        return None, "models_unreadable"
    return Models(detector=detector, embedder=embedder), None


def _listing(store) -> list[dict[str, Any]]:
    """Everybody, each photograph carrying its own small picture.

    The thumbnail travels as a data URL rather than from an address of its
    own: a face served over HTTP is one more endpoint to get wrong, and
    these are small. Synchronous -- it reads files -- so it is handed to an
    executor.
    """
    people = store.people()
    for person in people:
        small = store.thumbnails(person["id"])
        for photo in person["photos"]:
            data = small.get(photo["id"])
            photo["thumbnail"] = (
                "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
                if data
                else None
            )
    return people


def _unreadable(connection, msg, store) -> bool:
    """Refuse a change while the record of who is enrolled is not understood.

    The store refuses it too, and would raise; this is here so the page gets
    the one sentence that explains an empty list it must not add to, rather
    than a not-found or a bare failure. ``people.py`` says why writing then
    is what would destroy the photographs.
    """
    if store.readable:
        return False
    connection.send_error(
        msg["id"], websocket_api.ERR_NOT_ALLOWED, "record_unreadable"
    )
    return True


def _bad_id(connection, msg, *values: Any) -> bool:
    """Refuse anything that is not one of our own ids, before it is used."""
    from .people import is_id

    if all(is_id(value) for value in values):
        return False
    connection.send_error(msg["id"], websocket_api.ERR_INVALID_FORMAT, "not_an_id")
    return True


@websocket_api.require_admin
@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/people"})
@websocket_api.async_response
async def ws_people(hass: HomeAssistant, connection, msg) -> None:
    from .people import MAX_NAME, MAX_PEOPLE, MAX_PHOTOS

    store = await _people(hass)
    models, why = await _face_models(hass)
    people = await hass.async_add_executor_job(_listing, store)
    connection.send_result(
        msg["id"],
        {
            "people": people,
            # Said before a photograph is offered, not only after one is
            # refused: a gate that cannot check has to say so where the
            # choosing happens.
            "models": {"ready": models is not None, "why": why},
            # Whether the list above is "nobody is enrolled" or "I could not
            # find out who is". The page has to be able to tell the two
            # apart, because the obvious thing to do with an empty list is
            # to start adding to it, and that is the one action that would
            # cost the household their photographs.
            "record": {"readable": store.readable},
            "limits": {
                "people": MAX_PEOPLE,
                "photos": MAX_PHOTOS,
                "name": MAX_NAME,
                "image": MAX_IMAGE_BASE64,
            },
        },
    )


@websocket_api.require_admin
@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/people/add", vol.Required("name"): str}
)
@websocket_api.async_response
async def ws_people_add(hass: HomeAssistant, connection, msg) -> None:
    store = await _people(hass)
    if _unreadable(connection, msg, store):
        return
    try:
        person = await store.async_add_person(msg["name"])
    except ValueError as error:
        connection.send_error(
            msg["id"], websocket_api.ERR_INVALID_FORMAT, str(error)
        )
        return
    connection.send_result(msg["id"], person)


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/people/remove",
        vol.Required("person_id"): str,
    }
)
@websocket_api.async_response
async def ws_people_remove(hass: HomeAssistant, connection, msg) -> None:
    """Take the person, their photographs and their vectors. All of it."""
    if _bad_id(connection, msg, msg["person_id"]):
        return
    store = await _people(hass)
    if _unreadable(connection, msg, store):
        return
    if not await store.async_remove_person(msg["person_id"]):
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such person"
        )
        return
    connection.send_result(msg["id"])


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/people/photo/add",
        vol.Required("person_id"): str,
        vol.Required("image"): str,
    }
)
@websocket_api.async_response
async def ws_people_photo_add(hass: HomeAssistant, connection, msg) -> None:
    """Measure a photograph, and keep it only if it passed.

    A refusal is an answer and not an error: the page has to show which of
    the checks failed, and what each of them read, so that a better
    photograph can be taken.
    """
    from .people import MAX_PHOTOS

    if _bad_id(connection, msg, msg["person_id"]):
        return
    image = msg["image"]
    if len(image) > MAX_IMAGE_BASE64:
        connection.send_error(
            msg["id"], websocket_api.ERR_INVALID_FORMAT, "image_too_big"
        )
        return
    store = await _people(hass)
    if _unreadable(connection, msg, store):
        return
    person = store.person(msg["person_id"])
    if person is None:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such person"
        )
        return
    # Asked here and not only where the photograph is kept: the store checks
    # it too, so the bound holds either way, but by then a picture has been
    # decoded and three models have run on it. A refusal that costs that much
    # is a way to make the machine work for nothing.
    if len(person["photos"]) >= MAX_PHOTOS:
        connection.send_error(
            msg["id"], websocket_api.ERR_INVALID_FORMAT, "too_many_photos"
        )
        return
    try:
        data = base64.b64decode(image, validate=True)
    except (binascii.Error, ValueError):
        connection.send_error(
            msg["id"], websocket_api.ERR_INVALID_FORMAT, "not_an_image"
        )
        return

    await _measure_and_keep(hass, connection, msg, store, data)


async def _measure_and_keep(
    hass: HomeAssistant, connection, msg, store, data: bytes, must_match=None
) -> None:
    """Put ``data`` through the gate, and keep it if it passed.

    One body for both ways in. Where a face came from changes nothing
    about whether it is a good enough sample to be compared against for
    ever, so a file from a phone and a frame from the peephole meet the
    same checks, in the same order, and are refused in the same words.
    """
    from .portrait import judge

    models, why = await _face_models(hass)
    known = store.vectors(msg["person_id"])
    # Decoding and three models' worth of arithmetic: not on the event loop.
    portrait = await hass.async_add_executor_job(
        partial(judge, data, models, known, must_match)
    )
    verdict = portrait.verdict
    # The gate knows it was handed no models; only this knows which kind of
    # none -- not installed at all, or installed and unopenable. The page
    # says different things about those, so the better answer wins.
    reason = verdict.why
    if reason == "no_models" and why:
        reason = why
    answer: dict[str, Any] = {
        "accepted": verdict.accepted,
        # `why` is the gate saying it could not check; `failed` is the gate
        # saying it checked and found something wanting. They are different
        # answers and the page says them differently.
        "why": reason,
        "failed": list(verdict.failed),
        "unmeasured": list(verdict.unmeasured),
        "measured": verdict.measured(),
        "photo": None,
    }
    if not verdict.accepted:
        connection.send_result(msg["id"], answer)
        return
    try:
        answer["photo"] = await store.async_add_photo(
            msg["person_id"],
            portrait.image,
            verdict.measured(),
            portrait.embedding,
        )
    except KeyError:
        # Removed while the photograph was being measured.
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such person"
        )
        return
    except ValueError as error:
        connection.send_error(
            msg["id"], websocket_api.ERR_INVALID_FORMAT, str(error)
        )
        return
    connection.send_result(msg["id"], answer)


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/people/photo/from_sighting",
        vol.Required("entry_id"): str,
        vol.Required("person_id"): str,
        vol.Required("sighting"): str,
    }
)
@websocket_api.async_response
async def ws_people_photo_from_sighting(hass: HomeAssistant, connection, msg) -> None:
    """Keep the face the peephole just saw, as this person's.

    **Why this is the better sample.** A photograph from a phone is a
    different lens, a different height and a different light from the one
    this door has, and a file cannot be checked for being a living person
    at all. A frame the peephole took is the very thing the recogniser
    compares against every day -- and it *can* be checked.

    The frame never left this process: the page holds a token, not a
    picture. What it names is what the engine was looking at.
    """
    from .face import sightings
    from .people import MAX_PHOTOS

    if _bad_id(connection, msg, msg["person_id"]):
        return
    entry = hass.config_entries.async_get_entry(msg["entry_id"])
    if entry is None:
        connection.send_error(msg["id"], websocket_api.ERR_NOT_FOUND, "no such entry")
        return
    held = sightings.take(hass, msg["sighting"], entry.entry_id)
    if held is None:
        # Expired, never held, or held at another door. One answer for
        # the three, because the page can do nothing different about any
        # of them: look again, and name what you are looking at.
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "sighting_gone"
        )
        return
    refused = sightings.refusal(held)
    if refused is not None:
        connection.send_error(msg["id"], websocket_api.ERR_NOT_ALLOWED, refused)
        return
    store = await _people(hass)
    if _unreadable(connection, msg, store):
        return
    person = store.person(msg["person_id"])
    if person is None:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such person"
        )
        return
    if len(person["photos"]) >= MAX_PHOTOS:
        connection.send_error(
            msg["id"], websocket_api.ERR_INVALID_FORMAT, "too_many_photos"
        )
        return
    # The frame was fetched out of the recording a second time, by a
    # seek rather than by the decode that judged it. This is where that
    # difference is settled: the face kept must be the face judged.
    await _measure_and_keep(
        hass, connection, msg, store, held.image, must_match=held.vector
    )


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/people/photo/remove",
        vol.Required("person_id"): str,
        vol.Required("photo_id"): str,
    }
)
@websocket_api.async_response
async def ws_people_photo_remove(hass: HomeAssistant, connection, msg) -> None:
    if _bad_id(connection, msg, msg["person_id"], msg["photo_id"]):
        return
    store = await _people(hass)
    if _unreadable(connection, msg, store):
        return
    if not await store.async_remove_photo(msg["person_id"], msg["photo_id"]):
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such photograph"
        )
        return
    connection.send_result(msg["id"])


# -- Calibrating the detector at this door ------------------------------------
#
# Two phases, and the second one is what makes the first one mean anything:
# somebody stands at the peephole, then walks to the far end of the same
# corridor and stays there. The arithmetic is in `face/calibrate.py` and the
# errands in `face/wizard.py`; these two commands are only the door between
# them and the page.


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/face/calibrate/phase",
        vol.Required("entry_id"): str,
        vol.Required("phase"): vol.In(("near", "far")),
    }
)
@websocket_api.async_response
async def ws_calibrate_phase(hass: HomeAssistant, connection, msg) -> None:
    """Takes one phase's frames and scores them. Minutes, not seconds."""
    entry = hass.config_entries.async_get_entry(msg["entry_id"])
    if entry is None:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such entry"
        )
        return
    wizard = await _wizard(hass)
    try:
        connection.send_result(
            msg["id"], await wizard.measure(hass, entry, msg["phase"])
        )
    except wizard.CalibrationError as refused:
        # Not an error of the page's making: it is the door answering, and
        # the words are meant to be shown to whoever is standing at it.
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_ALLOWED, str(refused)
        )


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/face/calibrate/accept",
        vol.Required("entry_id"): str,
    }
)
@websocket_api.async_response
async def ws_calibrate_accept(hass: HomeAssistant, connection, msg) -> None:
    """Writes down what was measured, evidence and all."""
    entry = hass.config_entries.async_get_entry(msg["entry_id"])
    if entry is None:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such entry"
        )
        return
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    wizard = await _wizard(hass)
    try:
        connection.send_result(
            msg["id"], await wizard.accept(hass, entry, recorder)
        )
    except wizard.CalibrationError as refused:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_ALLOWED, str(refused)
        )


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/face/calibrate/naming",
        vol.Required("entry_id"): str,
    }
)
@websocket_api.async_response
async def ws_calibrate_naming(hass: HomeAssistant, connection, msg) -> None:
    """Measures how sure this door must be before it says a name.

    Nobody has to stand anywhere for this one: the evidence is already on
    the disk, in the clips this door recorded. Minutes, not seconds --
    every clip is read and every face in it vectored.
    """
    entry = hass.config_entries.async_get_entry(msg["entry_id"])
    if entry is None:
        connection.send_error(msg["id"], websocket_api.ERR_NOT_FOUND, "no such entry")
        return
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    wizard = await _wizard(hass)
    try:
        bars = await wizard.measure_bars(hass, entry, recorder)
    except wizard.CalibrationError as refused:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_ALLOWED, str(refused)
        )
        return
    connection.send_result(
        msg["id"],
        {
            "measured": bars.measured,
            "certain": bars.certain,
            "doubt": bars.doubt,
            "why": bars.why,
            "evidence": bars.evidence,
        },
    )


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/face/calibrate/naming/accept",
        vol.Required("entry_id"): str,
    }
)
@websocket_api.async_response
async def ws_calibrate_naming_accept(hass: HomeAssistant, connection, msg) -> None:
    """Writes the two bars down, with the evidence behind them."""
    entry = hass.config_entries.async_get_entry(msg["entry_id"])
    if entry is None:
        connection.send_error(msg["id"], websocket_api.ERR_NOT_FOUND, "no such entry")
        return
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    wizard = await _wizard(hass)
    try:
        connection.send_result(
            msg["id"], await wizard.accept_bars(hass, entry, recorder)
        )
    except wizard.CalibrationError as refused:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_ALLOWED, str(refused)
        )


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/face/calibrate/distance",
        vol.Required("entry_id"): str,
        vol.Required("near_metres"): vol.Coerce(float),
        vol.Required("far_metres"): vol.Coerce(float),
    }
)
@websocket_api.async_response
async def ws_calibrate_distance(hass: HomeAssistant, connection, msg) -> None:
    """How far away the two stands already walked actually were.

    Nothing is taken and nothing is woken: both points were in hand the
    moment the threshold was measured, because the detector returns the
    two eyes with every face it finds. All that is missing is the number
    only the person who walked it knows.
    """
    entry = hass.config_entries.async_get_entry(msg["entry_id"])
    if entry is None:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such entry"
        )
        return
    wizard = await _wizard(hass)
    try:
        connection.send_result(
            msg["id"],
            await wizard.how_far(
                hass, entry, msg["near_metres"], msg["far_metres"]
            ),
        )
    except wizard.CalibrationError as refused:
        # The door answering, not a fault of the page: these words are
        # meant to be read by whoever is standing at it with a tape.
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_ALLOWED, str(refused)
        )


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/face/calibrate/distance/forget",
        vol.Required("entry_id"): str,
    }
)
@websocket_api.async_response
async def ws_calibrate_distance_forget(
    hass: HomeAssistant, connection, msg
) -> None:
    """Throws the fitted distance away, and the sensor with it."""
    entry = hass.config_entries.async_get_entry(msg["entry_id"])
    if entry is None:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such entry"
        )
        return
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    wizard = await _wizard(hass)
    connection.send_result(
        msg["id"], await wizard.forget_distance(hass, entry, recorder)
    )


async def clip_to_watch(hass: HomeAssistant, entry_id: str, name: str):
    """The replay of one clip, boxed, or ``LookupError``.

    **The same two guards every other clip command makes, in the same
    order**: the shape of the name first, then that the file it leads to
    is really under this recorder's own folder. A name off a wire that
    reaches a path is the oldest hole there is, and this one arrives in a
    URL rather than in a websocket message, which changes nothing about
    that.
    """
    entry = hass.config_entries.async_get_entry(entry_id)
    if entry is None:
        raise LookupError(entry_id)
    if not _well_formed(name):
        raise LookupError(name)
    runtime = (hass.data.get(DOMAIN) or {}).get(entry_id)
    if runtime is None:
        raise LookupError(entry_id)
    recorder = await async_recorder_for(hass, runtime, entry_id)
    root = recorder.root()
    if not await hass.async_add_executor_job(_clip_exists, root, name):
        raise LookupError(name)
    asking, watching, client = [
        await hass.async_add_import_executor_job(
            importlib.import_module, where, __package__
        )
        for where in (".face.asking", ".face.watching", ".face.client")
    ]
    faces = asking.shared(hass)
    if faces.worker is None:
        faces.worker = client.Worker(hass)
    return watching.over(
        hass,
        faces.worker,
        root / name,
        await asking._measured_at(hass, runtime, entry),
        said=_said_of(),
        naming=_naming_for(hass, entry),
    )


async def live_to_watch(hass: HomeAssistant, entry_id: str):
    """The door's own stream, boxed, or ``LookupError``.

    **Only in always-on video**, which is the owner's own condition on
    the whole feature: outside it the peephole is asleep, and a debug
    view is not a reason to wake a camera that runs on a battery.
    """
    entry = hass.config_entries.async_get_entry(entry_id)
    if entry is None:
        raise LookupError(entry_id)
    runtime = (hass.data.get(DOMAIN) or {}).get(entry_id)
    if runtime is None:
        raise LookupError(entry_id)
    asking, watching, client, frames = [
        await hass.async_add_import_executor_job(
            importlib.import_module, where, __package__
        )
        for where in (
            ".face.asking", ".face.watching", ".face.client", ".face.frames"
        )
    ]
    if not asking.in_always_on_video(hass, entry):
        raise LookupError("not in always-on video")
    faces = asking.shared(hass)
    if faces.worker is None:
        faces.worker = client.Worker(hass)
    tap = faces.taps.get(entry_id)
    if tap is None:
        tap = faces.taps[entry_id] = frames.Tap(runtime.stream)

    def since():
        """How long ago motion was last seen here, in seconds."""
        when = (hass.data.get(MOTION_DATA) or {}).get(entry_id)
        if not when:
            return None
        try:
            return (dt_util.now() - dt_util.parse_datetime(when)).total_seconds()
        except (TypeError, ValueError):
            return None

    return watching.at_the_door(
        hass,
        faces.worker,
        tap,
        since,
        await asking._measured_at(hass, runtime, entry),
        said=_said_of(),
        naming=_naming_for(hass, entry),
        # Asked every frame, not once: always-on video can be turned off
        # while somebody is watching, and asked once this would hold a
        # battery peephole awake for five minutes after the switch.
        still_awake=lambda: asking.in_always_on_video(hass, entry),
    )


def _said_of():
    """What is written beside each box: who it is, and whether it is real.

    *"il mette unkonwn ou le nom de la personne si connue en db et si
    elle est fake passe en rouge et met fake"*.

    So three things, in this order of importance:

    **Red and FAKE** where the spoof model looked at that face and
    refused it. The name is written underneath in the same red, because a
    photograph of somebody who lives here is exactly the case worth
    reading, and "FAKE" alone would leave you wondering whose photograph.

    **The name** where the face is certainly somebody enrolled.
    Certainly, and not merely resembling: a face that *looks like* a
    resident is a sentence a box on a video cannot carry.

    **UNKNOWN** otherwise, which includes a face nobody could be compared
    against. Amber where the spoof model could say nothing at all, so
    that a face it never managed to weigh is not drawn as a living one.

    The detector's own confidence stays, under the rest: it is what
    somebody debugging a door reads when the boxes are in odd places, and
    losing it to gain a name would be a trade rather than a gain.
    """

    def said(row):
        from .const import FACE_BOX_LIVE, FACE_BOX_NAME, FACE_BOX_SCORE
        from .const import FACE_LIVE_ENOUGH
        from .face import overlay
        from .vision.verdict import LIVE, SPOOF, UNDETERMINED

        score, live = row[FACE_BOX_SCORE], row[FACE_BOX_LIVE]
        name = row[FACE_BOX_NAME] if len(row) > FACE_BOX_NAME else None
        if live < 0.0:
            shade = overlay.COLOURS[UNDETERMINED]
            lines = [(name or "UNKNOWN", shade)]
        elif live < FACE_LIVE_ENOUGH:
            shade = overlay.COLOURS[SPOOF]
            lines = [("FAKE", shade), (name or "UNKNOWN", shade)]
        else:
            shade = overlay.COLOURS[LIVE]
            lines = [(name or "UNKNOWN", shade)]
        return [*lines, (f"{score:.2f}", shade)]

    return said


def _naming_for(hass: HomeAssistant, entry):
    """Who each face is, asked once a look and carried along the walk.

    The worker sends a vector a face and is never told who lives here.
    This is where the comparison happens, against the people enrolled on
    this machine, with the same two bars a run at the door uses --
    ``asking.naming_each`` is that one answer, so a drawing cannot
    disagree with the verdict underneath it.

    **And a name earned once is kept while the face is still there.**
    Measured on one real arrival: of 194 faces drawn over a walk up the
    corridor, 12 reached the bar -- the second or so where the face was
    40 to 76 px. The same person a moment either side scored 0.2 to 0.5,
    small or turned away, and was drawn as UNKNOWN. A name that flickers
    on for one second in the middle of an arrival reads as a recogniser
    that does not work, and the reading is wrong: a track is one person,
    which is the same reasoning the calibration labels its evidence by.

    So a box that overlaps a face named a moment ago keeps that name.
    The memory is this view's own and lasts ``FACE_NAME_HOLD``; somebody
    else standing exactly where the last person stood, within that, is
    not a thing an arrival does.
    """
    # (box, name, when it was *earned*). Per view, so two pages watching
    # two doors cannot lend each other a name.
    remembered: list[tuple[list[float], str, float]] = []

    async def naming(rows, vectors):
        from .face import asking
        from .const import FACE_BOX_LIVE, FACE_LIVE_ENOUGH

        if not rows:
            return rows
        names = await asking.naming_each(
            hass, entry, asking.runtime_of(hass, entry), vectors
        )
        now = time.monotonic()
        # **Against what was remembered before this look**, so that a name
        # given to one face cannot be lent to the face beside it in the
        # same frame.
        before = [one for one in remembered if now - one[2] <= FACE_NAME_HOLD]
        found: list[str | None] = [
            names[at] if at < len(names) else None for at in range(len(rows))
        ]
        earned: dict[int, float] = {}
        _carry(rows, found, earned, before)
        remembered[:] = before + [
            # Carried with the time it was *earned*, never with now: a name
            # restamped at every look would never reach the hold, and the
            # engine would never have to recognise that face again.
            (list(row[:4]), found[at], earned.get(at, now))
            for at, row in enumerate(rows)
            # And only a face the spoof model vouched for may lend its name
            # onwards. A photograph of somebody who lives here looks like
            # them, so it is named -- and must not hand that name to the
            # live face that steps in front of it.
            if found[at] is not None and row[FACE_BOX_LIVE] >= FACE_LIVE_ENOUGH
        ]
        return [(*row, found[at]) for at, row in enumerate(rows)]

    return naming


def _carry(rows, found, earned, before) -> None:
    """Hands each remembered name to at most one face, best overlap first.

    One person is one box: a name the engine gave outright in this look
    stays where it was given, a remembered name is claimed once, and a
    face takes at most one name. Without that, two people on the landing
    with one of them remembered would both be drawn as that one.
    """
    taken = {name for name in found if name is not None}
    claimed: set[int] = set()
    wants = []
    for at, row in enumerate(rows):
        if found[at] is not None:
            continue
        for which, (was, name, when) in enumerate(before):
            share = _shared(row[:4], was)
            if share > FACE_NAME_OVERLAP:
                wants.append((share, at, which, name, when))
    for _share, at, which, name, when in sorted(wants, key=lambda one: -one[0]):
        if found[at] is not None or which in claimed or name in taken:
            continue
        found[at] = name
        earned[at] = when
        claimed.add(which)
        taken.add(name)


def _shared(one, other) -> float:
    """How much two boxes share, over what they cover together."""
    left = max(one[0], other[0])
    top = max(one[1], other[1])
    right = min(one[0] + one[2], other[0] + other[2])
    bottom = min(one[1] + one[3], other[1] + other[3])
    if right <= left or bottom <= top:
        return 0.0
    both = (right - left) * (bottom - top)
    whole = one[2] * one[3] + other[2] * other[3] - both
    return both / whole if whole > 0 else 0.0


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/face/watch",
        vol.Required("entry_id"): str,
        vol.Optional("name"): str,
    }
)
@websocket_api.async_response
async def ws_face_watch(hass: HomeAssistant, connection, msg) -> None:
    """Where to watch a clip being looked at, as a signed URL.

    Signed and short-lived: an ``<img>`` cannot carry a bearer token, and
    a secret of our own would be a second thing to get right where Home
    Assistant already has one.
    """
    from homeassistant.components.http.auth import async_sign_path

    entry = hass.config_entries.async_get_entry(msg["entry_id"])
    name = msg.get("name")
    # No name is the door itself, live. A name is a recording, and it
    # goes through the same shape check every other clip command makes.
    if entry is None or (name is not None and not _well_formed(name)):
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_FOUND, "no such clip"
        )
        return
    path = (
        f"/api/imou_vd1_local/watch/{entry.entry_id}/{name}"
        if name is not None
        else f"/api/imou_vd1_local/live/{entry.entry_id}"
    )
    connection.send_result(
        msg["id"],
        {"url": async_sign_path(hass, path, timedelta(minutes=WATCH_MINUTES))},
    )


# -- the add-on, offered again where the config flow is long past --------------
#
# The same offer the config flow makes, in the same words and off the same
# measurement, for the owner who said no then or who set his peephole up
# before any of this existed. Both commands are an administrator's: one of
# them downloads eighty megabytes and starts a container.


@websocket_api.require_admin
@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/face/addon"})
@websocket_api.async_response
async def ws_addon(hass: HomeAssistant, connection, msg) -> None:
    """What the add-on is doing, in one word, and where it comes from."""
    from . import supervisor

    connection.send_result(
        msg["id"],
        {
            "state": await supervisor.async_state(hass),
            # Only an install that has just been tried has one of these;
            # asking is not trying, so there is nothing to report yet.
            "why": None,
            "repository": FACE_ADDON_REPOSITORY,
        },
    )


@websocket_api.require_admin
@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/face/addon/install"}
)
@websocket_api.async_response
async def ws_addon_install(hass: HomeAssistant, connection, msg) -> None:
    """Fetch it and start it. Minutes, and the page says so while it waits."""
    from . import supervisor

    if not supervisor.faces_possible(hass):
        # The page cannot show the button here, and a websocket is not a
        # screen: the command behind it is closed too.
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_ALLOWED, supervisor.NO_SUPERVISOR
        )
        return
    why = await supervisor.async_install(hass)
    connection.send_result(
        msg["id"],
        {
            "why": why,
            "state": await supervisor.async_state(hass),
            "repository": FACE_ADDON_REPOSITORY,
        },
    )


async def _wizard(hass: HomeAssistant):
    """The calibration module, imported off the event loop.

    Late, like everything that reaches the engine: it pulls in numpy by way
    of the readings it builds, and a Home Assistant whose owner never asks
    for face recognition should never pay for that import.
    """
    return await hass.async_add_import_executor_job(
        importlib.import_module, ".face.wizard", __package__
    )


# -- trying the recogniser on a clip already recorded --------------------------
#
# The debug page's other half. The live debug camera shows what the engine
# makes of somebody at the door; this shows what it would have made of
# somebody in a recording -- the same engine, the same thresholds, the same
# drawing, so that one algorithm is never looked at through two pictures.


@websocket_api.require_admin
@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/face/try",
        vol.Required("entry_id"): str,
        vol.Required("name"): str,
    }
)
@websocket_api.async_response
async def ws_face_try(hass: HomeAssistant, connection, msg) -> None:
    """Run the whole recogniser over one clip. Seconds, not instant."""
    entry = hass.config_entries.async_get_entry(msg["entry_id"])
    if entry is None:
        connection.send_error(msg["id"], websocket_api.ERR_NOT_FOUND, "no such entry")
        return
    recorder = await _recorder(hass, connection, msg)
    if recorder is None:
        return
    name = msg["name"]
    # The same two checks every other clip command makes, in the same
    # order: the shape of the name first, then that the file it leads to
    # is really under this recorder's own folder. A name off a wire that
    # reaches a path is the oldest hole there is.
    if not _well_formed(name):
        connection.send_error(
            msg["id"], websocket_api.ERR_INVALID_FORMAT, "not a clip name"
        )
        return
    root = recorder.root()
    # `_clip_exists`, the same one the other clip commands use: a second
    # copy of "is this really one of ours" is a second answer waiting to
    # disagree with the first.
    if not await hass.async_add_executor_job(_clip_exists, root, name):
        connection.send_error(msg["id"], websocket_api.ERR_NOT_FOUND, "no such clip")
        return
    trying = await hass.async_add_import_executor_job(
        importlib.import_module, ".face.trying", __package__
    )
    try:
        connection.send_result(
            msg["id"],
            await trying.on_clip(
                hass, entry, root / name,
                recorder.store.settings(entry.entry_id).get(
                    "clip_seconds"
                )
            ),
        )
    except trying.TryError as refused:
        connection.send_error(
            msg["id"], websocket_api.ERR_NOT_ALLOWED, str(refused)
        )

