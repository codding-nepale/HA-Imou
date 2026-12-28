"""The panel, and the commands its page uses to speak to the integration."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from homeassistant.components import websocket_api
from homeassistant.components.frontend import websocket_get_translations
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.translation import async_get_translations

from custom_components.imou_vd1_local import panel as panel_module
from custom_components.imou_vd1_local.const import DOMAIN
from custom_components.imou_vd1_local.panel import async_register_panel
from custom_components.imou_vd1_local.people import MAX_PHOTOS
from custom_components.imou_vd1_local.portrait import Models
from custom_components.imou_vd1_local.recorder import MEDIA_SUBDIR
from faces import FakeDetector, FakeEmbedder, blur, draw, jpeg, unit

CLIPS = ("2026-12-19/08-00-00.mp4", "2026-12-20/12-04-11.mp4")
# The clip folder is the device id slugified, never the device name: a name
# is not unique and does not stay put.
FOLDER = "dev1"


@pytest.fixture
async def media(hass, entry, tmp_path):
    """A loaded entry with its runtime, two clips on the disk, the door open."""
    hass.http = SimpleNamespace(async_register_static_paths=AsyncMock())
    with patch.object(panel_module.frontend, "async_register_built_in_panel"):
        await async_register_panel(hass)
    hass.config.media_dirs = {"local": str(tmp_path)}
    runtime = SimpleNamespace(
        stream=SimpleNamespace(async_prewarm=AsyncMock(return_value=True)),
        stream_url="http://127.0.0.1/main",
        assistant_url="http://127.0.0.1/assistant",
        coordinator=SimpleNamespace(
            device_id="DEV1",
            data=SimpleNamespace(device_name="Door Bell", sensors={"battery": {}}),
        ),
    )
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = runtime
    root = tmp_path / MEDIA_SUBDIR / FOLDER
    for name in CLIPS:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mp4data")
    return root


async def call(client, command, **payload):
    await client.send_json_auto_id({"type": f"{DOMAIN}/{command}", **payload})
    return await client.receive_json()


async def test_clips_lists_newest_first_with_a_media_url(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)
    reply = await call(client, "clips", entry_id=entry.entry_id)
    assert reply["success"]
    names = [c["name"] for c in reply["result"]]
    assert names == [CLIPS[1], CLIPS[0]]
    first = reply["result"][0]
    assert first["size"] == 7
    assert first["kept"] is False
    assert first["url"] == f"/media/local/{MEDIA_SUBDIR}/{FOLDER}/{CLIPS[1]}"
    assert first["when"].startswith("2026-12-20T12:04:11")


async def test_clips_keep_marks_a_clip(hass, hass_ws_client, entry, media):
    client = await hass_ws_client(hass)
    reply = await call(
        client, "clips/keep", entry_id=entry.entry_id, name=CLIPS[0], keep=True
    )
    assert reply["success"]
    listed = (await call(client, "clips", entry_id=entry.entry_id))["result"]
    assert {c["name"]: c["kept"] for c in listed} == {CLIPS[0]: True, CLIPS[1]: False}


async def test_clips_delete_removes_the_file_and_its_mark(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)
    await call(client, "clips/keep", entry_id=entry.entry_id, name=CLIPS[0], keep=True)
    reply = await call(client, "clips/delete", entry_id=entry.entry_id, name=CLIPS[0])
    assert reply["success"]
    assert not (media / CLIPS[0]).exists()
    assert not (media / "2026-12-19").exists()  # the empty day goes too
    assert (media / CLIPS[1]).exists()
    store = hass.data[f"{DOMAIN}_recording"]["store"]
    assert store.kept(entry.entry_id) == set()


@pytest.mark.parametrize(
    "name",
    [
        "../../secrets.yaml",
        "../dev1/2026-12-20/12-04-11.mp4",
        "/etc/passwd",
        "2026-12-20/../2026-12-19/08-00-00.mp4",
        "2026-12-20",
        "",
    ],
)
async def test_clips_delete_refuses_a_name_that_escapes_the_root(
    hass, hass_ws_client, entry, media, tmp_path, name
):
    secret = tmp_path / "secrets.yaml"
    secret.write_text("token: x")
    client = await hass_ws_client(hass)
    reply = await call(client, "clips/delete", entry_id=entry.entry_id, name=name)
    assert not reply["success"]
    assert reply["error"]["code"] == "invalid_format"
    assert secret.exists()
    assert all((media / c).exists() for c in CLIPS)


async def test_keep_refuses_a_name_that_escapes_the_root(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)
    reply = await call(
        client, "clips/keep", entry_id=entry.entry_id, name="../x.mp4", keep=True
    )
    assert reply["error"]["code"] == "invalid_format"


async def test_a_clip_gone_since_the_listing_answers_not_found(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)
    listed = (await call(client, "clips", entry_id=entry.entry_id))["result"]
    (media / listed[0]["name"]).unlink()  # the sweep got there first
    reply = await call(
        client, "clips/delete", entry_id=entry.entry_id, name=listed[0]["name"]
    )
    assert not reply["success"]
    assert reply["error"]["code"] == "not_found"


async def test_an_unknown_entry_answers_not_found(hass, hass_ws_client, media):
    client = await hass_ws_client(hass)
    reply = await call(client, "clips", entry_id="nope")
    assert reply["error"]["code"] == "not_found"


async def test_settings_set_requires_an_admin(
    hass, hass_ws_client, hass_read_only_access_token, entry, media
):
    client = await hass_ws_client(hass, hass_read_only_access_token)
    reply = await call(
        client, "settings/set", entry_id=entry.entry_id, changes={"enabled": True}
    )
    assert not reply["success"]
    assert reply["error"]["code"] == "unauthorized"
    store = hass.data.get(f"{DOMAIN}_recording", {}).get("store")
    assert store is None or store.settings(entry.entry_id)["enabled"] is False


async def test_clips_delete_requires_an_admin(
    hass, hass_ws_client, hass_read_only_access_token, entry, media
):
    client = await hass_ws_client(hass, hass_read_only_access_token)
    reply = await call(client, "clips/delete", entry_id=entry.entry_id, name=CLIPS[0])
    assert reply["error"]["code"] == "unauthorized"
    assert (media / CLIPS[0]).exists()


async def test_clips_keep_requires_an_admin(
    hass, hass_ws_client, hass_read_only_access_token, entry, media
):
    client = await hass_ws_client(hass, hass_read_only_access_token)
    reply = await call(
        client, "clips/keep", entry_id=entry.entry_id, name=CLIPS[0], keep=True
    )
    assert reply["error"]["code"] == "unauthorized"
    store = hass.data.get(f"{DOMAIN}_recording", {}).get("store")
    assert store is None or store.kept(entry.entry_id) == set()


async def test_a_name_with_other_scripts_digits_is_not_a_clip_name(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)
    name = "٢٠٢٦-١٢-٢٠/١٢-٠٤-١١.mp4"
    for command, extra in (("clips/keep", {"keep": True}), ("clips/delete", {})):
        reply = await call(client, command, entry_id=entry.entry_id, name=name, **extra)
        assert reply["error"]["code"] == "invalid_format"
    assert hass.data[f"{DOMAIN}_recording"]["store"].kept(entry.entry_id) == set()


async def test_a_symlinked_day_is_never_followed(
    hass, hass_ws_client, entry, media, tmp_path
):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    target = outside / "12-00-00.mp4"
    target.write_bytes(b"precious")
    (media / "2026-12-21").symlink_to(outside, target_is_directory=True)
    client = await hass_ws_client(hass)
    reply = await call(
        client, "clips/delete", entry_id=entry.entry_id, name="2026-12-21/12-00-00.mp4"
    )
    assert not reply["success"]
    assert target.read_bytes() == b"precious"


async def test_a_symlinked_clip_is_never_followed(
    hass, hass_ws_client, entry, media, tmp_path
):
    target = tmp_path / "secrets.yaml"
    target.write_bytes(b"precious")
    (media / "2026-12-20" / "13-00-00.mp4").symlink_to(target)
    client = await hass_ws_client(hass)
    reply = await call(
        client, "clips/delete", entry_id=entry.entry_id, name="2026-12-20/13-00-00.mp4"
    )
    assert not reply["success"]
    assert target.read_bytes() == b"precious"
    assert (media / "2026-12-20" / "13-00-00.mp4").is_symlink()


async def test_settings_get_does_not(
    hass, hass_ws_client, hass_read_only_access_token, entry, media
):
    client = await hass_ws_client(hass, hass_read_only_access_token)
    reply = await call(client, "settings/get", entry_id=entry.entry_id)
    assert reply["success"]
    assert reply["result"]["clip_seconds"] == 30
    for command in ("clips", "status"):
        assert (await call(client, command, entry_id=entry.entry_id))["success"]


async def test_settings_set_writes_and_returns_the_settings(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)
    reply = await call(
        client,
        "settings/set",
        entry_id=entry.entry_id,
        changes={"clip_seconds": 45, "enabled": True},
    )
    assert reply["success"]
    assert reply["result"]["clip_seconds"] == 45
    again = await call(client, "settings/get", entry_id=entry.entry_id)
    assert again["result"]["enabled"] is True


@pytest.mark.parametrize(
    "changes",
    [
        {"rm_rf": True},
        {"clip_seconds": 0},
        {"clip_seconds": 99999},
        {"clip_seconds": "30"},
        {"keep_days": -1},
        {"enabled": "yes"},
    ],
)
async def test_settings_set_refuses_what_makes_no_sense(
    hass, hass_ws_client, entry, media, changes
):
    client = await hass_ws_client(hass)
    reply = await call(client, "settings/set", entry_id=entry.entry_id, changes=changes)
    assert not reply["success"]
    assert reply["error"]["code"] == "invalid_format"


async def test_writing_settings_through_the_door_does_not_reload_the_entry(
    hass, hass_ws_client, entry, media
):
    # A recording in progress dies if the integration reloads.
    listener = AsyncMock()
    entry.add_update_listener(listener)
    client = await hass_ws_client(hass)
    reply = await call(
        client, "settings/set", entry_id=entry.entry_id, changes={"enabled": True}
    )
    assert reply["success"]
    await hass.async_block_till_done()
    listener.assert_not_called()


async def test_status_tells_what_the_recorder_tells_and_the_last_motion(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)
    reply = await call(client, "status", entry_id=entry.entry_id)
    assert reply["success"]
    assert reply["result"] == {
        "recording": False,
        "since": None,
        "missed": 0,
        "last_error": None,
        "last_error_at": None,
        "battery_cost": None,
        "last_motion": None,
    }
    # Nothing observed yet, so no figure: the page has to say so rather than
    # show a consumption nobody measured.
    assert reply["result"]["battery_cost"] is None
    panel_module.note_motion(hass, entry.entry_id)
    reply = await call(client, "status", entry_id=entry.entry_id)
    assert reply["result"]["last_motion"] is not None


async def test_entries_lists_the_loaded_peepholes(hass, hass_ws_client, entry, media):
    client = await hass_ws_client(hass)
    reply = await call(client, "entries")
    assert reply["success"]
    assert reply["result"] == [
        {
            "entry_id": entry.entry_id,
            "title": entry.title,
            "camera": None,
            "has_battery": True,
            "faces": True,
        }
    ]


async def test_the_panel_is_registered_once_for_the_instance(hass):
    hass.http = SimpleNamespace(async_register_static_paths=AsyncMock())
    with patch.object(panel_module.frontend, "async_register_built_in_panel") as register:
        await async_register_panel(hass)
        await async_register_panel(hass)
    assert register.call_count == 1
    assert hass.http.async_register_static_paths.await_count == 1
    kwargs = register.call_args.kwargs
    assert kwargs["component_name"] == "custom"
    assert kwargs["require_admin"] is False


async def test_a_retry_after_a_failed_registration_really_registers(hass):
    # The static paths fail, so the setup fails, so Home Assistant tries
    # again. A flag left standing would make the second attempt do nothing
    # and leave the instance with no page and no panel.js, saying nothing.
    hass.http = SimpleNamespace(
        async_register_static_paths=AsyncMock(side_effect=OSError("no path for you"))
    )
    with patch.object(panel_module.frontend, "async_register_built_in_panel"):
        with pytest.raises(OSError):
            await async_register_panel(hass)
    assert hass.data.get(panel_module.PANEL_REGISTERED) is False

    hass.http = SimpleNamespace(async_register_static_paths=AsyncMock())
    with patch.object(panel_module.frontend, "async_register_built_in_panel") as again:
        await async_register_panel(hass)
    assert again.call_count == 1


async def test_a_disabled_camera_is_not_offered_as_one(
    hass, hass_ws_client, entry, media
):
    registry = er.async_get(hass)
    camera = registry.async_get_or_create(
        "camera", DOMAIN, "judas", config_entry=entry, suggested_object_id="judas"
    )
    client = await hass_ws_client(hass)
    reply = await call(client, "entries")
    assert reply["result"][0]["camera"] == camera.entity_id

    registry.async_update_entity(
        camera.entity_id, disabled_by=er.RegistryEntryDisabler.USER
    )
    # It has no state at all now, so naming it would get past the page's
    # "there is no camera" guard and hand the live view nothing to play.
    assert hass.states.get(camera.entity_id) is None
    reply = await call(client, "entries")
    assert reply["result"][0]["camera"] is None


async def test_no_media_folder_is_said_to_the_page_in_words(
    hass, hass_ws_client, entry, media
):
    hass.config.media_dirs = {}
    client = await hass_ws_client(hass)
    asks = (
        ("clips", {}),
        ("clips/keep", {"name": CLIPS[0], "keep": True}),
        ("clips/delete", {"name": CLIPS[0]}),
    )
    for command, payload in asks:
        reply = await call(client, command, entry_id=entry.entry_id, **payload)
        assert reply["success"] is False
        # Not "Unknown error", which is what the page printed before and
        # what the recording half of this code never said.
        assert "media folder" in reply["error"]["message"]


async def test_a_directory_wearing_a_clips_name_is_not_deleted(
    hass, hass_ws_client, entry, media
):
    decoy = media / "2026-12-18" / "08-00-00.mp4"
    decoy.mkdir(parents=True)
    client = await hass_ws_client(hass)
    reply = await call(
        client, "clips/delete", entry_id=entry.entry_id, name="2026-12-18/08-00-00.mp4"
    )
    assert reply["error"]["code"] == "not_found"
    assert decoy.is_dir()


async def test_keeping_a_directory_wearing_a_clips_name_is_refused(
    hass, hass_ws_client, entry, media
):
    decoy = media / "2026-12-18" / "08-00-00.mp4"
    decoy.mkdir(parents=True)
    client = await hass_ws_client(hass)
    reply = await call(
        client,
        "clips/keep",
        entry_id=entry.entry_id,
        name="2026-12-18/08-00-00.mp4",
        keep=True,
    )
    assert reply["error"]["code"] == "not_found"


# -- the face recognition settings --------------------------------------------- #


async def test_the_face_settings_start_switched_off_and_at_their_defaults(
    hass, hass_ws_client, entry, media
):
    """Off by default, and the two thresholds are the design's own numbers."""
    client = await hass_ws_client(hass)
    reply = await call(client, "settings/get", entry_id=entry.entry_id)
    settings = reply["result"]
    assert settings["face_enabled"] is False
    assert settings["face_certain"] == 45
    assert settings["face_doubt"] == 36
    assert settings["face_accept_undetermined"] is False


@pytest.mark.parametrize(
    "changes",
    [
        {"face_certain": 101},
        {"face_certain": 0},
        {"face_doubt": 101},
        {"face_doubt": 0},
        {"face_certain": "most of the time"},
        {"face_certain": True},
        {"face_enabled": "yes"},
        {"face_accept_undetermined": 1},
    ],
)
async def test_a_face_setting_that_makes_no_sense_is_refused(
    hass, hass_ws_client, entry, media, changes
):
    client = await hass_ws_client(hass)
    reply = await call(client, "settings/set", entry_id=entry.entry_id, changes=changes)
    assert not reply["success"]
    assert reply["error"]["code"] == "invalid_format"


@pytest.mark.parametrize(
    "changes",
    [
        {"face_detect_threshold": 0.29},  # under the floor
        {"face_detect_threshold": 1.01},
        {"face_detect_threshold": "half"},
        {"face_detect_threshold": True},  # a bool is not a threshold
        {"face_detect_size": 224},  # not a size the detector runs
        {"face_detect_size": 320.0},
        {"face_detect_size": True},
        # The evidence is written by a measurement and by nothing else.
        {"face_detect_calibration": {"at": "2026-12-26T14:02:11+01:00"}},
        {"face_detect_calibration": None},
    ],
)
async def test_a_calibration_setting_that_makes_no_sense_is_refused(
    hass, hass_ws_client, entry, media, changes
):
    client = await hass_ws_client(hass)
    reply = await call(client, "settings/set", entry_id=entry.entry_id, changes=changes)
    assert not reply["success"]
    assert reply["error"]["code"] == "invalid_format"


@pytest.mark.parametrize(
    "changes", [{"face_detect_threshold": 0.62}, {"face_detect_size": 640}]
)
async def test_setting_a_calibrated_number_by_hand_clears_its_evidence(
    hass, hass_ws_client, entry, media, changes
):
    """A number somebody typed must not wear the proof of a measured one.

    The page would otherwise go on printing "mesuré le 26/12 à votre porte"
    under a figure nobody measured, which is the one thing a calibration
    exists to stop.
    """
    from custom_components.imou_vd1_local.recorder import async_recorder_for

    client = await hass_ws_client(hass)
    recorder = await async_recorder_for(
        hass, hass.data[DOMAIN][entry.entry_id], entry.entry_id
    )
    await recorder.store.async_set(
        entry.entry_id,
        {
            "face_detect_threshold": 0.465,
            "face_detect_size": 320,
            "face_detect_calibration": {"at": "2026-12-26T14:02:11+01:00"},
        },
    )

    reply = await call(client, "settings/set", entry_id=entry.entry_id, changes=changes)

    assert reply["success"]
    assert reply["result"]["face_detect_calibration"] is None


async def test_the_other_settings_leave_a_calibration_alone(
    hass, hass_ws_client, entry, media
):
    from custom_components.imou_vd1_local.recorder import async_recorder_for

    client = await hass_ws_client(hass)
    recorder = await async_recorder_for(
        hass, hass.data[DOMAIN][entry.entry_id], entry.entry_id
    )
    evidence = {"at": "2026-12-26T14:02:11+01:00"}
    await recorder.store.async_set(
        entry.entry_id,
        {
            "face_detect_threshold": 0.465,
            "face_detect_calibration": evidence,
            # Measured too, so that the clearing below is a change and not
            # a value that was already empty.
            "face_naming_calibration": {"at": "2026-12-27T19:00:00+01:00"},
        },
    )

    reply = await call(
        client, "settings/set", entry_id=entry.entry_id, changes={"face_doubt": 40}
    )

    # A naming bar set by hand clears the naming calibration and nothing
    # else: the detector's own evidence is about another question.
    assert reply["result"]["face_detect_calibration"] == evidence
    assert reply["result"]["face_naming_calibration"] is None


async def test_a_doubt_threshold_at_or_above_the_certain_one_is_refused(
    hass, hass_ws_client, entry, media
):
    """The band between them is the whole point.

    Equal thresholds leave no band at all, and a doubt above certain inverts
    it: a face would be asked about *because* it matched well. Neither
    raises anything on its own, so the refusal has to happen here.
    """
    client = await hass_ws_client(hass)
    for changes in ({"face_doubt": 75, "face_certain": 75}, {"face_doubt": 80, "face_certain": 60}):
        reply = await call(
            client, "settings/set", entry_id=entry.entry_id, changes=changes
        )
        assert not reply["success"], changes
        assert "face_doubt" in reply["error"]["message"]


async def test_the_two_thresholds_are_judged_together_even_when_one_is_sent(
    hass, hass_ws_client, entry, media
):
    """The half that matters.

    A page sends only what the owner touched. Judging the change on its own
    would let a doubt of 90 past a stored certain of 75, because each number
    is fine by itself — it is the pair that is wrong.
    """
    client = await hass_ws_client(hass)
    reply = await call(
        client, "settings/set", entry_id=entry.entry_id, changes={"face_doubt": 90}
    )
    assert not reply["success"]
    assert "face_doubt" in reply["error"]["message"]


async def test_a_face_setting_the_pair_allows_is_saved(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)
    reply = await call(
        client,
        "settings/set",
        entry_id=entry.entry_id,
        changes={"face_enabled": True, "face_certain": 90, "face_doubt": 60},
    )
    assert reply["success"]
    assert reply["result"]["face_certain"] == 90
    assert reply["result"]["face_doubt"] == 60


# -- the people, and the photographs behind them -------------------------------
#
# The models are not published, so the two the gate needs are stood in for
# here -- except where the point is exactly what happens when there are none,
# which is what every installation does today.


@pytest.fixture
def faces(hass, tmp_path):
    """A configuration directory of this test's own to keep faces in."""
    hass.config.config_dir = str(tmp_path / "config")
    return tmp_path / "config"


@pytest.fixture
def models(hass, faces):
    """A detector and an embedder that answer for the drawn portrait."""
    frame, face = draw()
    shelf = {"detector": FakeDetector(face), "embedder": FakeEmbedder()}
    hass.data[panel_module.FACE_MODELS_DATA] = {
        "models": Models(detector=shelf["detector"], embedder=shelf["embedder"]),
        "why": None,
    }
    return shelf


def _photo(frame=None) -> str:
    if frame is None:
        frame, _ = draw()
    return base64.b64encode(jpeg(frame)).decode("ascii")


async def _person(client, name="Raphaël"):
    reply = await call(client, "people/add", name=name)
    assert reply["success"], reply
    return reply["result"]


async def _enrol(client, person_id, frame=None):
    return await call(
        client, "people/photo/add", person_id=person_id, image=_photo(frame)
    )


async def test_nobody_is_enrolled_to_begin_with(hass, hass_ws_client, entry, media, faces):
    client = await hass_ws_client(hass)
    reply = await call(client, "people")
    assert reply["success"]
    assert reply["result"]["people"] == []
    assert reply["result"]["limits"]["photos"] == MAX_PHOTOS


async def test_with_no_models_the_page_is_told_before_it_offers_to_check(
    hass, hass_ws_client, entry, media, faces
):
    """The tab has to be able to say it up front, not only after a refusal.

    Nothing is published under the model URLs yet, so this is the answer
    every installation gets today, and the page says so where a photograph
    would be chosen.
    """
    client = await hass_ws_client(hass)
    reply = await call(client, "people")
    assert reply["result"]["models"] == {"ready": False, "why": "no_models"}


async def test_a_person_is_added_and_listed(hass, hass_ws_client, entry, media, faces):
    client = await hass_ws_client(hass)
    person = await _person(client)
    assert person["name"] == "Raphaël"
    assert person["photos"] == []
    listed = (await call(client, "people"))["result"]["people"]
    assert [p["id"] for p in listed] == [person["id"]]


@pytest.mark.parametrize("name", ["", "   ", "x" * 65, "a\x00b", 7, None])
async def test_a_name_that_is_not_a_name_is_refused(
    hass, hass_ws_client, entry, media, faces, name
):
    client = await hass_ws_client(hass)
    reply = await call(client, "people/add", name=name)
    assert not reply["success"]
    assert reply["error"]["code"] == "invalid_format"
    assert (await call(client, "people"))["result"]["people"] == []


async def test_a_photograph_that_cannot_be_checked_is_not_kept(
    hass, hass_ws_client, entry, media, faces
):
    """No models, no check, no photograph. Said, and not silently accepted."""
    client = await hass_ws_client(hass)
    person = await _person(client)
    reply = await _enrol(client, person["id"])
    assert reply["success"], reply
    assert reply["result"]["accepted"] is False
    assert reply["result"]["why"] == "no_models"
    assert reply["result"]["failed"] == []
    listed = (await call(client, "people"))["result"]["people"]
    assert listed[0]["photos"] == []
    assert not list((faces / DOMAIN / "faces").rglob("*.jpg"))


async def test_a_good_photograph_is_kept_with_its_readings_and_a_thumbnail(
    hass, hass_ws_client, entry, media, faces, models
):
    client = await hass_ws_client(hass)
    person = await _person(client)
    reply = await _enrol(client, person["id"])
    assert reply["success"], reply
    assert reply["result"]["accepted"] is True, reply["result"]["failed"]
    assert reply["result"]["why"] is None
    # The readings behind the verdict, not only the verdict.
    assert reply["result"]["measured"]["sharp"]["value"] > 0

    listed = (await call(client, "people"))["result"]["people"]
    photos = listed[0]["photos"]
    assert len(photos) == 1
    assert photos[0]["thumbnail"].startswith("data:image/jpeg;base64,")
    assert photos[0]["measured"]["size"]["bar"] == 112
    # A vector is biometric data and the browser has no use for one.
    assert "embedding" not in json.dumps(listed)
    kept = list((faces / DOMAIN / "faces").rglob("*.jpg"))
    assert len(kept) == 2  # the photograph and its thumbnail


async def test_a_photograph_that_fails_the_gate_is_refused_by_name_and_not_kept(
    hass, hass_ws_client, entry, media, faces, models
):
    client = await hass_ws_client(hass)
    person = await _person(client)
    frame, _ = draw()
    reply = await _enrol(client, person["id"], blur(frame, 6.0))
    assert reply["success"]
    assert reply["result"]["accepted"] is False
    assert "sharp" in reply["result"]["failed"]
    assert reply["result"]["why"] is None  # it was checked, and found wanting
    listed = (await call(client, "people"))["result"]["people"]
    assert listed[0]["photos"] == []
    assert not list((faces / DOMAIN / "faces").rglob("*.jpg"))


async def test_a_second_photograph_is_held_against_the_first(
    hass, hass_ws_client, entry, media, faces, models
):
    """Somebody else's face, offered under a name already enrolled."""
    client = await hass_ws_client(hass)
    person = await _person(client)
    assert (await _enrol(client, person["id"]))["result"]["accepted"] is True
    models["embedder"].given = unit(0.0, 1.0)  # another person entirely
    reply = await _enrol(client, person["id"])
    assert reply["result"]["accepted"] is False
    assert "agrees" in reply["result"]["failed"]
    assert len((await call(client, "people"))["result"]["people"][0]["photos"]) == 1


async def test_a_photograph_for_somebody_who_is_not_enrolled(
    hass, hass_ws_client, entry, media, faces, models
):
    client = await hass_ws_client(hass)
    reply = await _enrol(client, "a" * 32)
    assert reply["error"]["code"] == "not_found"


@pytest.mark.parametrize(
    "person_id",
    ["", "..", "../../etc", "a" * 31, "a" * 33, "A" * 32, "../" + "a" * 29, "a/b"],
)
async def test_an_id_that_is_not_an_id_is_refused_by_every_command(
    hass, hass_ws_client, entry, media, faces, models, person_id
):
    """The same bad id at every door that takes one."""
    client = await hass_ws_client(hass)
    person = await _person(client)
    await _enrol(client, person["id"])
    photo = (await call(client, "people"))["result"]["people"][0]["photos"][0]

    asks = (
        ("people/remove", {"person_id": person_id}),
        ("people/photo/add", {"person_id": person_id, "image": _photo()}),
        ("people/photo/remove", {"person_id": person_id, "photo_id": photo["id"]}),
        ("people/photo/remove", {"person_id": person["id"], "photo_id": person_id}),
    )
    for command, payload in asks:
        reply = await call(client, command, **payload)
        assert not reply["success"], (command, person_id)
        assert reply["error"]["code"] == "invalid_format", (command, person_id)
    # And the real person came through it untouched.
    listed = (await call(client, "people"))["result"]["people"]
    assert len(listed) == 1 and len(listed[0]["photos"]) == 1


@pytest.mark.parametrize(
    "image",
    [
        "not base64 at all!",
        "data:image/jpeg;base64,/9j/4AAQ",
        "////",  # base64, but nothing a decoder will take
        "",
    ],
)
async def test_what_is_not_a_picture_is_refused(
    hass, hass_ws_client, entry, media, faces, models, image
):
    client = await hass_ws_client(hass)
    person = await _person(client)
    reply = await call(
        client, "people/photo/add", person_id=person["id"], image=image
    )
    if reply["success"]:
        # A decoder may take it and find nothing in it: either way, refused.
        assert reply["result"]["accepted"] is False
        assert reply["result"]["why"] == "not_an_image"
    else:
        assert reply["error"]["code"] == "invalid_format"
    assert not list((faces / DOMAIN / "faces").rglob("*.jpg"))


async def test_a_picture_too_big_to_arrive_is_refused_before_it_is_read(
    hass, hass_ws_client, entry, media, faces, models
):
    """Bounded at the door, not after it has been decoded in the house."""
    client = await hass_ws_client(hass)
    person = await _person(client)
    huge = "A" * (panel_module.MAX_IMAGE_BASE64 + 4)
    reply = await call(
        client, "people/photo/add", person_id=person["id"], image=huge
    )
    assert not reply["success"]
    assert reply["error"]["code"] == "invalid_format"
    assert "too" in reply["error"]["message"]


async def test_a_photograph_is_removed_from_the_list_and_from_the_disk(
    hass, hass_ws_client, entry, media, faces, models
):
    client = await hass_ws_client(hass)
    person = await _person(client)
    await _enrol(client, person["id"])
    photo = (await call(client, "people"))["result"]["people"][0]["photos"][0]

    reply = await call(
        client, "people/photo/remove", person_id=person["id"], photo_id=photo["id"]
    )
    assert reply["success"]
    assert (await call(client, "people"))["result"]["people"][0]["photos"] == []
    assert not list((faces / DOMAIN / "faces").rglob("*.jpg"))


async def test_a_photograph_already_gone_answers_not_found(
    hass, hass_ws_client, entry, media, faces, models
):
    client = await hass_ws_client(hass)
    person = await _person(client)
    await _enrol(client, person["id"])
    photo = (await call(client, "people"))["result"]["people"][0]["photos"][0]
    payload = {"person_id": person["id"], "photo_id": photo["id"]}
    assert (await call(client, "people/photo/remove", **payload))["success"]
    assert (await call(client, "people/photo/remove", **payload))["error"][
        "code"
    ] == "not_found"


async def test_removing_a_person_takes_their_faces_off_the_disk(
    hass, hass_ws_client, entry, media, faces, models
):
    """Deleting means deleting: the vector and the pixels, both."""
    client = await hass_ws_client(hass)
    person = await _person(client)
    await _enrol(client, person["id"])
    assert list((faces / DOMAIN / "faces").rglob("*.jpg"))

    reply = await call(client, "people/remove", person_id=person["id"])
    assert reply["success"]
    assert (await call(client, "people"))["result"]["people"] == []
    assert not list((faces / DOMAIN / "faces").rglob("*.jpg"))
    assert not (faces / DOMAIN / "faces" / person["id"]).exists()
    reply = await call(client, "people/remove", person_id=person["id"])
    assert reply["error"]["code"] == "not_found"


async def test_a_record_that_could_not_be_read_is_said_and_locks_every_change(
    hass, hass_ws_client, entry, media, faces, models
):
    """The page must be able to tell an empty list from a lost one.

    Nothing may be written while the record is unreadable, because the save
    would name only whoever was added since and every folder it did not
    mention would be swept at the next restart. The page is told which of
    the two it is looking at, in one word it has a sentence for.
    """
    client = await hass_ws_client(hass)
    person = await _person(client)
    await _enrol(client, person["id"])
    photo = (await call(client, "people"))["result"]["people"][0]["photos"][0]
    assert (await call(client, "people"))["result"]["record"] == {"readable": True}

    # The record goes bad under a running instance, as a restore or a
    # half-written file would leave it.
    store = hass.data[panel_module.PEOPLE_DATA]["store"]
    store._readable = False

    listed = await call(client, "people")
    assert listed["result"]["record"] == {"readable": False}
    for command, payload in (
        ("people/add", {"name": "Someone"}),
        ("people/remove", {"person_id": person["id"]}),
        ("people/photo/add", {"person_id": person["id"], "image": _photo()}),
        (
            "people/photo/remove",
            {"person_id": person["id"], "photo_id": photo["id"]},
        ),
    ):
        reply = await call(client, command, **payload)
        assert not reply["success"], command
        assert reply["error"]["message"] == "record_unreadable", command
    # And not one of them touched the disk on the way to being refused.
    assert len(list((faces / DOMAIN / "faces").rglob("*.jpg"))) == 2


async def test_every_face_command_is_an_administrators(
    hass, hass_ws_client, hass_read_only_access_token, entry, media, faces, models
):
    """Who is enrolled is as much a secret as the faces themselves."""
    admin = await hass_ws_client(hass)
    person = await _person(admin)
    await _enrol(admin, person["id"])
    photo = (await call(admin, "people"))["result"]["people"][0]["photos"][0]

    client = await hass_ws_client(hass, hass_read_only_access_token)
    asks = (
        ("people", {}),
        ("people/add", {"name": "intruder"}),
        ("people/remove", {"person_id": person["id"]}),
        ("people/photo/add", {"person_id": person["id"], "image": _photo()}),
        ("people/photo/remove", {"person_id": person["id"], "photo_id": photo["id"]}),
        # Measuring the door, and fitting a distance to it, are the same
        # kind of work as setting the threshold by hand.
        (
            "face/calibrate/distance",
            {"entry_id": "any", "near_metres": 0.4, "far_metres": 6.0},
        ),
        ("face/calibrate/distance/forget", {"entry_id": "any"}),
        # And measuring how sure the door must be before it says a name:
        # it reads every clip and compares every face with the household.
        ("face/calibrate/naming", {"entry_id": "any"}),
        ("face/calibrate/naming/accept", {"entry_id": "any"}),
        # Installing an add-on is an administrator's errand anywhere in
        # Home Assistant, and this one downloads eighty megabytes.
        ("face/addon", {}),
        ("face/addon/install", {}),
        # Watching the engine work on a recording of the landing is the
        # same kind of looking as everything else behind this door.
        ("face/watch", {"entry_id": "any", "name": "2026-12-27/10-31-06.mp4"}),
        # A face off the peephole is a photograph like any other, and is
        # kept behind the same door.
        (
            "people/photo/from_sighting",
            {
                "entry_id": "any",
                "person_id": person["id"],
                "sighting": "any",
            },
        ),
    )
    for command, payload in asks:
        reply = await call(client, command, **payload)
        assert reply["error"]["code"] == "unauthorized", command
    # Nothing of it happened: the person, the photograph and the file stand.
    listed = (await call(admin, "people"))["result"]["people"]
    assert len(listed) == 1 and len(listed[0]["photos"]) == 1
    assert len(list((faces / DOMAIN / "faces").rglob("*.jpg"))) == 2


async def test_the_entry_listing_says_whether_an_add_on_can_exist_here(
    hass, hass_ws_client, entry, media, no_supervisor
):
    """What the page hangs the whole feature on.

    It travels with the listing rather than with the settings because the
    listing is the first thing the page is told -- and because on such an
    installation the settings have no face key in them to read an answer
    off at all.
    """
    client = await hass_ws_client(hass)
    assert (await call(client, "entries"))["result"][0]["faces"] is False


async def test_the_entry_listing_says_so_where_one_can(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)
    assert (await call(client, "entries"))["result"][0]["faces"] is True


async def test_the_page_can_ask_what_the_add_on_is_doing(
    hass, hass_ws_client, entry, media
):
    """One word, and the address, which is what the page needs to say both
    the offer and the one thing the owner may have to do by hand."""
    from custom_components.imou_vd1_local import supervisor
    from custom_components.imou_vd1_local.const import FACE_ADDON_REPOSITORY

    client = await hass_ws_client(hass)
    with patch.object(
        supervisor, "async_state", AsyncMock(return_value=supervisor.NOT_INSTALLED)
    ):
        reply = await call(client, "face/addon")
    assert reply["result"] == {
        "state": "not_installed",
        "why": None,
        "repository": FACE_ADDON_REPOSITORY,
    }


async def test_installing_from_the_page_says_what_came_of_it(
    hass, hass_ws_client, entry, media
):
    """Including when nothing did: a named reason the page has words for,
    never an error the owner has to read a traceback for."""
    from custom_components.imou_vd1_local import supervisor

    client = await hass_ws_client(hass)
    with (
        patch.object(
            supervisor,
            "async_install",
            AsyncMock(return_value=supervisor.REPOSITORY_REFUSED),
        ),
        patch.object(
            supervisor,
            "async_state",
            AsyncMock(return_value=supervisor.NOT_INSTALLED),
        ),
    ):
        reply = await call(client, "face/addon/install")
    assert reply["result"]["why"] == "repository_refused"
    assert reply["result"]["state"] == "not_installed"


async def test_installing_from_the_page_is_refused_where_there_is_no_supervisor(
    hass, hass_ws_client, entry, media, no_supervisor
):
    """The page cannot show the button there, and the command behind it
    must not be reachable either: a websocket is not a screen."""
    from custom_components.imou_vd1_local import supervisor

    client = await hass_ws_client(hass)
    with patch.object(supervisor, "async_install", AsyncMock()) as install:
        reply = await call(client, "face/addon/install")
    install.assert_not_awaited()
    assert reply["error"]["code"] == "not_allowed"


async def test_a_model_that_cannot_be_run_is_said_and_nothing_is_kept(
    hass, hass_ws_client, entry, media, faces
):
    """A broken model is this machine's problem, not the photograph's."""
    frame, face = draw()

    class Broken:
        def faces(self, frame):
            raise ValueError("is this YuNet, at this input size?")

    hass.data[panel_module.FACE_MODELS_DATA] = {
        "models": Models(detector=Broken(), embedder=FakeEmbedder()),
        "why": None,
    }
    client = await hass_ws_client(hass)
    person = await _person(client)
    reply = await _enrol(client, person["id"])
    assert reply["result"]["accepted"] is False
    assert reply["result"]["why"] == "engine_failed"
    assert not list((faces / DOMAIN / "faces").rglob("*.jpg"))


async def test_models_that_cannot_be_opened_are_said_as_that_and_not_as_absent(
    hass, hass_ws_client, entry, media, faces
):
    """Two kinds of "no models", and the owner can act on only one of them.

    Not installed is a download. Installed and unopenable is a damaged file
    on this machine. The gate itself cannot tell them apart -- it was simply
    handed none -- so the better answer has to come from here.
    """
    hass.data[panel_module.FACE_MODELS_DATA] = {
        "models": None,
        "why": "models_unreadable",
    }
    client = await hass_ws_client(hass)
    assert (await call(client, "people"))["result"]["models"] == {
        "ready": False,
        "why": "models_unreadable",
    }
    person = await _person(client)
    reply = await _enrol(client, person["id"])
    assert reply["result"]["accepted"] is False
    assert reply["result"]["why"] == "models_unreadable"


def test_models_that_are_not_there_are_told_apart_from_models_that_are_broken(
    tmp_path,
):
    """The guard's own reading of whether it can guard, both ways.

    Read off the real lookup, not a stand-in: this is the one path that will
    run on every installation until the weights are published.
    """
    assert panel_module._open_models(tmp_path / "nothing") == (None, "no_models")

    half = tmp_path / "half"
    (half / "yunet").mkdir(parents=True)
    (half / "yunet" / "graph.json").write_text("{}")
    assert panel_module._open_models(half) == (None, "no_models")

    whole = tmp_path / "whole"
    for name in panel_module.FACE_MODEL_NAMES:
        (whole / name).mkdir(parents=True)
        (whole / name / "graph.json").write_text("not a graph")
        (whole / name / "weights.npz").write_bytes(b"not an archive")
    # Every file is there and not one of them can be read: that is a
    # different sentence on the page, and a different thing to do about it.
    assert panel_module._open_models(whole) == (None, "models_unreadable")


async def test_the_photographs_of_one_person_are_bounded(
    hass, hass_ws_client, entry, media, faces, models
):
    client = await hass_ws_client(hass)
    person = await _person(client)
    for _ in range(MAX_PHOTOS):
        assert (await _enrol(client, person["id"]))["result"]["accepted"] is True
    reply = await _enrol(client, person["id"])
    assert not reply["success"]
    assert reply["error"]["code"] == "invalid_format"
    assert "too_many_photos" in reply["error"]["message"]


async def test_a_photograph_over_the_bound_is_refused_before_the_models_run(
    hass, hass_ws_client, entry, media, faces
):
    """The bound is held twice, and the first time is the one that matters.

    The store refuses an over-full person as well, so the photograph is
    never written either way -- which is why a test that only reads the
    error cannot tell the two apart. The difference is the work done before
    the refusal: without the earlier check a caller can spend a decode and
    a run of both models, over and over, on photographs that were never
    going to be kept.
    """
    frame, face = draw()
    runs = []

    class Counted(FakeDetector):
        def faces(self, frame):
            runs.append(1)
            return super().faces(frame)

    hass.data[panel_module.FACE_MODELS_DATA] = {
        "models": Models(detector=Counted(face), embedder=FakeEmbedder()),
        "why": None,
    }
    client = await hass_ws_client(hass)
    person = await _person(client)
    for _ in range(MAX_PHOTOS):
        assert (await _enrol(client, person["id"]))["result"]["accepted"] is True
    assert len(runs) == MAX_PHOTOS

    reply = await _enrol(client, person["id"])

    assert not reply["success"]
    assert "too_many_photos" in reply["error"]["message"]
    # Not one more run of the detector: the refusal came first.
    assert len(runs) == MAX_PHOTOS


# -- the words the page shows --------------------------------------------------
#
# They live where the rest of the integration's words live: a "panel" section
# of strings.json and of translations/<language>.json, served to the browser
# by Home Assistant itself. These tests are pointed at those files, because
# that is now the source of truth; what panel.js keeps is a floor, and the
# floor is checked against English rather than trusted.


INTEGRATION = Path(__file__).parents[1] / "custom_components/imou_vd1_local"
PAGE = INTEGRATION / "frontend/panel.js"
TRANSLATIONS = INTEGRATION / "translations"
# English and French are written by the people who wrote the integration. The
# other thirteen belong to whoever speaks them, and are left alone: a machine
# translation nobody can read is worse than the English they fall back to.
# English and French are the two the integration was written in. The owner
# asked for the other thirteen to be filled in as well, against the earlier
# rule that an unread translation is worse than the English behind it -- so
# they are now held to the same standard rather than left alone: every key
# English has, none English has not, nothing blank, and the same {holes}.
FILLED = (
    "en", "fr", "cs", "da", "de", "es", "it", "nb", "nl", "pl", "pt", "ru",
    "sk", "sv", "zh-Hans",
)
# What Home Assistant flattens a section's keys to before the browser sees them.
PREFIX = f"component.{DOMAIN}.panel."


def _panel_words(language):
    """The page's words for one language, as the integration ships them."""
    file = TRANSLATIONS / f"{language}.json"
    return json.loads(file.read_text(encoding="utf-8")).get("panel", {})


def _page():
    return PAGE.read_text(encoding="utf-8")


def _floor():
    """The English the page carries for when it cannot be told any.

    Written out as plain JSON inside panel.js precisely so that it can be
    read back here and compared, key for key, with the file a translator
    edits. A floor that has drifted from English is a floor that shows the
    owner something nobody wrote.
    """
    page = _page()
    body = page.split("const FLOOR = ", 1)[1].split("\n  };", 1)[0] + "\n}"
    return json.loads(body)


def _settings_offered():
    """Every setting the page puts on a form, read off the page itself.

    Over the whole file, because there is more than one form now: the face
    settings moved to a tab of their own. Reading one form would leave the
    other's wording held to nothing at all, which is exactly the hole this
    test exists to close.
    """
    page = _page()
    names = re.findall(r'name: "([a-z_]+)", selector', page)
    names += re.findall(r'number\("([a-z_]+)"', page)
    return names


def _schema_names(constant):
    """The settings one tab's form offers, by name, in order."""
    body = _page().split(f"const {constant} = [", 1)[1].split("];", 1)[0]
    return re.findall(r'"([a-z_]+)"', body)


def test_the_face_settings_left_the_general_list_for_the_tab_about_faces():
    """Five settings about faces, in the middle of a list about recording.

    That is what the owner was looking at when he asked for a tab of their
    own, so the move is pinned here: the general form must no longer carry
    one of them, and the faces form must carry all five.
    """
    general = _schema_names("GENERAL_SETTINGS")
    faces = _schema_names("FACE_SETTINGS")
    assert [name for name in general if name.startswith("face_")] == []
    assert faces == [
        "face_enabled",
        "face_certain",
        "face_doubt",
        "face_accept_undetermined",
        "face_debug",
    ]
    # And between them they still offer every setting the integration keeps,
    # so that moving them did not quietly drop one off the page -- bar the
    # five a calibration owns. Those are not form rows: two of them are
    # measured at the door and shown with the evidence behind them, two
    # *are* that evidence, which the page may never write at all, and the
    # last is the distance fitted from the same two stands.
    #
    # The two naming bars are not here: they stay form rows, because an
    # owner may always set them by hand -- what the measurement adds is a
    # proposal and the proof behind it, and typing one clears that proof.
    from custom_components.imou_vd1_local.store import DEFAULT_SETTINGS

    measured = {
        "face_detect_threshold",
        "face_detect_size",
        "face_detect_calibration",
        "face_naming_calibration",
        "face_distance_fit",
    }
    assert measured < set(DEFAULT_SETTINGS)
    assert set(general) | set(faces) == set(DEFAULT_SETTINGS) - measured
    # Every name in those two lists is a control the page can really build:
    # one named in a list and missing from the table would reach ha-form as
    # nothing at all, which is a blank form and no error anywhere.
    assert set(general) | set(faces) == set(_settings_offered()) - measured


def _placeholders(text):
    return set(re.findall(r"\{(\w+)\}", text))


def _keys(words, prefix=""):
    """Every key in a translation file, at every depth, dotted."""
    found = set()
    for key, value in words.items():
        found.add(prefix + key)
        if isinstance(value, dict):
            found |= _keys(value, f"{prefix}{key}.")
    return found


def _words_request(language):
    """The message panel.js sends for its words, read off panel.js.

    Read rather than written out here, so that the schema it is handed to
    and the websocket it is sent down are judging the page's own message and
    not a copy of it that could stay right while the page went wrong.
    """
    ask = _page().split("function wordsRequest(language) {", 1)[1].split("}", 1)[0]
    # The user's own language, never one chosen here.
    assert "language," in ask, ask
    assert "integration: DOMAIN" in ask, "the page must ask for this integration only"
    return {
        "type": re.search(r'type: "([^"]+)"', ask).group(1),
        "language": language,
        "category": re.search(r'category: "([^"]+)"', ask).group(1),
        "integration": DOMAIN,
    }


def test_every_setting_on_the_page_is_named_in_both_languages():
    """A setting whose wording is filed under the wrong key shows its key.

    The page asks for a setting's label as ``set_<name>`` and its hint as
    ``set_<name>_hint``. File the wording under the bare name and nothing
    errors: the owner is simply shown ``set_face_enabled`` where the label
    belongs, and no hint at all. That is how five settings shipped once, so
    the check is over every setting the page offers rather than over the one
    that happened to be noticed -- and it is pointed at the translation
    files, which are now where the wording lives.
    """
    names = _settings_offered()
    assert len(names) >= 15, f"only found {names}"

    missing = [
        f"{language}:{key}"
        for language in FILLED
        for name in names
        for key in (f"set_{name}", f"set_{name}_hint")
        if not _panel_words(language).get(key)
    ]
    assert not missing, f"not worded in both languages: {missing}"


def test_the_two_written_languages_say_the_same_things():
    """A key added to one language and forgotten in the other.

    English alone would leave a French page half in English; French alone
    would be a string no English reader ever sees, which is how a typo in a
    key survives. The placeholders have to match too: Home Assistant checks
    them when it lays a language over English and drops any key whose
    placeholders differ, so a French "{temps}" would not be wrong on the
    screen -- it would be silently absent from it.
    """
    english, french = _panel_words("en"), _panel_words("fr")
    assert english, "no panel section in en.json"
    assert set(english) == set(french), {
        "only in English": sorted(set(english) - set(french)),
        "only in French": sorted(set(french) - set(english)),
    }
    differ = {
        key: (_placeholders(english[key]), _placeholders(french[key]))
        for key in english
        if _placeholders(english[key]) != _placeholders(french[key])
    }
    assert not differ, differ


def test_the_page_can_say_every_word_with_no_answer_from_home_assistant():
    """The floor in panel.js covers English exactly.

    It is what the page shows while the strings are in flight and if they
    never come. A key that English has and the floor has not is a raw
    ``set_keep_days`` on the screen of anybody whose websocket hiccuped; a
    key the floor has and English has not is wording no translator can
    reach.
    """
    assert _floor() == _panel_words("en")


def test_the_page_keeps_no_table_of_its_own_in_any_other_language():
    """One source of truth, or the two drift and only one is translatable.

    French in panel.js would be a second table: edited in the file no
    translator opens, and shown in preference to the one they do.
    """
    page = _page()
    french, english = _panel_words("fr"), _panel_words("en")
    assert french, "no panel section in fr.json"
    # Quoted, and only where the French differs from the English: a table is
    # quoted strings, while a unit and a line of nothing but placeholders are
    # the same in both languages and the English floor is entitled to those.
    stowaways = [
        key
        for key, text in french.items()
        if text != english[key] and f'"{text}"' in page
    ]
    assert not stowaways, f"French wording still in panel.js: {stowaways}"


def test_the_french_wording_stays_french():
    """English leaking into the French column, a word at a time."""
    english_words = (" the ", " and ", " for ", " with ", " that ", " this ")
    assert _panel_words("fr"), "no panel section in fr.json"
    leaks = {
        key: [word.strip() for word in english_words if word in text]
        for key, text in _panel_words("fr").items()
        if any(word in text for word in english_words)
    }
    assert not leaks, leaks


def test_every_language_says_everything_and_says_it_with_the_same_holes():
    """No language may be short a word, carry one nobody can read, or
    quietly drop a ``{placeholder}``.

    A missing key still falls back to English, so the first of those is
    only untidy. The other two are not: a key English has not got is one
    nobody can fall back from, and a sentence that loses its hole prints a
    blank where a time, a count or a name should have been.
    """
    english = json.loads((TRANSLATIONS / "en.json").read_text(encoding="utf-8"))
    holes = lambda text: set(re.findall(r"\{(\w+)\}", text))
    flat_english = _flat(english)
    for language in FILLED:
        words = json.loads(
            (TRANSLATIONS / f"{language}.json").read_text(encoding="utf-8")
        )
        assert set(words) == {"config", "options", "entity", "services", "panel"}, language
        flat = _flat(words)
        assert set(flat) == set(flat_english), language
        for key, text in flat.items():
            assert str(text).strip(), f"{language}: {key} is blank"
            assert holes(str(text)) == holes(str(flat_english[key])), (
                f"{language}: {key}"
            )


def _flat(tree, prefix=""):
    out = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def test_the_page_and_the_version_the_browser_caches_it_by_move_together():
    """A page the browser never fetches again is a page nobody changed.

    Home Assistant hands the module out as ``panel.js?v=<PANEL_VERSION>``,
    and a browser that has seen that address keeps what it already has --
    which is how a fix ships, is confirmed on a fresh profile, and is still
    missing for the owner. Nothing in a file says what version it belongs
    to, so the two are pinned together here: change the page and this fails
    until the version follows it. Then put both right, in that order.
    """
    digest = hashlib.sha256(PAGE.read_bytes()).hexdigest()
    assert (panel_module.PANEL_VERSION, digest) == (
        "20",
        "2f2a586dc936044ea4c4a846c086560b02be0bcacfb5121ad7e7f19a3f61ba13",
    ), "panel.js changed: bump PANEL_VERSION and pin the new digest here"


def test_the_source_file_and_the_english_translation_stay_the_same_file():
    """strings.json is what Home Assistant's own tooling reads.

    A panel section in en.json alone would be invisible to it, and the next
    person to regenerate en.json from strings.json would delete the page's
    wording without noticing.
    """
    source = json.loads((INTEGRATION / "strings.json").read_text(encoding="utf-8"))
    english = json.loads((TRANSLATIONS / "en.json").read_text(encoding="utf-8"))
    assert source == english


def test_the_page_asks_for_this_integrations_own_section_and_no_other():
    """The exact message, judged by the schema that will receive it.

    ``frontend/get_translations`` takes the category as a free string, which
    is what lets a section Home Assistant has never heard of be served at
    all. The guard against that freedom is this: the message the page builds
    is handed to Home Assistant's own schema here, so a renamed field fails
    in the test rather than in a browser nobody is watching.
    """
    message = _words_request("fr")
    assert message["category"] == "panel"
    # Raises if Home Assistant would refuse the message.
    websocket_get_translations._ws_schema({"id": 1, **message})


async def test_home_assistant_serves_the_panel_section_to_the_page(
    hass, hass_ws_client
):
    """A section Home Assistant has never heard of, asked for as a browser asks.

    Not the helper underneath but the command itself, over a websocket, with
    Home Assistant's own schema in front of it: the category is a free string
    and the cache is built from whatever sections a file holds, so "panel" is
    served exactly like "config" or "entity". The frontend component is not
    set up here -- it wants the built frontend package, which a test
    environment has not got -- so its command is registered by hand, which is
    the same function Home Assistant registers at startup.
    """
    websocket_api.async_register_command(hass, websocket_get_translations)
    client = await hass_ws_client(hass)
    await client.send_json_auto_id(_words_request("fr"))
    reply = await client.receive_json()
    assert reply["success"], reply
    words = reply["result"]["resources"]
    french = _panel_words("fr")
    assert words[f"{PREFIX}tab_settings"] == french["tab_settings"]
    assert words[f"{PREFIX}set_steady_light"] == french["set_steady_light"]
    assert len(words) == len(french)


async def test_a_language_that_has_been_translated_is_answered_in_itself(hass):
    """German now has a panel section, so the page must read German.

    This used to assert the opposite -- that German came back as English,
    because nobody had translated it. The owner asked for the thirteen to
    be filled in, so the claim is turned over rather than deleted: what is
    served must now be the language asked for, and not a key anywhere.
    """
    words = await async_get_translations(hass, "de", "panel", [DOMAIN])
    english = _panel_words("en")
    assert set(words) == {f"{PREFIX}{key}" for key in english}
    assert words[f"{PREFIX}tab_recordings"] != english["tab_recordings"]
    assert all(text.strip() for text in words.values())


async def test_a_language_translated_in_part_keeps_english_for_the_rest(hass):
    """Half a translation is half English, never half empty.

    Home Assistant lays the chosen language over English rather than
    replacing it, so a key French has not got comes back in English. This is
    what the thirteen untranslated files rely on, and what a half-finished
    fourteenth would rely on too.
    """
    words = await async_get_translations(hass, "fr", "panel", [DOMAIN])
    english = _panel_words("en")
    # "Pages" is the same word in both, so pick one that is not.
    assert words[f"{PREFIX}tab_live"] != english["tab_live"]
    assert all(text for text in words.values())


# -- what the page does with all this, run as a browser would run it -----------
#
# panel.js reaches for `customElements` as it defines itself and for the DOM
# only when it draws, and answering in words needs no drawing: so the page is
# built here with a stub for a browser, asked for its words, and read.

HARNESS = r"""
const fs = require("node:fs");
const [page, enPath, frPath] = process.argv.slice(2);

let Panel = null;
globalThis.HTMLElement = class { attachShadow() { return {}; } };
globalThis.customElements = {
  get: () => undefined,
  define: (name, cls) => { Panel = cls; },
  whenDefined: () => new Promise(() => {}),
};
// Enough of an element for the page to build with: it keeps what it is
// given, so that a tab can be rendered here and read back. Nothing draws.
function element(tag) {
  const node = {
    tagName: tag,
    children: [],
    attributes: {},
    listeners: {},
    classList: { toggle() {}, add() {}, remove() {} },
    append(...kids) { for (const kid of kids) this.children.push(kid); },
    replaceChildren(...kids) { this.children = kids.slice(); },
    setAttribute(name, value) { this.attributes[name] = value; },
    removeAttribute(name) { delete this.attributes[name]; },
    addEventListener(name, fn) { (this.listeners[name] = this.listeners[name] || []).push(fn); },
    querySelector() { return null; },
    remove() {},
  };
  // Writing textContent empties the element, as a browser's does. The page
  // leans on that: a block that is redrawn clears itself with
  // `box.textContent = ""` and then appends, and a stub that kept the old
  // children would show two drawings at once and let a stale one pass.
  let text = "";
  Object.defineProperty(node, "textContent", {
    enumerable: true,
    get: () => text,
    set(value) {
      text = value;
      node.children = [];
    },
  });
  return node;
}
globalThis.document = { createElement: element };
globalThis.window = {
  setInterval: () => 0, clearInterval() {}, setTimeout: () => 0, clearTimeout() {},
  localStorage: { getItem: () => null, setItem() {} },
};
new Function(fs.readFileSync(page, "utf8"))();

const PREFIX = "component.imou_vd1_local.panel.";
const section = (file) => JSON.parse(fs.readFileSync(file, "utf8")).panel;
const resources = (words) =>
  Object.fromEntries(Object.entries(words).map(([k, v]) => [PREFIX + k, v]));

// One page, with a Home Assistant that answers however the scenario says.
function open(answer) {
  const panel = new Panel();
  panel.asked = [];
  panel.drawn = 0;
  // Drawing is the one thing a stub browser cannot do; everything the words
  // touch is above it.
  panel._load = () => { panel.painted = true; };
  panel._draw = () => { panel.drawn += 1; };
  panel.hass = {
    language: "fr",
    locale: { language: "fr" },
    callWS: (message) => { panel.asked.push(message); return answer(message); },
  };
  return panel;
}

const settle = async () => { for (let i = 0; i < 5; i += 1) await new Promise((r) => setTimeout(r, 0)); };

(async () => {
  const report = {};

  // Asked, and never answered.
  const waiting = open(() => new Promise(() => {}));
  report.asked = waiting.asked[0];
  report.painted_before_any_answer = !!waiting.painted;
  report.while_waiting = waiting.t("tab_live");

  // Asked, and refused -- then told the state of the house twice over, as
  // Home Assistant tells a page every few seconds for as long as it is open.
  const refused = open(() => Promise.reject(new Error("Connection lost")));
  await settle();
  refused.hass = refused.hass;
  refused.hass = refused.hass;
  await settle();
  report.after_a_refusal = refused.t("set_face_debug");
  report.after_a_refusal_with_a_number = refused.t("record", { seconds: 30 });
  report.asked_once_after_a_refusal = refused.asked.length;
  // Left, and come back to: the connection that refused may be up again.
  refused.disconnectedCallback();
  refused.connectedCallback();
  await settle();
  report.asked_again_on_coming_back = refused.asked.length;

  // Answered. What was drawn from the floor is standing on the screen by
  // then, so it has to be marked for building again -- a bar whose labels
  // and a tab whose form were settled when they were built.
  const told = open(() => Promise.resolve({ resources: resources(section(frPath)) }));
  told._shown = { tab: "settings", entry: "abc" };
  told._barKey = "en|wide|nomenu|live";
  await settle();
  report.rebuilds_what_is_on_screen = told._shown === null && told._barKey === null;
  told.disconnectedCallback();
  told.connectedCallback();
  await settle();
  report.asked_once_when_already_told = told.asked.length;
  report.told = told.t("tab_live");
  report.told_a_label = told.t("set_steady_light");
  report.told_with_a_number = told.t("record", { seconds: 30 });
  report.redrew_once_told = told.drawn;

  // What the page says about a photograph that was refused. The heart of
  // "say which of them failed, so a better one can be taken" -- and of the
  // rule that a check which could not be made says so instead of giving
  // advice about a photograph it never read.
  const faces = Panel.FACES;
  report.refusal = faces.refusal(told, {
    accepted: false,
    why: null,
    failed: ["sharp", "turn", "eyes"],
    measured: {
      sharp: { value: 0.0471, bar: 0.12 },
      turn: { value: 0.3, bar: 0.2 },
      eyes: { value: null, bar: 0.35 },
      lit: { value: 136.4, bar: [45, 200] },
    },
  });
  report.refusal_with_no_models = faces.refusal(told, {
    accepted: false, why: "no_models", failed: [], measured: {},
  });
  report.reading_of_a_band = faces.readingOf(told, "lit", { value: 136.4, bar: [45, 200] });
  report.reading_of_nothing = faces.readingOf(told, "eyes", { value: null, bar: 0.35 });

  // Answered, with one word missing from the answer.
  const holed = section(frPath);
  delete holed.set_face_debug;
  const half = open(() => Promise.resolve({ resources: resources(holed) }));
  await settle();
  report.missing_word = half.t("set_face_debug");
  report.missing_word_neighbour = half.t("set_face_debug_hint");

  // The bar, and the faces tab built and filled as a browser would build
  // it: nothing is drawn here, but every line of it is run -- and the name,
  // which is whatever somebody typed, comes back as text and not as markup.
  report.tabs = Panel.TABS.map((tab) => [tab.id, tab.labelKey, !!tab.admin]);
  const shown = open(() => Promise.resolve({ resources: resources(section(frPath)) }));
  await settle();
  const facesTab = Panel.TABS.find((tab) => tab.id === "faces");
  const built = facesTab.render(shown);
  await settle();
  shown.people = [
    {
      id: "a".repeat(32),
      name: "<script>alert(1)</script>",
      photos: [
        { id: "b".repeat(32), added: null, measured: {}, thumbnail: "data:image/jpeg;base64,AAA" },
        { id: "c".repeat(32), added: null, measured: {}, thumbnail: "javascript:alert(1)" },
      ],
    },
  ];
  shown.models = { ready: false, why: "no_models" };
  shown.record = { readable: true };
  shown.limits = { image: 1000 };
  facesTab.update(built, shown);
  const walk = (node) => [node, ...(node.children || []).flatMap(walk)];
  const nodes = walk(built);
  report.faces_said = nodes.map((node) => node.textContent || "").join("\n");
  report.faces_sources = nodes.filter((node) => node.src).map((node) => node.src);
  report.faces_name_is_text = nodes.some(
    (node) => node.textContent === "<script>alert(1)</script>",
  );
  report.faces_built_nodes = nodes.length;
  report.faces_add_enabled_when_readable = built._refs.add.disabled === false;

  // The same tab told the record could not be read. The empty list and the
  // lost list look the same, so the page has to say which, and must not
  // leave the one button that would destroy the photographs inviting.
  const lost = open(() => Promise.resolve({ resources: resources(section(frPath)) }));
  await settle();
  const lostTab = facesTab.render(lost);
  await settle();
  lost.people = [];
  lost.models = { ready: false, why: "no_models" };
  lost.record = { readable: false };
  facesTab.update(lostTab, lost);
  report.faces_lost_said = walk(lostTab)
    .map((node) => node.textContent || "")
    .join("\n");
  report.faces_add_disabled_when_lost = lostTab._refs.add.disabled === true;
  // Setting the words on a hidden element says nothing to anybody, so the
  // showing is read rather than the saying -- here, and on the tab above
  // whose record was fine, where it has to stay out of the way.
  report.faces_lost_alert_shown = lostTab._refs.record.hidden === false;
  report.faces_alert_hidden_when_readable = built._refs.record.hidden === true;

  // A tab's Save sends that tab's own settings and nobody else's. Both
  // forms hold a copy of the whole dict, so the one thing that tells them
  // apart is the list of names each was built from. ha-form has to be
  // loadable for this one, or the tab puts a notice where its form goes.
  customElements.get = (name) => (name === "ha-form" ? class {} : undefined);
  const saving = open(() => Promise.resolve({ resources: resources(section(frPath)) }));
  await settle();
  const formTab = Panel.TABS.find((tab) => tab.id === "faces");
  const sheet = formTab.render(saving);
  await settle();
  saving.settings = {
    clip_seconds: 30, keep_days: 7, steady_light: false,
    face_enabled: false, face_certain: 75, face_doubt: 55,
    face_accept_undetermined: false, face_debug: false,
  };
  formTab.update(sheet, saving);
  const sheetRefs = sheet._refs.settings;
  report.faces_tab_has_a_form = !!sheetRefs;
  // Somebody raises the certainty here, on the tab about faces.
  sheetRefs.draft = { ...saving.settings, face_certain: 90 };
  sheetRefs.dirty = true;
  // And while they are typing, another administrator changes a recording
  // setting elsewhere and the poll brings it in. This form is dirty, so it
  // keeps what is in it -- including a stale copy of the setting it does
  // not own, which it must not send back over the top of the new one.
  saving.settings = { ...saving.settings, clip_seconds: 45 };
  let sent = null;
  saving.saveSettings = (changes) => { sent = changes; return Promise.resolve(null); };
  sheetRefs.save.listeners.click[0]();
  await settle();
  report.faces_form_sent = sent;
  customElements.get = () => undefined;

  // The bar where no add-on can exist. `entries` is what carries that
  // answer, because it is the first thing the page is told and because the
  // settings do not carry a face key at all on such an installation.
  const bar = open(() => Promise.resolve({ resources: resources(section(frPath)) }));
  bar.hass = { ...bar.hass, user: { is_admin: true } };
  await settle();
  bar.entries = [{ entry_id: "a", faces: true }];
  bar.entry = bar.entries[0];
  report.tabs_where_faces_can_be = bar._tabs().map((tab) => tab.id);
  bar.entry = { entry_id: "a", faces: false };
  report.tabs_where_faces_cannot_be = bar._tabs().map((tab) => tab.id);
  // And an address naming the tab that is not there lands somewhere real.
  bar.route = { path: "/faces" };
  report.faces_by_address_without_an_addon = bar._currentTab().id;

  // The offer, drawn on the faces tab in each state the add-on can be in.
  // Nothing is installed from here without a click.
  const offer = open(() => Promise.resolve({ resources: resources(section(frPath)) }));
  offer.hass = { ...offer.hass, user: { is_admin: true } };
  await settle();
  const offerTab = Panel.TABS.find((tab) => tab.id === "faces");
  const offerBuilt = offerTab.render(offer);
  await settle();
  offer.people = [];
  offer.models = { ready: true, why: null };
  offer.record = { readable: true };
  offer.limits = { image: 1000 };
  const readOffer = (state) => {
    offer.addon = { state, repository: "https://example.invalid/repo" };
    offerTab.update(offerBuilt, offer);
    return walk(offerBuilt).map((node) => node.textContent || "").join("\n");
  };
  report.offer_when_not_installed = readOffer("not_installed");
  report.offer_when_the_store_refused = readOffer("repository_refused");
  report.offer_when_running = readOffer("running");
  report.offer_installed_nothing_by_itself = offer.asked.filter(
    (message) => String(message.type).includes("addon/install"),
  ).length;

  // Answered with nothing in it at all.
  const empty = open(() => Promise.resolve({}));
  await settle();
  report.after_an_empty_answer = empty.t("tab_live");

  // Two languages in flight at once, because the user changed theirs while
  // the first answer was still on its way. The slow one must not land last.
  let answerInFrench = null;
  const crossed = open((message) =>
    message.language === "fr"
      ? new Promise((resolve) => { answerInFrench = resolve; })
      : Promise.resolve({ resources: resources(section(enPath)) }));
  crossed.hass = { language: "en", locale: { language: "en" }, callWS: crossed.hass.callWS };
  await settle();
  answerInFrench({ resources: resources(section(frPath)) });
  await settle();
  report.after_two_languages_crossed = crossed.t("tab_live");

  process.stdout.write(JSON.stringify(report));
})();
"""


@pytest.fixture(scope="module")
def page_answers(tmp_path_factory):
    """What the real panel.js answers, run the way a browser runs it."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed, so the page cannot be run here")
    script = tmp_path_factory.mktemp("words") / "harness.js"
    script.write_text(HARNESS, encoding="utf-8")
    done = subprocess.run(
        [
            node,
            str(script),
            str(PAGE),
            str(TRANSLATIONS / "en.json"),
            str(TRANSLATIONS / "fr.json"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_page_paints_before_the_strings_arrive(page_answers):
    """A websocket round trip is not allowed to hold up the first paint.

    The page asks and carries on: the floor is on the screen while the
    answer is still in flight, and what arrives replaces it.
    """
    assert page_answers["painted_before_any_answer"] is True
    assert page_answers["while_waiting"] == "Live"


def test_the_page_asks_home_assistant_exactly_once_for_its_words(page_answers):
    """The message the page really sends, as it really sends it."""
    assert page_answers["asked"] == {
        "type": "frontend/get_translations",
        "language": "fr",
        "category": "panel",
        "integration": DOMAIN,
    }
    assert page_answers["asked_once_after_a_refusal"] == 1


def test_a_page_that_is_refused_its_words_reads_english(page_answers):
    """Not a key, not a blank, not "undefined": the English sentence."""
    assert page_answers["after_a_refusal"] == _panel_words("en")["set_face_debug"]
    assert page_answers["after_a_refusal_with_a_number"] == "Record 30 s"
    # An answer carrying nothing is the same case, and must not read as a
    # page whose every word is now blank.
    assert page_answers["after_an_empty_answer"] == _panel_words("en")["tab_live"]


def test_a_page_that_is_refused_its_words_asks_again_when_it_comes_back(page_answers):
    """Refused once is not refused for good.

    A refusal is remembered, or the asking would repeat every three seconds
    for as long as the page is open. What lifts it is leaving the page and
    coming back, by which time the connection that failed may well be up --
    and that is the only thing a page in English can do about it.

    A page that already has its words asks for nothing on its way back in:
    it has them, and asking again would throw away what is drawn.
    """
    assert page_answers["asked_again_on_coming_back"] == 2
    assert page_answers["asked_once_when_already_told"] == 1


def test_a_page_that_is_told_its_words_shows_them(page_answers):
    french = _panel_words("fr")
    assert page_answers["told"] == french["tab_live"]
    assert page_answers["told_a_label"] == french["set_steady_light"]
    assert page_answers["told_with_a_number"] == "Enregistrer 30 s"
    # And draws again, or the words would land behind a page already painted
    # -- the whole of it, since a bar's labels and a form's are settled when
    # they are built and nothing later goes back over them.
    assert page_answers["redrew_once_told"] >= 1
    assert page_answers["rebuilds_what_is_on_screen"] is True


def test_an_answer_in_a_language_nobody_is_in_any_more_is_dropped(page_answers):
    """The user changed their language while the first answer was in flight.

    Two are then on their way at once, and nothing orders them: a slow
    French answer landing after a quick English one would leave the page in
    French under an English profile, with no further event to put it right.
    """
    assert page_answers["after_two_languages_crossed"] == _panel_words("en")["tab_live"]


def test_the_bar_carries_a_tab_of_its_own_for_faces(page_answers):
    """What the owner asked for, in the order he will see it.

    An administrator's, like Settings: who is enrolled is as much a secret
    as the faces themselves, and nobody else may add or remove one.
    """
    assert page_answers["tabs"] == [
        ["live", "tab_live", False],
        ["recordings", "tab_recordings", False],
        ["faces", "tab_faces", True],
        ["settings", "tab_settings", True],
    ]


def test_the_faces_tab_is_off_the_bar_where_no_add_on_can_exist(page_answers):
    """Home Assistant Container and Core: the option is gone, not refusing.

    The owner's ruling, in his words: « on enlève l'option pour les versions
    qui ne peuvent pas installer d'image Debian ». A tab that opens and says
    "not here" is still an option on the screen; this one is not drawn.
    """
    assert page_answers["tabs_where_faces_can_be"] == [
        "live",
        "recordings",
        "faces",
        "settings",
    ]
    assert page_answers["tabs_where_faces_cannot_be"] == [
        "live",
        "recordings",
        "settings",
    ]
    # And typing the address of a tab that is not there lands on a real one
    # rather than on nothing at all.
    assert page_answers["faces_by_address_without_an_addon"] == "live"


def test_the_page_offers_the_add_on_and_says_what_it_costs(page_answers):
    """The second place the offer is made: for the owner who said no at
    setup time, or who was never asked because he set the peephole up before
    this existed.

    The figures are the same ones, because they are the same measurement.
    """
    french = _panel_words("fr")
    offered = page_answers["offer_when_not_installed"]
    assert french["addon_what"] in offered
    assert french["addon_install"] in offered
    # Nothing was downloaded by the page's own hand.
    assert page_answers["offer_installed_nothing_by_itself"] == 0
    # Once it is running the offer is gone and what is said is what is true.
    running = page_answers["offer_when_running"]
    assert french["addon_running"] in running
    assert french["addon_install"] not in running
    # And the one case the owner has to finish himself is said in words,
    # with the address in them.
    refused = page_answers["offer_when_the_store_refused"]
    assert "https://example.invalid/repo" in refused


def test_the_faces_tab_builds_and_fills_without_a_browser_falling_over(
    page_answers,
):
    """Rendered and updated with a person on it, for real, in node.

    Nothing else runs this code: an exception in it would leave the tab
    blank, with the page's own error handling nowhere near it.
    """
    french = _panel_words("fr")
    assert page_answers["faces_built_nodes"] > 10
    said = page_answers["faces_said"]
    assert french["faces_where"] in said
    assert french["faces_not_live"] in said
    assert french["faces_models_missing"] in said
    assert french["faces_add_photo"] in said
    # One photograph has a picture; the other's is gone and is said to be.
    assert french["faces_photo_missing"] in said


def test_a_name_somebody_typed_is_put_on_the_page_as_text(page_answers):
    """A name is a name, and a public integration will be typed at.

    It is set with textContent, so a name that looks like markup is shown
    as the characters it is -- and the test holds the hostile one, not a
    polite one.
    """
    assert page_answers["faces_name_is_text"] is True


def test_a_lost_record_is_said_on_the_page_and_adding_is_shut(page_answers):
    """An empty list and a lost one look identical, so the page says which.

    And the Add button goes dead, because adding somebody to a list that
    only looks empty is the action that makes the next restart sweep every
    photograph the record no longer mentions. The twin is that the button
    works when the record is fine.
    """
    french = _panel_words("fr")
    assert french["faces_record_unreadable"] in page_answers["faces_lost_said"]
    # Said *and* shown: words set on a hidden element are no warning at all.
    assert page_answers["faces_lost_alert_shown"] is True
    assert page_answers["faces_add_disabled_when_lost"] is True
    # The twins, on a tab whose record was read: no alarm, and Add works.
    assert page_answers["faces_alert_hidden_when_readable"] is True
    assert page_answers["faces_add_enabled_when_readable"] is True


def test_a_tab_saves_the_settings_it_offers_and_leaves_the_others_alone(
    page_answers,
):
    """The faces form carries five settings; it may send those five.

    Both forms are handed a copy of the whole settings dict, so neither can
    be told from the other by what is in its draft -- only by the list of
    names it was built from. The scenario behind this is the one that does
    damage: a form left dirty while somebody else changes a setting on the
    other tab, then saved. Sending every key would push the stale copy back
    over the other administrator's change without a word to either of them.
    """
    assert page_answers["faces_tab_has_a_form"] is True
    assert page_answers["faces_form_sent"] == {"face_certain": 90}


def test_nothing_but_a_picture_this_integration_made_reaches_a_src(page_answers):
    """A thumbnail is a data URL we encoded. Anything else is not loaded."""
    assert page_answers["faces_sources"] == ["data:image/jpeg;base64,AAA"]


def test_the_page_never_builds_markup_from_anything():
    """No innerHTML, now or at any later reading of this file."""
    page = _page()
    for forbidden in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "new Function",
        "eval(",
    ):
        assert forbidden not in page, forbidden


def test_a_refused_photograph_is_told_check_by_check_in_the_users_language(
    page_answers,
):
    """What the owner asked for: not "invalid photo", but which of them.

    Each failed check carries its own sentence and the number behind it, so
    that the next photograph can be a better one rather than another guess.
    """
    french = _panel_words("fr")
    said = page_answers["refusal"]
    assert said.startswith(french["faces_photo_refused"])
    assert french["face_why_sharp"] in said
    assert french["face_why_turn"] in said
    # The reading behind the verdict, in the user's own figures.
    assert "0,05" in said and "0,12" in said
    # And nothing about a check that was not among the failures.
    assert french["face_why_lit"] not in said


def test_a_check_that_could_not_be_made_says_so_rather_than_giving_advice(
    page_answers,
):
    """A guard that cannot see has to say so, in the same breath as its verdict.

    "The eyes cannot be made out, take off dark glasses" is advice about a
    photograph that was read. When the eye region could not be measured at
    all, that sentence would be an invention: the page says the measure
    could not be taken, and names which one.
    """
    french = _panel_words("fr")
    said = page_answers["refusal"]
    expected = french["faces_unmeasured"].replace("{what}", french["face_check_eyes"])
    assert expected in said
    assert french["face_why_eyes"] not in said
    assert page_answers["reading_of_nothing"] == ""


def test_a_photograph_nothing_could_be_checked_about_says_only_that(page_answers):
    french = _panel_words("fr")
    said = page_answers["refusal_with_no_models"]
    assert french["face_why_no_models"] in said
    assert said.count("\n") == 1  # the heading and the reason, nothing else


def test_a_reading_against_a_band_says_both_ends(page_answers):
    """A number against half a band is a number nobody can act on."""
    said = page_answers["reading_of_a_band"]
    assert "136,4" in said and "45" in said and "200" in said


def test_one_word_missing_from_the_answer_is_shown_in_english(page_answers):
    """The third way this can go wrong, and the one that shows up as a key.

    Home Assistant underlays English itself, so this is a belt on top of a
    brace -- but it is the belt that holds if the answer is ever built
    anywhere else.
    """
    assert page_answers["missing_word"] == _panel_words("en")["set_face_debug"]
    assert page_answers["missing_word_neighbour"] == _panel_words("fr")["set_face_debug_hint"]


# -- the two commands a calibration is driven by ------------------------------


async def test_calibrating_an_entry_that_is_not_there_says_so(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)

    reply = await call(client, "face/calibrate/phase", entry_id="nobody", phase="near")

    assert not reply["success"]
    assert reply["error"]["code"] == "not_found"


async def test_a_phase_that_is_not_one_of_the_two_never_reaches_the_peephole(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)

    reply = await call(
        client, "face/calibrate/phase", entry_id=entry.entry_id, phase="middle"
    )

    assert not reply["success"]
    # Refused by the command's own schema, before anything is imported.
    assert reply["error"]["code"] == "invalid_format"


async def test_calibrating_without_always_on_video_says_so_and_takes_nothing(
    hass, hass_ws_client, entry, media
):
    """The peephole is asleep unless it is in always-on video.

    Said in words rather than failing somewhere further in, because the
    person reading it is standing at their door waiting for something to
    happen.
    """
    client = await hass_ws_client(hass)

    reply = await call(
        client, "face/calibrate/phase", entry_id=entry.entry_id, phase="near"
    )

    assert not reply["success"]
    assert reply["error"]["code"] == "not_allowed"
    assert "always-on video" in reply["error"]["message"]


async def test_accepting_with_nothing_measured_says_so(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)

    reply = await call(client, "face/calibrate/accept", entry_id=entry.entry_id)

    assert not reply["success"]
    assert reply["error"]["code"] == "not_allowed"
    assert "no measurement" in reply["error"]["message"]


async def test_the_measurement_of_a_households_eyes_is_not_everybodys(
    hass, hass_ws_client, hass_read_only_access_token, entry, media
):
    """Everyone of the house may read this page. Not everything on it.

    Whoever lives here is entitled to see who is at the door, so the
    panel is registered with no admin requirement and the settings reach
    every account on this instance -- a child's, a guest's, a scoped
    token's. The distance fit is the one thing in them that measures a
    *person* rather than a door: two eye spacings at two distances, and
    the lens constant to divide them by sitting in the same record.
    """
    from custom_components.imou_vd1_local.recorder import async_recorder_for

    admin = await hass_ws_client(hass)
    # Written where the wizard writes it. The page cannot set this key at
    # all -- there is one writer, and it is the measurement.
    recorder = await async_recorder_for(
        hass, hass.data[DOMAIN][entry.entry_id], entry.entry_id
    )
    fit = {
        "at": "2026-12-26T19:00:00+01:00",
        "focal_px": 1100.0,
        "residual": 0.01,
        "points": 2,
        "size": 640,
        "near_metres": 0.4,
        "near_eyes_px": 160.0,
        "far_metres": 6.0,
        "far_eyes_px": 10.7,
    }
    await recorder.store.async_set(entry.entry_id, {"face_distance_fit": fit})

    theirs = await call(admin, "settings/get", entry_id=entry.entry_id)
    assert theirs["result"]["face_distance_fit"] == fit

    client = await hass_ws_client(hass, hass_read_only_access_token)
    anybody = await call(client, "settings/get", entry_id=entry.entry_id)

    # When it was measured, and nothing else: that is all the page shows.
    assert anybody["result"]["face_distance_fit"] == {"at": fit["at"]}
    # And the rest of the settings still come through, or the page breaks
    # for everybody but the owner.
    assert anybody["result"]["face_detect_threshold"] == (
        theirs["result"]["face_detect_threshold"]
    )


async def test_putting_a_distance_to_stands_nobody_walked_says_so(
    hass, hass_ws_client, entry, media
):
    """The two stands come from the threshold measurement, not from here.

    Nothing is woken and nothing is taken: the detector returned the two
    eyes with every face it found on the way, so both points of the fit
    were in hand before anybody typed a number. Without that walk there
    is nothing to put a distance to, and saying so is better than
    fitting a lens to one point.
    """
    client = await hass_ws_client(hass)

    reply = await call(
        client,
        "face/calibrate/distance",
        entry_id=entry.entry_id,
        near_metres=0.4,
        far_metres=6.0,
    )

    assert not reply["success"]
    assert reply["error"]["code"] == "not_allowed"
    assert "no stand was measured" in reply["error"]["message"]


async def test_a_distance_for_an_entry_that_is_not_there_says_so(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)

    reply = await call(
        client,
        "face/calibrate/distance",
        entry_id="nobody",
        near_metres=0.4,
        far_metres=6.0,
    )

    assert reply["error"]["code"] == "not_found"


async def test_a_stand_that_is_not_a_number_never_reaches_the_arithmetic(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)

    reply = await call(
        client,
        "face/calibrate/distance",
        entry_id=entry.entry_id,
        near_metres="an arm's length",
        far_metres=6.0,
    )

    # Refused by the command's own schema, before anything is imported.
    assert reply["error"]["code"] == "invalid_format"


async def test_the_fitted_distance_can_be_thrown_away(
    hass, hass_ws_client, entry, media
):
    """An owner who moves house is better served by an entity gone
    unavailable than by one still quoting their old corridor."""
    client = await hass_ws_client(hass)

    reply = await call(
        client, "face/calibrate/distance/forget", entry_id=entry.entry_id
    )

    assert reply["success"], reply
    assert reply["result"]["face_distance_fit"] is None


# -- trying the recogniser on a clip ------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "../../../etc/passwd",
        "2026-12-24/../../../etc/passwd",
        "2026-12-24/17-18-15.mp4/../../x",
        "notes.txt",
        "2026-12-24/17-18-15.mkv",
        "/2026-12-24/17-18-15.mp4",
        "2026-12-24\\17-18-15.mp4",
        "",
    ],
)
async def test_a_name_that_is_not_one_of_our_clips_never_reaches_a_file(
    hass, hass_ws_client, entry, media, name
):
    """A name off a wire that reaches a path is the oldest hole there is.

    The same guard every other clip command uses, in the same order: the
    shape of the name first, then that the file is under this recorder's
    own folder.
    """
    client = await hass_ws_client(hass)

    reply = await call(client, "face/try", entry_id=entry.entry_id, name=name)

    assert not reply["success"]
    assert reply["error"]["code"] == "invalid_format"


async def test_a_clip_that_is_not_there_is_not_tried(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)

    reply = await call(
        client, "face/try", entry_id=entry.entry_id, name="2026-12-24/17-18-15.mp4"
    )

    assert not reply["success"]
    assert reply["error"]["code"] == "not_found"


async def test_trying_a_clip_of_an_entry_that_is_not_there_says_so(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)

    reply = await call(
        client, "face/try", entry_id="nobody", name="2026-12-24/17-18-15.mp4"
    )

    assert not reply["success"]
    assert reply["error"]["code"] == "not_found"


async def test_a_day_folder_that_is_a_symlink_out_is_refused(
    hass, hass_ws_client, entry, media, tmp_path
):
    """The one way a well-formed name can still leave the folder.

    `..` never gets past the shape of the name, so the only route out is
    a link: a day folder pointing somewhere else, with a perfectly
    ordinary clip name inside it. The check that catches that is the one
    every clip command shares, so this guards all of them.
    """
    outside = tmp_path / "elsewhere"
    (outside / "2026-12-25").mkdir(parents=True)
    (outside / "2026-12-25" / "09-00-00.mp4").write_bytes(b"not ours")
    (media / "2026-12-25").symlink_to(outside / "2026-12-25")
    client = await hass_ws_client(hass)

    reply = await call(
        client, "face/try", entry_id=entry.entry_id, name="2026-12-25/09-00-00.mp4"
    )

    assert not reply["success"]
    assert reply["error"]["code"] == "not_found"


# -- naming a face the peephole saw -------------------------------------------


@pytest.fixture(autouse=True)
def let_sightings_go(hass):
    """What the integration does on unload, for a test that walked away.

    A held sighting owns a timer that will drop it. A test that holds one
    and ends without taking it would leave that timer running, which is
    exactly the complaint Home Assistant's own harness makes -- and
    exactly what unloading a door does for real.
    """
    yield
    from custom_components.imou_vd1_local.face import sightings

    sightings.forget(hass)


_BOUND = object()


def _held(hass, entry_id, frame=None, outcome="stranger_live", vector=_BOUND):
    """A sighting of the drawn portrait, as a clip's answer would leave it."""
    from custom_components.imou_vd1_local.face import sightings

    if frame is None:
        frame, _ = draw()
    return sightings.keep(
        hass,
        entry_id,
        jpeg(frame),
        outcome,
        unit(1.0, 0.0) if vector is _BOUND else vector,
    )


async def test_a_face_the_peephole_saw_can_be_added_to_a_person(
    hass, hass_ws_client, entry, media, faces, models
):
    """The sample that actually matters: this lens, this angle, this light."""
    client = await hass_ws_client(hass)
    person = await _person(client)
    token = _held(hass, entry.entry_id)

    reply = await call(
        client,
        "people/photo/from_sighting",
        entry_id=entry.entry_id,
        person_id=person["id"],
        sighting=token,
    )

    assert reply["success"], reply
    assert reply["result"]["accepted"], reply["result"]
    listed = (await call(client, "people"))["result"]["people"]
    assert len(listed[0]["photos"]) == 1


async def test_the_same_checks_a_file_gets_are_run_on_a_sighting(
    hass, hass_ws_client, entry, media, faces, models
):
    """Where a face came from changes nothing about whether it is a good one.

    The same gate, the same checks, the same words for a refusal -- a
    bad sample enrolled is a bad sample compared against for ever.
    """
    client = await hass_ws_client(hass)
    person = await _person(client)
    frame, _ = draw()
    token = _held(hass, entry.entry_id, frame=blur(frame, 4))

    reply = await call(
        client,
        "people/photo/from_sighting",
        entry_id=entry.entry_id,
        person_id=person["id"],
        sighting=token,
    )

    assert reply["success"], reply
    assert not reply["result"]["accepted"]
    assert "sharp" in reply["result"]["failed"]


async def test_a_sighting_nobody_is_looking_at_any_more_is_refused(
    hass, hass_ws_client, entry, media, faces, models
):
    client = await hass_ws_client(hass)
    person = await _person(client)

    reply = await call(
        client,
        "people/photo/from_sighting",
        entry_id=entry.entry_id,
        person_id=person["id"],
        sighting="a-token-nobody-ever-held",
    )

    assert reply["error"]["code"] == "not_found"
    assert reply["error"]["message"] == "sighting_gone"


@pytest.mark.parametrize("outcome", ["known_spoof", "stranger_spoof"])
async def test_a_sighting_judged_a_spoof_is_never_enrolled(
    hass, hass_ws_client, entry, media, faces, models, outcome
):
    """A spoof enrolled is a key cut for whoever held the photograph up."""
    client = await hass_ws_client(hass)
    person = await _person(client)
    token = _held(hass, entry.entry_id, outcome=outcome)

    reply = await call(
        client,
        "people/photo/from_sighting",
        entry_id=entry.entry_id,
        person_id=person["id"],
        sighting=token,
    )

    assert reply["error"]["message"] == "spoof"
    assert not (await call(client, "people"))["result"]["people"][0]["photos"]


async def test_a_run_that_bound_no_identity_enrols_nobody(
    hass, hass_ws_client, entry, media, faces, models
):
    client = await hass_ws_client(hass)
    person = await _person(client)
    token = _held(hass, entry.entry_id, vector=None)

    reply = await call(
        client,
        "people/photo/from_sighting",
        entry_id=entry.entry_id,
        person_id=person["id"],
        sighting=token,
    )

    assert reply["error"]["message"] == "unbound"


async def test_a_frame_that_does_not_carry_the_face_judged_is_refused(
    hass, hass_ws_client, entry, media, faces, models
):
    """The seek that fetched it is not the decode that judged it.

    A clip whose clock does not start at zero, or a second person in
    shot, and the frame fetched again is a face the run never said a
    word about -- with the run's liveness attached to it.
    """
    client = await hass_ws_client(hass)
    person = await _person(client)
    token = _held(hass, entry.entry_id, vector=unit(0.0, 1.0))

    reply = await call(
        client,
        "people/photo/from_sighting",
        entry_id=entry.entry_id,
        person_id=person["id"],
        sighting=token,
    )

    assert reply["success"], reply
    assert not reply["result"]["accepted"]
    assert "same_sighting" in reply["result"]["failed"]


async def test_a_sighting_at_one_door_is_not_a_sighting_at_another(
    hass, hass_ws_client, entry, media, faces, models
):
    client = await hass_ws_client(hass)
    person = await _person(client)
    token = _held(hass, "another-door")

    reply = await call(
        client,
        "people/photo/from_sighting",
        entry_id=entry.entry_id,
        person_id=person["id"],
        sighting=token,
    )

    assert reply["error"]["message"] == "sighting_gone"


# -- watching a clip being looked at ------------------------------------------


async def test_where_to_watch_a_clip_is_a_signed_short_lived_url(
    hass, hass_ws_client, entry, media
):
    """An `<img>` cannot carry a bearer token.

    Home Assistant mints signed URLs tied to the asking user for exactly
    this, so there is no second secret of ours to get right.
    """
    client = await hass_ws_client(hass)

    reply = await call(
        client, "face/watch", entry_id=entry.entry_id,
        name="2026-12-27/10-31-06.mp4",
    )

    assert reply["success"], reply
    url = reply["result"]["url"]
    assert url.startswith(
        f"/api/imou_vd1_local/watch/{entry.entry_id}/2026-12-27/10-31-06.mp4"
    )
    assert "authSig=" in url


@pytest.mark.parametrize(
    "name", ["", "..", "../../etc/passwd", "2026-12-27/../../x.mp4", "x.txt"]
)
async def test_a_name_that_is_not_a_clip_never_reaches_a_url(
    hass, hass_ws_client, entry, media, name
):
    """A name off a wire that reaches a path is the oldest hole there is.

    It arrives in a URL here rather than in a websocket message, which
    changes nothing about that.
    """
    client = await hass_ws_client(hass)

    reply = await call(client, "face/watch", entry_id=entry.entry_id, name=name)

    assert not reply["success"]
    assert reply["error"]["code"] == "not_found"


async def test_watching_a_clip_of_another_door_says_nothing(
    hass, hass_ws_client, entry, media
):
    client = await hass_ws_client(hass)

    reply = await call(
        client, "face/watch", entry_id="nobody", name="2026-12-27/10-31-06.mp4"
    )

    assert reply["error"]["code"] == "not_found"


async def test_a_clip_that_is_not_there_is_not_replayed(hass, entry, media):
    """The second of the two guards, which only the URL path reaches.

    The command that mints the URL checks the shape of the name; whether
    the file it leads to is really under this recorder's own folder is
    checked where the file is opened, because between the two a name can
    become a symlink.
    """
    with pytest.raises(LookupError) as refused:
        await panel_module.clip_to_watch(
            hass, entry.entry_id, "2026-12-27/23-59-59.mp4"
        )

    # The *file* is what was refused, not the door: a test that only
    # asserts an absence passes just as well when the thing could never
    # have appeared.
    assert str(refused.value) == "2026-12-27/23-59-59.mp4"


async def test_a_clip_of_a_door_that_is_not_set_up_is_not_replayed(
    hass, entry, media
):
    with pytest.raises(LookupError) as refused:
        await panel_module.clip_to_watch(
            hass, "nobody", "2026-12-27/10-31-06.mp4"
        )

    assert str(refused.value) == "nobody"


async def test_the_door_cannot_be_watched_unless_it_is_awake(hass, entry, media):
    """The owner's own condition on the whole feature.

    « la cam doit etre en AOV obligatoirement » -- outside always-on
    video the peephole is asleep, and a debug view is not a reason to
    wake a camera that runs on a battery.
    """
    with pytest.raises(LookupError):
        await panel_module.live_to_watch(hass, entry.entry_id)


async def test_watching_a_door_that_is_not_set_up_says_nothing(hass, entry, media):
    with pytest.raises(LookupError) as refused:
        await panel_module.live_to_watch(hass, "nobody")

    assert str(refused.value) == "nobody"


async def test_where_to_watch_the_door_itself_needs_no_clip_name(
    hass, hass_ws_client, entry, media
):
    """No name is the door itself. A name is a recording."""
    client = await hass_ws_client(hass)

    reply = await call(client, "face/watch", entry_id=entry.entry_id)

    assert reply["success"], reply
    assert reply["result"]["url"].startswith(
        f"/api/imou_vd1_local/live/{entry.entry_id}"
    )
    assert "authSig=" in reply["result"]["url"]


# -- what is written beside each box on the debug view ----------------------
#
# *"il mette unkonwn ou le nom de la personne si connue en db et si elle est
# fake passe en rouge et met fake"*. These are that sentence, one clause at
# a time, read off the lines the drawing is actually given.


def _lines(live: float, name=None, score: float = 0.91, turn: float = -31.5):
    """One face as the drawing really receives it.

    Box, the detector's confidence, how live it looked, **which way it
    was turned**, and the name this side put to it. The turn is not zero
    on purpose: it sits between the liveness and the name, and a drawing
    that read its columns by counting would write an angle where a name
    belongs.
    """
    said = panel_module._said_of()
    return said((10.0, 20.0, 30.0, 40.0, score, live, turn, name))


def _shade(which):
    from custom_components.imou_vd1_local.face import overlay

    return overlay.COLOURS[which]


def test_a_face_nobody_knows_is_drawn_as_unknown():
    from custom_components.imou_vd1_local.vision.verdict import LIVE

    lines = _lines(0.95)

    assert lines[0] == ("UNKNOWN", _shade(LIVE))


def test_a_face_that_is_known_is_drawn_with_the_name():
    from custom_components.imou_vd1_local.vision.verdict import LIVE

    lines = _lines(0.95, "Rebecca")

    assert lines[0] == ("Rebecca", _shade(LIVE))


def test_the_angle_a_face_is_turned_by_is_never_written_as_its_name():
    """The column that was added between the two.

    The worker learned to send which way a face is turned, and it went
    into the row at six -- where the name was being read from. Every box
    in the live view would have carried "-31.5" where a name belongs,
    and nothing would have failed: the tests on either side each built
    their own rows.
    """
    from custom_components.imou_vd1_local.vision.verdict import LIVE

    assert _lines(0.95, "Rebecca", turn=-44.0)[0] == ("Rebecca", _shade(LIVE))
    assert _lines(0.95, None, turn=-44.0)[0] == ("UNKNOWN", _shade(LIVE))


def test_a_face_the_spoof_model_refuses_is_red_and_says_fake():
    """And says whose photograph it is, where that is known.

    "FAKE" on its own would leave somebody reading the page wondering
    whose face was being held up, which is the one thing they would want
    to know.
    """
    from custom_components.imou_vd1_local.vision.verdict import SPOOF

    red = _shade(SPOOF)
    known = _lines(0.1, "Rebecca")
    unknown = _lines(0.1)

    assert known[:2] == [("FAKE", red), ("Rebecca", red)]
    assert unknown[:2] == [("FAKE", red), ("UNKNOWN", red)]
    assert all(shade == red for _text, shade in known)


def test_a_face_that_could_not_be_weighed_is_not_drawn_as_a_living_one():
    """``-1`` is "nothing could be said", which is not "it is real"."""
    from custom_components.imou_vd1_local.vision.verdict import LIVE, UNDETERMINED

    known = _lines(-1.0, "Rebecca")
    unknown = _lines(-1.0)

    assert known[0] == ("Rebecca", _shade(UNDETERMINED))
    assert known[0][1] != _shade(LIVE)
    # And a face nobody knows still says so, rather than being a box with
    # nothing beside it at all.
    assert unknown[0] == ("UNKNOWN", _shade(UNDETERMINED))


def test_the_bar_is_the_one_the_worker_judges_by():
    """Two numbers in two files, because the worker cannot import ours.

    It runs as a script outside the package. If these ever part, a face
    the engine vouched for would be drawn as a fake, or worse.
    """
    from custom_components.imou_vd1_local.const import FACE_LIVE_ENOUGH
    from custom_components.imou_vd1_local.vision.verdict import LIVE, SPOOF

    assert _lines(FACE_LIVE_ENOUGH)[0][1] == _shade(LIVE)
    assert _lines(FACE_LIVE_ENOUGH - 0.001)[0][1] == _shade(SPOOF)


def test_the_detectors_own_confidence_is_still_there():
    """What somebody debugging a door reads when the boxes are odd."""
    lines = _lines(0.95, "Rebecca", score=0.42)

    assert lines[-1][0] == "0.42"


async def test_the_names_come_from_the_people_of_this_house(hass):
    """And are asked for once a look, not once a face.

    A landing with three people on it would otherwise open the people
    file three times for every frame drawn.
    """
    from custom_components.imou_vd1_local.face import asking

    asked = []

    async def naming_each(hass_, entry, runtime, vectors):
        asked.append(list(vectors))
        return ["Rebecca", None]

    entry = SimpleNamespace(entry_id="E")
    with patch.object(asking, "naming_each", naming_each):
        naming = panel_module._naming_for(hass, entry)
        rows = await naming(
            [(1.0, 2.0, 3.0, 4.0, 0.9, 0.9), (5.0, 6.0, 7.0, 8.0, 0.8, 0.2)],
            [[0.1], [0.2]],
        )

    assert len(asked) == 1
    assert rows[0][6] == "Rebecca"
    assert rows[1][6] is None


async def test_no_face_asks_nobody(hass):
    from custom_components.imou_vd1_local.face import asking

    async def never(*args):
        raise AssertionError("the people file was opened for no face at all")

    with patch.object(asking, "naming_each", never):
        naming = panel_module._naming_for(hass, SimpleNamespace(entry_id="E"))

        assert await naming([], []) == []


def test_the_page_offers_the_naming_calibration():
    """The card has to reach the two commands that do the work.

    Named here rather than left to a headless run of the whole tab: a
    button wired to a command nobody registered is a card that looks
    right and does nothing, and the names are the join between them.
    """
    page = PAGE.read_text(encoding="utf-8")

    assert "face/calibrate/naming" in page
    assert "face/calibrate/naming/accept" in page
    # Every word the card can show is reached from it. Named, not
    # pattern-matched on `t("...")`: one of them is chosen by a condition
    # and never appears as a literal call.
    for key in (
        "name_cal_title", "name_cal_none", "name_cal_cost", "name_cal_start",
        "name_cal_working", "name_cal_result", "name_cal_refused",
        "name_cal_measured",
    ):
        assert f'"{key}"' in page, key


def test_the_naming_bars_can_still_be_set_by_hand():
    """A measurement proposes; it does not take the dial away.

    The two bars stay ordinary settings on the form, and typing one
    clears the evidence rather than being refused -- which is the
    opposite of the threshold's rule, and deliberately so: a threshold
    has a floor the page enforces, and these two have each other.
    """
    from custom_components.imou_vd1_local.panel import _invalid

    assert _invalid({"face_certain": 51}) is None
    assert _invalid({"face_doubt": 36}) is None
    # And refused as a calibration's own, not merely as the wrong shape:
    # a dict fails the "must be text" rule at the end of the function too,
    # which would let this test pass with the rule gone.
    said = _invalid({"face_naming_calibration": {"at": "now"}})
    # The whole sentence, because the key's own name carries the word
    # "calibration" and the fallback rule at the end of the function says
    # "must be text" about the very same dict.
    assert said == (
        "face_naming_calibration is written by a calibration, not by the page"
    )


# -- a name earned once is kept while the face is still there -----------------


async def test_a_name_is_carried_along_the_walk(hass):
    """The fault this exists to fix, from a real arrival.

    Of 194 faces drawn over one walk up the corridor, 12 reached the
    bar -- the second or so where the face was 40 to 76 px. The same
    person a moment either side scored 0.2 to 0.5, smaller or turned,
    and was drawn as UNKNOWN. A name that flickers on for one second in
    the middle of an arrival reads as a recogniser that does not work.
    """
    from custom_components.imou_vd1_local.face import asking

    answers = [["maman"], [None], [None]]

    async def naming_each(hass_, entry, runtime, vectors):
        return answers.pop(0)

    entry = SimpleNamespace(entry_id="E")
    with patch.object(asking, "naming_each", naming_each):
        naming = panel_module._naming_for(hass, entry)
        near = await naming([(10.0, 10.0, 40.0, 40.0, 0.9, 0.9)], [[0.1]])
        on = await naming([(14.0, 10.0, 40.0, 40.0, 0.9, 0.9)], [[0.1]])
        away = await naming([(400.0, 10.0, 40.0, 40.0, 0.9, 0.9)], [[0.1]])

    assert near[0][6] == "maman"
    assert on[0][6] == "maman", "the name was dropped the moment the score dipped"
    assert away[0][6] is None, "a box somewhere else is not that face"


async def test_a_name_is_not_kept_for_ever(hass):
    """Somebody else standing where the last person stood is not an
    arrival, but it is a thing that happens -- a few seconds later.
    """
    from custom_components.imou_vd1_local.face import asking

    answers = [["maman"], [None]]

    async def naming_each(hass_, entry, runtime, vectors):
        return answers.pop(0)

    clock = [1000.0]
    with (
        patch.object(asking, "naming_each", naming_each),
        patch.object(panel_module.time, "monotonic", lambda: clock[0]),
    ):
        naming = panel_module._naming_for(hass, SimpleNamespace(entry_id="E"))
        await naming([(10.0, 10.0, 40.0, 40.0, 0.9, 0.9)], [[0.1]])
        clock[0] += panel_module.FACE_NAME_HOLD + 0.1
        later = await naming([(10.0, 10.0, 40.0, 40.0, 0.9, 0.9)], [[0.1]])

    assert later[0][6] is None


async def test_two_views_do_not_lend_each_other_a_name(hass):
    """The memory is one view's own: two pages on two doors must not
    name each other's visitors.
    """
    from custom_components.imou_vd1_local.face import asking

    async def never(hass_, entry, runtime, vectors):
        return [None]

    entry = SimpleNamespace(entry_id="E")
    with patch.object(asking, "naming_each", naming_each := never):
        first = panel_module._naming_for(hass, entry)
        second = panel_module._naming_for(hass, entry)
        await first([(10.0, 10.0, 40.0, 40.0, 0.9, 0.9)], [[0.1]])
        rows = await second([(10.0, 10.0, 40.0, 40.0, 0.9, 0.9)], [[0.1]])

    assert rows[0][6] is None


def test_how_much_two_boxes_share():
    assert panel_module._shared([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert panel_module._shared([0, 0, 10, 10], [100, 0, 10, 10]) == 0.0
    # Touching along an edge is not sharing.
    assert panel_module._shared([0, 0, 10, 10], [10, 0, 10, 10]) == 0.0
    assert 0.0 < panel_module._shared([0, 0, 10, 10], [5, 0, 10, 10]) < 1.0


async def test_the_hold_runs_from_the_last_real_match(hass):
    """Not from the last look. A name restamped every time the face is
    still there would never reach the hold at all, and the engine would
    never have to recognise that face again.

    Raised by a security reading of this very function.
    """
    from custom_components.imou_vd1_local.face import asking

    answers = [["maman"]] + [[None]] * 8

    async def naming_each(hass_, entry, runtime, vectors):
        return answers.pop(0)

    clock = [1000.0]
    with (
        patch.object(asking, "naming_each", naming_each),
        patch.object(panel_module.time, "monotonic", lambda: clock[0]),
    ):
        naming = panel_module._naming_for(hass, SimpleNamespace(entry_id="E"))
        said = []
        for _ in range(9):
            # The face never leaves, and is never recognised again.
            rows = await naming([(10.0, 10.0, 40.0, 40.0, 0.9, 0.9)], [[0.1]])
            said.append(rows[0][6])
            clock[0] += panel_module.FACE_NAME_HOLD / 2

    assert said[0] == "maman" and said[1] == "maman"
    assert said[-1] is None, "the name was held for ever by being restamped"


async def test_a_photograph_does_not_hand_its_name_to_a_live_face(hass):
    """A photograph of somebody who lives here looks like them, so it is
    named -- and must not lend that name to whoever steps in front of it.
    """
    from custom_components.imou_vd1_local.const import FACE_LIVE_ENOUGH
    from custom_components.imou_vd1_local.face import asking

    answers = [["maman"], [None]]

    async def naming_each(hass_, entry, runtime, vectors):
        return answers.pop(0)

    with patch.object(asking, "naming_each", naming_each):
        naming = panel_module._naming_for(hass, SimpleNamespace(entry_id="E"))
        spoof = await naming(
            [(10.0, 10.0, 40.0, 40.0, 0.9, FACE_LIVE_ENOUGH - 0.1)], [[0.1]]
        )
        after = await naming([(12.0, 10.0, 40.0, 40.0, 0.9, 0.95)], [[0.1]])

    # The photograph is still named on the drawing -- whose photograph it
    # is, is the thing worth reading -- but it leaves nothing behind.
    assert spoof[0][6] == "maman"
    assert after[0][6] is None


async def test_one_remembered_name_goes_to_one_face(hass):
    """Two people on the landing, one of them remembered: they must not
    both be drawn as that one.
    """
    from custom_components.imou_vd1_local.face import asking

    answers = [["maman"], [None, None]]

    async def naming_each(hass_, entry, runtime, vectors):
        return answers.pop(0)

    with patch.object(asking, "naming_each", naming_each):
        naming = panel_module._naming_for(hass, SimpleNamespace(entry_id="E"))
        await naming([(10.0, 10.0, 40.0, 40.0, 0.9, 0.9)], [[0.1]])
        both = await naming(
            [
                (12.0, 10.0, 40.0, 40.0, 0.9, 0.9),
                (14.0, 10.0, 40.0, 40.0, 0.9, 0.9),
            ],
            [[0.1], [0.2]],
        )

    assert [row[6] for row in both].count("maman") == 1


async def test_a_name_the_engine_gave_is_not_lent_to_the_face_beside_it(hass):
    """It was given to a face, not to a place."""
    from custom_components.imou_vd1_local.face import asking

    async def naming_each(hass_, entry, runtime, vectors):
        return ["maman", None]

    with patch.object(asking, "naming_each", naming_each):
        naming = panel_module._naming_for(hass, SimpleNamespace(entry_id="E"))
        rows = await naming(
            [
                (10.0, 10.0, 40.0, 40.0, 0.9, 0.9),
                (12.0, 10.0, 40.0, 40.0, 0.9, 0.9),
            ],
            [[0.1], [0.2]],
        )

    assert [row[6] for row in rows] == ["maman", None]
