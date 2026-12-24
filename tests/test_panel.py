"""The panel, and the commands its page uses to speak to the integration."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.helpers import entity_registry as er

from custom_components.imou_vd1_local import panel as panel_module
from custom_components.imou_vd1_local.const import DOMAIN
from custom_components.imou_vd1_local.panel import async_register_panel
from custom_components.imou_vd1_local.recorder import MEDIA_SUBDIR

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
    assert settings["face_certain"] == 75
    assert settings["face_doubt"] == 55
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


def test_every_setting_on_the_page_is_named_in_both_languages():
    """A setting whose wording is filed under the wrong key shows its key.

    The page asks for a setting's label as ``set_<name>`` and its hint as
    ``set_<name>_hint``. File the wording under the bare name and nothing
    errors: the owner is simply shown ``set_face_enabled`` where the label
    belongs, and no hint at all. That is how five settings shipped once,
    so the check is over every setting the page offers rather than over
    the one that happened to be noticed.
    """
    import re
    from pathlib import Path

    page = (
        Path(__file__).parents[1]
        / "custom_components/imou_vd1_local/frontend/panel.js"
    ).read_text(encoding="utf-8")
    offered = page.split("return [")[1].split("];")[0]
    names = re.findall(r'name: "([a-z_]+)", selector', offered)
    names += re.findall(r'number\("([a-z_]+)"', offered)
    assert len(names) >= 15, f"only found {names}"

    missing = [
        key
        for name in names
        for key in (f"set_{name}:", f"set_{name}_hint:")
        # Twice: once in the English table, once in the French one.
        if page.count(key) != 2
    ]
    assert not missing, f"not worded in both languages: {missing}"
