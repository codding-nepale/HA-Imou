"""The panel, and the commands its page uses to speak to the integration."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.components import websocket_api
from homeassistant.components.frontend import websocket_get_translations
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.translation import async_get_translations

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
FILLED = ("en", "fr")
UNFILLED = ("cs", "da", "de", "es", "it", "nb", "nl", "pl", "pt", "ru", "sk", "sv", "zh-Hans")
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
    """Every setting the form puts on the screen, read off the form itself."""
    offered = _page().split("return [")[1].split("];")[0]
    names = re.findall(r'name: "([a-z_]+)", selector', offered)
    names += re.findall(r'number\("([a-z_]+)"', offered)
    return names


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


def test_the_thirteen_other_languages_are_left_as_they_were():
    """Untouched, and never filled in by a machine.

    Each still parses, still carries the four sections it had, and has no
    panel section of its own: a blank or a guess there would be shown in
    preference to the English that is otherwise served in its place.
    """
    english = json.loads((TRANSLATIONS / "en.json").read_text(encoding="utf-8"))
    for language in UNFILLED:
        words = json.loads((TRANSLATIONS / f"{language}.json").read_text(encoding="utf-8"))
        assert set(words) == {"config", "options", "entity", "services"}, language
        assert "panel" not in words, language
        # Never a key English has not got, at any depth: a key with no
        # English behind it is one nobody can read and nobody can fall back
        # from. They are allowed to have fewer -- these thirteen already lag
        # on the TURN options, and those fall back to English today.
        assert _keys(words) <= _keys(english), sorted(_keys(words) - _keys(english))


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
        "5",
        "e958842844a8e5ca483774a418c2155b71df1da8324c68948e8e1ab781ebc6c1",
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


async def test_a_language_nobody_has_translated_is_answered_in_english(hass):
    """German has no panel section: the page must read English, not keys."""
    words = await async_get_translations(hass, "de", "panel", [DOMAIN])
    assert words, "German was answered with nothing at all"
    assert words == {f"{PREFIX}{key}": text for key, text in _panel_words("en").items()}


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
globalThis.document = { createElement: () => ({ append() {}, setAttribute() {} }) };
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

  // Answered, with one word missing from the answer.
  const holed = section(frPath);
  delete holed.set_face_debug;
  const half = open(() => Promise.resolve({ resources: resources(holed) }));
  await settle();
  report.missing_word = half.t("set_face_debug");
  report.missing_word_neighbour = half.t("set_face_debug_hint");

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


def test_one_word_missing_from_the_answer_is_shown_in_english(page_answers):
    """The third way this can go wrong, and the one that shows up as a key.

    Home Assistant underlays English itself, so this is a belt on top of a
    brace -- but it is the belt that holds if the answer is ever built
    anywhere else.
    """
    assert page_answers["missing_word"] == _panel_words("en")["set_face_debug"]
    assert page_answers["missing_word_neighbour"] == _panel_words("fr")["set_face_debug_hint"]
