"""The store the recording settings are kept in."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from custom_components.imou_vd1_local.store import VD1Store


async def test_settings_start_from_the_defaults(hass):
    store = VD1Store(hass)
    await store.async_load()
    assert store.settings("entry-1") == {
        "enabled": False, "trigger_entity": None, "trigger_to": None,
        "skip_entity": None, "skip_when": None,
        "clip_seconds": 30, "continuous": False, "segment_seconds": 600,
        "hold_ready": False, "keep_days": 14, "keep_gigabytes": 5,
        # Face recognition. Written down before anything reads them, so a
        # setting chosen today survives the release that starts using it.
        "face_enabled": False, "face_certain": 45, "face_doubt": 36,
        "face_accept_undetermined": False, "face_debug": False,
        # Nothing until a calibration at this door writes them. None means
        # the model's own, which is a benchmark's number and not a door's.
        "face_detect_threshold": None, "face_detect_size": None,
        "face_detect_calibration": None,
        # Nor until the naming calibration has read this door's own clips.
        "face_naming_calibration": None,
        # Nor until somebody puts a tape measure to two stands at this
        # door: a fisheye and an average skull are not a distance.
        "face_distance_fit": None,
        # Off until chosen: lifting the veil costs a third more processor
        # time on the assistant's encoder and over two thirds on the live
        # one, and this integration runs on machines that have none spare.
        "steady_light": False,
    }


async def test_without_a_supervisor_the_face_settings_are_not_there_at_all(
    hass, no_supervisor
):
    """Home Assistant Container and Core cannot run the add-on, so the whole
    feature is absent rather than present and refusing.

    Absent from the settings is absent everywhere: the page draws what it is
    given, the trigger asks the same dict whether to look at a face, and the
    entities are made from it. One question, asked once, in this file.
    """
    store = VD1Store(hass)
    await store.async_load()
    settings = store.settings("entry-1")
    assert [key for key in settings if key.startswith("face_")] == []
    # And the rest is untouched: nothing else goes with it.
    assert settings["clip_seconds"] == 30
    assert settings["steady_light"] is False


async def test_without_a_supervisor_a_face_setting_cannot_be_written(
    hass, no_supervisor
):
    """A page that cannot show it must not be able to set it either."""
    store = VD1Store(hass)
    await store.async_load()
    with pytest.raises(ValueError):
        await store.async_set("entry-1", {"face_enabled": True})


async def test_a_face_setting_already_written_is_kept_but_not_handed_out(
    hass, no_supervisor
):
    """Moving a configuration to a Container must not throw the choice away.

    The setting stays on the disk, unreadable here and unread; move back to
    an installation with a Supervisor and it is answered again, as it was.
    """
    store = VD1Store(hass)
    store._settings["entry-1"] = {"face_enabled": True, "clip_seconds": 45}
    settings = store.settings("entry-1")
    assert "face_enabled" not in settings
    assert settings["clip_seconds"] == 45
    assert store._settings["entry-1"]["face_enabled"] is True


async def test_set_merges_and_leaves_other_entries_alone(hass):
    store = VD1Store(hass)
    await store.async_load()
    await store.async_set("entry-1", {"clip_seconds": 45})
    assert store.settings("entry-1")["clip_seconds"] == 45
    assert store.settings("entry-2")["clip_seconds"] == 30


async def test_set_refuses_an_unknown_key(hass):
    store = VD1Store(hass)
    await store.async_load()
    with pytest.raises(ValueError):
        await store.async_set("entry-1", {"rm_rf": True})


async def test_keep_marks_survive_a_reload(hass):
    store = VD1Store(hass)
    await store.async_load()
    await store.async_keep("entry-1", "2026-12-20/12-04-11.mp4", True)
    again = VD1Store(hass)
    await again.async_load()
    assert again.kept("entry-1") == {"2026-12-20/12-04-11.mp4"}


async def test_writing_a_setting_does_not_touch_the_config_entry(hass, entry):
    # Writing a setting must not reload the integration: an entry that
    # changes tells its listener, which reloads, and a recording under way
    # would die with it.
    listener = AsyncMock()
    entry.add_update_listener(listener)

    # A control: the listener really does hear a true change of options.
    hass.config_entries.async_update_entry(entry, options={"cooldown_seconds": 11})
    await hass.async_block_till_done()
    assert listener.await_count == 1

    before = dict(entry.options)
    store = VD1Store(hass)
    await store.async_load()
    await store.async_set(entry.entry_id, {"enabled": True})
    await store.async_keep(entry.entry_id, "2026-12-20/12-04-11.mp4", True)
    await hass.async_block_till_done()

    assert listener.await_count == 1  # not called again
    assert dict(entry.options) == before
