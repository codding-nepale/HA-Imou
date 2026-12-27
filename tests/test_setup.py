"""Setting the entry up for real: what it plugs in, what it unplugs.

Nothing that is measured here is faked: `async_setup_entry` and
`async_unload_entry` are called just as they are, by Home Assistant.
"""

from __future__ import annotations

import asyncio
import pathlib
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import yaml
from homeassistant.components import persistent_notification as pn
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.exceptions import ServiceNotSupported
from homeassistant.helpers import entity_registry as er, selector
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)

from custom_components.imou_vd1_local.api import PowerShape
from custom_components.imou_vd1_local.const import (
    CLOUD_HOSTS,
    DOMAIN,
    RENAMED_CLOUD_HOSTS,
    SERVICE_CAPABILITIES,
    SERVICE_PREPARE,
    SERVICE_RECORD,
    SERVICE_STOP_RECORD,
    cloud_region,
)
from custom_components.imou_vd1_local.local_stream import VD1Stream
from custom_components.imou_vd1_local import panel
from custom_components.imou_vd1_local.panel import PANEL_REGISTERED, PANEL_URL_PATH
from custom_components.imou_vd1_local.trigger import (
    ARRIVAL_ID,
    WARM_DATA,
    VD1Trigger,
    async_announce,
)

MOTION = "binary_sensor.motion"


@pytest.fixture
def no_jpeg(monkeypatch):
    jpeg = types.ModuleType("turbojpeg")
    jpeg.TurboJPEG = object
    monkeypatch.setitem(sys.modules, "turbojpeg", jpeg)


@pytest.fixture
async def installed(hass, no_jpeg, tmp_path):
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={"app_id": "id", "app_secret": "secret", "device_id": "DEV1"},
        options={"cooldown_seconds": 10},
    )
    entry.add_to_hass(hass)
    # Two of the four declared dependencies cannot be set up here:
    # `frontend` wants the `hass_frontend` package and `ffmpeg` the
    # `haffmpeg` one, which a repository with no build step does not carry.
    # We declare those two set up; `http` and `stream` do get set up for
    # real, and they are the ones this file makes use of.
    hass.config.components.add("ffmpeg")
    hass.config.components.add("frontend")
    hass.config.media_dirs = {"local": str(tmp_path)}
    hass.http = SimpleNamespace(
        register_view=Mock(),
        async_register_static_paths=AsyncMock(),
        server_port=8123,
    )
    # The model the cloud hands back, cut down to what the platforms read.
    device = SimpleNamespace(
        device_id="DEV1",
        device_name="Door Bell",
        model="VD1",
        swversion="1.0",
        sensors={},
        switches={},
        selects={},
    )
    with (
        patch(
            "custom_components.imou_vd1_local.api.ImouCloud.async_get_ha_device",
            AsyncMock(return_value=device),
        ),
        patch(
            "custom_components.imou_vd1_local.api.ImouCloud.async_local_password",
            AsyncMock(return_value="pw"),
        ),
        patch(
            "custom_components.imou_vd1_local.api.ImouCloud.async_update", AsyncMock()
        ),
        patch(
            "custom_components.imou_vd1_local.api.ImouCloud.async_close", AsyncMock()
        ),
        # Without this, the switch platform asks the cloud whether it can
        # change the power mode -- and opens a real socket.
        patch(
            "custom_components.imou_vd1_local.api.ImouCloud.async_power_shape",
            AsyncMock(return_value=PowerShape()),
        ),
        patch("custom_components.imou_vd1_local.panel.frontend"),
        patch("custom_components.imou_vd1_local.add_extra_js_url"),
        patch(
            "custom_components.imou_vd1_local.push.async_register_push", AsyncMock()
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        yield entry


def recorder_of(hass, entry):
    """The recorder that setting the entry up made for it."""
    return hass.data[f"{DOMAIN}_recording"]["recorders"][entry.entry_id]


def settings_store(hass, entry):
    return hass.data[f"{DOMAIN}_recording"]["store"]


def listeners(hass) -> int:
    """How many state-change listeners the bus carries."""
    return hass.bus.async_listeners().get(EVENT_STATE_CHANGED, 0)


# -- what setting up plugs in --------------------------------------------------


async def test_setup_puts_the_trigger_on_the_bus_and_the_page_in_the_sidebar(
    hass, installed
):
    assert installed.state is ConfigEntryState.LOADED
    assert installed.entry_id in hass.data[DOMAIN]
    assert hass.data.get(PANEL_REGISTERED) is True
    recorder = recorder_of(hass, installed)
    # And nothing records: setting up does not choose for the user, and
    # the world may move about in front of the door all it likes.
    with patch.object(
        type(recorder), "async_record", AsyncMock(return_value=None)
    ) as record:
        for state in ("off", "on", "off", "on"):
            hass.states.async_set(MOTION, state)
            await hass.async_block_till_done()
        await asyncio.sleep(0)
    record.assert_not_awaited()
    assert recorder.status()["recording"] is False
    assert recorder._holds == 0


async def test_a_setting_saved_while_running_takes_effect_with_no_reload(
    hass, installed, freezer
):
    # The whole point of the store being apart: writing a setting does not
    # touch the entry, so it does not reload the integration, so it does
    # not cut off the live view somebody is watching.
    recorder = recorder_of(hass, installed)
    store = settings_store(hass, installed)
    with patch.object(
        type(recorder), "async_record", AsyncMock(return_value=None)
    ) as record:
        await store.async_set(
            installed.entry_id,
            {"enabled": True, "trigger_entity": MOTION, "trigger_to": "on"},
        )
        assert installed.state is ConfigEntryState.LOADED  # nothing reloaded
        hass.states.async_set(MOTION, "off")
        await hass.async_block_till_done()
        hass.states.async_set(MOTION, "on")
        await hass.async_block_till_done()
        await asyncio.sleep(0)
    assert record.await_count == 1


async def save_settings(hass, entry, **changes) -> None:
    """Writes settings the way the panel's page does."""
    connection = Mock()
    connection.user.is_admin = True
    panel.ws_settings_set(
        hass,
        connection,
        {
            "id": 1,
            "type": f"{DOMAIN}/settings/set",
            "entry_id": entry.entry_id,
            "changes": changes,
        },
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    connection.send_error.assert_not_called()
    connection.send_result.assert_called_once()


def debug_camera(hass) -> str | None:
    return er.async_get(hass).async_get_entity_id(
        "camera", DOMAIN, "DEV1_camera_face_debug"
    )


async def test_the_debug_camera_is_there_only_while_its_toggle_is_on(
    hass, installed
):
    def cameras() -> int:
        return len(hass.states.async_entity_ids("camera"))

    assert debug_camera(hass) is None
    for_use = cameras()

    await save_settings(hass, installed, face_debug=True)
    assert installed.state is ConfigEntryState.LOADED
    assert hass.states.get(debug_camera(hass)) is not None
    assert cameras() == for_use + 1
    registry = er.async_get(hass)
    assert registry.async_get(debug_camera(hass)).entity_category == "diagnostic"

    # Off again, and nothing of it is left, not even a greyed-out name.
    await save_settings(hass, installed, face_debug=False)
    assert installed.state is ConfigEntryState.LOADED
    assert debug_camera(hass) is None
    assert cameras() == for_use


async def test_without_a_supervisor_the_face_entities_are_never_made(
    no_supervisor, hass, installed
):
    """No Supervisor, no add-on, and by the owner's ruling no recognition.

    An entity that exists and never has a value is worse than one that was
    never made: it is a name a dashboard can be pointed at and an automation
    can wait on for ever. So the two the recogniser feeds are not created,
    and neither is the debug camera whose setting is not there to be read.
    """
    registry = er.async_get(hass)
    unique = {
        entity.unique_id
        for entity in er.async_entries_for_config_entry(registry, installed.entry_id)
    }
    assert "DEV1_face_last" not in unique
    assert "DEV1_face_distance" not in unique
    assert debug_camera(hass) is None
    # The rest of the integration is untouched: this removes a feature, not
    # the peephole.
    assert "DEV1_wakes_last_hour" in unique
    assert hass.states.async_entity_ids("camera")


async def test_with_a_supervisor_the_face_entities_are_made(hass, installed):
    """The control for the test above: on the owner's own kind of
    installation both of them are there, and that is what makes their
    absence mean something."""
    unique = {
        entity.unique_id
        for entity in er.async_entries_for_config_entry(
            er.async_get(hass), installed.entry_id
        )
    }
    assert {"DEV1_face_last", "DEV1_face_distance"} <= unique


async def test_only_a_change_of_the_debug_toggle_reloads(hass, installed):
    # A reload cuts the live view: no other write may cost that.
    with patch.object(hass.config_entries, "async_schedule_reload") as reload:
        await save_settings(hass, installed, steady_light=True)
        await save_settings(hass, installed, face_debug=False)  # as it was
        reload.assert_not_called()
        await save_settings(hass, installed, face_debug=True)
        reload.assert_called_once_with(installed.entry_id)
        await save_settings(hass, installed, face_debug=True, clip_seconds=20)
        await save_settings(hass, installed, steady_light=False)
        reload.assert_called_once()


async def test_the_page_never_takes_the_debug_camera_for_its_picture(
    hass, installed
):
    await save_settings(hass, installed, face_debug=True)
    registry = er.async_get(hass)
    debug = debug_camera(hass)
    assert debug is not None
    for entity in er.async_entries_for_config_entry(registry, installed.entry_id):
        if entity.domain == "camera" and entity.entity_id != debug:
            registry.async_update_entity(
                entity.entity_id, disabled_by=er.RegistryEntryDisabler.USER
            )
    assert panel._camera_of(hass, installed.entry_id) is None


async def test_the_debug_camera_refuses_the_actions_meant_for_use(
    hass, installed
):
    # It is a camera, so the camera actions offer it; it can do none of
    # them. Named outright it must refuse in words, and a call aimed at
    # every camera must pass it by rather than die on it halfway.
    await save_settings(hass, installed, face_debug=True)
    debug = debug_camera(hass)
    assert debug is not None

    for service in (SERVICE_PREPARE, SERVICE_RECORD, SERVICE_STOP_RECORD):
        with pytest.raises(ServiceNotSupported):
            await hass.services.async_call(
                DOMAIN, service, {"entity_id": debug}, blocking=True
            )
    with pytest.raises(ServiceNotSupported):
        await hass.services.async_call(
            DOMAIN,
            SERVICE_CAPABILITIES,
            {"entity_id": debug},
            blocking=True,
            return_response=True,
        )

    # And the ones for use still answer when the call is aimed at them all.
    recorder = AsyncMock()
    with patch(
        "custom_components.imou_vd1_local.camera.async_recorder_for",
        AsyncMock(return_value=recorder),
    ):
        await hass.services.async_call(
            DOMAIN, SERVICE_STOP_RECORD, {"entity_id": "all"}, blocking=True
        )
    assert recorder.async_stop.await_count  # the cameras for use were reached


def test_the_editor_is_told_the_same_rule_as_the_platform(no_jpeg):
    # `services.yaml` is the editor's copy of what camera.py enforces: no
    # action is offered to a camera that cannot do it. Home Assistant
    # refuses a description whose feature name it cannot resolve, so this
    # pins the spelling as well as the rule.
    from homeassistant.components.camera import CameraEntityFeature

    from custom_components.imou_vd1_local import camera

    described = yaml.safe_load(
        (pathlib.Path(camera.__file__).parent / "services.yaml").read_text()
    )
    assert described
    for name, description in described.items():
        target = selector.TargetSelector(description["target"]).config
        assert target["entity"][0]["supported_features"] == [
            CameraEntityFeature.STREAM.value
        ], name


async def test_setup_says_hello_once_and_never_again(hass, installed):
    notice = pn._async_get_or_create_notifications(hass)[ARRIVAL_ID]
    assert PANEL_URL_PATH in notice["message"]
    assert await async_announce(hass) is False


# -- what unloading unplugs ----------------------------------------------------


async def test_unload_takes_the_listener_the_timer_and_the_hold_with_it(
    hass, installed, freezer
):
    recorder = recorder_of(hass, installed)
    store = settings_store(hass, installed)
    await store.async_set(
        installed.entry_id, {"enabled": True, "hold_ready": True}
    )
    opened: list = []
    with (
        patch.object(
            VD1Trigger, "_open_stream", lambda self, url: _held(opened, url)
        ),
        # The prewarm talks to the real peephole, which is not here.
        patch.object(VD1Stream, "async_prewarm", AsyncMock(return_value=True)),
    ):
        freezer.tick(11)
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
        assert len(opened) == 1  # the peephole is held awake
        assert hass.data[WARM_DATA][installed.entry_id] is opened[0]
        assert recorder._holds == 1

        before = listeners(hass)
        assert await hass.config_entries.async_unload(installed.entry_id)
        await hass.async_block_till_done()

    assert installed.state is ConfigEntryState.NOT_LOADED
    # The listener, the timer, the held stream, the shelf and the count.
    assert listeners(hass) == before - 1
    assert opened[0].stopped == 1
    assert hass.data[WARM_DATA] == {}
    assert recorder._holds == 0
    assert installed.entry_id not in hass.data[DOMAIN]
    # And not one tick more: a timer left running would hold a device on
    # battery awake with nobody left to let it go.
    prewarms = len(opened)
    freezer.tick(120)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(opened) == prewarms


async def test_unload_stops_the_segment_loop(hass, installed, freezer):
    recorder = recorder_of(hass, installed)
    store = settings_store(hass, installed)
    await store.async_set(
        installed.entry_id, {"enabled": True, "continuous": True}
    )
    with patch.object(
        type(recorder), "_record", AsyncMock(return_value=None)
    ):
        freezer.tick(11)
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
        assert recorder._continuous is not None
        assert await hass.config_entries.async_unload(installed.entry_id)
        await hass.async_block_till_done()
    assert recorder._continuous is None


async def test_a_state_change_during_the_unload_starts_nothing(
    hass, installed, freezer
):
    # The runtime is taken away in the first line of `async_unload_entry`,
    # and several `await`s separate that from the moment the listener
    # leaves the bus.
    recorder = recorder_of(hass, installed)
    store = settings_store(hass, installed)
    await store.async_set(
        installed.entry_id,
        {"enabled": True, "trigger_entity": MOTION, "trigger_to": "on"},
    )
    hass.states.async_set(MOTION, "off")
    await hass.async_block_till_done()
    # What the first line of `async_unload_entry` does, put back after so
    # that the real unload at the end of the test goes through.
    runtime = hass.data[DOMAIN].pop(installed.entry_id)
    try:
        with patch.object(
            type(recorder), "async_record", AsyncMock(return_value=None)
        ) as record:
            hass.states.async_set(MOTION, "on")
            await hass.async_block_till_done()
            await asyncio.sleep(0)
        record.assert_not_awaited()
    finally:
        hass.data[DOMAIN][installed.entry_id] = runtime


def _held(opened: list, url: str):
    """A Home Assistant stream in make-believe, but held for real."""
    stream = SimpleNamespace(
        url=url,
        stopped=0,
        dynamic_stream_settings=SimpleNamespace(preload_stream=True),
    )
    outputs: dict = {}

    async def stop() -> None:
        stream.stopped += 1
        outputs.clear()

    async def remove_provider(provider) -> None:
        outputs.pop(provider.name, None)
        if not outputs:
            await stop()

    def add_provider(fmt, timeout=None):
        outputs[fmt] = SimpleNamespace(name=fmt, last_segment=None)
        return outputs[fmt]

    stream.add_provider = add_provider
    stream.outputs = lambda: dict(outputs)
    stream.remove_provider = remove_provider
    stream.start = AsyncMock()
    stream.stop = stop
    opened.append(stream)
    return stream


# -- the cloud region, after the labels were translated ---------------------- #


def test_a_region_saved_before_the_translation_still_finds_its_server():
    """The labels were French, and a config entry stores the label itself.

    Somebody who set this up on the Oregon server would otherwise match no
    key at all, and the lookup's fallback would move them to the default
    one -- another continent's cloud, chosen for them in silence.
    """
    assert cloud_region("Amérique du Nord (Oregon)") == "North America (Oregon)"
    assert CLOUD_HOSTS[cloud_region("Chine")] == "openapi.lechange.cn"


def test_a_region_saved_in_the_new_spelling_is_left_alone():
    assert cloud_region("Europe (Frankfurt)") == "Europe (Frankfurt)"


@pytest.mark.parametrize("stored", [None, "", "Somewhere else entirely"])
def test_a_region_we_cannot_place_falls_back_to_the_first(stored):
    assert cloud_region(stored) == next(iter(CLOUD_HOSTS))


def test_every_old_label_names_a_region_that_exists():
    """A rename that points nowhere would be worse than no table at all."""
    assert set(RENAMED_CLOUD_HOSTS.values()) <= set(CLOUD_HOSTS)


# -- the models, fetched on setting up and never opened ----------------------


def _watch_fetch(monkeypatch, tmp_path, fail=None):
    """What the fetch is asked for, with no network behind it.

    Put in place **before** the entry is set up, because the background
    task starts there: a failure arranged afterwards would arrive after
    the download it was meant to break.
    """
    from custom_components.imou_vd1_local.vision import fetch

    seen = SimpleNamespace(asked=[])

    async def fetched(hass_, name):
        seen.asked.append(name)
        if fail is not None:
            raise fail
        return tmp_path / name

    monkeypatch.setattr(fetch, "async_fetch_model", fetched)
    return seen


@pytest.fixture
def fetches(monkeypatch, tmp_path):
    return _watch_fetch(monkeypatch, tmp_path)


@pytest.fixture
def fetches_refused(monkeypatch, tmp_path):
    from custom_components.imou_vd1_local.vision.fetch import VisionDownloadError

    return _watch_fetch(
        monkeypatch, tmp_path, fail=VisionDownloadError("no network")
    )


async def test_setting_up_fetches_every_recognition_model(
    hass, fetches, installed
):
    """Downloaded at install and at update, and never opened.

    The digests live in `const.MODELS`, so a release recording a newer
    model no longer matches what is on disk and the bundle is replaced --
    which is what makes this an update path and not only an install one.
    """
    from custom_components.imou_vd1_local.const import FACE_MODELS

    await hass.async_block_till_done(wait_background_tasks=True)

    assert tuple(fetches.asked) == FACE_MODELS
    assert installed.state is ConfigEntryState.LOADED


@pytest.fixture
def short_config(hass, monkeypatch):
    """A configuration directory a unix socket's path will fit inside.

    The shared test one lives under `site-packages`, which is most of the
    hundred-odd bytes a `sockaddr_un` has. The door says so and carries on
    there; this is for the tests that need the socket itself.
    """
    import tempfile

    made = Path(tempfile.mkdtemp(prefix="vd1s-"))
    monkeypatch.setattr(hass.config, "config_dir", str(made))
    yield made
    shutil.rmtree(made, ignore_errors=True)


async def test_the_add_on_is_listened_for_from_set_up(
    short_config, hass, fetches, installed
):
    """Not from the first visitor, which is when the socket used to appear.

    The add-on starts before Home Assistant and calls until something
    answers. If nothing answered until somebody stood at the door, its log
    would read "waiting for Home Assistant to listen" for hours and an
    owner would have no way to tell that from a fault.

    No model is opened by this and no process is started: it is an object
    and a socket.
    """
    from custom_components.imou_vd1_local.face import asking, doorway

    await hass.async_block_till_done(wait_background_tasks=True)

    assert hass.data.get(doorway.DATA) is not None, (
        "nothing is listening for the add-on"
    )
    # And no worker was made: the socket is the standard library and
    # nothing more, which is the whole reason it is not the worker's.
    # That it imports nothing of the engine is proved structurally, in
    # `tests/face/test_doorway.py`, where another test file cannot have
    # loaded it first.
    assert asking.shared(hass).worker is None


async def test_without_a_supervisor_nothing_listens_for_an_add_on(
    short_config, no_supervisor, hass, fetches, installed
):
    """There can be no add-on, so there is no socket and no worker made."""
    from custom_components.imou_vd1_local.face import doorway

    await hass.async_block_till_done(wait_background_tasks=True)

    assert hass.data.get(doorway.DATA) is None


async def test_without_a_supervisor_no_model_is_downloaded_at_all(
    no_supervisor, hass, fetches, installed
):
    """Tens of megabytes for a feature this installation cannot have.

    The bundles are fetched at every setup so that an update replaces them.
    Where face recognition is not offered there is nothing to replace, and
    the download is a cost with nothing on the other side of it.
    """
    await hass.async_block_till_done(wait_background_tasks=True)

    assert fetches.asked == []
    assert installed.state is ConfigEntryState.LOADED


async def test_a_model_that_cannot_be_fetched_never_refuses_the_peephole(
    hass, fetches_refused, installed
):
    # Not having them refuses a photograph and a run at the door, in words
    # of their own. Neither is a reason to refuse the camera.
    await hass.async_block_till_done(wait_background_tasks=True)

    assert fetches_refused.asked  # it really was tried
    assert installed.state is ConfigEntryState.LOADED
    assert hass.states.async_entity_ids("camera")
