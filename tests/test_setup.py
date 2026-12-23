"""L'installation réelle de l'entrée : ce qu'elle branche, ce qu'elle débranche.

Rien n'est simulé ici de ce qui est mesuré : `async_setup_entry` et
`async_unload_entry` sont appelées telles quelles, par Home Assistant.
"""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from homeassistant.components import persistent_notification as pn
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import EVENT_STATE_CHANGED
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)

from custom_components.imou_vd1_local.const import DOMAIN
from custom_components.imou_vd1_local.local_stream import VD1Stream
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
    # Deux des quatre dépendances déclarées ne peuvent pas s'installer ici :
    # `frontend` veut le paquet `hass_frontend` et `ffmpeg` le paquet
    # `haffmpeg`, qu'un dépôt sans étape de compilation n'embarque pas. On
    # les déclare installées ; `http` et `stream`, eux, s'installent pour de
    # bon et sont ceux dont ce fichier se sert.
    hass.config.components.add("ffmpeg")
    hass.config.components.add("frontend")
    hass.config.media_dirs = {"local": str(tmp_path)}
    hass.http = SimpleNamespace(
        register_view=Mock(),
        async_register_static_paths=AsyncMock(),
        server_port=8123,
    )
    # Le modèle que le cloud rend, réduit à ce que les plateformes lisent.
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
        # Sans ca, la plateforme « switch » demande au cloud s'il sait
        # changer de mode d'alimentation -- et ouvre une vraie socket.
        patch(
            "custom_components.imou_vd1_local.api.ImouCloud.async_supports_power_mode",
            AsyncMock(return_value=False),
        ),
        patch("custom_components.imou_vd1_local.panel.frontend"),
        patch("custom_components.imou_vd1_local.add_extra_js_url"),
        patch(
            "custom_components.imou_vd1_local.push.async_register_push", AsyncMock()
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    return entry


def recorder_of(hass, entry):
    """L'enregistreur que l'installation a fabriqué pour cette entrée."""
    return hass.data[f"{DOMAIN}_recording"]["recorders"][entry.entry_id]


def settings_store(hass, entry):
    return hass.data[f"{DOMAIN}_recording"]["store"]


def listeners(hass) -> int:
    """Combien d'abonnés aux changements d'état porte le bus."""
    return hass.bus.async_listeners().get(EVENT_STATE_CHANGED, 0)


# -- ce que l'installation branche ---------------------------------------------


async def test_setup_puts_the_trigger_on_the_bus_and_the_page_in_the_sidebar(
    hass, installed
):
    assert installed.state is ConfigEntryState.LOADED
    assert installed.entry_id in hass.data[DOMAIN]
    assert hass.data.get(PANEL_REGISTERED) is True
    recorder = recorder_of(hass, installed)
    # Et rien n'enregistre : l'installation ne choisit pas pour
    # l'utilisateur, et le monde peut bien bouger devant la porte.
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
    # Tout l'intérêt du magasin à part : écrire un réglage ne touche pas à
    # l'entrée, donc ne recharge pas l'intégration, donc ne coupe pas le
    # direct que quelqu'un regarde.
    recorder = recorder_of(hass, installed)
    store = settings_store(hass, installed)
    with patch.object(
        type(recorder), "async_record", AsyncMock(return_value=None)
    ) as record:
        await store.async_set(
            installed.entry_id,
            {"enabled": True, "trigger_entity": MOTION, "trigger_to": "on"},
        )
        assert installed.state is ConfigEntryState.LOADED  # rien n'a rechargé
        hass.states.async_set(MOTION, "off")
        await hass.async_block_till_done()
        hass.states.async_set(MOTION, "on")
        await hass.async_block_till_done()
        await asyncio.sleep(0)
    assert record.await_count == 1


async def test_setup_says_hello_once_and_never_again(hass, installed):
    notice = pn._async_get_or_create_notifications(hass)[ARRIVAL_ID]
    assert PANEL_URL_PATH in notice["message"]
    assert await async_announce(hass) is False


# -- ce que le déchargement débranche ------------------------------------------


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
        # Le préchauffage parle au vrai judas, qui n'est pas là.
        patch.object(VD1Stream, "async_prewarm", AsyncMock(return_value=True)),
    ):
        freezer.tick(11)
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
        assert len(opened) == 1  # le judas est tenu éveillé
        assert hass.data[WARM_DATA][installed.entry_id] is opened[0]
        assert recorder._holds == 1

        before = listeners(hass)
        assert await hass.config_entries.async_unload(installed.entry_id)
        await hass.async_block_till_done()

    assert installed.state is ConfigEntryState.NOT_LOADED
    # L'abonnement, la minuterie, le flux tenu, l'étagère et le compte.
    assert listeners(hass) == before - 1
    assert opened[0].stopped == 1
    assert hass.data[WARM_DATA] == {}
    assert recorder._holds == 0
    assert installed.entry_id not in hass.data[DOMAIN]
    # Et plus un tic : une minuterie survivante tiendrait un appareil sur
    # batterie éveillé sans plus personne pour le relâcher.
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
    # Le runtime part en tête de `async_unload_entry`, et plusieurs `await`
    # le séparent du moment où l'abonnement quitte le bus.
    recorder = recorder_of(hass, installed)
    store = settings_store(hass, installed)
    await store.async_set(
        installed.entry_id,
        {"enabled": True, "trigger_entity": MOTION, "trigger_to": "on"},
    )
    hass.states.async_set(MOTION, "off")
    await hass.async_block_till_done()
    # Ce que fait la première ligne de `async_unload_entry`, remis en place
    # ensuite pour que le vrai déchargement de la fin du test aboutisse.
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
    """Un flux Home Assistant pour de faux, mais tenu pour de vrai."""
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
