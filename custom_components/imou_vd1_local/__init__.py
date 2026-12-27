"""Imou VD1 integration (local): live view stays local, waking and sleeping
go through the cloud."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

from homeassistant.components.frontend import add_extra_js_url
from homeassistant.components.http import StaticPathConfig
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant

from .api import ImouCloud
from .charge import Gate
from .const import (
    CLOUD_HOSTS,
    cloud_region,
    CONF_APP_ID,
    FACE_MODELS,
    WATCH_VIEW,
    CONF_APP_SECRET,
    CONF_COOLDOWN,
    CONF_MAX_WAKES_PER_HOUR,
    CONF_RESOLUTION,
    CONF_TURN_API_TOKEN,
    CONF_TURN_KEY_ID,
    CONF_VIDEO_CODEC,
    DEFAULT_COOLDOWN,
    DEFAULT_MAX_WAKES_PER_HOUR,
    DEFAULT_RESOLUTION,
    DEFAULT_VIDEO_CODEC,
    DOMAIN,
    POWER_MODE_DATA,
    RESOLUTIONS,
)
from .coordinator import VD1Coordinator
from .face import async_release as async_release_faces
from .face import async_wait_for_the_addon
from .hls import VD1HlsManager, VD1HlsView
from .local_stream import VD1Stream
from .panel import async_register_panel, async_track_motion, async_track_sweep
from .recorder import async_recorder_for, async_release_recorder
from .supervisor import faces_possible
from .trigger import VD1Trigger, async_announce
from .turn import VD1Turn, valid_key_id

_LOGGER = logging.getLogger(__name__)

FRONTEND_PATH = "/imou_vd1_local/prepare.js"
# Bumped by hand whenever prepare.js changes, so browsers that cached the
# previous one fetch it again instead of running yesterday's copy.
FRONTEND_VERSION = "10"
FRONTEND_REGISTERED = f"{DOMAIN}_frontend"

PLATFORMS: list[Platform] = [
    Platform.CAMERA,
    Platform.SENSOR,
    Platform.BINARY_SENSOR,
    Platform.BUTTON,
    Platform.SELECT,
    Platform.SWITCH,
]


@dataclass
class VD1Runtime:
    cloud: ImouCloud
    coordinator: VD1Coordinator
    stream: VD1Stream
    stream_url: str
    assistant_url: str
    hls: VD1HlsManager
    # None unless a Cloudflare TURN key is configured; the assistants'
    # camera then offers it to Alexa alongside its own addresses.
    turn: VD1Turn | None = None
    # Whether anything should be asked of the peephole at all. See charge.py:
    # it refuses only on something measured, and never on not knowing.
    gate: Gate | None = None


async def _async_serve_prepare_script(hass: HomeAssistant) -> None:
    """Hand the dashboard the little script that warms the peephole early.

    The peephole needs twelve seconds to show a picture, ten of them its own
    hardware. Nothing can shorten that once the click has happened, so the
    script starts the warm-up a moment before: a pointer resting on the
    "prepare" button, or a finger landing on it. It is registered once for
    the instance, not once per peephole.
    """
    if hass.data.get(FRONTEND_REGISTERED):
        return
    hass.data[FRONTEND_REGISTERED] = True
    await hass.http.async_register_static_paths(
        [
            StaticPathConfig(
                FRONTEND_PATH,
                str(Path(__file__).parent / "frontend" / "prepare.js"),
                # Cached copies would outlive a fix; the version below is what
                # lets a new one through.
                cache_headers=False,
            )
        ]
    )
    add_extra_js_url(hass, f"{FRONTEND_PATH}?v={FRONTEND_VERSION}")


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    await _async_serve_prepare_script(hass)
    await async_register_panel(hass)

    host = CLOUD_HOSTS[cloud_region(entry.data.get("region"))]
    cloud = ImouCloud(
        entry.data[CONF_APP_ID], entry.data[CONF_APP_SECRET], host
    )

    max_wakes = entry.options.get(CONF_MAX_WAKES_PER_HOUR, DEFAULT_MAX_WAKES_PER_HOUR)
    coordinator = VD1Coordinator(hass, entry, cloud, max_wakes_per_hour=max_wakes)
    await coordinator.async_config_entry_first_refresh()

    cooldown = entry.options.get(CONF_COOLDOWN, DEFAULT_COOLDOWN)
    async def _tls_off() -> None:
        await cloud.async_set_tls(coordinator.device_id, enabled=False)

    async def _on_stopped() -> None:
        # The device sleeps shortly after the stream stops; refresh the state
        # so the status returns to "sleep".
        await asyncio.sleep(40)
        await coordinator.async_request_refresh()

    gate = Gate()
    codec = entry.options.get(CONF_VIDEO_CODEC, DEFAULT_VIDEO_CODEC)
    resolution = entry.options.get(CONF_RESOLUTION, DEFAULT_RESOLUTION)
    scale = RESOLUTIONS.get(resolution, RESOLUTIONS[DEFAULT_RESOLUTION])
    stream = VD1Stream(
        hass.loop,
        host_getter=coordinator.async_host,
        password_getter=coordinator.async_password,
        waker=coordinator.async_wake,
        cooldown=cooldown,
        wake_gate=coordinator.wake_gate,
        tls_off=_tls_off,
        on_stopped=_on_stopped,
        codec=codec,
        scale=scale,
        gate=gate,
    )

    # HTTP view that serves the MPEG-TS stream; go2rtc / HA's stream read it.
    import secrets

    from .http_view import (
        VD1AssistantStreamView,
        VD1LiveWatchView,
        VD1StreamView,
        VD1WatchView,
    )

    token = secrets.token_urlsafe(24)
    hass.http.register_view(VD1StreamView(token, stream))
    # One replay view for the whole integration, not one a door: its URL
    # carries the entry, and Home Assistant refuses a second view under a
    # name it already knows.
    if not hass.data.get(WATCH_VIEW):
        hass.data[WATCH_VIEW] = True
        hass.http.register_view(VD1WatchView())
        hass.http.register_view(VD1LiveWatchView())
    # Second endpoint, re-encoded to what voice assistants expect. Same
    # token, same pipeline; it only runs when something actually reads it.
    hass.http.register_view(VD1AssistantStreamView(token, stream))
    port = hass.http.server_port or 8123
    base = f"http://127.0.0.1:{port}/api/imou_vd1_local/{token}"
    # Voice assistants fetch their segments from the internet, so this one
    # is addressed by path only: Home Assistant prefixes its public URL.
    hls = VD1HlsManager(hass, stream, f"/api/imou_vd1_local/{token}")
    hass.http.register_view(VD1HlsView(token, hls))
    entry.async_on_unload(hls.async_start_reaper())

    # A relay for the Echo Show, which reaches neither our local addresses
    # nor WebRTC media through the HTTP tunnel. Optional: without a key the
    # camera negotiates exactly as before.
    turn: VD1Turn | None = None
    key_id = (entry.options.get(CONF_TURN_KEY_ID) or "").strip()
    api_token = (entry.options.get(CONF_TURN_API_TOKEN) or "").strip()
    if key_id and api_token:
        if valid_key_id(key_id):
            turn = VD1Turn(hass, key_id, api_token)
            turn.async_start()
            entry.async_on_unload(turn.async_stop)
        else:
            _LOGGER.warning(
                "VD1: the TURN key identifier is not in the expected form; "
                "ignoring it rather than putting it in a URL"
            )

    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = VD1Runtime(
        cloud=cloud,
        coordinator=coordinator,
        stream=stream,
        stream_url=base,
        assistant_url=f"{base}/assistant",
        hls=hls,
        turn=turn,
        gate=gate,
    )

    # Events (doorbell, motion) arrive as a webhook push.
    from .push import async_register_push

    await async_register_push(hass, entry, cloud, coordinator, gate)

    runtime = hass.data[DOMAIN][entry.entry_id]
    entry.async_on_unload(async_track_motion(hass, entry, runtime))
    entry.async_on_unload(async_track_sweep(hass, entry, runtime))

    # The trigger the page builds for you. It reads the recording store by
    # itself, so changing what records -- or turning it off -- never reloads
    # the integration and never cuts the live view someone is watching.
    recorder = await async_recorder_for(hass, runtime, entry.entry_id)
    trigger = VD1Trigger(hass, recorder.store, recorder, entry.entry_id)
    # Unload runs these last-registered-first, so the listener below goes
    # before the hold is let go of: nothing can re-arm it on the way out.
    # And the release is awaited -- a hold that outlived the unload would
    # keep a battery device awake with nobody left to let go of it.
    entry.async_on_unload(trigger.async_release)
    entry.async_on_unload(trigger.async_listen())

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_reload))
    _fetch_the_models(hass, entry)
    _wait_for_the_addon(hass)
    # Setup worked: point the owner at the page, once in the life of this
    # instance, and say there that nothing is recorded until they choose.
    await async_announce(hass)
    return True


def _wait_for_the_addon(hass: HomeAssistant) -> None:
    """Make the socket the face add-on calls, now rather than later.

    The add-on starts before Home Assistant does and calls every half
    second until something answers. Made at the first look instead, the
    socket would not exist until somebody stood at the door -- so an owner
    who had just installed the add-on would read "waiting for Home
    Assistant to listen" in its log and have no way to tell that from a
    fault.

    No model is opened and no process is started by this: it is an object
    and a socket. Where there is no Supervisor there is no add-on to call,
    and nothing is made at all.
    """
    if not faces_possible(hass):
        return
    try:
        async_wait_for_the_addon(hass)
    except Exception as error:  # noqa: BLE001
        # Being unable to wait for the add-on costs speed and nothing else:
        # the worker started here answers either way.
        _LOGGER.debug("VD1: the face add-on cannot be waited for: %s", error)


def _fetch_the_models(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Fetch the recognition bundles, and do not open one.

    **Downloaded, never loaded.** `async_fetch_model` writes files and
    checks their digests; nothing here imports numpy or opens a model, so
    an installation that never uses face recognition pays disk and one
    download and no memory at all.

    It runs at every setup, which is what makes an update fetch again: the
    digests live in `const.MODELS`, so a release that records a newer
    model no longer matches what is on disk and the bundle is replaced.
    Reading and hashing tens of megabytes is why this is off the event
    loop and off Home Assistant's task list -- a startup that waited for
    it would be a startup that waited on a network.

    A failure is logged and nothing more. The models are wanted for a
    photograph offered on the faces page and for a run at the door; not
    having them refuses those two in words of their own, and neither is a
    reason to refuse the peephole.

    **And not fetched at all where the feature cannot exist.** Home
    Assistant Container and Core have no Supervisor, so no add-on, and by
    the owner's ruling no face recognition -- tens of megabytes for
    something nothing will ever open. `supervisor.py` is where that one
    question is asked.
    """
    if not faces_possible(hass):
        return

    async def fetch() -> None:
        from .vision.fetch import async_fetch_model

        for name in FACE_MODELS:
            try:
                await async_fetch_model(hass, name)
            except Exception as error:  # noqa: BLE001
                _LOGGER.debug("VD1: %s was not fetched: %s", name, error)
                return
        _LOGGER.debug("VD1: the recognition models are in place")

    entry.async_create_background_task(
        hass, fetch(), f"{DOMAIN}-models-{entry.entry_id}"
    )


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    unloaded = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unloaded:
        runtime: VD1Runtime = hass.data[DOMAIN].pop(entry.entry_id)
        # A mode read before a reload says nothing about the peephole after it.
        hass.data.get(POWER_MODE_DATA, {}).pop(entry.entry_id, None)
        await async_release_recorder(hass, entry.entry_id)
        # Before the stream goes: see the function's own words.
        await async_release_faces(hass, entry)
        await runtime.hls.async_shutdown()
        await runtime.stream.async_shutdown()
        await runtime.cloud.async_close()
    return unloaded


async def _async_reload(hass: HomeAssistant, entry: ConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)
