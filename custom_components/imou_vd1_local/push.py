"""Imou events as they arrive, by push webhook (doorbell, motion).

The platform signs the requests made to its API, not the ones it sends: no
documented format carries a `system` block, and the ones that do arrive have
none. So what guards the address is the webhook id, which cannot be guessed,
and then the device and the application a push names. A signature that is
there anyway is checked, and a badly signed push is not acted on. Home
Assistant's public URL (Cloudflare, say) has to be reachable from the
internet.

The VD1's v2 catalogue exposes no "button" event: the doorbell's exact
msgType is not known in advance. Motion is dispatched on the types we know,
the doorbell on the plausible ones, and any unknown type is logged so it can
be identified in real conditions.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from typing import Any
from urllib.parse import urlparse

from aiohttp.web import Request, Response
from homeassistant.components import webhook
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.network import NoURLAvailableError, get_url

from .charge import EVENT_MODE_CHANGED
from .const import (
    CONF_APP_ID,
    CONF_APP_SECRET,
    DOMAIN,
    SIGNAL_SUPPLY_CHANGED,
    STATUS_OFFLINE,
    STATUS_ONLINE,
    STATUS_SLEEP,
)

_LOGGER = logging.getLogger(__name__)

SIGNAL_MOTION = f"{DOMAIN}_motion"
SIGNAL_MOTION_CLEAR = f"{DOMAIN}_motion_clear"

# The subscription flag a capability device needs. Without it the
# cloud sends this application nothing, whatever the device does.
CAPABILITY_FLAG = "capabilityEvent"

# What the signature does not cover has to be covered some other way. It
# is over the time, the nonce and the secret, not over what is being said:
# a valid signature caught once would otherwise forge any event at all, for
# ever. Hence a window -- wide, because two clocks never agree -- and one
# single use per nonce.
PUSH_WINDOW = 900.0
NONCES_KEPT = 4096
_seen: dict[str, float] = {}

# Imou words the same event three ways. The capability wording is dotted
# and self-evident (``detection.person.detected``); the older wording is
# not, and two of its names -- ``alarmPIR`` and ``human`` -- carry neither
# "motion" nor "detect", so no amount of matching on substrings would have
# caught them. Every name below was read off Imou's own legacy message-type
# table rather than guessed; which of them a given peephole actually sends
# is not documented anywhere we could find, and listening for one it never
# says costs nothing.
MOTION_TYPES = {
    "131330",
    "218103808",
    "217",
    "motion",
    "humanDetect",
    # Legacy wording, from Imou's message-type table.
    "videoMotion",  # motion detection
    "mobileDetect",  # motion + PIR
    "alarmPIR",  # PIR alone
    "human",  # human detection
    "crossLineDetection",
    "crossRegionDetection",
    "hoveringAlarm",
}

# A capability event says what happened at its end: ``detection.pir.detected``
# against ``detection.pir.cleared``. Both carry "detect", so the match below
# would otherwise read the end of a presence as the start of one -- and on a
# peephole a "cleared" arrives for every "detected".
CLEARED = ".cleared"

# The older "alarm" subscription, which is the fallback when the current one
# is refused, wraps every event of a device with a productId in one msgType
# and says which event it was by number: motion, then person.
LEGACY_EVENT_TYPE = "iotEvent"
LEGACY_MOTION_EVENTS = {"32000", "33000"}

# The callback is registered with callbackFlag="alarm,deviceStatus", so the
# cloud already pushes status changes as they happen — no polling, no call
# quota spent. Spellings vary by firmware and region, hence a map rather
# than a comparison.
STATUS_WORDS = {
    "online": STATUS_ONLINE,
    "on": STATUS_ONLINE,
    "offline": STATUS_OFFLINE,
    "off": STATUS_OFFLINE,
    "sleep": STATUS_SLEEP,
    "sleeping": STATUS_SLEEP,
    "dormant": STATUS_SLEEP,
}
STATUS_KEYS = ("status", "deviceStatus", "onlineStatus", "devStatus", "state")

# What the peephole says about itself while it is awake: a property report,
# about once a minute, naming each property and what it is worth. It is not
# an alarm and never means someone is at the door -- ``detection.motion.
# enabled`` says the feature is switched on, not that it just fired -- so
# nothing here may light the motion sensor. It is still worth reading: the
# device announces here that it went back to sleep, and treating the whole
# message as unknown put a warning in the log every single minute.
PROPERTY_REPORT_TYPE = "device.property.report"

# "off" means offline only where the property is about the device itself.
# A peephole whose white light is off is wide awake, and a ``sleep.plan``
# set to "on" is a schedule, not a device asleep -- so only a property whose
# name carries this word is read as a status at all.
STATUS_PROPERTY_WORD = "status"


def _signal(base: str, device_id: str) -> str:
    return f"{base}_{device_id}"


async def async_register_push(
    hass: HomeAssistant, entry: ConfigEntry, cloud, coordinator, gate=None
) -> None:
    """Register the webhook and tell the Imou cloud its URL.

    ``gate`` is this entry's ``charge.Gate``, or None where there is none
    (the tests that only ask what the cloud was told). The push stream is
    the one place the peephole says anything about its own power without
    being asked and without costing a wake-up, so it is where the gate
    learns.
    """
    device_id = coordinator.device_id
    app_id = entry.data.get(CONF_APP_ID, "")
    app_secret = entry.data[CONF_APP_SECRET]
    webhook_id = entry.data.get("webhook_id") or webhook.async_generate_id()
    if entry.data.get("webhook_id") != webhook_id:
        hass.config_entries.async_update_entry(
            entry, data={**entry.data, "webhook_id": webhook_id}
        )

    async def handler(
        hass: HomeAssistant, webhook_id: str, request: Request
    ) -> Response:
        try:
            payload: dict[str, Any] = await request.json()
        except Exception:  # noqa: BLE001
            # Not an event. The Imou platform tries the address before it
            # will accept it, and nothing is done with a request carrying no
            # event, so answering plainly is both correct and the thing that
            # gets the callback registered.
            return Response(status=200)

        if not isinstance(payload, dict) or not payload:
            # The platform's check of the address, which arrives as `{}`.
            return Response(status=200)

        if not _may_be_acted_on(payload, app_id, app_secret, device_id):
            # Answer plainly all the same: the platform gives up on an
            # address that stops returning 2xx, and a caller who has no
            # business here learns nothing from a 200 it was going to get
            # anyway.
            _LOGGER.warning(
                "VD1: a push arrived that is not for this device and "
                "application, or whose signature is wrong, so it was not "
                "acted on. Fields present: %s",
                sorted(payload)[:12],
            )
            return Response(status=200)

        _dispatch(hass, coordinator, device_id, payload, gate)
        return Response(status=200)

    webhook.async_register(
        hass,
        DOMAIN,
        "Imou VD1",
        webhook_id,
        handler,
        local_only=False,
        # The cloud tries this address and accepts only a 2xx answer. A
        # webhook takes POST and PUT by default and replies 405 to anything
        # else, so a check made any other way had the whole callback refused
        # as an "invalid parameter" -- which is how a week went by without a
        # single doorbell press reaching Home Assistant. Opening the other
        # two methods costs nothing: a request with no event body is read as
        # a check and does nothing at all.
        allowed_methods=["GET", "HEAD", "POST", "PUT"],
    )
    entry.async_on_unload(lambda: webhook.async_unregister(hass, webhook_id))

    # webhook.async_generate_url() would happily hand back an internal
    # address: it allows internal URLs and IPs, and never uses the Nabu Casa
    # one (allow_cloud is False there). The cloud has to reach this from the
    # internet, so ask for exactly that and say so plainly when there is none,
    # rather than posting a LAN address and reading back "invalid parameter".
    try:
        base = get_url(
            hass,
            allow_internal=False,
            allow_ip=False,
            require_ssl=True,
            require_standard_port=True,
        )
    except NoURLAvailableError:
        _LOGGER.warning(
            "VD1: no public HTTPS address for this Home Assistant, so the "
            "Imou cloud has nowhere to push to. Doorbell and motion events "
            "stay off until one is set in Settings > System > Network "
            "(https, port 443, trusted certificate). Local live view is "
            "unaffected"
        )
        return

    callback_url = f"{base}{webhook.async_generate_path(webhook_id)}"
    try:
        shape = await cloud.async_set_message_callback(callback_url)
        # The URL carries the webhook id, which is the only thing guarding an
        # unauthenticated endpoint. Logs get pasted into issues; keep it out.
        _LOGGER.warning(
            "VD1: Imou push callback registered, accepted shape: %s "
            "(URL withheld from the log)",
            shape,
        )
        # Succeeding on the fallback is not success. A peephole speaks in
        # capability events, and the cloud sends those only to an
        # application subscribed to them -- so an account that accepted
        # only the old "alarm" wording will be sent nothing at all, and
        # will look exactly like a device that never detects anything.
        # That silence cost weeks once. It does not get to be silent.
        if CAPABILITY_FLAG not in shape:
            _LOGGER.warning(
                "VD1: the cloud would not subscribe this application to "
                "device capability messages (%s was refused), so motion "
                "events will not arrive however the peephole is set. On "
                "the Imou developer console (open.imoulife.com outside "
                "China), under Message Push Service, tick Device "
                "Capability Messages, save, wait five minutes, then "
                "reload this integration",
                CAPABILITY_FLAG,
            )
    except Exception as exc:  # noqa: BLE001
        current = await cloud.async_describe_message_callback()
        _LOGGER.warning(
            "VD1: the Imou cloud refused our callback (%s). Host offered: %s. "
            "Currently registered there: %s",
            exc,
            urlparse(base).hostname,
            current,
        )


def _device_named_by(payload: dict[str, Any]) -> str:
    """The device a push says it is about: `deviceId`, or `did` when older."""
    body = payload.get("body")
    return str(
        payload.get("deviceId")
        or payload.get("did")
        or (body.get("deviceId") if isinstance(body, dict) else None)
        or ""
    )


def _may_be_acted_on(
    payload: dict[str, Any], app_id: str, app_secret: str, device_id: str
) -> bool:
    """True when a push is ours to act on.

    The `system` block and its signature belong to the requests made *to* the
    OpenAPI. None of the push formats Imou documents carries one, and neither
    do the pushes that really arrive, so requiring it turned every event away.

    **The webhook id is the whole of the protection here, so treat it as the
    secret it is.** Say that plainly rather than let the signature below read
    as a guarantee: a forger who knows the address simply leaves the `system`
    block out, and the check never runs. It is kept because a genuine signed
    push should still be held to it, replay included -- not because it keeps
    anyone out. This is the same bargain every webhook integration in Home
    Assistant makes; what it costs is that the address must not be shared,
    and that it is worth changing if it ever is.

    The device is checked first and always, signature or not: a push about
    another peephole is none of our business however it was signed. Then the
    application, whenever the push names one (the documented capability
    messages leave it out).
    """
    if _device_named_by(payload) != device_id:
        return False
    if "system" in payload:
        return _signed_by_the_platform(payload, app_secret)
    named = payload.get("appId")
    return named is None or str(named) == app_id


def _signed_by_the_platform(payload: dict[str, Any], app_secret: str) -> bool:
    """True when the signature this push carries is the platform's own.

    The same scheme the OpenAPI uses for its requests: an md5 of the time,
    the nonce and the application's secret, which only the platform and this
    instance know. The address itself is unguessable, but it travels in
    settings and in logs, and this is what makes knowing it insufficient.

    The signature covers the time, the nonce and the secret, but not what is
    being said. So one seen on the wire would otherwise forge any event, for
    ever: it is accepted only inside a window, and only once.
    """
    system = payload.get("system")
    if not isinstance(system, dict):
        return False
    sign = str(system.get("sign") or "")
    stamp = system.get("time")
    nonce = system.get("nonce")
    if not sign or stamp is None or nonce is None:
        return False
    now = time.time()
    try:
        when = float(stamp)
    except (TypeError, ValueError):
        return False
    if abs(now - when) > PUSH_WINDOW:
        _LOGGER.warning(
            "VD1: a push arrived signed for %.0f s away from now, outside the "
            "window, so it was not acted on",
            abs(now - when),
        )
        return False

    expected = hashlib.md5(  # noqa: S324 - the platform's scheme, not ours
        f"time:{stamp},nonce:{nonce},appSecret:{app_secret}".encode()
    ).hexdigest()
    if not hmac.compare_digest(expected, sign.strip().lower()):
        return False

    # Only now, so that replaying a nonce under a wrong signature cannot
    # spend it and lock the real push out.
    key = f"{when:.0f}:{nonce}"
    for seen, expiry in list(_seen.items()):
        if expiry < now:
            del _seen[seen]
    if key in _seen:
        _LOGGER.warning("VD1: a push repeated one already seen; not acted on twice")
        return False
    if len(_seen) >= NONCES_KEPT:
        _seen.clear()
    _seen[key] = now + PUSH_WINDOW
    return True


def _status_from(payload: dict[str, Any]) -> str | None:
    """The device status carried by a push, whatever shape it arrives in."""
    body = payload.get("body")
    sources = (payload, body if isinstance(body, dict) else {})
    for source in sources:
        for key in STATUS_KEYS:
            value = source.get(key)
            if isinstance(value, str) and value.lower() in STATUS_WORDS:
                return STATUS_WORDS[value.lower()]
    # Device status messages have no status field: the msgType is the status.
    return STATUS_WORDS.get(str(payload.get("msgType") or "").lower())


def _properties_of(payload: dict[str, Any]) -> dict[str, Any]:
    """``propertyId -> value``, as a property report carries them."""
    properties = payload.get("properties")
    if not isinstance(properties, dict):
        return {}
    return {str(name): value for name, value in properties.items()}


def _spoken_words(value: Any) -> list[str]:
    """The words a property is worth: its own, or those of its fields."""
    if isinstance(value, str):
        return [value.lower()]
    if isinstance(value, dict):
        return [field.lower() for field in value.values() if isinstance(field, str)]
    return []


def _status_reported(properties: dict[str, Any]) -> str | None:
    """The device status a property report states, if it states one."""
    for name, value in properties.items():
        if STATUS_PROPERTY_WORD not in name.lower():
            continue
        for word in _spoken_words(value):
            if word in STATUS_WORDS:
                return STATUS_WORDS[word]
    return None


def _read_property_report(coordinator, properties: dict[str, Any], gate=None) -> None:
    if (status := _status_reported(properties)) is not None:
        coordinator.apply_push_status(status)
    if gate is not None:
        # Measured at this very webhook on 25 December: on this peephole the
        # report carries one property and one only, `power.battery.info`,
        # about once a minute while it is awake. It was logged by name and
        # thrown away, which is the whole reason nobody could say what a
        # charging VD1 reports.
        gate.reported(properties)
    # Names only, never what they are worth: a property may carry a URL that
    # opens a recording. At debug, not at warning: this arrives once a minute
    # for as long as the peephole stays awake, and a warning a minute buries
    # the one line that matters -- a push that really was dropped.
    _LOGGER.debug("VD1: property report, properties=%s", sorted(properties)[:20])


def _dispatch(
    hass: HomeAssistant,
    coordinator,
    device_id: str,
    payload: dict[str, Any],
    gate=None,
) -> None:
    did = _device_named_by(payload)
    if did and did != device_id:
        return

    msg_type = str(
        payload.get("msgType")
        or payload.get("type")
        or (payload.get("body") or {}).get("msgType")
        or ""
    )

    if msg_type == PROPERTY_REPORT_TYPE:
        _read_property_report(coordinator, _properties_of(payload), gate)
        return

    if gate is not None and gate.heard(msg_type, payload):
        # A power message: never motion, never a status. Both battery alarms
        # were logged as unhandled every time they arrived -- which is how
        # the only word this integration ever got about a charge went into
        # the log and no further.
        if msg_type == EVENT_MODE_CHANGED:
            # The supply changed, so the always-on-video switch is now
            # stating a mode from before it did. It reads itself when it is
            # added and after its own writes and at no other time, so
            # charging the peephole -- which reboots it -- left that switch
            # repeating yesterday's answer for as long as nobody reloaded.
            async_dispatcher_send(hass, _signal(SIGNAL_SUPPLY_CHANGED, device_id))
        return

    status = _status_from(payload)
    if status is not None:
        coordinator.apply_push_status(status)
        return

    low = msg_type.lower()
    content = payload.get("content")
    legacy_motion = (
        msg_type == LEGACY_EVENT_TYPE
        and isinstance(content, dict)
        and str(content.get("event")) in LEGACY_MOTION_EVENTS
    )
    if low.endswith(CLEARED):
        # Said plainly rather than waited out: the device knows when the
        # doorway emptied and we do not. Asked first, because a capability
        # event names its end with the same "detect" its beginning carries.
        async_dispatcher_send(hass, _signal(SIGNAL_MOTION_CLEAR, device_id), payload)
    elif msg_type in MOTION_TYPES or "motion" in low or "detect" in low or legacy_motion:
        async_dispatcher_send(hass, _signal(SIGNAL_MOTION, device_id), payload)
    else:
        # Said out loud, not at info: a push that arrived and was dropped
        # is the one thing an operator chasing silence has to see, and the
        # default log level never shows info. Keys only, never values: a
        # push may carry URLs or tokens.
        _LOGGER.warning(
            "VD1: unhandled push msgType=%r, fields=%s",
            msg_type,
            sorted(payload)[:12],
        )
