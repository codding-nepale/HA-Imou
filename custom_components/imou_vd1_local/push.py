"""Réception des événements Imou par webhook push (sonnette, mouvement).

La plateforme signe ses envois, du même geste que son API : une empreinte
md5 de l'heure, du nonce et du secret de l'application. On la vérifie donc,
et un envoi mal signé n'est pas traité. S'y ajoutent, en profondeur, un
identifiant de webhook non devinable et un filtrage sur l'identifiant
d'appareil. L'URL publique de Home Assistant (p. ex. Cloudflare) doit être
joignable depuis Internet.

Le catalogue v2 du VD1 n'expose pas d'événement « bouton » : le msgType exact
de la sonnette n'est pas connu d'avance. On dispatche le mouvement sur les
types connus, la sonnette sur les types plausibles, et on journalise tout
type inconnu pour qu'il soit identifié en conditions réelles.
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

from .const import (
    CONF_APP_SECRET,
    DOMAIN,
    STATUS_OFFLINE,
    STATUS_ONLINE,
    STATUS_SLEEP,
)

_LOGGER = logging.getLogger(__name__)

SIGNAL_MOTION = f"{DOMAIN}_motion"
SIGNAL_MOTION_CLEAR = f"{DOMAIN}_motion_clear"

# Ce que la signature ne couvre pas, il faut le couvrir autrement. Elle
# porte sur l'heure, le nonce et le secret, pas sur le contenu : une
# signature valide interceptee une fois servirait sinon a forger n'importe
# quel evenement, indefiniment. D'ou une fenetre, large parce que deux
# horloges ne sont jamais d'accord, et un seul usage par nonce.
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


def _signal(base: str, device_id: str) -> str:
    return f"{base}_{device_id}"


async def async_register_push(
    hass: HomeAssistant, entry: ConfigEntry, cloud, coordinator
) -> None:
    """Enregistre le webhook et déclare son URL au cloud Imou."""
    device_id = coordinator.device_id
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

        if not _signed_by_the_platform(payload, app_secret):
            # Answer plainly all the same: the platform gives up on an
            # address that stops returning 2xx, and an unsigned caller
            # learns nothing from a 200 it was going to get anyway.
            _LOGGER.warning(
                "VD1: a push arrived that is not signed with this "
                "application's secret, so it was not acted on. Fields "
                "present: %s",
                sorted(payload)[:12],
            )
            return Response(status=200)

        _dispatch(hass, coordinator, device_id, payload)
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
    except Exception as exc:  # noqa: BLE001
        current = await cloud.async_describe_message_callback()
        _LOGGER.warning(
            "VD1: the Imou cloud refused our callback (%s). Host offered: %s. "
            "Currently registered there: %s",
            exc,
            urlparse(base).hostname,
            current,
        )


def _signed_by_the_platform(payload: dict[str, Any], app_secret: str) -> bool:
    """True when this push carries the platform's own signature.

    The same scheme the OpenAPI uses for its requests: an md5 of the time,
    the nonce and the application's secret, which only the platform and this
    instance know. The address itself is unguessable, but it travels in
    settings and in logs, and this is what makes knowing it insufficient.

    A request with no `system` block is not treated as an event. The check
    the platform makes before accepting an address arrives empty, so it must
    not be read as a forgery -- there is simply nothing in it to act on.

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
    return None


def _dispatch(
    hass: HomeAssistant, coordinator, device_id: str, payload: dict[str, Any]
) -> None:
    did = str(
        payload.get("deviceId")
        or payload.get("did")
        or (payload.get("body") or {}).get("deviceId")
        or ""
    )
    if did and did != device_id:
        return

    msg_type = str(
        payload.get("msgType")
        or payload.get("type")
        or (payload.get("body") or {}).get("msgType")
        or ""
    )

    status = _status_from(payload)
    if status is not None:
        coordinator.apply_push_status(status)
        return

    low = msg_type.lower()
    if low.endswith(CLEARED):
        # Said plainly rather than waited out: the device knows when the
        # doorway emptied and we do not.
        async_dispatcher_send(hass, _signal(SIGNAL_MOTION_CLEAR, device_id), payload)
    elif msg_type in MOTION_TYPES or "motion" in low or "detect" in low:
        async_dispatcher_send(hass, _signal(SIGNAL_MOTION, device_id), payload)
    else:
        # Keys only, never values: a push may carry URLs or tokens.
        _LOGGER.info(
            "VD1: unhandled push msgType=%r, fields=%s",
            msg_type,
            sorted(payload)[:12],
        )
