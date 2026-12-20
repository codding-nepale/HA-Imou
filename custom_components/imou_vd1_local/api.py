"""Imou cloud access.

Everything that goes through the cloud lives here — and nothing else: video
stays strictly local (project constraint). For the non-video data plane
(battery, status, settings, sensors) we reuse the official ``pyimouapi``
device model (``ImouHaDeviceManager`` / ``ImouHaDevice``), exactly like the
official integration, so battery and sensors update live. Only the live video
path is our own local implementation.
"""

from __future__ import annotations

import logging

from pyimouapi.device import ImouDeviceManager
from pyimouapi.ha_device import ImouHaDevice, ImouHaDeviceManager
from pyimouapi.openapi import ImouOpenApiClient
from pyimouapi.play_token import (
    aes_key_from_play_token_key,
    decrypt_play_token,
    dev_login_password,
)

from .const import (
    API_MESSAGE_CALLBACK_SET,
    API_PROPERTY_SET,
    API_WAKE,
    LOCAL_USER,
    PROP_TLS,
)

_LOGGER = logging.getLogger(__name__)


class ImouAuthError(Exception):
    """Invalid App ID / App Secret."""


class ImouQuotaError(Exception):
    """Cloud call quota exhausted (OP1013)."""


class ImouApiError(Exception):
    """Generic cloud error."""


def _raise_for_code(exc: Exception) -> None:
    code = str(getattr(exc, "api_code", "") or "")
    if code in ("OP1011", "OP1007"):
        raise ImouAuthError(str(exc)) from exc
    if code == "OP1013":
        raise ImouQuotaError(str(exc)) from exc


class ImouCloud:
    """Thin wrapper around pyimouapi, oriented at a single VD1."""

    def __init__(self, app_id: str, app_secret: str, host: str) -> None:
        self._client = ImouOpenApiClient(app_id, app_secret, host)
        self._devices = ImouDeviceManager(self._client)
        self._ha = ImouHaDeviceManager(self._devices)

    async def async_close(self) -> None:
        await self._client.async_close()

    # --- credentials / discovery -------------------------------------- #

    async def async_validate(self) -> None:
        """Verify the credentials (raises ImouAuthError otherwise)."""
        try:
            await self._client.async_get_token()
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouAuthError(str(exc)) from exc

    async def async_list_cameras(self) -> list[ImouHaDevice]:
        """Every device on the account, as the official library models them.

        Not filtered by model any more. What decides whether a camera can be
        watched locally is whether it answers on its own video port, not what
        it is called -- and the model strings vary by region and firmware, so
        a filter on them turned perfectly good cameras away. The setup tries
        the one you pick; a device that cannot serve locally says so then,
        which is a better answer than never being offered.
        """
        try:
            return await self._ha.async_get_devices()
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc

    async def async_get_ha_device(self, device_id: str) -> ImouHaDevice:
        """Build the official HA device model for one camera and refresh it."""
        try:
            devices = await self._ha.async_get_devices(
                configure_device_ids={device_id}
            )
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc
        device = next((d for d in devices if d.device_id == device_id), None)
        if device is None:
            raise ImouApiError(f"VD1 {device_id} not found")
        await self.async_update(device)
        return device

    async def async_update(self, device: ImouHaDevice) -> None:
        """Refresh the device's live state (battery, status, sensors…)."""
        try:
            await self._ha.async_update_device_status(device)
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc

    async def async_local_password(self, device: ImouHaDevice) -> str | None:
        """Decrypt the local login password from the device's play token."""
        token = device.play_token_v2 or ""
        if not token:
            return None
        try:
            key_hex = await self._client.async_get_play_token_key(device.device_id)
        except Exception:  # noqa: BLE001
            return None
        if not key_hex:
            return None
        key = aes_key_from_play_token_key(key_hex)
        if key is None:
            return None
        plain = decrypt_play_token(token, key)
        if plain is None:
            return None
        return dev_login_password(plain)

    # --- actions ------------------------------------------------------- #

    async def async_wake(self, device_id: str) -> None:
        """Wake the device (one call, negligible against the quota)."""
        try:
            await self._client.async_request_api(
                API_WAKE, {"deviceId": device_id, "url": "/device/wakeup"}
            )
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc

    async def async_set_tls(self, device_id: str, enabled: bool) -> None:
        """Enable/disable the private-service TLS.

        Disabling TLS is required: otherwise the local video port 8086 rejects
        every plaintext connection (measured 2026-11-28).
        """
        try:
            await self._client.async_request_api(
                API_PROPERTY_SET,
                {"deviceId": device_id, "properties": {PROP_TLS: 1 if enabled else 0}},
            )
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc

    async def async_reboot(self, device_id: str) -> None:
        try:
            await self._client.async_request_api(
                "/openapi/v2/device.reboot.execute", {"deviceId": device_id}
            )
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc

    async def async_set_message_callback(self, url: str) -> str:
        """Subscribe to the device's events; return the shape accepted.

        What the cloud objects to was narrowed down by asking, in order,
        every plausible wording and then the one request that cannot be
        worded wrong. Turning the subscription *off* needs neither address
        nor flags, and it was accepted — so this application may speak to
        this endpoint. Turning it *on* was refused for the address below,
        for the same address with its port spelled out, for four spellings
        of the flags, and for a reserved address twenty characters long
        that the whole internet can reach. Always "invalid parameter", and
        always inside a tenth of a second, far too soon for anyone to have
        tried reaching us.

        So it is not the address, nor its length, nor its host, nor the
        flags: it is being allowed to turn it on at all. That is a setting
        on the Imou developer console, not anything this code can word
        differently. Two shapes are still offered, so that the day it is
        granted, events start arriving without another release.
        """
        last: Exception | None = None
        # The console offers exactly two tick-boxes, Device Capability
        # Messages and Device Status Messages, and the pair below is what
        # they spell. "alarm" is offered nowhere, so it is tried second and
        # only in case an older account still answers to it.
        for flags in ("capabilityEvent,deviceStatus", "alarm,deviceStatus"):
            try:
                await self._client.async_request_api(
                    API_MESSAGE_CALLBACK_SET,
                    {"status": "on", "callbackUrl": url, "callbackFlag": flags},
                )
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("VD1: callback flags %r refused: %s", flags, exc)
                last = exc
                continue
            return f"flags {flags}"
        raise ImouApiError(
            f"{last} — and the cloud refuses to turn message push on whatever "
            f"address it is offered, a reserved one included, while turning it "
            f"off is accepted. So this is not about the address: no message "
            f"type is subscribed for this application. On the Imou developer "
            f"console (open.imoulife.com for everywhere outside China), under "
            f"Message Push Service, tick both Device Capability Messages and "
            f"Device Status Messages and save — the page says changes take "
            f"five minutes — then restart Home Assistant"
        )

    async def async_describe_message_callback(self) -> str:
        """What the cloud currently has registered, in a form safe to log.

        Used to make sense of an OP1003 refusal, which says "invalid
        parameter" without saying which one. The callback URL is left out:
        it carries the webhook id, and that id is all that guards an
        unauthenticated endpoint.
        """
        try:
            data = await self._client.async_get_message_callback()
        except Exception as exc:  # noqa: BLE001
            return f"unreadable ({exc})"
        if not isinstance(data, dict):
            return "no settings returned"
        shown = {
            key: value
            for key, value in data.items()
            if "url" not in key.lower() and "token" not in key.lower()
        }
        return f"{shown or 'empty'} (fields: {sorted(data)})"

    @property
    def ha_manager(self) -> ImouHaDeviceManager:
        return self._ha

    @property
    def local_user(self) -> str:
        return LOCAL_USER
