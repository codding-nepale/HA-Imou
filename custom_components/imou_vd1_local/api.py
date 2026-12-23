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
from dataclasses import dataclass, field
from typing import Any

from pyimouapi.device import ImouDeviceManager
from pyimouapi.ha_device import ImouHaDevice, ImouHaDeviceManager
from pyimouapi.openapi import ImouOpenApiClient
from pyimouapi.play_token import (
    aes_key_from_play_token_key,
    decrypt_play_token,
    dev_login_password,
)

from .const import (
    API_CAPABILITY_LIST,
    API_MESSAGE_CALLBACK_SET,
    API_PROPERTY_GET,
    API_PROPERTY_SET,
    API_SERVICE_INVOKE,
    API_WAKE,
    LOCAL_USER,
    MAX_LABEL,
    MAX_SPELLED_SPAN,
    POWER_LEVERS,
    POWER_MODES_KNOWN,
    PROP_POWER_MODE,
    PROP_TLS,
    SERVICE_POWER_SUPPLY,
)

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PowerShape:
    """What the device says about its own power domain.

    `levers` are the settings it will let you write, each with the values
    it takes. `services` are the things it will let you ask it to do --
    the half of a capability list this integration used to ignore.
    """

    levers: dict[str, set[int]] = field(default_factory=dict)
    services: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SupplyResult:
    """Where the peephole says it landed after switching supply."""

    mode: int | None = None
    refused: bool = False


def _output_of(answer: Any) -> dict[str, Any]:
    """What an invoked service returned, wherever the reply put it."""
    if not isinstance(answer, dict):
        return {}
    for source in (answer, answer.get("data")):
        if isinstance(source, dict) and isinstance(source.get("outputData"), dict):
            return source["outputData"]
    return {}


def _whole(value: Any) -> int | None:
    """The whole number a value carries, or None if it is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _properties_of(answer: Any):
    """Every property a capability list names, whatever shape it arrived in."""
    for capability in _capabilities_of(answer):
        for prop in capability.get("properties") or []:
            if isinstance(prop, dict) and prop.get("propertyId"):
                yield prop


def _capability_shape(answer: Any) -> dict[str, Any]:
    """A capability list reduced to what a human needs to read it."""
    found: dict[str, Any] = {}
    for prop in _properties_of(answer):
        try:
            found.update(_one_property(prop))
        except Exception as exc:  # noqa: BLE001
            # One odd entry must not take the whole report down with it.
            # This call is read when nothing else explains itself, so it
            # is the last thing that should fail.
            _LOGGER.debug("VD1: a capability could not be read: %s", exc)
            found[str(prop.get("propertyId"))] = {"unreadable": True}
    return {
        "properties": dict(sorted(found.items())),
        # A capability is not only its settings. Some things a device will
        # not let you *set* it can still be told to *do* -- and reading
        # only the settings is how this integration spent an evening
        # certain that leaving always-on video was impossible, when the
        # list it never read may say otherwise.
        "services": _services_of(answer),
        "events": _events_of(answer),
    }


def _capabilities_of(answer: Any):
    """Every capability block, through whichever wrapper it arrived in.

    Nothing here trusts the shape it is given. This device has already
    answered with a list where a dict was expected, and that one surprise
    took the whole report down -- the report being what gets read when
    nothing else explains itself.
    """
    if not isinstance(answer, dict):
        return
    inner = answer.get("data")
    blocks = (inner if isinstance(inner, dict) else answer).get("capabilities")
    if not isinstance(blocks, list):
        return
    for capability in blocks:
        if isinstance(capability, dict):
            yield capability


def _label(value: Any) -> str | None:
    """A human-readable name, kept short.

    These reports are pasted into bug threads, so a free-form field the
    cloud fills in is not copied out whole and unseen.
    """
    if not isinstance(value, str):
        return None
    value = value.strip()
    if len(value) <= MAX_LABEL:
        return value or None
    return value[:MAX_LABEL] + "..."


def _services_of(answer: Any) -> dict[str, Any]:
    """Every action the device says it can be told to perform."""
    found: dict[str, Any] = {}
    for capability in _capabilities_of(answer):
        for service in capability.get("services") or []:
            if not isinstance(service, dict) or not service.get("serviceId"):
                continue
            inputs = [
                str(field.get("field"))
                for field in service.get("inputData") or []
                if isinstance(field, dict) and field.get("field")
            ]
            found[str(service["serviceId"])] = {
                "name": _label(service.get("name")),
                "takes": inputs or None,
            }
    return dict(sorted(found.items()))


def _events_of(answer: Any) -> dict[str, Any]:
    """Every event the device says it can send -- which is also the list of
    what motion could ever arrive as."""
    found: dict[str, Any] = {}
    for capability in _capabilities_of(answer):
        for event in capability.get("events") or []:
            if isinstance(event, dict) and event.get("eventId"):
                found[str(event["eventId"])] = _label(event.get("name"))
    return dict(sorted(found.items()))


def _one_property(prop: dict[str, Any]) -> dict[str, Any]:
    """One line of the report: what it is, and what it takes."""
    specs = _specs_of(prop)
    # Asked once, and a range is reported as its two bounds rather than
    # spelled out: a report is for reading, and nobody reads a million
    # numbers.
    values = _values_in(specs)
    span = _span_in(specs)
    accepts: Any = sorted(values) if values else None
    if accepts is None and span is not None:
        accepts = {"min": span[0], "max": span[1]}
    return {
        str(prop["propertyId"]): {
            "writable": "w" in str(prop.get("accessMode") or "rw"),
            "accepts": accepts,
            "name": prop.get("name"),
        }
    }


def _specs_of(prop: dict[str, Any]) -> dict[str, Any]:
    """A property's constraint block, whichever shape it arrived in.

    The documentation shows an object. A real VD1 answers with a *list* --
    which crashed the capability report outright, on the one call written
    to be run when nothing else explains itself. Entries are merged left to
    right so the first mention of a key wins, which is the harmless reading
    when a device sends several.
    """
    specs = (prop.get("dataType") or {}).get("specs")
    if isinstance(specs, dict):
        return specs
    if isinstance(specs, list):
        merged: dict[str, Any] = {}
        for entry in specs:
            if isinstance(entry, dict):
                for key, value in entry.items():
                    merged.setdefault(key, value)
        return merged
    return {}


def _span_in(specs: dict[str, Any]) -> tuple[int, int] | None:
    """The two bounds a specs block names, if it names a range at all."""
    span = specs.get("range") or []
    if len(span) != 2:
        return None
    low, high = _whole(span[0]), _whole(span[1])
    if low is None or high is None or low > high:
        return None
    return low, high


def _values_in(specs: dict[str, Any]) -> set[int]:
    """The whole numbers a specs block allows, from its list or its range.

    A range is only spelled out while it is small. The bounds come from the
    cloud, and ``[0, 2147483647]`` is a perfectly legal thing for it to say
    -- spelling that one out would spend the machine's memory at setup, on
    a number this side chose to believe. Past the cap the range is read as
    no useful constraint at all, which is what a span that wide is.
    """
    listed = {
        found
        for entry in specs.get("list") or []
        if (found := _whole((entry or {}).get("value"))) is not None
    }
    if listed:
        return listed
    span = _span_in(specs)
    if span is None or span[1] - span[0] > MAX_SPELLED_SPAN:
        return set()
    return set(range(span[0], span[1] + 1))


def _writable_values(answer: Any, property_id: str) -> set[int] | None:
    """What one property accepts, or None when it is absent or read-only."""
    for prop in _properties_of(answer):
        if str(prop["propertyId"]) != property_id:
            continue
        if "w" not in str(prop.get("accessMode") or "rw"):
            return None
        return _values_in(_specs_of(prop))
    return None


def _accepted_values(answer: Any, property_id: str) -> set[int]:
    """What a capability list says may be written to one property.

    A property whose ``accessMode`` has no ``w`` cannot be written at all,
    whatever its values say, and is reported as accepting none. One that is
    there but names no constraint falls back to the values Imou's own table
    documents: the device has not narrowed them, and refusing on its silence
    would hide a control that works.
    """
    values = _writable_values(answer, property_id)
    if values is None:
        return set()
    if values:
        return values
    return set(POWER_MODES_KNOWN) if property_id == PROP_POWER_MODE else {0, 1}


def _int_at(answer: Any, key: str) -> int | None:
    """The whole number a property answer carries, wherever it sits.

    The reply has been seen as ``{"properties": {...}}`` and as the bare
    mapping; neither shape is worth a failure, and a value that is not a
    whole number is not a mode.
    """
    if not isinstance(answer, dict):
        return None
    for source in (answer.get("properties"), answer.get("data"), answer):
        if isinstance(source, dict) and key in source:
            value = source[key]
            if isinstance(value, bool):
                return None
            if isinstance(value, int):
                return value
            try:
                return int(str(value))
            except (TypeError, ValueError):
                return None
    return None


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

    # --- how the device spends its battery ---------------------------- #

    async def async_power_shape(self, device_id: str) -> PowerShape:
        """What this device will accept being set to, and what it will do.

        Asked rather than assumed, and asked for the *values* rather than
        merely whether the property exists. A VD1 answers that only one is
        allowed -- always-on video -- so it can be told to start watching
        and never to stop, and a switch offering the way back promises
        something the device refuses. Learning that from a refusal, after
        the press, is finding out too late.

        Every lever the power domain documents is asked for, not only the
        mode: a peephole that will not leave always-on video through its
        mode may still leave it through another, and the only way to know
        is what the device itself declares. What comes back is the writable
        ones, each with the values it takes.

        And the settings are only half of it. The same answer says which
        *actions* the device will take, which is the half that was never
        read -- and the way out of always-on video turns out to be one of
        them rather than a setting at all. Both come from this one call:
        the daily allowance on this interface has been spent before.

        An empty shape means no switch: nothing writable, or the device
        would not say. The quiet side to be wrong on.
        """
        try:
            answer = await self._client.async_request_api(
                API_CAPABILITY_LIST, {"deviceId": device_id}
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: capability list refused: %s", exc)
            return PowerShape()
        return PowerShape(
            levers={
                name: _accepted_values(answer, name)
                for name in POWER_LEVERS
                if _writable_values(answer, name) is not None
            },
            services=frozenset(_services_of(answer)),
        )

    async def async_invoke_service(
        self, device_id: str, service_id: str, inputs: dict[str, Any]
    ) -> dict[str, Any]:
        """Tell the device to do something, and return what it answers.

        Not a setting: Imou is explicit that these run once and are not
        idempotent, and that a timeout does not mean the action did not
        happen. So this is never retried blindly -- the caller reads the
        answer and decides.
        """
        body: dict[str, Any] = {
            "deviceId": device_id,
            "serviceId": service_id,
            "inputData": inputs,
        }
        try:
            answer = await self._client.async_request_api(API_SERVICE_INVOKE, body)
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc
        return _output_of(answer)

    async def async_switch_supply(self, device_id: str, work: int) -> SupplyResult:
        """Tell the peephole which supply it is living on.

        This is the real lever. `power.mode.mode` is a setting and a VD1
        accepts one value in it, so there was never a mode to write; the
        supply is an action, and the mode follows from it. The device
        answers with where it landed, which is believed over anything
        this side might assume.
        """
        answer = await self.async_invoke_service(
            device_id, SERVICE_POWER_SUPPLY, {"work": work}
        )
        return SupplyResult(
            mode=_whole(answer.get("model")),
            # `ret` is 0 for success and 1 for refusal. A device that says
            # nothing is not read as having refused: the documented failure
            # is one specific case, not silence.
            refused=_whole(answer.get("ret")) == 1,
        )

    async def async_capability_report(self, device_id: str) -> dict[str, Any]:
        """Everything the device says it can do, in a form safe to paste.

        Read-only, and written for the moment a control refuses and nobody
        can say why. A VD1 takes a single value for its power mode, so
        always-on video cannot be left through that one; which property
        does leave it is a question only the device can answer, and
        guessing at the settings of somebody's front door is not a thing
        to do.

        What comes back is the shape, never the content: property names,
        whether each may be written, and the values each accepts. No
        device id, no address, no token -- so it can be pasted as it is.
        """
        try:
            answer = await self._client.async_request_api(
                API_CAPABILITY_LIST, {"deviceId": device_id}
            )
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc
        return _capability_shape(answer)

    async def async_properties(
        self, device_id: str, names: tuple[str, ...]
    ) -> dict[str, int | None]:
        """Read several properties in one call, each or None if unsaid."""
        try:
            answer = await self._client.async_request_api(
                API_PROPERTY_GET,
                {"deviceId": device_id, "properties": list(names)},
            )
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc
        return {name: _int_at(answer, name) for name in names}

    async def async_power_mode(self, device_id: str) -> int | None:
        """The mode the device is in, or None if it will not say."""
        try:
            answer = await self._client.async_request_api(
                API_PROPERTY_GET,
                {"deviceId": device_id, "properties": [PROP_POWER_MODE]},
            )
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc
        return _int_at(answer, PROP_POWER_MODE)

    async def async_set_property(
        self, device_id: str, name: str, value: int
    ) -> None:
        try:
            await self._client.async_request_api(
                API_PROPERTY_SET,
                {"deviceId": device_id, "properties": {name: value}},
            )
        except Exception as exc:  # noqa: BLE001
            _raise_for_code(exc)
            raise ImouApiError(str(exc)) from exc

    async def async_set_power_mode(self, device_id: str, mode: int) -> None:
        await self.async_set_property(device_id, PROP_POWER_MODE, mode)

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

        ``basePush`` is the whole reason nothing used to arrive. It says
        whether the messages of devices bound to the *consumer* Imou Life
        account -- which is how a peephole someone owns is bound -- reach
        this application at all, and the platform's default is "2",
        meaning they do not. The subscription was therefore accepted, read
        back as on, and delivered nothing: a silence indistinguishable
        from a device that never detects anything. It is sent as "1" here,
        the only value that asks for those devices' messages.

        ``callbackFlag`` must carry ``capabilityEvent`` for a device that
        speaks in capabilities, which this one does. ``alarm`` is asked
        for as well, because the older alarm wording is what some
        firmwares still send; an account whose console has it unticked
        refuses the pair, so plainer shapes are tried in turn behind it.
        """
        shape, last = await self._try_every_shape(url)
        if shape is not None:
            return shape
        # Every shape refused while a subscription is already registered.
        # Seen on this account: the plainest shape accepted at one reload
        # and refused thirteen minutes later, with the registration still
        # reading as on in between. A slot that is already taken is not an
        # invalid parameter, whatever the code says -- so it is given up
        # first, and then asked for again.
        _LOGGER.debug("VD1: every shape refused; letting the subscription go")
        try:
            await self._client.async_request_api(
                API_MESSAGE_CALLBACK_SET, {"status": "off"}
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: the subscription would not even be let go: %s", exc)
        else:
            shape, retried = await self._try_every_shape(url)
            if shape is not None:
                _LOGGER.warning(
                    "VD1: the Imou subscription had to be let go and taken "
                    "again before the cloud would accept it (%s)",
                    shape,
                )
                return shape
            last = retried or last
        raise ImouApiError(
            f"{last} — the cloud refused every shape of the subscription, the "
            f"plainest included, and refused them again after the existing "
            f"one was given up. What is left is what the account has been "
            f"granted. "
            f"On the Imou developer console (open.imoulife.com outside China), "
            f"under Message Push Service, tick Device Capability Messages and "
            f"Device Status Messages and save — the page says changes take "
            f"five minutes — then reload the integration"
        )

    async def _try_every_shape(
        self, url: str
    ) -> tuple[str | None, Exception | None]:
        """Ask for the subscription, widest shape first.

        Each later shape drops what an account may not have been granted,
        so one of them fits every console.
        """
        last: Exception | None = None
        for flags in (
            "capabilityEvent,deviceStatus,alarm",
            "capabilityEvent,deviceStatus",
            "alarm,deviceStatus",
        ):
            try:
                await self._client.async_request_api(
                    API_MESSAGE_CALLBACK_SET,
                    {
                        "status": "on",
                        "callbackUrl": url,
                        "callbackFlag": flags,
                        # Without this the cloud keeps the messages of
                        # app-bound devices to itself, and says nothing.
                        "basePush": "1",
                    },
                )
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("VD1: callback flags %r refused: %s", flags, exc)
                last = exc
                continue
            return f"flags {flags}", None
        return None, last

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
