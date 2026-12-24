"""Config flow: App ID + App Secret, as in the official integration.

The user types nothing but their Open Platform credentials. The integration
finds the VD1, fetches and decrypts its local password, offers the IP it
detected, and turns TLS off -- which local plaintext access cannot do
without.
"""

from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol
from homeassistant.config_entries import ConfigFlow, ConfigFlowResult, OptionsFlow
from homeassistant.core import callback

from homeassistant.helpers.selector import (
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)

from .api import ImouApiError, ImouAuthError, ImouCloud, ImouQuotaError
from .turn import valid_key_id
from .const import (
    CLOUD_HOSTS,
    cloud_region,
    CODEC_COPY,
    CODEC_H264,
    CONF_APP_ID,
    CONF_APP_SECRET,
    CONF_COOLDOWN,
    CONF_DEVICE_ID,
    CONF_HOST,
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
)

_LOGGER = logging.getLogger(__name__)


class VD1ConfigFlow(ConfigFlow, domain=DOMAIN):
    """Config flow for the Imou VD1 (local) integration."""

    VERSION = 1

    def __init__(self) -> None:
        self._app_id: str = ""
        self._app_secret: str = ""
        self._region: str = next(iter(CLOUD_HOSTS))
        self._cloud: ImouCloud | None = None
        self._devices: list[dict[str, Any]] = []

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        if user_input is not None:
            self._app_id = user_input[CONF_APP_ID].strip()
            self._app_secret = user_input[CONF_APP_SECRET].strip()
            self._region = user_input["region"]
            host = CLOUD_HOSTS[self._region]
            cloud = ImouCloud(self._app_id, self._app_secret, host)
            try:
                await cloud.async_validate()
                self._devices = await cloud.async_list_cameras()
            except ImouAuthError:
                errors["base"] = "invalid_auth"
            except ImouQuotaError:
                errors["base"] = "quota"
            except ImouApiError:
                errors["base"] = "cannot_connect"
            else:
                self._cloud = cloud
                if not self._devices:
                    errors["base"] = "no_vd1"
                else:
                    return await self.async_step_device()
            await cloud.async_close()

        schema = vol.Schema(
            {
                vol.Required(CONF_APP_ID): str,
                # Masked: a secret typed in the clear is a secret on a
                # screen, and these get set up over someone's shoulder.
                vol.Required(CONF_APP_SECRET): TextSelector(
                    TextSelectorConfig(type=TextSelectorType.PASSWORD)
                ),
                vol.Required("region", default=self._region): vol.In(
                    list(CLOUD_HOSTS)
                ),
            }
        )
        return self.async_show_form(
            step_id="user", data_schema=schema, errors=errors
        )

    async def async_step_device(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        choices = {
            d.device_id: f"{d.device_name or 'VD1'} ({d.model or 'VD1'})"
            for d in self._devices
        }

        if user_input is not None:
            device_id = user_input[CONF_DEVICE_ID]
            host = user_input.get(CONF_HOST, "").strip()
            await self.async_set_unique_id(device_id)
            self._abort_if_unique_id_configured()
            assert self._cloud is not None
            try:
                await self._cloud.async_set_tls(device_id, enabled=False)
            except ImouApiError as exc:
                _LOGGER.warning("Could not disable TLS: %s", exc)
            device = next(
                (d for d in self._devices if d.device_id == device_id), None
            )
            name = str(device.device_name if device else "Imou VD1")
            await self._cloud.async_close()
            return self.async_create_entry(
                title=name,
                data={
                    CONF_APP_ID: self._app_id,
                    CONF_APP_SECRET: self._app_secret,
                    "region": self._region,
                    CONF_DEVICE_ID: device_id,
                    CONF_HOST: host,
                },
            )

        # The cloud model does not expose the local IP; the user provides it.
        default_host = ""

        schema = vol.Schema(
            {
                vol.Required(CONF_DEVICE_ID): vol.In(choices),
                vol.Optional(CONF_HOST, default=default_host): str,
            }
        )
        return self.async_show_form(
            step_id="device", data_schema=schema, errors=errors
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Change the keys without losing the peephole.

        An application's secret is rotated now and then -- after it has been
        shared to debug something, for one -- and until now the only way to
        carry a new one in was to remove the integration and set it up again,
        taking every entity id, every automation and every dashboard card
        with it. The peephole itself does not change, so nothing else should.
        """
        entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}

        if user_input is not None:
            app_id = user_input[CONF_APP_ID].strip()
            app_secret = user_input[CONF_APP_SECRET].strip()
            region = user_input["region"]
            cloud = ImouCloud(app_id, app_secret, CLOUD_HOSTS[region])
            try:
                await cloud.async_validate()
                devices = await cloud.async_list_cameras()
            except ImouAuthError:
                errors["base"] = "invalid_auth"
            except ImouQuotaError:
                errors["base"] = "quota"
            except ImouApiError:
                errors["base"] = "cannot_connect"
            else:
                known = entry.data.get(CONF_DEVICE_ID)
                if known and known not in {d.device_id for d in devices}:
                    # New keys that cannot see this peephole would leave the
                    # entry pointing at a device nobody can reach.
                    errors["base"] = "not_this_device"
                else:
                    await cloud.async_close()
                    return self.async_update_reload_and_abort(
                        entry,
                        data_updates={
                            CONF_APP_ID: app_id,
                            CONF_APP_SECRET: app_secret,
                            "region": region,
                        },
                    )
            await cloud.async_close()

        schema = vol.Schema(
            {
                vol.Required(
                    CONF_APP_ID, default=entry.data.get(CONF_APP_ID, "")
                ): str,
                # Never handed back for editing, and masked on the way in:
                # a secret shown in a form is a secret on a screen, and it
                # is being replaced anyway.
                vol.Required(CONF_APP_SECRET): TextSelector(
                    TextSelectorConfig(type=TextSelectorType.PASSWORD)
                ),
                vol.Required(
                    "region",
                    default=cloud_region(entry.data.get("region")),
                ): vol.In(list(CLOUD_HOSTS)),
            }
        )
        return self.async_show_form(
            step_id="reconfigure", data_schema=schema, errors=errors
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry) -> OptionsFlow:
        return VD1OptionsFlow(config_entry)


class VD1OptionsFlow(OptionsFlow):
    """Options: how long before sleep, and the ceiling on wake-ups."""

    def __init__(self, config_entry) -> None:
        self._entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        if user_input is not None:
            key_id = (user_input.get(CONF_TURN_KEY_ID) or "").strip()
            if key_id and not valid_key_id(key_id):
                # It goes into a URL path with our bearer token attached;
                # refuse anything that could point somewhere else.
                errors[CONF_TURN_KEY_ID] = "invalid_turn_key"
            else:
                return self.async_create_entry(title="", data=user_input)

        options = self._entry.options
        schema = vol.Schema(
            {
                vol.Optional(
                    CONF_VIDEO_CODEC,
                    default=options.get(CONF_VIDEO_CODEC, DEFAULT_VIDEO_CODEC),
                ): vol.In(
                    {
                        CODEC_H264: "H.264 (plays everywhere)",
                        CODEC_COPY: "H.265 as it comes (no CPU)",
                    }
                ),
                vol.Optional(
                    CONF_RESOLUTION,
                    default=options.get(CONF_RESOLUTION, DEFAULT_RESOLUTION),
                ): vol.In(
                    {
                        "full": "Pleine (2880x1620)",
                        "1080p": "1080p",
                        "720p": "720p",
                    }
                ),
                vol.Optional(
                    CONF_COOLDOWN,
                    default=options.get(CONF_COOLDOWN, DEFAULT_COOLDOWN),
                ): vol.All(vol.Coerce(int), vol.Range(min=0, max=120)),
                vol.Optional(
                    CONF_MAX_WAKES_PER_HOUR,
                    default=options.get(
                        CONF_MAX_WAKES_PER_HOUR, DEFAULT_MAX_WAKES_PER_HOUR
                    ),
                ): vol.All(vol.Coerce(int), vol.Range(min=1, max=120)),
                # The Cloudflare TURN relay, optional: without it, an Echo
                # Show that is not on Home Assistant's own network can reach
                # none of the addresses offered. Leave empty to do without.
                vol.Optional(
                    CONF_TURN_KEY_ID,
                    default=options.get(CONF_TURN_KEY_ID, ""),
                ): str,
                vol.Optional(
                    CONF_TURN_API_TOKEN,
                    default=options.get(CONF_TURN_API_TOKEN, ""),
                ): TextSelector(
                    TextSelectorConfig(type=TextSelectorType.PASSWORD)
                ),
            }
        )
        return self.async_show_form(
            step_id="init", data_schema=schema, errors=errors
        )
