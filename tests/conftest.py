"""Fixtures shared by the integration's tests."""

from __future__ import annotations

import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.imou_vd1_local.const import DOMAIN


@pytest.fixture(autouse=True)
def _enable_custom_integrations(enable_custom_integrations):
    """Lets Home Assistant load custom_components/ during the tests."""
    yield


@pytest.fixture
def entry(hass):
    """A config entry, added to hass but never set up."""
    config_entry = MockConfigEntry(domain=DOMAIN, options={"cooldown_seconds": 10})
    config_entry.add_to_hass(hass)
    return config_entry
