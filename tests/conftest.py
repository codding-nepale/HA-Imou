"""Fixtures partagées des tests de l'intégration."""

from __future__ import annotations

import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.imou_vd1_local.const import DOMAIN


@pytest.fixture(autouse=True)
def _enable_custom_integrations(enable_custom_integrations):
    """Laisse Home Assistant charger custom_components/ pendant les tests."""
    yield


@pytest.fixture
def entry(hass):
    """Une entrée de configuration, ajoutée à hass mais jamais installée."""
    config_entry = MockConfigEntry(domain=DOMAIN, options={"cooldown_seconds": 10})
    config_entry.add_to_hass(hass)
    return config_entry
