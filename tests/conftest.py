"""Fixtures shared by the integration's tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.imou_vd1_local.const import DOMAIN

#: The one question the whole integration asks about the kind of installation
#: it is running on: ``supervisor.faces_possible``, which is the only
#: ``is_hassio`` call there is. Patching it here rather than adding "hassio"
#: to ``hass.config.components`` keeps it available to the tests that have no
#: ``hass`` at all -- the ones that read ``panel.js`` off the disk.
_ASKED = "custom_components.imou_vd1_local.supervisor.is_hassio"


@pytest.fixture(autouse=True)
def _enable_custom_integrations(enable_custom_integrations):
    """Lets Home Assistant load custom_components/ during the tests."""
    yield


@pytest.fixture(autouse=True)
def supervised():
    """Every test runs on the kind of installation the owner has.

    His is Home Assistant OS, which has a Supervisor, and face recognition
    is offered only where one is -- so that is the default here, and a test
    about the other kind of installation asks for ``no_supervisor``.
    """
    with patch(_ASKED, return_value=True):
        yield


@pytest.fixture
def no_supervisor():
    """Home Assistant Container or Core: no Supervisor, so no add-on.

    Set up after ``supervised`` because a test asks for it by name, so this
    patch is the inner one and it is the one that answers.
    """
    with patch(_ASKED, return_value=False):
        yield


@pytest.fixture
def entry(hass):
    """A config entry, added to hass but never set up."""
    config_entry = MockConfigEntry(domain=DOMAIN, options={"cooldown_seconds": 10})
    config_entry.add_to_hass(hass)
    return config_entry
