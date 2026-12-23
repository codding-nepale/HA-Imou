"""Ce qu'on accepte d'un envoi de la plateforme, et ce qu'on en fait.

Les corps sont ceux de la documentation d'Imou, avec des identifiants fictifs.
"""

from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.imou_vd1_local import push
from custom_components.imou_vd1_local.const import (
    CONF_APP_ID,
    CONF_APP_SECRET,
    DOMAIN,
    STATUS_OFFLINE,
    STATUS_ONLINE,
)

APP_ID = "lcd0000000000"
APP_SECRET = "a-secret"
DEVICE_ID = "TESTVD1000012345"

MOTION = {
    "msgType": "detection.motion.detected",
    "deviceId": DEVICE_ID,
    "productId": "56WGTET2",
    "channelId": "0",
    "outputData": {},
    "time": 1673406989,
    "localTime": "20230111T111629",
}
PROPERTY_REPORT = {
    "msgType": "device.property.report",
    "appId": APP_ID,
    "deviceId": DEVICE_ID,
    "productId": "56WGTET2",
    "channelId": "0",
    "properties": {"privacy.cover.enabled": {"enabled": 1, "planEnabled": 0}},
    "time": 1673406989,
    "localTime": "20230111T111629",
}


def _legacy(event: str) -> dict:
    return {
        "msgType": "iotEvent",
        "appId": APP_ID,
        "did": DEVICE_ID,
        "channelId": "0",
        "time": "20250901195200",
        "content": {"event": event, "outputData": {}},
    }


def _status(word: str) -> dict:
    return {"id": -1, "appId": APP_ID, "did": DEVICE_ID, "cid": -1, "msgType": word}


def _signed(payload: dict, secret: str = APP_SECRET, nonce: str = "n-1") -> dict:
    stamp = int(time.time())
    sign = hashlib.md5(
        f"time:{stamp},nonce:{nonce},appSecret:{secret}".encode()
    ).hexdigest()
    return {**payload, "system": {"time": stamp, "nonce": nonce, "sign": sign}}


@pytest.fixture
async def post(hass, hass_client_no_auth):
    """Le webhook, enregistré pour de vrai, et ce qu'il a déclenché."""
    push._seen.clear()
    assert await async_setup_component(hass, "webhook", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            CONF_APP_ID: APP_ID,
            CONF_APP_SECRET: APP_SECRET,
            "webhook_id": "a-webhook-id",
        },
    )
    entry.add_to_hass(hass)
    coordinator = SimpleNamespace(device_id=DEVICE_ID, apply_push_status=Mock())
    await push.async_register_push(hass, entry, AsyncMock(), coordinator)

    motions: list[dict] = []
    async_dispatcher_connect(
        hass, push._signal(push.SIGNAL_MOTION, DEVICE_ID), motions.append
    )
    client = await hass_client_no_auth()

    async def _post(body) -> None:
        answer = await client.post("/api/webhook/a-webhook-id", json=body)
        await hass.async_block_till_done()
        # Whatever is made of it: the platform drops an address that fails.
        assert answer.status == 200

    _post.motions = motions
    _post.status = coordinator.apply_push_status
    return _post


@pytest.mark.parametrize(
    "body",
    [MOTION, {**MOTION, "appId": APP_ID}, _legacy("32000"), _legacy("33000")],
    ids=["capability", "capability-with-app", "legacy-motion", "legacy-person"],
)
async def test_unsigned_motion_is_acted_on(post, body) -> None:
    await post(body)
    assert post.motions == [body]


@pytest.mark.parametrize(
    ("word", "status"), [("online", STATUS_ONLINE), ("offline", STATUS_OFFLINE)]
)
async def test_status_message_is_read_from_its_type(post, word, status) -> None:
    await post(_status(word))
    post.status.assert_called_once_with(status)
    assert post.motions == []


@pytest.mark.parametrize(
    "body",
    [
        {**MOTION, "deviceId": "ANOTHERDEVICE"},
        {**MOTION, "appId": "lcd9999999999"},
        {k: v for k, v in MOTION.items() if k != "deviceId"},
    ],
    ids=["another-device", "another-application", "no-device"],
)
async def test_push_for_someone_else_is_turned_away(post, body, caplog) -> None:
    await post(body)
    assert post.motions == []
    assert "not acted on" in caplog.text


async def test_property_report_and_other_events_are_not_motion(post) -> None:
    await post(PROPERTY_REPORT)
    await post(_legacy("312200"))
    assert post.motions == []
    post.status.assert_not_called()


@pytest.mark.parametrize("body", [{}, []], ids=["empty", "not-an-object"])
async def test_address_check_is_answered_in_silence(post, body, caplog) -> None:
    await post(body)
    assert post.motions == []
    assert "not acted on" not in caplog.text


async def test_signature_is_checked_when_there_is_one(post) -> None:
    good = _signed(MOTION)
    await post(good)
    await post(good)  # replayed
    await post(_signed(MOTION, secret="not-the-secret", nonce="n-2"))
    await post({**MOTION, "system": {}})
    assert post.motions == [good]
