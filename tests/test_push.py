"""What we accept from a push, and what we make of it.

This file exists because motion never once arrived, for weeks, and nothing
here was covered enough to say so. Two separate faults produced that
silence, and they are tested from both ends: whether the cloud is willing to
send anything at all, and whether what it sends is let through the door.

The bodies below are the ones Imou documents, with made-up identifiers.
"""

from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.imou_vd1_local import push
from custom_components.imou_vd1_local import push as push_module
from custom_components.imou_vd1_local.api import ImouCloud
from custom_components.imou_vd1_local.const import (
    CONF_APP_ID,
    CONF_APP_SECRET,
    DOMAIN,
    STATUS_OFFLINE,
    STATUS_ONLINE,
)
from custom_components.imou_vd1_local.push import (
    CLEARED,
    MOTION_TYPES,
    SIGNAL_MOTION,
    SIGNAL_MOTION_CLEAR,
    _dispatch,
    _signal,
)

APP_ID = "lcd0000000000"
APP_SECRET = "a-secret"
DEVICE_ID = "TESTVD1000012345"


# ===========================================================================
# What the cloud is asked for
# ===========================================================================


class FakeClient:
    """Keeps what went out to the cloud, and accepts all of it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def async_request_api(self, api: str, body: dict):
        self.calls.append((api, dict(body)))
        return {}


@pytest.fixture
def cloud() -> ImouCloud:
    made = ImouCloud.__new__(ImouCloud)
    made._client = FakeClient()
    return made


async def test_the_subscription_asks_for_app_bound_devices(cloud):
    """Without ``basePush``, the cloud keeps to itself the messages of the
    devices bound through the Imou Life app -- which is to say everybody's.
    The subscription was accepted, read back as on, and delivered nothing.
    """
    await cloud.async_set_message_callback("https://example.invalid/hook")
    _api, body = cloud._client.calls[0]
    assert body["basePush"] == "1"


async def test_the_subscription_asks_for_capability_events(cloud):
    await cloud.async_set_message_callback("https://example.invalid/hook")
    _api, body = cloud._client.calls[0]
    assert "capabilityEvent" in body["callbackFlag"]
    assert body["status"] == "on"


async def test_a_refused_shape_is_followed_by_a_plainer_one(monkeypatch, cloud):
    """An account whose console does not grant "alarm" refuses the widest
    shape; the next one must go out, and carry the same ``basePush``."""
    refused = {"once": False}

    async def refuse_once(api: str, body: dict):
        cloud._client.calls.append((api, dict(body)))
        if not refused["once"]:
            refused["once"] = True
            raise RuntimeError("OP1003")
        return {}

    monkeypatch.setattr(cloud._client, "async_request_api", refuse_once)
    shape = await cloud.async_set_message_callback("https://example.invalid/hook")
    assert len(cloud._client.calls) == 2
    assert all(body["basePush"] == "1" for _api, body in cloud._client.calls)
    assert "capabilityEvent" in shape


async def test_a_slot_already_taken_is_given_up_and_asked_for_again(
    monkeypatch, cloud
):
    """What the live account actually did.

    The plainest shape was accepted at one reload and refused at the next,
    thirteen minutes later, with the registration still reading as on in
    between. A slot that is already taken is not an invalid parameter,
    whatever the code says -- so it is let go, then asked for again.
    """
    seen: list[dict] = []

    async def refuse_until_let_go(api: str, body: dict):
        cloud._client.calls.append((api, dict(body)))
        seen.append(body)
        if body.get("status") == "off":
            return {}
        if not any(b.get("status") == "off" for b in seen):
            raise RuntimeError("OP1003:Invalid parameter")
        return {}

    monkeypatch.setattr(cloud._client, "async_request_api", refuse_until_let_go)
    shape = await cloud.async_set_message_callback("https://example.invalid/hook")
    assert "capabilityEvent" in shape
    # It was let go exactly once, and only after everything else had failed.
    offs = [b for b in seen if b.get("status") == "off"]
    assert len(offs) == 1
    assert seen.index(offs[0]) == 3


async def test_a_subscription_that_works_is_never_let_go(cloud):
    """The dangerous half. Giving up a working subscription to take it
    again would leave a window where the peephole reports to nobody."""
    await cloud.async_set_message_callback("https://example.invalid/hook")
    assert all(body.get("status") != "off" for _api, body in cloud._client.calls)


async def test_a_refusal_that_survives_letting_go_is_reported(monkeypatch, cloud):
    async def always_refuse(api: str, body: dict):
        cloud._client.calls.append((api, dict(body)))
        if body.get("status") == "off":
            return {}
        raise RuntimeError("OP1003:Invalid parameter")

    monkeypatch.setattr(cloud._client, "async_request_api", always_refuse)
    with pytest.raises(Exception) as refusal:
        await cloud.async_set_message_callback("https://example.invalid/hook")
    assert "given up" in str(refusal.value)


# ===========================================================================
# What a push is turned into, asked of the sorting itself
# ===========================================================================


class Heard:
    """The signals sent, in order, with no Home Assistant around."""

    def __init__(self, monkeypatch) -> None:
        self.signals: list[str] = []
        monkeypatch.setattr(
            push_module,
            "async_dispatcher_send",
            lambda _hass, signal, _payload: self.signals.append(signal),
        )

    @property
    def motion(self) -> int:
        return self.signals.count(_signal(SIGNAL_MOTION, DEVICE_ID))

    @property
    def cleared(self) -> int:
        return self.signals.count(_signal(SIGNAL_MOTION_CLEAR, DEVICE_ID))


@pytest.fixture
def heard(monkeypatch) -> Heard:
    return Heard(monkeypatch)


@pytest.fixture
def coordinator() -> SimpleNamespace:
    return SimpleNamespace(apply_push_status=lambda _status: None)


def send(coordinator, msg_type: str) -> None:
    _dispatch(
        None, coordinator, DEVICE_ID, {"deviceId": DEVICE_ID, "msgType": msg_type}
    )


@pytest.mark.parametrize("msg_type", ["alarmPIR", "human"])
def test_the_two_words_no_substring_would_have_caught(msg_type, heard, coordinator):
    """"alarmPIR" and "human" carry neither "motion" nor "detect".

    That is the trap: the code used to look for those two substrings, and so
    dropped in silence two names Imou's own table documents. It noted them in
    the log as unhandled, which nobody reads. Which of them a given peephole
    uses is documented nowhere; listening for both costs nothing.
    """
    send(coordinator, msg_type)
    assert heard.motion == 1
    assert heard.cleared == 0


@pytest.mark.parametrize(
    "msg_type",
    ["videoMotion", "mobileDetect", "crossLineDetection", "detection.motion.detected"],
)
def test_the_other_wordings_are_motion_too(msg_type, heard, coordinator):
    send(coordinator, msg_type)
    assert heard.motion == 1


def test_a_presence_that_ended_does_not_read_as_one_beginning(heard, coordinator):
    """``detection.pir.cleared`` carries "detect" just as its twin does.

    Once the subscription was mended this message arrives for every
    detection. Taken for a beginning it would light the sensor at the very
    moment the doorway empties -- and since every "detected" has its
    "cleared", motion would never fall again.
    """
    send(coordinator, "detection.pir.cleared")
    assert heard.cleared == 1
    assert heard.motion == 0


def test_a_detection_and_its_end_are_heard_in_order(heard, coordinator):
    send(coordinator, "detection.pir.detected")
    send(coordinator, "detection.pir.cleared")
    assert heard.signals == [
        _signal(SIGNAL_MOTION, DEVICE_ID),
        _signal(SIGNAL_MOTION_CLEAR, DEVICE_ID),
    ]


def test_the_suffix_is_the_whole_word():
    """``CLEARED`` has to carry the dot, or any word ending in "cleared"
    would pass for the end of a presence."""
    assert CLEARED == ".cleared"


def test_another_camera_is_not_our_motion(heard, coordinator):
    _dispatch(
        None,
        coordinator,
        DEVICE_ID,
        {"deviceId": "ANOTHER-PEEPHOLE", "msgType": "alarmPIR"},
    )
    assert heard.signals == []


def test_a_message_that_says_nothing_known_is_not_motion(heard, coordinator):
    send(coordinator, "record.event.recorded")
    assert heard.signals == []


def test_every_listed_wording_is_a_word_not_a_fragment():
    """The names come from Imou's table, not from a hunch: none may be empty
    or carry a space, which would betray something typed by hand."""
    assert MOTION_TYPES
    for name in MOTION_TYPES:
        assert name and name.strip() == name and " " not in name


# ===========================================================================
# What gets through the door, asked of the webhook itself
# ===========================================================================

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
    """The webhook, registered for real, and what it set off."""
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


async def test_a_push_that_was_dropped_is_said_out_loud(post, caplog) -> None:
    """A message that arrived and was let fall is the one thing an operator
    chasing silence has to see, and the default level never shows info."""
    caplog.set_level("WARNING")
    await post({**MOTION, "msgType": "something.else.happened"})
    assert post.motions == []
    assert "unhandled push" in caplog.text


@pytest.mark.parametrize(
    ("shape", "warned"),
    [("flags alarm,deviceStatus", True), ("flags capabilityEvent,alarm", False)],
    ids=["fell-back", "got-capability-events"],
)
async def test_falling_back_to_the_old_wording_is_not_success(
    hass, caplog, shape, warned
) -> None:
    """The subscription was accepted, so nothing looked wrong -- while the
    cloud had agreed to send only a wording this peephole never uses. It
    looks exactly like a device that never detects anything, and it cost
    weeks once.
    """
    caplog.set_level("WARNING")
    assert await async_setup_component(hass, "webhook", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            CONF_APP_ID: APP_ID,
            CONF_APP_SECRET: APP_SECRET,
            "webhook_id": "another-webhook-id",
        },
    )
    entry.add_to_hass(hass)
    cloud = AsyncMock()
    cloud.async_set_message_callback = AsyncMock(return_value=shape)
    coordinator = SimpleNamespace(device_id=DEVICE_ID, apply_push_status=Mock())
    # The cloud needs somewhere public to push to before it is asked at all.
    with patch.object(push, "get_url", return_value="https://example.invalid"):
        await push.async_register_push(hass, entry, cloud, coordinator)

    assert ("Device Capability Messages" in caplog.text) is warned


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


async def test_a_property_report_is_not_called_unhandled(post, caplog) -> None:
    """The peephole reports its properties about once a minute while awake.

    Warning about each one buries the message that matters -- a push that
    really was dropped -- under a line a minute, for ever.
    """
    caplog.set_level("WARNING")
    await post(PROPERTY_REPORT)
    assert "unhandled push" not in caplog.text


async def test_a_property_that_names_the_status_moves_the_sensor(post) -> None:
    """The peephole says it fell asleep inside a property report, where
    nothing used to look: the status field this code reads is not there."""
    await post({**PROPERTY_REPORT, "properties": {"device.status": "sleep"}})
    post.status.assert_called_once_with("sleep")


async def test_something_switched_off_is_not_the_peephole_going_offline(
    post,
) -> None:
    """"off" means offline only where the property is about the device.

    A peephole whose white light is off is wide awake, and reading that as
    an offline device would put the whole integration to sleep on a lamp.
    """
    await post(
        {
            **PROPERTY_REPORT,
            "properties": {"whiteLight.mode": "off", "sleep.plan": "on"},
        }
    )
    post.status.assert_not_called()


async def test_a_detection_setting_is_not_a_detection(post) -> None:
    """``detection.motion.enabled`` says the feature is on, not that someone
    is at the door. Read as an event it would pin the sensor on for good."""
    await post(
        {
            **PROPERTY_REPORT,
            "properties": {"detection.motion.enabled": 1, "human.detect": True},
        }
    )
    assert post.motions == []


async def test_what_a_property_carries_is_never_logged(post, caplog) -> None:
    """Only the names, as everywhere else here: a push may carry a URL that
    opens a recording, and the log is read by more people than the owner."""
    caplog.set_level("DEBUG")
    await post(
        {
            **PROPERTY_REPORT,
            "properties": {"storage.media": "https://example.invalid/secret.mp4"},
        }
    )
    assert "storage.media" in caplog.text
    assert "secret.mp4" not in caplog.text


@pytest.mark.parametrize("body", [{}, []], ids=["empty", "not-an-object"])
async def test_address_check_is_answered_in_silence(post, body, caplog) -> None:
    await post(body)
    assert post.motions == []
    assert "not acted on" not in caplog.text


async def test_a_signed_push_about_another_peephole_is_still_none_of_ours(
    post, caplog
) -> None:
    """The device is asked first, signature or not.

    A valid signature says the platform sent it, not that it concerns us --
    and one with no device named at all used to get through the door on its
    signature alone, because the sorting downstream only drops a device that
    disagrees, never a device that is missing.
    """
    await post(_signed({**MOTION, "deviceId": "ANOTHERDEVICE"}))
    await post(_signed({k: v for k, v in MOTION.items() if k != "deviceId"}, nonce="n-3"))
    assert post.motions == []
    assert "not acted on" in caplog.text


async def test_signature_is_checked_when_there_is_one(post) -> None:
    good = _signed(MOTION)
    await post(good)
    await post(good)  # replayed
    await post(_signed(MOTION, secret="not-the-secret", nonce="n-2"))
    await post({**MOTION, "system": {}})
    assert post.motions == [good]
