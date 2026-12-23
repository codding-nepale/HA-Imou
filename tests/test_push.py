"""Ce que le cloud Imou pousse, et ce qu'on en fait.

Ce fichier existe parce que la detection de mouvement n'a jamais bascule une
seule fois, des semaines durant, sans qu'aucun test ne puisse le dire : rien
ici n'etait couvert. Chaque cas ci-dessous echoue contre le code d'avant.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from custom_components.imou_vd1_local import push as push_module
from custom_components.imou_vd1_local.api import ImouCloud
from custom_components.imou_vd1_local.push import (
    CLEARED,
    MOTION_TYPES,
    SIGNAL_MOTION,
    SIGNAL_MOTION_CLEAR,
    _dispatch,
    _signal,
)

DEVICE = "7G0ABC1DEF23456"


class Heard:
    """Les signaux envoyes, dans l'ordre, sans Home Assistant autour."""

    def __init__(self, monkeypatch) -> None:
        self.signals: list[str] = []
        monkeypatch.setattr(
            push_module,
            "async_dispatcher_send",
            lambda _hass, signal, _payload: self.signals.append(signal),
        )

    @property
    def motion(self) -> int:
        return self.signals.count(_signal(SIGNAL_MOTION, DEVICE))

    @property
    def cleared(self) -> int:
        return self.signals.count(_signal(SIGNAL_MOTION_CLEAR, DEVICE))


@pytest.fixture
def heard(monkeypatch) -> Heard:
    return Heard(monkeypatch)


@pytest.fixture
def coordinator() -> SimpleNamespace:
    return SimpleNamespace(apply_push_status=lambda _status: None)


def send(coordinator, msg_type: str) -> None:
    _dispatch(None, coordinator, DEVICE, {"deviceId": DEVICE, "msgType": msg_type})


# -- les deux mots qu'aucune correspondance approximative n'aurait pris ---- #


@pytest.mark.parametrize("msg_type", ["alarmPIR", "human"])
def test_the_two_words_no_substring_would_have_caught(msg_type, heard, coordinator):
    """« alarmPIR » et « human » ne portent ni « motion » ni « detect ».

    C'est tout le piege : le code d'avant cherchait ces deux sous-chaines, et
    laissait donc tomber en silence deux noms que la table d'Imou documente
    pourtant. Il les notait en journal comme non gerees, ce que personne ne
    lit. Lequel un judas donne emploie n'est documente nulle part ; les
    ecouter tous les deux ne coute rien.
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


# -- la fin d'une presence n'est pas son debut ---------------------------- #


def test_a_presence_that_ended_does_not_read_as_one_beginning(heard, coordinator):
    """``detection.pir.cleared`` porte « detect » comme son jumeau.

    Une fois l'abonnement repare, ce message arrive pour chaque detection.
    Pris pour un debut, il rallumerait le capteur juste au moment ou le
    palier se vide -- et comme chaque « detected » a son « cleared », le
    mouvement ne retomberait plus jamais.
    """
    send(coordinator, "detection.pir.cleared")
    assert heard.cleared == 1
    assert heard.motion == 0


def test_a_detection_and_its_end_are_heard_in_order(heard, coordinator):
    send(coordinator, "detection.pir.detected")
    send(coordinator, "detection.pir.cleared")
    assert heard.signals == [
        _signal(SIGNAL_MOTION, DEVICE),
        _signal(SIGNAL_MOTION_CLEAR, DEVICE),
    ]


def test_the_suffix_is_the_whole_word():
    """``CLEARED`` doit porter le point.

    Sans lui, n'importe quel mot finissant par « cleared » passerait pour une
    fin de presence.
    """
    assert CLEARED == ".cleared"


# -- ce qui ne nous regarde pas ------------------------------------------- #


def test_another_camera_is_not_our_motion(heard, coordinator):
    _dispatch(
        None,
        coordinator,
        DEVICE,
        {"deviceId": "UN-AUTRE-JUDAS", "msgType": "alarmPIR"},
    )
    assert heard.signals == []


def test_a_message_that_says_nothing_known_is_not_motion(heard, coordinator):
    send(coordinator, "record.event.recorded")
    assert heard.signals == []


# -- l'abonnement lui-meme ------------------------------------------------ #


class FakeClient:
    """Retient ce qui part vers le cloud, et accepte tout."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def async_request_api(self, api: str, body: dict):
        self.calls.append((api, dict(body)))
        return {}


@pytest.fixture
def cloud() -> ImouCloud:
    created = ImouCloud.__new__(ImouCloud)
    created._client = FakeClient()
    return created


async def test_the_subscription_asks_for_app_bound_devices(cloud):
    """Sans ``basePush``, le cloud garde pour lui les messages des appareils
    lies au compte de l'application Imou Life -- c'est-a-dire ceux de tout le
    monde. L'abonnement etait accepte, se relisait « on », et ne livrait rien.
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
    """Un compte dont la console n'accorde pas « alarm » refuse la forme la
    plus large ; la suivante doit partir, et porter le meme ``basePush``."""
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


def test_every_listed_wording_is_a_word_not_a_fragment():
    """Les noms viennent de la table d'Imou, pas d'une intuition : aucun ne
    doit etre vide ni porter d'espace, ce qui trahirait une saisie a la main.
    """
    assert MOTION_TYPES
    for name in MOTION_TYPES:
        assert name and name.strip() == name and " " not in name
