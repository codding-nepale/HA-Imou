"""Le mode « video permanente », depuis Home Assistant.

C'est le reglage qui decide si le judas regarde la porte ou dort, et il ne
se touchait jusqu'ici que depuis l'application Imou. Il se paie en batterie,
donc chaque cas ci-dessous verifie non seulement qu'on peut l'allumer, mais
qu'on peut revenir en arriere -- et a quoi.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.imou_vd1_local import switch as switch_module
from custom_components.imou_vd1_local.api import ImouCloud, _int_at
from custom_components.imou_vd1_local.const import POWER_MODE_AOV, PROP_POWER_MODE
from custom_components.imou_vd1_local.store import VD1Store
from custom_components.imou_vd1_local.switch import VD1AovSwitch

DEVICE = "7G0ABC1DEF23456"
ENTRY = "une-entree"
# Une valeur quelconque de la table d'Imou qui n'est pas AOV.
SAVING = 2


# -- lire une reponse de propriete ---------------------------------------- #


@pytest.mark.parametrize(
    "answer",
    [
        {"properties": {PROP_POWER_MODE: 10}},
        {"data": {PROP_POWER_MODE: 10}},
        {PROP_POWER_MODE: 10},
        {"properties": {PROP_POWER_MODE: "10"}},
    ],
)
def test_the_mode_is_found_whatever_shape_it_arrives_in(answer):
    assert _int_at(answer, PROP_POWER_MODE) == 10


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"properties": {}},
        {"properties": {PROP_POWER_MODE: None}},
        {"properties": {PROP_POWER_MODE: "pas un nombre"}},
        # Un booleen est un entier en Python, et ne serait pas un mode.
        {"properties": {PROP_POWER_MODE: True}},
        "pas un objet",
    ],
)
def test_what_is_not_a_mode_is_not_read_as_one(answer):
    assert _int_at(answer, PROP_POWER_MODE) is None


# -- le cloud -------------------------------------------------------------- #


class FakeClient:
    def __init__(self, answer=None, fail_first=False) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._answer = answer if answer is not None else {}
        self._fail_first = fail_first

    async def async_request_api(self, api: str, body: dict):
        self.calls.append((api, dict(body)))
        if self._fail_first and len(self.calls) == 1:
            raise RuntimeError("DV1007 device offline")
        return self._answer


def cloud_with(answer=None, fail_first=False) -> ImouCloud:
    made = ImouCloud.__new__(ImouCloud)
    made._client = FakeClient(answer, fail_first)
    return made


async def test_a_device_that_will_not_say_is_taken_as_unable():
    """Le silence se lit « non ».

    Proposer l'interrupteur a un judas qui refuserait chaque pression serait
    pire que ne rien proposer du tout.
    """
    cloud = cloud_with(fail_first=True)
    assert await cloud.async_supports_power_mode(DEVICE) is False


async def test_a_device_that_lists_the_property_can_be_switched():
    cloud = cloud_with({"capabilities": [{"id": PROP_POWER_MODE}]})
    assert await cloud.async_supports_power_mode(DEVICE) is True


async def test_a_device_that_lists_other_properties_cannot():
    cloud = cloud_with({"capabilities": [{"id": "power.battery.level"}]})
    assert await cloud.async_supports_power_mode(DEVICE) is False


async def test_the_mode_is_written_as_a_property():
    cloud = cloud_with()
    await cloud.async_set_power_mode(DEVICE, POWER_MODE_AOV)
    _api, body = cloud._client.calls[0]
    assert body["deviceId"] == DEVICE
    assert body["properties"] == {PROP_POWER_MODE: POWER_MODE_AOV}


def test_the_value_that_means_watching_is_the_documented_one():
    """Dix, lu dans la table d'Imou. Ecrit ici pour qu'une relecture
    distraite ne le remplace pas par un autre entier plausible."""
    assert POWER_MODE_AOV == 10


# -- l'interrupteur -------------------------------------------------------- #


class FakeStore:
    def __init__(self, remembered: int | None = None) -> None:
        self.remembered = remembered
        self.writes: list[int | None] = []

    def mode_before_aov(self, _entry_id: str) -> int | None:
        return self.remembered

    async def async_remember_mode(self, _entry_id: str, mode: int | None) -> None:
        self.remembered = mode
        self.writes.append(mode)


class FakeCloud:
    def __init__(self, mode: int | None = SAVING, refuse_first: bool = False) -> None:
        self.mode = mode
        self.refuse_first = refuse_first
        self.sets: list[int] = []
        self.wakes = 0

    async def async_power_mode(self, _device_id: str) -> int | None:
        return self.mode

    async def async_set_power_mode(self, _device_id: str, mode: int) -> None:
        if self.refuse_first and not self.wakes:
            raise RuntimeError("DV1007 device offline")
        self.sets.append(mode)
        self.mode = mode

    async def async_wake(self, _device_id: str) -> None:
        self.wakes += 1


async def _nothing(self) -> None:
    """Le `async_will_remove_from_hass` du parent, qui n'a rien a dire ici."""


class Later:
    """La confirmation differee, retenue au lieu d'etre posee sur une boucle.

    Elle n'est pas simulee par un faux : c'est elle qui a fait replonger
    l'interrupteur, donc les tests la declenchent eux-memes et regardent ce
    qu'elle fait.
    """

    def __init__(self, monkeypatch) -> None:
        self.pending: list = []
        self.cancelled = 0
        monkeypatch.setattr(switch_module, "async_call_later", self._schedule)

    def _schedule(self, _hass, _delay, action):
        self.pending.append(action)

        def cancel() -> None:
            self.cancelled += 1
            if action in self.pending:
                self.pending.remove(action)

        return cancel

    async def fire(self) -> None:
        for action in list(self.pending):
            self.pending.remove(action)
            await action(None)


@pytest.fixture
def later(monkeypatch) -> Later:
    return Later(monkeypatch)


def switch_with(cloud: FakeCloud, store: FakeStore) -> VD1AovSwitch:
    """L'entite sans Home Assistant autour : seule sa logique est en jeu."""
    made = VD1AovSwitch.__new__(VD1AovSwitch)
    made.coordinator = SimpleNamespace(device_id=DEVICE)
    made._runtime = SimpleNamespace(cloud=cloud)
    made._store = store
    made._entry_id = ENTRY
    made._mode = None
    made._confirming = None
    made.hass = None
    made.async_write_ha_state = lambda: None
    return made


async def test_an_unknown_mode_is_not_said_to_be_off():
    """Tant que rien n'a ete lu, l'interrupteur ne pretend rien."""
    switch = switch_with(FakeCloud(), FakeStore())
    assert switch.is_on is None


async def test_reading_remembers_the_mode_to_come_back_to():
    cloud, store = FakeCloud(mode=SAVING), FakeStore()
    switch = switch_with(cloud, store)
    await switch._read()
    assert switch.is_on is False
    assert store.remembered == SAVING


async def test_reading_a_device_already_watching_remembers_nothing():
    """Sinon on noterait « video permanente » comme l'etat a restaurer, et
    l'eteindre le rallumerait."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore()
    switch = switch_with(cloud, store)
    await switch._read()
    assert switch.is_on is True
    assert store.remembered is None


async def test_switching_on_asks_for_the_documented_mode(later):
    cloud, store = FakeCloud(mode=SAVING), FakeStore()
    switch = switch_with(cloud, store)
    await switch.async_turn_on()
    assert cloud.sets == [POWER_MODE_AOV]
    assert switch.is_on is True


async def test_switching_off_puts_back_what_the_device_was_in(later):
    cloud, store = FakeCloud(mode=SAVING), FakeStore()
    switch = switch_with(cloud, store)
    await switch._read()  # retient SAVING
    await switch.async_turn_on()
    await switch.async_turn_off()
    assert cloud.sets == [POWER_MODE_AOV, SAVING]


# -- le defaut signale : l'interrupteur ne restait pas allume ------------- #


class SlowToObey(FakeCloud):
    """Un appareil qui prend l'ordre et met du temps a l'appliquer.

    C'est le cas normal d'un judas sur batterie, et la documentation d'Imou
    le dit : « une ecriture qui expire ne signifie pas qu'elle a echoue ».
    """

    async def async_power_mode(self, _device_id: str) -> int | None:
        return SAVING  # toujours l'ancien mode, tant qu'il n'a pas obei


async def test_the_switch_stays_on_when_the_device_is_slow_to_obey(later):
    """Le defaut vecu : relire dans la foulee ramenait l'ancien mode, et
    l'interrupteur retombait a l'instant meme ou on le pressait."""
    switch = switch_with(SlowToObey(), FakeStore())
    await switch.async_turn_on()
    assert switch.is_on is True


async def test_an_order_the_device_never_carried_out_is_not_pretended(later):
    """L'optimisme qu'on ne verifie jamais est un mensonge : la confirmation
    differee doit dire la verite si l'appareil n'a pas obei."""
    switch = switch_with(SlowToObey(), FakeStore())
    await switch.async_turn_on()
    assert switch.is_on is True
    await later.fire()
    assert switch.is_on is False


async def test_the_confirmation_agrees_when_the_device_did_obey(later):
    cloud = FakeCloud(mode=SAVING)
    switch = switch_with(cloud, FakeStore())
    await switch.async_turn_on()
    await later.fire()
    assert switch.is_on is True


async def test_a_second_press_does_not_leave_two_confirmations_pending(later):
    switch = switch_with(FakeCloud(mode=SAVING), FakeStore())
    await switch.async_turn_on()
    await switch.async_turn_on()
    assert len(later.pending) == 1
    assert later.cancelled == 1


async def test_leaving_cancels_the_confirmation(later, monkeypatch):
    """Une minuterie qui survit au retrait de l'entite irait ecrire l'etat
    d'un objet que Home Assistant a deja oublie."""
    # Le parent n'a rien a faire ici et demande un hass : on le neutralise
    # pour que ce soit bien la methode sous test qui s'execute.
    monkeypatch.setattr(
        switch_module.VD1Entity,
        "async_will_remove_from_hass",
        _nothing,
        raising=False,
    )
    switch = switch_with(FakeCloud(mode=SAVING), FakeStore())
    await switch.async_turn_on()
    assert len(later.pending) == 1

    await switch.async_will_remove_from_hass()

    assert later.pending == []
    assert later.cancelled == 1
    assert switch._confirming is None


async def test_an_answer_that_says_nothing_leaves_what_we_had(later):
    """L'autre moitie du defaut : une lecture muette remettait l'etat a
    « inconnu », ce que Home Assistant montre comme eteint."""
    cloud = FakeCloud(mode=SAVING)
    switch = switch_with(cloud, FakeStore())
    await switch.async_turn_on()
    cloud.mode = None  # le cloud repond sans donner de mode
    await switch._read()
    assert switch.is_on is True


async def test_switching_off_with_nothing_remembered_says_so():
    """Neuf modes existent chez Imou ; en choisir un au hasard serait
    decider a la place du proprietaire. On le dit plutot que de deviner."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = switch_with(cloud, store)
    with pytest.raises(HomeAssistantError) as refusal:
        await switch.async_turn_off()
    assert "Imou" in str(refusal.value)
    assert cloud.sets == []


async def test_a_sleeping_peephole_is_woken_once_and_then_obeys(later):
    """Un judas dort presque tout le temps : le premier refus est attendu,
    pas une panne."""
    cloud, store = FakeCloud(mode=SAVING, refuse_first=True), FakeStore()
    switch = switch_with(cloud, store)
    await switch.async_turn_on()
    assert cloud.wakes == 1
    assert cloud.sets == [POWER_MODE_AOV]


async def test_a_peephole_already_listening_is_not_woken_for_nothing(later):
    cloud, store = FakeCloud(mode=SAVING), FakeStore()
    switch = switch_with(cloud, store)
    await switch.async_turn_on()
    assert cloud.wakes == 0


async def test_a_refusal_that_survives_the_wake_is_reported():
    class Stubborn(FakeCloud):
        async def async_set_power_mode(self, _device_id: str, mode: int) -> None:
            raise RuntimeError("DV2004 value out of range")

    switch = switch_with(Stubborn(), FakeStore())
    with pytest.raises(HomeAssistantError):
        await switch.async_turn_on()


# -- le magasin ------------------------------------------------------------ #


async def test_the_remembered_mode_survives_a_restart(hass):
    """Sans cela, redemarrer Home Assistant pendant que le judas veille
    rendrait l'interrupteur impossible a eteindre."""
    store = VD1Store(hass)
    await store.async_load()
    assert store.mode_before_aov(ENTRY) is None
    await store.async_remember_mode(ENTRY, SAVING)

    again = VD1Store(hass)
    await again.async_load()
    assert again.mode_before_aov(ENTRY) == SAVING


async def test_an_old_store_without_the_bucket_simply_has_none(hass):
    """Les sauvegardes ecrites avant que ce seau existe doivent se lire
    sans migration."""
    store = VD1Store(hass)
    await store.async_load()
    await store.async_set(ENTRY, {"clip_seconds": 42})
    await store._store.async_save({"settings": store._settings, "kept": {}})

    again = VD1Store(hass)
    await again.async_load()
    assert again.mode_before_aov(ENTRY) is None
    assert again.settings(ENTRY)["clip_seconds"] == 42
