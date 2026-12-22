"""Le déclencheur interne : ce qu'il enregistre, ce qu'il refuse d'enregistrer,
et ce qu'il tient éveillé — jamais plus longtemps qu'on ne le lui a demandé."""

from __future__ import annotations

import asyncio
import sys
import types
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from homeassistant.components import persistent_notification as pn
from homeassistant.components.stream.const import (
    ATTR_STREAMS,
    DOMAIN as STREAM_DOMAIN,
)
from homeassistant.helpers.storage import Store
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.imou_vd1_local import trigger as trigger_module
from custom_components.imou_vd1_local.const import DOMAIN, PREWARM_GRACE
from custom_components.imou_vd1_local.panel import PANEL_URL_PATH
from custom_components.imou_vd1_local.store import VD1Store
from custom_components.imou_vd1_local.trigger import (
    ARRIVAL_ID,
    HOLD_RENEW,
    SETTINGS_RECHECK,
    WARM_DATA,
    VD1Trigger,
    async_announce,
    warm_stream,
)

MAIN_URL = "http://127.0.0.1/api/imou_vd1_local/a-secret-token"
MOTION = "binary_sensor.motion"
DOOR = "binary_sensor.someone_at_the_door"
OTHER = "binary_sensor.the_other_one"


class FakeWarmStream:
    """Stands in for Home Assistant's own ``Stream``, kept warm by the hold.

    Copied from that class where it matters, and the places it is awkward are
    the places the real one is:

    * ``stop`` drops every output in one go and says ``cleanup`` to none of
      them -- which is the whole reason the hold may not call it;
    * ``stop`` only quits the worker thread when ``preload_stream`` is false,
      so ``thread_alive`` stays set otherwise, exactly as the real thread
      stays running;
    * ``remove_provider`` cleans up one output, drops it, and stops the
      stream only once nothing is left.

    ``dynamic_stream_settings`` is a plain mutable object because Home
    Assistant's ``DynamicStreamSettings`` is a plain mutable dataclass.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self.providers: list[str] = []
        self.removed: list[str] = []
        self.cleaned: list[str] = []
        self.started = 0
        self.stopped = 0
        self.thread_alive = False
        self.dynamic_stream_settings = SimpleNamespace(preload_stream=True)
        self._outputs: dict[str, Any] = {}

    def add_provider(self, fmt: str, timeout: int | None = None):
        self.providers.append(fmt)
        output = SimpleNamespace(
            name=fmt, last_segment=None, cleanup=lambda: self.cleaned.append(fmt)
        )
        self._outputs[fmt] = output
        return output

    def outputs(self) -> dict[str, Any]:
        return dict(self._outputs)

    def buffered(self, fmt: str = "hls") -> None:
        """A segment has landed, so there is something to look back on."""
        self._outputs[fmt].last_segment = object()

    def outputs_gone(self) -> None:
        """The outputs went some other way, and nothing said ``stop``."""
        self._outputs = {}

    async def remove_provider(self, provider) -> None:
        if provider.name in self._outputs:
            self._outputs[provider.name].cleanup()
            self.removed.append(provider.name)
            del self._outputs[provider.name]
        if not self._outputs:
            await self.stop()

    async def start(self) -> None:
        self.started += 1
        self.thread_alive = True

    async def stop(self) -> None:
        self.stopped += 1
        self._outputs = {}
        if not self.dynamic_stream_settings.preload_stream:
            self.thread_alive = False


class FakeRecorder:
    """Only what the trigger is allowed to ask of the real one."""

    def __init__(self, store: VD1Store) -> None:
        self.store = store
        self.records: list[int | None] = []
        self.stops = 0
        self.hold = False
        self.running = asyncio.Event()
        self.finish = asyncio.Event()
        # What the real recorder counts: a hold begun, a hold ended.
        self.holds = 0
        self.began = 0
        self.ended = 0
        # The segment loop: whether it runs, and how often it was asked.
        self.looping = False
        self.starts = 0
        self.halts = 0

    async def async_record(self, seconds: int | None = None):
        self.records.append(seconds)
        if self.hold:
            self.running.set()
            await self.finish.wait()
        return "a clip"

    async def async_stop(self) -> bool:
        # Comme le vrai : il arrête la boucle avant le clip en cours.
        self.stops += 1
        await self.async_stop_continuous()
        self.finish.set()
        return True

    async def async_start_continuous(self) -> None:
        # Idempotent, like the real one: a loop already running is left be.
        self.starts += 1
        self.looping = True

    async def async_stop_continuous(self) -> None:
        self.halts += 1
        self.looping = False

    def hold_began(self) -> None:
        self.holds += 1
        self.began += 1

    def hold_ended(self) -> None:
        self.holds = max(0, self.holds - 1)
        self.ended += 1

    def source_url(self) -> str:
        return MAIN_URL


@pytest.fixture
def listed(hass):
    """La liste des flux que tient le composant « stream » de HA.

    ``create_stream`` y ajoute ce qu'il fabrique, et HA la parcourt à
    l'extinction : un flux qu'on y laisse est un cadavre qu'elle visite.
    """
    return hass.data.setdefault(STREAM_DOMAIN, {}).setdefault(ATTR_STREAMS, [])


@pytest.fixture
def warm(monkeypatch, listed):
    """Every stream the hold opens, in the order it opened them."""
    opened: list[FakeWarmStream] = []

    def open_stream(self, url):
        stream = FakeWarmStream(url)
        opened.append(stream)
        listed.append(stream)  # ce que fait create_stream
        return stream

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    return opened


@pytest.fixture
def runtime(hass, entry):
    """Le pipeline partagé, là où le reste de l'intégration va le chercher."""
    prewarms: list[dict] = []

    async def async_prewarm(timeout=None, grace=None):
        prewarms.append({"timeout": timeout, "grace": grace})
        return True

    pipeline = SimpleNamespace(async_prewarm=async_prewarm, prewarms=prewarms)
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = SimpleNamespace(
        stream=pipeline,
        stream_url=MAIN_URL,
        assistant_url=MAIN_URL + "/assistant",
    )
    return pipeline


@pytest.fixture
async def made(hass, entry, runtime, warm):
    """Le déclencheur, le moteur qu'il commande, et le magasin qu'il relit.

    ``listen()`` retient le désabonnement et le rend à la fin : une minuterie
    qui survit à un test est exactement le défaut qu'on veut voir ici.
    """
    store = VD1Store(hass)
    await store.async_load()
    recorder = FakeRecorder(store)
    trigger = VD1Trigger(hass, store, recorder, entry.entry_id)
    stops: list = []
    setup = SimpleNamespace(
        trigger=trigger,
        recorder=recorder,
        store=store,
        listen=lambda: stops.append(trigger.async_listen()),
    )
    yield setup
    while stops:
        stops.pop()()
    await trigger.async_release()
    # Un clip tenu ouvert par le faux moteur doit se refermer avant la fin :
    # une tâche qui survit au test est le défaut qu'on vient y chercher.
    recorder.finish.set()
    for clip in list(trigger._clips):
        await clip
    await hass.async_block_till_done()


async def chosen(store, entry, **changes) -> None:
    """Ce que la page écrit quand on choisit « enregistrer sur ceci »."""
    await store.async_set(
        entry.entry_id,
        {"enabled": True, "trigger_entity": MOTION, "trigger_to": "on", **changes},
    )


async def arrive(hass, entity: str, state: str) -> None:
    hass.states.async_set(entity, state)
    await hass.async_block_till_done()


# -- ce qui déclenche, et ce qui ne déclenche pas ------------------------------


async def test_nothing_is_recorded_while_disabled(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, enabled=False)
    made.listen()
    await arrive(hass, MOTION, "on")
    assert recorder.records == []


async def test_nothing_is_recorded_until_a_trigger_has_been_chosen(
    hass, made, entry
):
    # L'installation ne choisit rien : qui ne veut pas d'enregistrement n'a
    # qu'à ne rien toucher.
    recorder, store = made.recorder, made.store
    await store.async_set(entry.entry_id, {"enabled": True})
    made.listen()
    await arrive(hass, MOTION, "on")
    assert recorder.records == []


async def test_an_entity_with_no_state_chosen_records_nothing(hass, made, entry):
    # La page peut très bien être à moitié remplie : l'entité choisie, l'état
    # pas encore. Un clip par changement d'état viderait la batterie en une
    # soirée, et personne ne l'a demandé.
    recorder, store = made.recorder, made.store
    await store.async_set(
        entry.entry_id, {"enabled": True, "trigger_entity": MOTION}
    )
    made.listen()
    await arrive(hass, MOTION, "on")
    await arrive(hass, MOTION, "off")
    assert recorder.records == []


async def test_reaching_the_chosen_state_records(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, MOTION, "off")
    assert recorder.records == []
    await arrive(hass, MOTION, "on")
    # Rien d'autre que « enregistre » : la durée est au magasin, que le
    # moteur lit lui-même, et la répéter ici ferait deux sources pour un
    # seul réglage.
    assert recorder.records == [None]


async def test_staying_in_the_chosen_state_records_once(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, MOTION, "on")
    hass.states.async_set(MOTION, "on", {"seen": 2})
    await hass.async_block_till_done()
    assert len(recorder.records) == 1


async def test_another_entity_reaching_that_state_records_nothing(
    hass, made, entry
):
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, OTHER, "on")
    assert recorder.records == []


async def test_the_trigger_entity_going_away_records_nothing(
    hass, made, entry, caplog
):
    # Une entité retirée est un changement d'état comme un autre, le nouvel
    # état en moins. Le bus avale ce qu'on lui lève à la figure : la trace
    # dans le journal est tout ce qui resterait d'un judas qui n'enregistre
    # plus rien.
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, MOTION, "on")
    hass.states.async_remove(MOTION)
    await hass.async_block_till_done()
    assert len(recorder.records) == 1
    assert [r for r in caplog.records if r.levelname == "ERROR"] == []


async def test_the_skip_condition_prevents_the_recording(hass, made, entry):
    trigger, recorder, store = made.trigger, made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    made.listen()
    await arrive(hass, DOOR, "on")  # quelqu'un est déjà au judas
    await arrive(hass, MOTION, "on")
    assert recorder.records == []
    # Et pas de tâche du tout : c'est le contrôle de `_on_state` qui tient
    # celui-ci, pas la relecture de `_record`. Les deux se ressemblent, et
    # supprimer le second rouvrirait la fenêtre du même souffle.
    assert trigger._clips == set()
    await arrive(hass, DOOR, "off")
    await arrive(hass, MOTION, "off")
    await arrive(hass, MOTION, "on")
    assert recorder.records == [None]


async def test_a_skip_entity_with_no_state_chosen_prevents_nothing(
    hass, made, entry
):
    # L'exception à moitié remplie n'excepte rien : la page offre l'entité et
    # l'état séparément, et tout bloquer entre les deux serait un judas muet
    # sans que rien ne le dise.
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR)
    made.listen()
    await arrive(hass, DOOR, "on")
    await arrive(hass, MOTION, "on")
    assert recorder.records == [None]


async def test_the_skip_condition_cuts_a_recording_that_has_begun(
    hass, made, entry
):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    recorder.hold = True
    made.listen()
    await arrive(hass, MOTION, "on")
    await recorder.running.wait()
    await arrive(hass, DOOR, "on")  # quelqu'un arrive pendant le clip
    assert recorder.stops == 1


async def test_the_skip_condition_leaves_continuous_recording_alone(
    hass, made, entry
):
    # Couper le continu, c'est l'éteindre pour de bon : personne n'a demandé
    # cela en disant « ne pas enregistrer si quelqu'un est là ».
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on", continuous=True)
    recorder.hold = True
    made.listen()
    await arrive(hass, MOTION, "on")
    await recorder.running.wait()
    await arrive(hass, DOOR, "on")
    assert recorder.stops == 0


async def test_an_exception_arriving_in_the_same_breath_stops_the_clip(
    hass, made, entry
):
    # Les deux rappels sont des `callback`, et le bus les enchaîne sans
    # rendre la main : un capteur de mouvement et un contact de porte dans
    # le même rapport Zigbee sont tous deux vus avant que la tâche du clip
    # n'ait commencé. Couper là ne coupe rien -- le moteur n'a pas encore de
    # clip à arrêter -- et celui-ci irait au bout de sa durée.
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    await arrive(hass, DOOR, "off")
    made.listen()
    hass.states.async_set(MOTION, "on")
    hass.states.async_set(DOOR, "on")
    await hass.async_block_till_done()
    assert recorder.records == []


async def test_the_skip_entity_moving_elsewhere_cuts_nothing(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    await arrive(hass, DOOR, "off")
    recorder.hold = True
    made.listen()
    await arrive(hass, MOTION, "on")
    await recorder.running.wait()
    await arrive(hass, DOOR, "unavailable")  # un changement, pas l'état visé
    assert recorder.stops == 0


async def test_finished_clips_are_not_kept(hass, made, entry):
    # Sans quoi l'ensemble grossit d'une tâche par clip pour la vie de
    # l'entrée, et chaque exception les parcourt toutes.
    trigger, recorder, store = made.trigger, made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    for _ in range(2):
        await arrive(hass, MOTION, "on")
        await arrive(hass, MOTION, "off")
    await hass.async_block_till_done()
    assert len(recorder.records) == 2
    assert trigger._clips == set()


async def test_another_entity_reaching_the_skip_state_cuts_nothing(
    hass, made, entry
):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    recorder.hold = True
    made.listen()
    await arrive(hass, MOTION, "on")
    await recorder.running.wait()
    await arrive(hass, OTHER, "on")
    assert recorder.stops == 0


async def test_the_skip_condition_cuts_nothing_when_no_clip_is_running(
    hass, made, entry
):
    recorder, store = made.recorder, made.store
    await chosen(store, entry, skip_entity=DOOR, skip_when="on")
    made.listen()
    await arrive(hass, DOOR, "on")
    assert recorder.stops == 0


async def test_changing_the_trigger_entity_moves_the_listener(hass, made, entry):
    recorder, store = made.recorder, made.store
    await chosen(store, entry)
    made.listen()
    await arrive(hass, MOTION, "on")
    assert len(recorder.records) == 1
    # La page écrit le réglage ; l'intégration n'est pas rechargée.
    await store.async_set(entry.entry_id, {"trigger_entity": OTHER})
    await arrive(hass, MOTION, "off")
    await arrive(hass, MOTION, "on")
    assert len(recorder.records) == 1  # l'ancienne entité ne dit plus rien
    await arrive(hass, OTHER, "on")
    assert len(recorder.records) == 2


# -- enregistrer sans attendre d'être déclenché --------------------------------


async def test_continuous_recording_follows_its_switch(
    hass, made, entry, freezer
):
    # L'interrupteur portait son avertissement de batterie, le README sa
    # section, le magasin sa valeur -- et rien ne démarrait la boucle.
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    made.listen()
    assert recorder.looping is False
    await chosen(store, entry, continuous=True)
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    await store.async_set(entry.entry_id, {"continuous": False})
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is False


async def test_nothing_loops_while_disabled(hass, made, entry, freezer):
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await store.async_set(
        entry.entry_id, {"enabled": False, "continuous": True}
    )
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is False
    assert recorder.starts == 0


async def test_switching_off_the_whole_thing_stops_the_loop(
    hass, made, entry, freezer
):
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry, continuous=True)
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    await store.async_set(entry.entry_id, {"enabled": False})
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is False


async def test_a_loop_stopped_from_elsewhere_is_started_again(
    hass, made, entry, freezer
):
    # `stop_record` arrête ce qui enregistre, boucle comprise. Un
    # interrupteur resté allumé pendant que rien n'enregistre est un
    # interrupteur qui ment : le réglage est la consigne permanente.
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry, continuous=True)
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    await recorder.async_stop()  # ce que fait l'action stop_record
    assert recorder.looping is False
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True


async def test_a_quiet_tick_asks_nothing_of_the_loop(hass, made, entry, freezer):
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry)  # continu éteint, et jamais allumé
    made.listen()
    for _ in range(3):
        freezer.tick(11)
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
    assert (recorder.starts, recorder.halts) == (0, 0)


async def test_continuous_and_hold_ready_live_side_by_side(
    hass, made, entry, warm, freezer
):
    recorder, store = made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry, continuous=True, hold_ready=True)
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    assert len(warm) == 1
    # Un seul maintien compté : les segments paient le leur depuis
    # l'enregistreur, et la boucle n'en ouvre pas un second.
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 0, 1)


async def test_releasing_stops_the_loop_before_letting_the_pipeline_go(
    hass, made, entry, warm, freezer
):
    trigger, recorder, store = made.trigger, made.recorder, made.store
    freezer.move_to("2026-12-22 08:00:00+00:00")
    await chosen(store, entry, continuous=True, hold_ready=True)
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert recorder.looping is True
    await trigger.async_release()
    assert recorder.looping is False
    assert warm[0].stopped == 1
    assert recorder.holds == 0


# -- tenir prêt ----------------------------------------------------------------


async def test_hold_ready_keeps_the_pipeline_warm_while_on(
    hass, made, runtime, warm, freezer
):
    trigger = made.trigger
    freezer.move_to("2026-12-21 08:00:00+00:00")
    await trigger.async_hold_ready(True)
    assert len(runtime.prewarms) == 1  # tout de suite, pas au premier tic
    # Lancé sans attendre : un renouvellement qui bloquerait le temps d'un
    # démarrage à froid serait un renouvellement que le suivant attend.
    assert runtime.prewarms[0] == {"timeout": 0, "grace": 30.0}
    # Et un flux Home Assistant vivant : c'est lui qui tient vraiment le
    # judas debout, et son tampon HLS est le pré-enregistrement.
    assert len(warm) == 1
    assert warm[0].providers == ["hls"]
    assert warm[0].started == 1
    assert warm[0].url == MAIN_URL
    # Dix secondes, bien à l'intérieur des trente que dure un préchauffage.
    # Les deux nombres sont écrits : un test qui les relit ne les tient pas.
    assert HOLD_RENEW == timedelta(seconds=10)
    assert PREWARM_GRACE == 30.0
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(runtime.prewarms) == 2
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(runtime.prewarms) == 3
    # Un seul flux : demander deux fois ne rouvre rien.
    await trigger.async_hold_ready(True)
    assert len(warm) == 1
    assert len(runtime.prewarms) == 3


async def test_hold_ready_stops_renewing_when_switched_off(
    hass, made, runtime, warm, freezer
):
    trigger = made.trigger
    freezer.move_to("2026-12-21 08:00:00+00:00")
    await trigger.async_hold_ready(True)
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(runtime.prewarms) == 2
    await trigger.async_hold_ready(False)
    assert warm[0].stopped == 1
    freezer.tick(120)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    # Pas un préchauffage de plus : un maintien qui survit à son extinction
    # est le pire défaut que cette fonction puisse avoir.
    assert len(runtime.prewarms) == 2
    assert len(warm) == 1


async def test_the_hold_follows_the_setting_without_a_reload(
    hass, made, entry, warm, freezer
):
    trigger, store = made.trigger, made.store
    freezer.move_to("2026-12-21 08:00:00+00:00")
    made.listen()
    assert warm == []
    await chosen(store, entry, hold_ready=True)
    assert SETTINGS_RECHECK == timedelta(seconds=10)
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(warm) == 1
    await store.async_set(entry.entry_id, {"hold_ready": False})
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert warm[0].stopped == 1


async def test_nothing_is_held_awake_while_disabled(hass, made, entry, warm, freezer):
    trigger, store = made.trigger, made.store
    freezer.move_to("2026-12-21 08:00:00+00:00")
    await store.async_set(
        entry.entry_id, {"enabled": False, "hold_ready": True}
    )
    made.listen()
    freezer.tick(11)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert warm == []


async def test_unloading_drops_the_listener_and_the_hold(
    hass, made, entry, runtime, warm, freezer
):
    trigger, recorder, store = made.trigger, made.recorder, made.store
    freezer.move_to("2026-12-21 08:00:00+00:00")
    await chosen(store, entry)
    unsubscribe = trigger.async_listen()
    await trigger.async_hold_ready(True)
    unsubscribe()
    await trigger.async_release()
    assert warm[0].stopped == 1
    freezer.tick(120)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(runtime.prewarms) == 1
    await arrive(hass, MOTION, "on")
    assert recorder.records == []


async def test_the_held_stream_is_offered_to_whoever_records(
    hass, made, entry, warm
):
    # C'est l'objet, pas l'adresse, qui porte le tampon : un enregistrement
    # ouvrant son propre flux n'aura jamais de pré-enregistrement.
    trigger = made.trigger
    assert warm_stream(hass, entry.entry_id) is None
    await trigger.async_hold_ready(True)
    warm[0].buffered()
    assert warm_stream(hass, entry.entry_id) is warm[0]
    await trigger.async_hold_ready(False)
    assert warm_stream(hass, entry.entry_id) is None


async def test_a_held_stream_with_nothing_buffered_yet_is_not_offered(
    hass, made, entry, warm
):
    # Le flux vient d'ouvrir : `recv()` attend le segment *suivant*, pas
    # celui qui serait déjà là, et sans minuterie. Un clip qu'on y enverrait
    # resterait planté, son `finally` ne tournerait jamais, le maintien ne
    # serait jamais décompté et la page dirait « enregistre » à jamais.
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    assert warm[0].started == 1
    assert warm_stream(hass, entry.entry_id) is None
    warm[0].buffered()
    assert warm_stream(hass, entry.entry_id) is warm[0]


async def test_a_held_stream_whose_output_has_gone_is_not_offered(
    hass, made, entry, warm
):
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    stream = warm[0]
    stream.buffered()
    assert warm_stream(hass, entry.entry_id) is stream
    await stream.remove_provider(stream.outputs()["hls"])
    assert warm_stream(hass, entry.entry_id) is None


async def test_the_hold_is_counted_from_end_to_end(hass, made, warm):
    # Le compte du moteur est ce qui transforme des secondes éveillées en
    # un coût par heure : un début sans fin banque des heures où rien
    # n'enregistrait, et le chiffre lit « bon marché ».
    trigger, recorder = made.trigger, made.recorder
    assert (recorder.began, recorder.ended, recorder.holds) == (0, 0, 0)
    await trigger.async_hold_ready(True)
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 0, 1)
    await trigger.async_hold_ready(False)
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 1, 0)


async def test_a_hold_whose_stream_will_not_start_is_not_left_counted(
    hass, made, warm, monkeypatch
):
    trigger, recorder = made.trigger, made.recorder

    class Broken(FakeWarmStream):
        async def start(self) -> None:
            raise RuntimeError("the worker would not start")

    def open_stream(self, url):
        stream = Broken(url)
        warm.append(stream)
        return stream

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    await trigger.async_hold_ready(True)
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 1, 0)
    assert warm[0].stopped == 1
    assert warm[0].dynamic_stream_settings.preload_stream is False


async def test_a_cancel_while_the_hold_starts_leaves_nothing_behind(
    hass, made, entry, warm, listed, monkeypatch
):
    # Un cancel est une BaseException : aucun `except Exception` ne le voit.
    # Le flux fabriqué juste avant lirait le judas tant que vit le
    # processus, et plus personne n'aurait de quoi l'arrêter.
    trigger, recorder = made.trigger, made.recorder
    reached = asyncio.Event()

    class Slow(FakeWarmStream):
        async def start(self) -> None:
            self.thread_alive = True
            reached.set()
            await asyncio.Event().wait()

    def open_stream(self, url):
        stream = Slow(url)
        warm.append(stream)
        listed.append(stream)
        return stream

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    starting = hass.async_create_task(trigger.async_hold_ready(True))
    await reached.wait()
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    await hass.async_block_till_done()
    assert warm[0].stopped == 1
    assert warm[0].thread_alive is False
    assert warm_stream(hass, entry.entry_id) is None
    assert listed == []
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 1, 0)


async def test_a_second_cancel_cannot_cut_the_teardown_in_half(
    hass, made, entry, warm, listed, monkeypatch
):
    # Le démontage est lui-même en plein `await` quand un second cancel
    # arrive. Coupé là, il a déjà lâché `_warm`, déjà vidé l'étagère et
    # déjà décompté le maintien -- pendant que le flux lit toujours, fil
    # vivant. Un maintien fuité dont les livres disent qu'il n'existe pas,
    # et le chiffre lit « bon marché » une fois de plus.
    trigger, recorder = made.trigger, made.recorder
    reached = asyncio.Event()
    letting_go = asyncio.Event()
    allowed = asyncio.Event()

    class Slow(FakeWarmStream):
        async def start(self) -> None:
            self.thread_alive = True
            reached.set()
            await asyncio.Event().wait()

        async def remove_provider(self, provider) -> None:
            letting_go.set()
            await allowed.wait()
            await super().remove_provider(provider)

    def open_stream(self, url):
        stream = Slow(url)
        warm.append(stream)
        listed.append(stream)
        return stream

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    starting = hass.async_create_task(trigger.async_hold_ready(True))
    await reached.wait()
    starting.cancel()  # le premier : il abandonne le démarrage
    await letting_go.wait()  # le démontage a commencé
    starting.cancel()  # le second : il ne doit pas l'emporter avec lui
    with pytest.raises(asyncio.CancelledError):
        await starting
    allowed.set()
    await hass.async_block_till_done()
    assert warm[0].stopped == 1
    assert warm[0].thread_alive is False
    assert warm[0].dynamic_stream_settings.preload_stream is False
    assert listed == []
    assert (recorder.began, recorder.ended, recorder.holds) == (1, 1, 0)


async def test_letting_go_clears_preload_so_the_worker_can_quit(
    hass, made, warm, listed
):
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    stream = warm[0]
    assert stream.thread_alive is True
    assert listed == [stream]
    await trigger.async_hold_ready(False)
    # Sans baisser le drapeau, `Stream.stop()` saute `_stop()` et le fil
    # continue de lire le judas pour toujours -- mesuré sur les vraies
    # classes, après `stop()` comme après `remove_provider()`.
    assert stream.dynamic_stream_settings.preload_stream is False
    assert stream.removed == ["hls"]
    assert stream.cleaned == ["hls"]
    assert stream.stopped == 1
    assert stream.thread_alive is False
    # Et plus de cadavre nulle part : ni dans la liste que HA parcourt à
    # l'extinction, ni dans l'étagère où l'enregistreur vient regarder.
    assert listed == []
    assert hass.data[WARM_DATA] == {}


async def test_letting_go_of_a_stream_whose_output_has_gone_still_stops_it(
    hass, made, warm
):
    # La sortie a pu partir autrement. Personne n'a alors dit au fil de
    # lecture de s'arrêter, et il lirait le judas tant que vit le processus.
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    stream = warm[0]
    stream.outputs_gone()
    await trigger.async_hold_ready(False)
    assert stream.removed == []
    assert stream.stopped == 1
    assert stream.thread_alive is False


async def test_letting_go_while_a_clip_writes_leaves_the_clip_alone(
    hass, made, warm
):
    # `Stream.stop()` vide les sorties sans dire `cleanup()` à aucune : la
    # sortie du clip resterait dans `recv()` pour toujours, rien ne pouvant
    # plus la réveiller.
    trigger = made.trigger
    await trigger.async_hold_ready(True)
    stream = warm[0]
    clip = stream.add_provider("recorder")  # ce qu'ajoute Stream.async_record
    await trigger.async_hold_ready(False)
    assert stream.removed == ["hls"]
    assert stream.stopped == 0
    assert stream.thread_alive is True
    assert stream.dynamic_stream_settings.preload_stream is False
    # Le clip fini, sa propre minuterie ferme tout, drapeau baissé compris.
    await stream.remove_provider(clip)
    assert stream.stopped == 1
    assert stream.thread_alive is False


async def test_two_holds_starting_at_once_open_one_stream(
    hass, made, runtime, warm, monkeypatch
):
    # Celui qu'on oublierait continuerait de lire le pipeline pour toujours,
    # et plus personne n'aurait de quoi rendormir le judas.
    trigger = made.trigger
    slow = asyncio.Event()
    opened = []

    def open_stream(self, url):
        stream = FakeWarmStream(url)
        opened.append(stream)
        warm.append(stream)
        return stream

    async def creep(timeout=None, grace=None):
        runtime.prewarms.append({"timeout": timeout, "grace": grace})
        await slow.wait()
        return True

    monkeypatch.setattr(VD1Trigger, "_open_stream", open_stream)
    runtime.async_prewarm = creep
    first = asyncio.create_task(trigger.async_hold_ready(True))
    second = asyncio.create_task(trigger.async_hold_ready(True))
    await asyncio.sleep(0)
    slow.set()
    await asyncio.gather(first, second)
    assert len(opened) == 1


async def test_releasing_while_a_hold_is_starting_still_lets_go(
    hass, made, runtime, warm
):
    # Le déchargement tombe pendant qu'un maintien démarre : s'il part sans
    # attendre, le flux s'ouvre derrière lui et plus rien ne le refermera.
    trigger = made.trigger
    slow = asyncio.Event()

    async def creep(timeout=None, grace=None):
        runtime.prewarms.append({"timeout": timeout, "grace": grace})
        await slow.wait()
        return True

    runtime.async_prewarm = creep
    starting = asyncio.create_task(trigger.async_hold_ready(True))
    await asyncio.sleep(0)
    releasing = asyncio.create_task(trigger.async_release())
    await asyncio.sleep(0)
    slow.set()
    await asyncio.gather(starting, releasing)
    assert len(warm) == 1
    assert warm[0].stopped == 1


async def test_a_hold_that_cannot_start_never_prints_the_address(
    hass, made, entry, warm, monkeypatch, caplog
):
    # L'adresse du flux porte le jeton d'accès de la vue : le journal de
    # Home Assistant part où partent les journaux.
    trigger, recorder = made.trigger, made.recorder
    hass.data[DOMAIN].pop(entry.entry_id)  # plus de runtime : reste l'adresse

    def explode(self, url):
        raise RuntimeError(f"nothing answers at {url}")

    monkeypatch.setattr(VD1Trigger, "_open_stream", explode)
    await trigger.async_hold_ready(True)
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "a-secret-token" not in logged
    assert "<stream>" in logged
    # Rien n'a été fabriqué, donc rien n'est dû.
    assert (recorder.began, recorder.ended) == (0, 0)


async def test_the_address_not_in_use_is_struck_out_too(
    hass, made, warm, monkeypatch, caplog
):
    # Codec `copy` : l'adresse en service est celle des assistants, mais
    # `stream_url` en est un préfixe strict et porte le même jeton. Une
    # exception qui cite la base nue ne serait rayée par rien si l'on ne
    # rayait que l'adresse en service.
    trigger = made.trigger
    monkeypatch.setattr(
        FakeRecorder, "source_url", lambda self: MAIN_URL + "/assistant"
    )

    def explode(self, url):
        raise RuntimeError(f"nothing answers at {MAIN_URL}")

    monkeypatch.setattr(VD1Trigger, "_open_stream", explode)
    await trigger.async_hold_ready(True)
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "a-secret-token" not in logged
    assert "<stream>" in logged


async def test_the_longer_address_is_struck_out_first(
    hass, made, warm, monkeypatch, caplog
):
    # Rayées de la plus longue à la plus courte, sinon le préfixe mange la
    # tête de l'autre et en laisse la queue pendre dans la ligne.
    trigger = made.trigger

    def explode(self, url):
        raise RuntimeError(f"nothing answers at {MAIN_URL}/assistant")

    monkeypatch.setattr(VD1Trigger, "_open_stream", explode)
    await trigger.async_hold_ready(True)
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "a-secret-token" not in logged
    assert "<stream>/assistant" not in logged


async def test_no_address_means_no_stream_and_nothing_counted(
    hass, made, warm, monkeypatch
):
    trigger, recorder = made.trigger, made.recorder

    def no_entry(self):
        raise RuntimeError("the config entry has gone")

    monkeypatch.setattr(FakeRecorder, "source_url", no_entry)
    await trigger.async_hold_ready(True)
    assert warm == []
    assert (recorder.began, recorder.ended) == (0, 0)


async def test_the_hold_asks_nothing_of_a_pipeline_that_has_gone(
    hass, made, entry, runtime, warm, caplog
):
    # À la décharge, `hass.data[DOMAIN][entry_id]` est retiré avant que les
    # rappels de déchargement ne tournent : le renouvellement tombe alors
    # sur rien, et doit le traverser sans un mot.
    trigger = made.trigger
    hass.data[DOMAIN].pop(entry.entry_id)
    await trigger.async_hold_ready(True)
    assert runtime.prewarms == []
    assert [r for r in caplog.records if r.name == trigger_module.__name__] == []


async def test_the_held_stream_keeps_its_buffer_when_nobody_reads_it(
    hass, monkeypatch
):
    import homeassistant.components.stream as stream_module

    # `camera.prefs` lives inside the camera package, which reaches for
    # turbojpeg on import -- present in a real Home Assistant, absent here.
    jpeg = types.ModuleType("turbojpeg")
    jpeg.TurboJPEG = object
    monkeypatch.setitem(sys.modules, "turbojpeg", jpeg)

    seen: dict = {}

    def create_stream(hass_, url, options, dynamic, stream_label=None):
        seen.update(url=url, preload=dynamic.preload_stream, label=stream_label)
        return FakeWarmStream(url)

    monkeypatch.setattr(stream_module, "create_stream", create_stream)
    trigger = VD1Trigger(hass, None, None, "an entry")
    assert trigger._open_stream("http://127.0.0.1/main").url == (
        "http://127.0.0.1/main"
    )
    assert seen["url"] == "http://127.0.0.1/main"
    assert seen["label"] == DOMAIN
    # Sans cela, la minuterie d'inactivité de la sortie HLS la retire au bout
    # de trente secondes faute de lecteur, et le tampon d'où viendrait un
    # pré-enregistrement s'en va avec elle.
    assert seen["preload"] is True


# -- l'arrivée -----------------------------------------------------------------


async def test_the_arrival_notice_says_nothing_is_recorded_yet(hass):
    assert await async_announce(hass) is True
    notice = pn._async_get_or_create_notifications(hass)[ARRIVAL_ID]
    assert PANEL_URL_PATH in notice["message"]
    assert "nothing is recorded" in notice["message"].lower()


async def test_an_arrival_that_cannot_be_remembered_is_not_said(hass, monkeypatch):
    # Dite d'abord et retenue ensuite, la même notice reviendrait à chaque
    # redémarrage pour toujours sur un `.storage` en lecture seule.
    async def refuse(self, data):
        raise OSError("read-only .storage")

    monkeypatch.setattr(Store, "async_save", refuse)
    assert await async_announce(hass) is False
    assert ARRIVAL_ID not in pn._async_get_or_create_notifications(hass)


async def test_the_arrival_notice_is_shown_once_and_not_again(hass):
    assert await async_announce(hass) is True
    pn.async_dismiss(hass, ARRIVAL_ID)  # l'utilisateur l'a lue et fermée
    # Une deuxième entrée de configuration, puis un redémarrage : la marque
    # est sur le disque, pas en mémoire.
    assert await async_announce(hass) is False
    assert await async_announce(hass) is False
    assert ARRIVAL_ID not in pn._async_get_or_create_notifications(hass)
