"""The "always-on video" mode, from Home Assistant.

This is the setting that decides whether the peephole watches the door or
sleeps, and until now it could only be touched from the Imou app. It is
paid for in battery, so every case below checks not only that it can be
switched on, but that it can be put back -- and put back to what.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.imou_vd1_local import switch as switch_module
from custom_components.imou_vd1_local.api import ImouCloud, SupplyResult, _int_at
from custom_components.imou_vd1_local.binary_sensor import VD1Motion
from custom_components.imou_vd1_local.const import (
    API_SERVICE_INVOKE,
    POWER_MODE_AOV,
    POWER_MODE_DATA,
    POWER_MODES_KNOWN,
    PROP_POWER_AUTOSAVE,
    PROP_POWER_MODE,
    PROP_POWER_THRESHOLD,
    PROP_POWER_VLOG,
    SERVICE_POWER_SUPPLY,
    SUPPLY_ON_BATTERY,
)
from custom_components.imou_vd1_local.store import VD1Store
from custom_components.imou_vd1_local.switch import VD1AovSwitch

DEVICE = "7G0ABC1DEF23456"
ENTRY = "une-entree"
# Any value at all from Imou's table that is not AOV.
SAVING = 2
# What the real peephole read while all this was being worked out.
BATTERY = 65


# -- reading a property answer -------------------------------------------- #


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
        # A boolean is an integer in Python, and would not be a mode.
        {"properties": {PROP_POWER_MODE: True}},
        "pas un objet",
    ],
)
def test_what_is_not_a_mode_is_not_read_as_one(answer):
    assert _int_at(answer, PROP_POWER_MODE) is None


# -- the cloud ------------------------------------------------------------- #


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


def listing(**kwargs) -> dict:
    """A capability list naming the power mode, shaped as Imou documents it."""
    prop = {"propertyId": PROP_POWER_MODE, "accessMode": "rw", **kwargs}
    return {"data": {"capabilities": [{"properties": [prop]}]}}


def enum(*values: int) -> dict:
    return listing(
        dataType={
            "type": "enum",
            "specs": {"list": [{"value": str(v)} for v in values]},
        }
    )


async def test_a_device_that_will_not_say_is_taken_as_unable():
    """Silence reads as "no".

    Offering the switch to a peephole that would refuse every press would
    be worse than offering nothing at all.
    """
    cloud = cloud_with(fail_first=True)
    assert (await cloud.async_power_shape(DEVICE)).levers == {}


async def test_a_device_that_lists_other_properties_offers_nothing():
    cloud = cloud_with(
        {
            "data": {
                "capabilities": [
                    {"properties": [{"propertyId": "power.battery.level"}]}
                ]
            }
        }
    )
    assert (await cloud.async_power_shape(DEVICE)).levers == {}


async def test_only_the_values_the_device_names_are_offered():
    """The whole point of asking. A VD1 answers with one value, always-on
    video, so the way back is not on offer -- which is exactly what the
    cloud said in the refusal this came from: allowed range {"values":
    ["10"]}. Finding that out from the refusal is finding out too late."""
    cloud = cloud_with(enum(POWER_MODE_AOV))
    assert ((await cloud.async_power_shape(DEVICE)).levers)[PROP_POWER_MODE] == {POWER_MODE_AOV}


async def test_a_device_that_names_several_offers_them_all():
    cloud = cloud_with(enum(SAVING, POWER_MODE_AOV))
    assert ((await cloud.async_power_shape(DEVICE)).levers)[PROP_POWER_MODE] == {SAVING, POWER_MODE_AOV}


async def test_a_range_is_read_as_the_values_it_spans():
    cloud = cloud_with(listing(dataType={"type": "int", "specs": {"range": [0, 3]}}))
    assert ((await cloud.async_power_shape(DEVICE)).levers)[PROP_POWER_MODE] == {0, 1, 2, 3}


async def test_a_property_that_cannot_be_written_offers_nothing():
    """Read-only is not a switch, whatever values it would report."""
    cloud = cloud_with(
        listing(
            accessMode="r",
            dataType={"type": "enum", "specs": {"list": [{"value": "10"}]}},
        )
    )
    assert (await cloud.async_power_shape(DEVICE)).levers == {}


async def test_a_device_that_names_no_constraint_falls_back_to_the_table():
    """It has not narrowed them; refusing on its silence would hide a
    control that works."""
    cloud = cloud_with(listing())
    assert ((await cloud.async_power_shape(DEVICE)).levers)[PROP_POWER_MODE] == set(POWER_MODES_KNOWN)


async def test_the_mode_is_written_as_a_property():
    cloud = cloud_with()
    await cloud.async_set_power_mode(DEVICE, POWER_MODE_AOV)
    _api, body = cloud._client.calls[0]
    assert body["deviceId"] == DEVICE
    assert body["properties"] == {PROP_POWER_MODE: POWER_MODE_AOV}


def test_the_value_that_means_watching_is_the_documented_one():
    """Ten, read off Imou's table. Written out here so that a distracted
    reading cannot swap it for some other plausible integer."""
    assert POWER_MODE_AOV == 10


async def test_a_span_too_wide_to_spell_out_is_not_spelled_out():
    """The bounds come from the cloud, and a whole 32-bit span is a legal
    thing for it to name. Writing that one out would spend the machine's
    memory at setup, on a number this side chose to believe."""
    cloud = cloud_with(
        listing(dataType={"type": "int", "specs": {"range": [0, 2147483647]}})
    )
    levers = (await cloud.async_power_shape(DEVICE)).levers
    # No useful constraint, so the documented table stands -- and nothing
    # the size of a telephone directory was built to find that out.
    assert levers[PROP_POWER_MODE] == set(POWER_MODES_KNOWN)


async def test_a_wide_span_is_reported_as_its_two_bounds():
    cloud = cloud_with(
        listing(dataType={"type": "int", "specs": {"range": [0, 2147483647]}})
    )
    report = await cloud.async_capability_report(DEVICE)
    assert report["properties"][PROP_POWER_MODE]["accepts"] == {
        "min": 0,
        "max": 2147483647,
    }


async def test_a_specs_block_sent_as_a_list_is_still_read():
    """What a real VD1 answers.

    The documentation shows ``specs`` as an object; the peephole sends a
    list, and reading it as an object took the whole report down with an
    AttributeError -- on the one call written to be run when nothing else
    explains itself.
    """
    cloud = cloud_with(
        listing(dataType={"type": "enum", "specs": [{"list": [{"value": "10"}]}]})
    )
    levers = (await cloud.async_power_shape(DEVICE)).levers
    assert levers[PROP_POWER_MODE] == {POWER_MODE_AOV}
    report = await cloud.async_capability_report(DEVICE)
    assert report["properties"][PROP_POWER_MODE]["accepts"] == [POWER_MODE_AOV]


async def test_one_unreadable_property_does_not_lose_the_others():
    """The report is read when nothing else explains itself, so it is the
    last thing that should fail outright."""
    cloud = cloud_with(
        {
            "data": {
                "capabilities": [
                    {
                        "properties": [
                            {"propertyId": "power.odd", "dataType": "not an object"},
                            {"propertyId": PROP_POWER_MODE, "accessMode": "rw"},
                        ]
                    }
                ]
            }
        }
    )
    report = await cloud.async_capability_report(DEVICE)
    assert PROP_POWER_MODE in report["properties"]
    assert report["properties"]["power.odd"] == {"unreadable": True}


async def test_the_report_lists_what_the_device_can_be_told_to_do():
    """A capability is not only its settings.

    Reading only the properties is how an evening went by certain that
    leaving always-on video was impossible: the peephole accepts a single
    value for its power mode, so nothing could be *set*. The list of
    actions, never read until now, is where a device says what it can be
    *told*.
    """
    cloud = cloud_with(
        {
            "data": {
                "capabilities": [
                    {
                        "capabilityId": "power.mode",
                        "properties": [],
                        "services": [
                            {
                                "serviceId": "power.mode.switch",
                                "name": "supply state switch",
                                "inputData": [{"field": "mode"}, {"field": "delay"}],
                            }
                        ],
                        "events": [
                            {"eventId": "power.mode.changed", "name": "mode changed"}
                        ],
                    }
                ]
            }
        }
    )
    report = await cloud.async_capability_report(DEVICE)
    assert report["services"]["power.mode.switch"] == {
        "name": "supply state switch",
        "takes": ["mode", "delay"],
    }
    assert report["events"]["power.mode.changed"] == "mode changed"


async def test_an_action_that_takes_nothing_still_appears():
    cloud = cloud_with(
        {
            "data": {
                "capabilities": [
                    {"services": [{"serviceId": "power.sleep.wake", "name": "wake"}]}
                ]
            }
        }
    )
    report = await cloud.async_capability_report(DEVICE)
    assert report["services"] == {"power.sleep.wake": {"name": "wake", "takes": None}}


async def test_a_device_with_no_actions_says_so_rather_than_breaking():
    cloud = cloud_with(enum(POWER_MODE_AOV))
    report = await cloud.async_capability_report(DEVICE)
    assert report["services"] == {}
    assert report["events"] == {}


async def test_an_action_without_a_name_to_call_it_by_is_left_out():
    cloud = cloud_with(
        {"data": {"capabilities": [{"services": [{"name": "sans identifiant"}, 12]}]}}
    )
    report = await cloud.async_capability_report(DEVICE)
    assert report["services"] == {}


@pytest.mark.parametrize(
    "answer",
    [
        # The shape that already took this report down once, in the field.
        {"data": ["pas un objet"]},
        {"data": {"capabilities": "pas une liste"}},
        # Not merely the wrong shape: a thing there is no way to walk.
        {"data": {"capabilities": 7}},
        {"data": {"capabilities": [None, 7, "texte"]}},
        {"capabilities": {"ni comme ceci": True}},
        [],
        None,
    ],
)
async def test_an_answer_of_the_wrong_shape_does_not_take_the_report_down(answer):
    """The report is what gets read when nothing else explains itself, so
    it is the last thing that should fail."""
    cloud = cloud_with(answer)
    report = await cloud.async_capability_report(DEVICE)
    assert report == {"properties": {}, "services": {}, "events": {}}


async def test_a_name_from_the_cloud_is_not_pasted_out_whole():
    """These reports are pasted into bug threads. A free-form field filled
    in elsewhere does not get copied out unread."""
    cloud = cloud_with(
        {
            "data": {
                "capabilities": [
                    {
                        "services": [{"serviceId": "x", "name": "a" * 500}],
                        "events": [{"eventId": "y", "name": "b" * 500}],
                    }
                ]
            }
        }
    )
    report = await cloud.async_capability_report(DEVICE)
    assert report["services"]["x"]["name"] == "a" * 80 + "..."
    assert report["events"]["y"] == "b" * 80 + "..."


async def test_a_name_that_is_not_text_is_simply_absent():
    cloud = cloud_with(
        {"data": {"capabilities": [{"services": [{"serviceId": "x", "name": 12}]}]}}
    )
    report = await cloud.async_capability_report(DEVICE)
    assert report["services"]["x"]["name"] is None


async def test_several_properties_are_read_in_one_call():
    """One call rather than one per setting: the daily quota on this
    account has already been reached once."""
    cloud = cloud_with(
        {"properties": {PROP_POWER_MODE: 10, PROP_POWER_AUTOSAVE: 1}}
    )
    said = await cloud.async_properties(DEVICE, (PROP_POWER_MODE, PROP_POWER_AUTOSAVE))
    assert said == {PROP_POWER_MODE: 10, PROP_POWER_AUTOSAVE: 1}
    assert len(cloud._client.calls) == 1
    # And the one call asked for all of them, not just the first.
    _api, body = cloud._client.calls[0]
    assert body["properties"] == [PROP_POWER_MODE, PROP_POWER_AUTOSAVE]


# -- asking the device to do something ------------------------------------- #


async def test_the_supply_switch_is_sent_as_an_action_not_a_setting():
    """The whole point. This never goes through `device.property.set`:
    it is an invoked service, with the supply named in `inputData`."""
    cloud = cloud_with({"data": {"outputData": {"model": "7", "ret": "0"}}})
    await cloud.async_switch_supply(DEVICE, SUPPLY_ON_BATTERY)
    api, body = cloud._client.calls[0]
    assert api == API_SERVICE_INVOKE
    assert body["serviceId"] == SERVICE_POWER_SUPPLY
    assert body["inputData"] == {"work": SUPPLY_ON_BATTERY}
    assert body["deviceId"] == DEVICE


async def test_the_mode_it_landed_in_is_read_back():
    """Imou warns that a number may arrive as text; it is a mode either way."""
    cloud = cloud_with({"data": {"outputData": {"model": "7", "ret": "0"}}})
    result = await cloud.async_switch_supply(DEVICE, SUPPLY_ON_BATTERY)
    assert result.mode == 7
    assert result.refused is False


@pytest.mark.parametrize(
    "answer",
    [
        {"data": {"outputData": {"model": 7}}},
        {"outputData": {"model": 7}},
    ],
)
async def test_the_answer_is_found_whichever_wrapper_it_came_in(answer):
    cloud = cloud_with(answer)
    assert (await cloud.async_switch_supply(DEVICE, SUPPLY_ON_BATTERY)).mode == 7


async def test_a_refusal_is_read_as_one():
    """`ret` is 1 when the device would not do it."""
    cloud = cloud_with({"data": {"outputData": {"ret": "1"}}})
    result = await cloud.async_switch_supply(DEVICE, SUPPLY_ON_BATTERY)
    assert result.refused is True


@pytest.mark.parametrize(
    "answer",
    [
        {"data": {"outputData": {"ret": "0", "model": "7"}}},
        # Silence is not a refusal: the documented failure is one specific
        # case, and a device that says nothing has not said no.
        {"data": {"outputData": {}}},
        {"data": {}},
        {},
    ],
)
async def test_what_is_not_a_refusal_is_not_read_as_one(answer):
    cloud = cloud_with(answer)
    assert (await cloud.async_switch_supply(DEVICE, SUPPLY_ON_BATTERY)).refused is False


async def test_an_action_the_device_declares_is_reported_with_the_settings():
    """One call answers both halves: the quota on this interface has been
    spent before."""
    cloud = cloud_with(
        {
            "data": {
                "capabilities": [
                    {
                        "properties": [
                            {
                                "propertyId": PROP_POWER_MODE,
                                "accessMode": "rw",
                                "dataType": {
                                    "type": "enum",
                                    "specs": {"list": [{"value": "10"}]},
                                },
                            }
                        ],
                        "services": [{"serviceId": SERVICE_POWER_SUPPLY}],
                    }
                ]
            }
        }
    )
    shape = await cloud.async_power_shape(DEVICE)
    assert shape.levers[PROP_POWER_MODE] == {POWER_MODE_AOV}
    assert SERVICE_POWER_SUPPLY in shape.services
    assert len(cloud._client.calls) == 1


async def test_a_device_that_will_not_say_offers_no_action_either():
    cloud = cloud_with(fail_first=True)
    assert (await cloud.async_power_shape(DEVICE)).services == frozenset()


async def test_a_setting_the_device_did_not_mention_reads_as_unknown():
    cloud = cloud_with({"properties": {PROP_POWER_MODE: 10}})
    said = await cloud.async_properties(DEVICE, (PROP_POWER_MODE, PROP_POWER_AUTOSAVE))
    assert said[PROP_POWER_AUTOSAVE] is None


async def test_the_report_says_what_each_property_takes():
    cloud = cloud_with(enum(SAVING, POWER_MODE_AOV))
    report = await cloud.async_capability_report(DEVICE)
    assert report["properties"][PROP_POWER_MODE] == {
        "writable": True,
        "accepts": [SAVING, POWER_MODE_AOV],
        "name": None,
    }


async def test_the_report_carries_nothing_that_should_not_be_pasted():
    """It is written to be put in an issue. A device id, an address or a
    token travelling in it would make that the wrong advice."""
    cloud = cloud_with(
        {
            "data": {
                "deviceId": DEVICE,
                "token": "not-for-anyone",
                "capabilities": [
                    {
                        "properties": [
                            {"propertyId": PROP_POWER_MODE, "accessMode": "rw"}
                        ]
                    }
                ],
            }
        }
    )
    report = await cloud.async_capability_report(DEVICE)
    said = str(report)
    assert DEVICE not in said
    assert "not-for-anyone" not in said
    assert PROP_POWER_MODE in said


# -- the switch ------------------------------------------------------------ #


class FakeStore:
    def __init__(
        self, remembered: int | None = None, levers: dict[str, int] | None = None
    ) -> None:
        self.remembered = remembered
        self.writes: list[int | None] = []
        self.levers = dict(levers or {})
        self.lever_writes: list[dict[str, int] | None] = []

    def mode_before_aov(self, _entry_id: str) -> int | None:
        return self.remembered

    async def async_remember_mode(self, _entry_id: str, mode: int | None) -> None:
        self.remembered = mode
        self.writes.append(mode)

    def levers_before_aov(self, _entry_id: str) -> dict[str, int]:
        return dict(self.levers)

    async def async_remember_levers(
        self, _entry_id: str, levers: dict[str, int] | None
    ) -> None:
        self.levers = dict(levers or {})
        self.lever_writes.append(levers)


class FakeCloud:
    def __init__(
        self,
        mode: int | None = SAVING,
        refuse_first: bool = False,
        lands_in: int | None = SAVING,
        refuses_supply: bool = False,
    ) -> None:
        self.mode = mode
        self.refuse_first = refuse_first
        self.lands_in = lands_in
        self.refuses_supply = refuses_supply
        self.sets: list[int] = []
        self.props: list[tuple[str, int]] = []
        self.supplies: list[int] = []
        # What the peephole says its power settings currently are.
        self.values: dict[str, int] = {}
        self.wakes = 0

    async def async_switch_supply(self, _device_id: str, work: int) -> SupplyResult:
        if self.refuse_first and not self.wakes:
            raise RuntimeError("DV1007 device offline")
        self.supplies.append(work)
        if self.refuses_supply:
            return SupplyResult(mode=None, refused=True)
        if self.lands_in is not None:
            self.mode = self.lands_in
        return SupplyResult(mode=self.lands_in, refused=False)

    async def async_power_mode(self, _device_id: str) -> int | None:
        return self.mode

    async def async_set_power_mode(self, _device_id: str, mode: int) -> None:
        if self.refuse_first and not self.wakes:
            raise RuntimeError("DV1007 device offline")
        self.sets.append(mode)
        self.mode = mode

    async def async_set_property(self, _device_id: str, name: str, value: int) -> None:
        self.props.append((name, value))

    async def async_properties(
        self, _device_id: str, names: tuple[str, ...]
    ) -> dict[str, int | None]:
        return {name: self.values.get(name) for name in names}

    async def async_wake(self, _device_id: str) -> None:
        self.wakes += 1


async def _nothing(self) -> None:
    """The parent's `async_will_remove_from_hass`, which says nothing here."""


class Later:
    """The deferred confirmation, held back instead of put on a loop.

    It is not stood in for by a fake: it is the thing that made the switch
    fall back, so the tests set it off themselves and watch what it does.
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


@pytest.fixture(autouse=True)
def _no_dispatcher(monkeypatch):
    """The switch tells the motion sensor when the mode moves; here there is
    no bus to tell it on, and that is not what these tests are about."""
    monkeypatch.setattr(
        switch_module, "async_dispatcher_send", lambda *_args, **_kw: None
    )


def switch_with(
    cloud: FakeCloud, store: FakeStore, accepted: set[int] | None = None
) -> VD1AovSwitch:
    """The entity with no Home Assistant around: only its logic is at play."""
    made = VD1AovSwitch.__new__(VD1AovSwitch)
    made.coordinator = SimpleNamespace(
        device_id=DEVICE, data=SimpleNamespace(battery=BATTERY)
    )
    made._runtime = SimpleNamespace(cloud=cloud)
    made._store = store
    made._entry_id = ENTRY
    levers = {SAVING, POWER_MODE_AOV} if accepted is None else set(accepted)
    made._levers = {PROP_POWER_MODE: levers}
    made._accepted = levers
    made._services = frozenset()
    made._mode = None
    made._confirming = None
    # Just enough Home Assistant for the shelf the motion sensor reads.
    made.hass = SimpleNamespace(data={})
    made.async_write_ha_state = lambda: None
    return made


async def test_an_unknown_mode_is_not_said_to_be_off():
    """As long as nothing has been read, the switch claims nothing."""
    switch = switch_with(FakeCloud(), FakeStore())
    assert switch.is_on is None


async def test_reading_remembers_the_mode_to_come_back_to():
    cloud, store = FakeCloud(mode=SAVING), FakeStore()
    switch = switch_with(cloud, store)
    await switch._read()
    assert switch.is_on is False
    assert store.remembered == SAVING


async def test_reading_a_device_already_watching_remembers_nothing():
    """Otherwise "always-on video" would be noted down as the state to put
    back, and switching it off would switch it on again."""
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
    await switch._read()  # remembers SAVING
    await switch.async_turn_on()
    await switch.async_turn_off()
    assert cloud.sets == [POWER_MODE_AOV, SAVING]


# -- the reported fault: the switch did not stay on ----------------------- #


class SlowToObey(FakeCloud):
    """A device that takes the order and is slow to carry it out.

    This is the ordinary case for a peephole on battery, and Imou's own
    documentation says as much: "a write that times out does not mean it
    failed".
    """

    async def async_power_mode(self, _device_id: str) -> int | None:
        return SAVING  # still the old mode, for as long as it has not obeyed


async def test_the_switch_stays_on_when_the_device_is_slow_to_obey(later):
    """The fault as lived: reading back straight away brought home the old
    mode, and the switch fell back the very moment it was pressed."""
    switch = switch_with(SlowToObey(), FakeStore())
    await switch.async_turn_on()
    assert switch.is_on is True


async def test_an_order_the_device_never_carried_out_is_not_pretended(later):
    """Optimism that is never checked is a lie: the deferred confirmation
    has to tell the truth when the device did not obey."""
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
    """A timer that outlives the removal of the entity would go and write
    the state of an object Home Assistant has already forgotten."""
    # The parent has nothing to do here and wants a hass: we take it out
    # of the way so that what runs is really the method under test.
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
    """The other half of the fault: a silent read put the state back to
    "unknown", which Home Assistant shows as off."""
    cloud = FakeCloud(mode=SAVING)
    switch = switch_with(cloud, FakeStore())
    await switch.async_turn_on()
    cloud.mode = None  # the cloud answers without giving a mode
    await switch._read()
    assert switch.is_on is True


async def test_switching_off_with_nothing_remembered_says_so():
    """Imou has nine modes; picking one at random would be deciding in the
    owner's place. We say so rather than guess."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = switch_with(cloud, store)
    with pytest.raises(HomeAssistantError) as refusal:
        await switch.async_turn_off()
    assert "Imou" in str(refusal.value)
    assert cloud.sets == []


async def test_a_peephole_that_only_takes_watching_says_so_before_trying(later):
    """The fault that produced this: a VD1 accepts one value for this
    setting, so "off" has nowhere to go. Said here as a sentence, before
    anything is sent, rather than coming back from the cloud as
    `DV2004:Parameter power.mode.mode is invalid`.
    """
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = switch_with(cloud, store, accepted={POWER_MODE_AOV})
    with pytest.raises(HomeAssistantError) as refusal:
        await switch.async_turn_off()
    said = str(refusal.value)
    assert "no setting here but always-on video" in said
    # And it must not offer a way back that this device does not have: the
    # refusal underneath says "choose a mode once and this switch can
    # return to it", which on a peephole that takes only always-on video
    # would be a promise nothing can keep.
    assert "can return to it" not in said
    assert cloud.sets == []


async def test_a_mode_the_device_no_longer_takes_is_not_sent(later):
    """Remembered, but refused since. Name what it does take rather than
    push a value and let the cloud do the explaining."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=3)
    switch = switch_with(cloud, store, accepted={SAVING, POWER_MODE_AOV})
    with pytest.raises(HomeAssistantError) as refusal:
        await switch.async_turn_off()
    assert "2" in str(refusal.value)
    assert cloud.sets == []


def switch_with_levers(
    cloud: FakeCloud, store: FakeStore, levers, services=()
) -> VD1AovSwitch:
    made = switch_with(cloud, store, accepted={POWER_MODE_AOV})
    made._levers = {k: set(v) for k, v in levers.items()}
    made._accepted = made._levers.get(PROP_POWER_MODE, set())
    made._services = frozenset(services)
    return made


# -- leaving always-on video for real -------------------------------------- #


async def test_the_supply_is_switched_when_the_mode_will_not_open(later):
    """A VD1 takes one value for its mode, so putting the mode back is not
    on offer. The way out is not a setting at all: `power.mode.switch` is
    an action, and telling the peephole it is on its battery is what
    reopens the choice of mode."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV, lands_in=SAVING), FakeStore(
        remembered=None
    )
    switch = switch_with_levers(
        cloud,
        store,
        {PROP_POWER_MODE: {POWER_MODE_AOV}},
        services=(SERVICE_POWER_SUPPLY,),
    )
    await switch.async_turn_off()
    assert cloud.supplies == [SUPPLY_ON_BATTERY]
    # Asked once, plainly: a peephole that was already listening is not
    # woken, and the supply is not named wrongly on the first try and
    # quietly corrected on a retry nobody asked for.
    assert cloud.wakes == 0
    # And the mode the device named is believed, rather than one chosen here.
    assert switch.is_on is False
    assert switch._mode == SAVING


async def test_the_power_saving_setting_is_never_written_to_get_out(later):
    """The lever that was tried for a week and changed nothing.

    `autoSave` is the peephole's willingness to drop into a saving mode
    later; it kept watching exactly as before. Being willing to save power
    is not being in another mode, and only the second was ever the point.
    """
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = switch_with_levers(
        cloud,
        store,
        {
            PROP_POWER_MODE: {POWER_MODE_AOV},
            PROP_POWER_VLOG: {0, 1},
            PROP_POWER_AUTOSAVE: {0, 1},
        },
    )
    with pytest.raises(HomeAssistantError):
        await switch.async_turn_off()
    assert cloud.props == []


async def test_an_action_the_device_does_not_offer_is_never_invoked(later):
    """Nothing is asked on a hunch. If the peephole names no way out, the
    refusal names what it does declare instead -- both halves of it."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = switch_with_levers(cloud, store, {PROP_POWER_MODE: {POWER_MODE_AOV}})
    with pytest.raises(HomeAssistantError) as refusal:
        await switch.async_turn_off()
    assert PROP_POWER_MODE in str(refusal.value)
    assert cloud.supplies == []
    assert cloud.sets == []


async def test_a_refusal_to_come_off_adapter_power_is_said_plainly(later):
    """The documented failure: always-on without an adapter. The device
    says it would not, and that is reported rather than swallowed."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV, refuses_supply=True), FakeStore(
        remembered=None
    )
    switch = switch_with_levers(
        cloud,
        store,
        {PROP_POWER_MODE: {POWER_MODE_AOV}},
        services=(SERVICE_POWER_SUPPLY,),
    )
    with pytest.raises(HomeAssistantError) as refusal:
        await switch.async_turn_off()
    assert "adapter" in str(refusal.value)
    # It is still watching, and the switch does not pretend otherwise.
    assert switch.is_on is not False


async def test_a_supply_switch_that_names_no_mode_is_gone_and_asked(later):
    """It took the order without saying where it landed, so the mode is
    read rather than assumed."""
    cloud, store = FakeCloud(mode=SAVING, lands_in=None), FakeStore(remembered=None)
    switch = switch_with_levers(
        cloud,
        store,
        {PROP_POWER_MODE: {POWER_MODE_AOV}},
        services=(SERVICE_POWER_SUPPLY,),
    )
    await switch.async_turn_off()
    assert cloud.supplies == [SUPPLY_ON_BATTERY]
    assert switch._mode == SAVING


async def test_a_sleeping_peephole_is_woken_once_for_the_supply_too(later):
    cloud, store = FakeCloud(
        mode=POWER_MODE_AOV, lands_in=SAVING, refuse_first=True
    ), FakeStore(remembered=None)
    switch = switch_with_levers(
        cloud,
        store,
        {PROP_POWER_MODE: {POWER_MODE_AOV}},
        services=(SERVICE_POWER_SUPPLY,),
    )
    await switch.async_turn_off()
    assert cloud.wakes == 1
    assert cloud.supplies == [SUPPLY_ON_BATTERY]


async def test_the_mode_the_device_landed_in_is_what_gets_remembered(later):
    """So that turning it on and off again puts back where it really was."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV, lands_in=7), FakeStore(
        remembered=None
    )
    switch = switch_with_levers(
        cloud,
        store,
        {PROP_POWER_MODE: {POWER_MODE_AOV}},
        services=(SERVICE_POWER_SUPPLY,),
    )
    await switch.async_turn_off()
    assert store.remembered == 7


# -- persuading a peephole that will not be told ---------------------------- #


def persuadable(cloud, store, threshold=range(0, 101)):
    return switch_with_levers(
        cloud,
        store,
        {
            PROP_POWER_MODE: {POWER_MODE_AOV},
            PROP_POWER_AUTOSAVE: {0, 1},
            PROP_POWER_THRESHOLD: set(threshold),
        },
    )


async def test_the_threshold_is_put_above_the_charge(later):
    """The whole reason the saving setting did nothing on its own.

    `autoSave` says the peephole *may* fall back into saving; the
    threshold is the battery level at which it does. The threshold sat
    below the charge, so the condition it waits for was never met.
    """
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = persuadable(cloud, store)
    await switch.async_turn_off()
    assert cloud.props == [(PROP_POWER_THRESHOLD, BATTERY), (PROP_POWER_AUTOSAVE, 1)]


async def test_the_gentlest_threshold_that_works_is_the_one_chosen(later):
    """It is the owner's setting being moved, not ours: no higher than
    it has to go."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = persuadable(cloud, store, threshold={10, 50, 70, 90, 100})
    await switch.async_turn_off()
    assert cloud.props[0] == (PROP_POWER_THRESHOLD, 70)


async def test_a_device_whose_thresholds_all_sit_below_gets_the_highest(later):
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = persuadable(cloud, store, threshold={10, 20, 30})
    await switch.async_turn_off()
    assert cloud.props[0] == (PROP_POWER_THRESHOLD, 30)


async def test_the_threshold_goes_first_and_then_the_permission(later):
    """Order matters: permission to save while the threshold is still
    below the charge is permission to do nothing."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = persuadable(cloud, store)
    await switch.async_turn_off()
    assert [name for name, _ in cloud.props] == [
        PROP_POWER_THRESHOLD,
        PROP_POWER_AUTOSAVE,
    ]


async def test_what_was_there_first_is_written_down(later):
    """So that turning always-on video back on gives the owner their own
    settings back, instead of leaving ours behind for good."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    cloud.values = {PROP_POWER_THRESHOLD: 20, PROP_POWER_AUTOSAVE: 0}
    switch = persuadable(cloud, store)
    await switch.async_turn_off()
    assert store.levers == {PROP_POWER_THRESHOLD: 20, PROP_POWER_AUTOSAVE: 0}


async def test_turning_it_back_on_puts_the_owners_settings_back_first(later):
    """In that order on purpose: with the threshold still above the
    charge, the device would be entitled to drop straight back out."""
    cloud, store = FakeCloud(mode=SAVING), FakeStore(
        levers={PROP_POWER_THRESHOLD: 20, PROP_POWER_AUTOSAVE: 0}
    )
    switch = persuadable(cloud, store)
    await switch.async_turn_on()
    assert cloud.props == [(PROP_POWER_THRESHOLD, 20), (PROP_POWER_AUTOSAVE, 0)]
    assert cloud.sets == [POWER_MODE_AOV]
    # And nothing is left to put back a second time.
    assert store.levers == {}


async def test_a_peephole_that_declares_neither_is_not_touched(later):
    """Nothing is written on a hunch: without both settings there is no
    condition to make true, and the refusal says so."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = switch_with_levers(cloud, store, {PROP_POWER_MODE: {POWER_MODE_AOV}})
    with pytest.raises(HomeAssistantError):
        await switch.async_turn_off()
    assert cloud.props == []


async def test_a_peephole_with_a_threshold_but_no_permission_is_not_touched(later):
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=None)
    switch = switch_with_levers(
        cloud,
        store,
        {PROP_POWER_MODE: {POWER_MODE_AOV}, PROP_POWER_THRESHOLD: {100}},
    )
    with pytest.raises(HomeAssistantError):
        await switch.async_turn_off()
    assert cloud.props == []


async def test_the_supply_action_is_preferred_over_persuading(later):
    """Asking outright beats arranging for the device to decide."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV, lands_in=SAVING), FakeStore(
        remembered=None
    )
    switch = switch_with_levers(
        cloud,
        store,
        {
            PROP_POWER_MODE: {POWER_MODE_AOV},
            PROP_POWER_AUTOSAVE: {0, 1},
            PROP_POWER_THRESHOLD: {100},
        },
        services=(SERVICE_POWER_SUPPLY,),
    )
    await switch.async_turn_off()
    assert cloud.supplies == [SUPPLY_ON_BATTERY]
    assert cloud.props == []


async def test_putting_the_mode_back_still_wins_where_it_is_offered(later):
    """A device that does take another mode is not sent down the side door:
    the owner's own mode beats one the device would pick."""
    cloud, store = FakeCloud(mode=POWER_MODE_AOV), FakeStore(remembered=SAVING)
    switch = switch_with_levers(
        cloud,
        store,
        {PROP_POWER_MODE: {SAVING, POWER_MODE_AOV}},
        services=(SERVICE_POWER_SUPPLY,),
    )
    await switch.async_turn_off()
    assert cloud.sets == [SAVING]
    assert cloud.supplies == []


async def test_a_sleeping_peephole_is_woken_once_and_then_obeys(later):
    """A peephole sleeps nearly all the time: the first refusal is what we
    expect, not a failure."""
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


# -- what the motion sensor makes of it ------------------------------------ #


def motion_with(mode: int | None, online: bool = True) -> VD1Motion:
    """The motion sensor with no Home Assistant around it either."""
    made = VD1Motion.__new__(VD1Motion)
    made.coordinator = SimpleNamespace(device_id=DEVICE, last_update_success=online)
    made._entry_id = ENTRY
    made.hass = SimpleNamespace(
        data={POWER_MODE_DATA: {ENTRY: mode}} if mode is not None else {}
    )
    return made


def test_motion_is_unavailable_while_the_peephole_is_not_watching():
    """Outside always-on video the device analyses nothing, so nothing can
    ever set this sensor. Left available it would sit at "Clear" for ever --
    which reads as "nobody came" when the truth is that nobody looked, and
    an automation written against it would quietly never fire."""
    assert motion_with(SAVING).available is False


def test_motion_is_available_once_the_peephole_watches():
    assert motion_with(POWER_MODE_AOV).available is True


def test_an_unknown_mode_does_not_hide_the_sensor():
    """Nothing read yet, or a device that will not say. Hiding it on
    ignorance would be the same mistake in the other direction."""
    assert motion_with(None).available is True


def test_a_device_that_is_not_answering_is_unavailable_whatever_its_mode():
    """The reason the base class gives still stands above this one."""
    assert motion_with(POWER_MODE_AOV, online=False).available is False


async def test_the_switch_leaves_the_mode_where_the_sensor_reads_it(later):
    """The two entities never speak; they share one shelf. If the switch
    stopped putting the mode there, the sensor would go back to claiming a
    quiet doorway it never looked at."""
    switch = switch_with(FakeCloud(mode=SAVING), FakeStore())
    await switch._read()
    assert switch.hass.data[POWER_MODE_DATA][ENTRY] == SAVING

    await switch.async_turn_on()
    assert switch.hass.data[POWER_MODE_DATA][ENTRY] == POWER_MODE_AOV


# -- the store ------------------------------------------------------------- #


async def test_the_remembered_mode_survives_a_restart(hass):
    """Without this, restarting Home Assistant while the peephole is
    watching would leave the switch impossible to turn off."""
    store = VD1Store(hass)
    await store.async_load()
    assert store.mode_before_aov(ENTRY) is None
    await store.async_remember_mode(ENTRY, SAVING)

    again = VD1Store(hass)
    await again.async_load()
    assert again.mode_before_aov(ENTRY) == SAVING


async def test_an_old_store_without_the_bucket_simply_has_none(hass):
    """Saves written before this bucket existed have to read back with no
    migration."""
    store = VD1Store(hass)
    await store.async_load()
    await store.async_set(ENTRY, {"clip_seconds": 42})
    await store._store.async_save({"settings": store._settings, "kept": {}})

    again = VD1Store(hass)
    await again.async_load()
    assert again.mode_before_aov(ENTRY) is None
    assert again.settings(ENTRY)["clip_seconds"] == 42
