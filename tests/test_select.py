"""The multi-choice settings, and where their chosen value really lives.

Wide dynamic range sat at "unknown" for as long as the entity existed, on a
peephole that was awake and answering. Nothing errored: the value was read
from a key the library never writes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from custom_components.imou_vd1_local.select import VD1Select


def _runtime(selects: dict) -> SimpleNamespace:
    device = SimpleNamespace(device_id="DEV1", selects=selects)
    coordinator = SimpleNamespace(device_id="DEV1", data=device)
    return SimpleNamespace(coordinator=coordinator, cloud=None)


def _select(entry: dict, key: str = "wide_dynamic") -> VD1Select:
    return VD1Select(_runtime({key: entry}), key)


def test_the_chosen_option_is_read_from_where_the_library_writes_it():
    """``pyimouapi`` records a select's value under ``current_option``.

    It writes it there and nowhere else -- twice in its own code, once for a
    device answering with a raw value and once for one answering with a
    name. Reading ``state`` instead finds nothing, for ever, and Home
    Assistant shows "unknown" without a word in the log.
    """
    chosen = _select({"options": ["off", "on"], "current_option": "on"})
    assert chosen.current_option == "on"


@pytest.mark.parametrize("value", ["off", "on"])
def test_both_ways_round_are_reported(value):
    """Pinned from both sides: a reader that always answered "on" would
    pass a test that only ever asked about "on"."""
    chosen = _select({"options": ["off", "on"], "current_option": value})
    assert chosen.current_option == value


def test_a_select_that_has_not_answered_yet_says_so():
    """Before the first read there is no value, and a guess would be worse
    than the gap: this entity is a setting on a device that sleeps."""
    assert _select({"options": ["off", "on"]}).current_option is None


def test_the_older_shape_is_still_read():
    """Some paths through the library carry the value under ``state``.

    Reading only the new key would trade one silent gap for another, so both
    are looked at and the one the library writes today is preferred.
    """
    assert _select({"options": ["off", "on"], "state": "on"}).current_option == "on"


def test_what_the_library_writes_wins_over_what_it_leaves_behind():
    """A stale ``state`` from an earlier shape must not outrank the value
    the library is writing now, or the entity would answer with history."""
    entry = {"options": ["off", "on"], "state": "off", "current_option": "on"}
    assert _select(entry).current_option == "on"


def test_a_value_that_is_not_a_word_is_still_shown():
    """Some devices answer with a number. Home Assistant's select takes
    strings, so it is said as one rather than dropped."""
    assert _select({"options": ["0", "1"], "current_option": 1}).current_option == "1"


def test_the_options_are_the_ones_the_device_offers():
    chosen = _select({"options": ["off", "on"], "current_option": "on"})
    assert chosen.options == ["off", "on"]
