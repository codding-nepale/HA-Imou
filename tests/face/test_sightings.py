"""What the page is looking at, held only for as long as it looks.

A face the peephole saw is the best sample there is of somebody who
comes to this door -- this lens, this angle, this corridor's light. The
way to let it be kept is to hold the frame it came from while the page
shows it, and to let go the moment nobody is looking.
"""

from __future__ import annotations

import pytest

from custom_components.imou_vd1_local.face import naming, sightings


class _Hass:
    """Only what a hold needs of Home Assistant: somewhere to put things."""

    def __init__(self) -> None:
        self.data: dict = {}


def _clock(start: float = 1000.0):
    """A clock the test moves, so no test waits for a deadline."""
    now = [start]

    def read() -> float:
        return now[0]

    def pass_(seconds: float) -> None:
        now[0] += seconds

    return read, pass_


def test_a_sighting_is_held_under_a_token_and_comes_back_whole():
    hass = _Hass()

    token = sightings.keep(hass, "entry", b"\xff\xd8jpeg", naming.STRANGER_LIVE)
    held = sightings.take(hass, token, "entry")

    assert held is not None
    assert held.image == b"\xff\xd8jpeg"
    assert held.outcome == naming.STRANGER_LIVE


def test_the_token_is_not_a_number_anybody_could_count_to():
    """Guessing one is guessing which face gets a name.

    The command behind it is admin-only, so this is a second lock on a
    door that is already locked. It costs nothing and it means a token
    that leaks into a log is still not a token anybody can derive.
    """
    hass = _Hass()

    tokens = {
        sightings.keep(hass, "entry", b"\xff\xd8", naming.STRANGER_LIVE)
        for _ in range(3)
    }

    assert len(tokens) == 3
    assert all(len(one) >= 16 for one in tokens)


def test_a_sighting_nobody_is_looking_at_any_more_is_refused(monkeypatch):
    read, pass_ = _clock()
    monkeypatch.setattr(sightings, "_now", read)
    hass = _Hass()
    token = sightings.keep(hass, "entry", b"\xff\xd8", naming.STRANGER_LIVE)

    pass_(sightings.HELD_SECONDS - 1)
    assert sightings.take(hass, token, "entry") is not None

    pass_(2)
    assert sightings.take(hass, token, "entry") is None


def test_an_expired_sighting_is_not_merely_hidden_but_dropped(monkeypatch):
    """A picture of somebody's doorstep is not kept against the clock.

    Refusing to hand it back while still holding the bytes would be the
    same memory and none of the honesty.
    """
    read, pass_ = _clock()
    monkeypatch.setattr(sightings, "_now", read)
    hass = _Hass()
    sightings.keep(hass, "entry", b"\xff\xd8", naming.STRANGER_LIVE)

    pass_(sightings.HELD_SECONDS + 1)
    sightings.keep(hass, "entry", b"\xff\xd8other", naming.STRANGER_LIVE)

    assert len(hass.data[sightings.DATA]) == 1


def test_only_so_many_are_held_and_the_oldest_goes_first():
    hass = _Hass()
    tokens = [
        sightings.keep(hass, "entry", bytes([at]), naming.STRANGER_LIVE)
        for at in range(sightings.MOST_HELD + 1)
    ]

    assert sightings.take(hass, tokens[0], "entry") is None
    assert sightings.take(hass, tokens[-1], "entry") is not None


def test_a_token_from_one_door_is_not_a_token_at_another():
    """Two peepholes in one house are two different sets of faces."""
    hass = _Hass()
    token = sightings.keep(hass, "front", b"\xff\xd8", naming.STRANGER_LIVE)

    assert sightings.take(hass, token, "back") is None
    assert sightings.take(hass, token, "front") is not None


@pytest.mark.parametrize("outcome", [naming.KNOWN_SPOOF, naming.STRANGER_SPOOF])
def test_a_face_the_engine_called_a_fake_is_never_enrolled(outcome):
    """The one rule here that is not a convenience.

    A spoof enrolled is a key cut for whoever held the photograph up:
    every later visit by that photograph matches a sample it put there
    itself.
    """
    held = sightings.Held(
        entry_id="entry", image=b"\xff\xd8", outcome=outcome, until=0.0
    )

    assert sightings.refusal(held) == "spoof"


@pytest.mark.parametrize("outcome", [naming.NOBODY, naming.SEVERAL])
def test_a_sighting_with_no_one_face_in_it_is_refused(outcome):
    held = sightings.Held(
        entry_id="entry", image=b"\xff\xd8", outcome=outcome, until=0.0
    )

    assert sightings.refusal(held) == "not_one_face"


@pytest.mark.parametrize(
    "outcome",
    [
        naming.KNOWN_LIVE,
        naming.STRANGER_LIVE,
        naming.KNOWN_UNSURE,
        naming.STRANGER_UNSURE,
    ],
)
def test_undetermined_is_not_an_accusation_and_may_still_be_kept(outcome):
    """Refusing it would make this useless on the recordings it runs on.

    A clip flattens the colour changes a pulse is read from, so a
    recording of a real person comes back undetermined routinely. The
    file upload beside this cannot check liveness **at all** and is
    allowed; refusing a sighting that was merely not proven would be
    stricter than the looser path next to it, for no gain.
    """
    held = sightings.Held(
        entry_id="entry", image=b"\xff\xd8", outcome=outcome, until=0.0
    )

    assert sightings.refusal(held) is None


def test_letting_go_of_a_door_lets_go_of_its_faces_only():
    hass = _Hass()
    front = sightings.keep(hass, "front", b"\xff\xd8", naming.STRANGER_LIVE)
    back = sightings.keep(hass, "back", b"\xff\xd8", naming.STRANGER_LIVE)

    sightings.forget(hass, "front")

    assert sightings.take(hass, front, "front") is None
    assert sightings.take(hass, back, "back") is not None


def test_a_still_too_big_to_hold_is_not_held():
    hass = _Hass()

    with pytest.raises(ValueError, match="too large"):
        sightings.keep(
            hass,
            "entry",
            b"\xff\xd8" + b"0" * sightings.BIGGEST,
            naming.STRANGER_LIVE,
        )
