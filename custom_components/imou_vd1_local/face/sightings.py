"""A face the peephole saw, held while the page is looking at it.

**Why a sighting is a better sample than a file.** A photograph from a
phone is a different lens, a different height and a different light from
the one this door has, and the faces page already warns that a file
cannot be checked for being a living person at all. A frame the peephole
took is the very thing the recogniser will be compared against every
day -- and it *can* be checked.

**Why it is held here rather than sent to the page and back.** The page
is shown a drawn picture, small and marked up. What gets enrolled is the
undrawn frame at full size, which is nobody's business but this
process's: sending it out so it can be sent back would put a picture of
somebody's doorstep through a browser for no reason, and would let
whatever came back be enrolled as whatever the page said it was.

So the frame stays here under a token, for as long as somebody is
plausibly still looking at the answer it belongs to, and no longer.
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from typing import Any

from . import naming

#: Where the hold lives on ``hass.data``.
DATA = "imou_vd1_local_face_sightings"

#: How long a sighting is held. Long enough to read an answer, think, and
#: pick a name out of a list; short enough that a picture of a doorstep
#: is not sitting in memory an hour after anybody cared about it.
HELD_SECONDS = 300.0

#: How many are held at once, across every door. Each is one full-size
#: still, so this and ``BIGGEST`` together are the whole bound on what
#: this costs: four stills, never more.
MOST_HELD = 4

#: The most one held still may weigh. A 2880-wide JPEG of a corridor
#: comes to a few hundred kilobytes; this is several times that, and it
#: is here so that a frame which is somehow enormous is refused at the
#: door rather than held for five minutes.
BIGGEST = 8 << 20

#: The outcomes that may be enrolled. Set out as what is allowed rather
#: than what is refused: an outcome added later arrives refused, which is
#: the way round that cannot cut somebody a key by inattention.
MAY_ENROL = frozenset(
    {
        naming.KNOWN_LIVE,
        naming.STRANGER_LIVE,
        naming.KNOWN_UNSURE,
        naming.STRANGER_UNSURE,
    }
)

#: Positively accused of being a photograph held up to the lens.
ACCUSED = frozenset({naming.KNOWN_SPOOF, naming.STRANGER_SPOOF})


def _now() -> float:
    """The monotonic clock. Named so a test can move it."""
    return time.monotonic()


@dataclass(frozen=True)
class Held:
    """One frame, what the engine made of it, and when it stops counting."""

    entry_id: str
    image: bytes
    outcome: str
    until: float


def keep(hass: Any, entry_id: str, image: bytes, outcome: str) -> str:
    """Hold ``image`` for ``entry_id`` and give back the token for it.

    The token is unguessable rather than a counter. The command that
    spends it is admin-only already, so this is a second lock on a locked
    door -- but it costs one call and it means a token that reaches a log
    is still not a token anybody can derive the next of.
    """
    if not isinstance(image, (bytes, bytearray)):
        raise ValueError("a sighting is held as bytes")
    if len(image) > BIGGEST:
        raise ValueError("the frame is too large to hold")
    holding: dict[str, Held] = hass.data.setdefault(DATA, {})
    now = _now()
    # Dropped, not merely hidden: holding the bytes of an expired
    # sighting while refusing to hand them back would be the same memory
    # and none of the honesty.
    for token in [one for one, held in holding.items() if held.until <= now]:
        del holding[token]
    while len(holding) >= MOST_HELD:
        # Insertion order is age order; the oldest goes first.
        del holding[next(iter(holding))]
    token = secrets.token_urlsafe(24)
    holding[token] = Held(
        entry_id=entry_id,
        image=bytes(image),
        outcome=str(outcome),
        until=now + HELD_SECONDS,
    )
    return token


def take(hass: Any, token: Any, entry_id: str) -> Held | None:
    """The sighting ``token`` stands for at ``entry_id``, or nothing.

    Nothing when it was never held, when nobody is looking at it any
    more, and when it belongs to another door: two peepholes in one house
    are two different sets of faces, and a token from one is not a token
    at the other.
    """
    holding: dict[str, Held] = hass.data.get(DATA) or {}
    if not isinstance(token, str):
        return None
    held = holding.get(token)
    if held is None:
        return None
    if held.until <= _now():
        del holding[token]
        return None
    if held.entry_id != entry_id:
        return None
    return held


def refusal(held: Held) -> str | None:
    """Why ``held`` may not be enrolled, or ``None`` when it may.

    **A face the engine called a fake is never enrolled.** That is the
    one rule here which is not a convenience: a spoof enrolled is a key
    cut for whoever held the photograph up, because every later visit by
    that same photograph then matches a sample it put there itself.

    **Undetermined is not an accusation.** A recording flattens the
    colour changes a pulse is read from, so a clip of a real person comes
    back undetermined routinely, and so does any night at this door. The
    file upload beside this cannot check liveness at all and is allowed;
    refusing a sighting that was merely not proven would be stricter than
    the looser path next to it, for nothing.
    """
    if held.outcome in ACCUSED:
        return "spoof"
    if held.outcome in MAY_ENROL:
        return None
    # Nobody there, or more than one: either way there is no single face
    # this answer was about, and a name put to the wrong one of two is
    # worse than no name.
    return "not_one_face"


def forget(hass: Any, entry_id: str | None = None) -> None:
    """Let go of what was held: for one door, or for all of them."""
    holding: dict[str, Held] = hass.data.get(DATA) or {}
    for token in [
        one
        for one, held in holding.items()
        if entry_id is None or held.entry_id == entry_id
    ]:
        del holding[token]
