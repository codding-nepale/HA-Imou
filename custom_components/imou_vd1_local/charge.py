"""Whether anything should be asked of the peephole at all, and what to say.

The owner charges this peephole by lifting it off its mount, and for the
hour or so that takes there is no camera at the door. What Home Assistant
made of that, on 25 December, was three recordings missed on "the camera did
not come up", thirty-three live-view connections held open twenty-eight
seconds each and then answered with a 5XX, and eleven hours in which nothing
but reloading the integration brought the peephole back. Not one line
anywhere said "it is away".

**The rule this file exists to hold: only a positive, measured signal ever
refuses. Silence never does.** A peephole that will not show the doorway
because it is unsure is worse than one that shows a stall -- the stall is at
least honest about not knowing, and a front door that goes blind on a
guess is the one failure here that cannot be walked back. So every path
below starts at "let it through" and needs evidence to say otherwise, and
``test_charge.py`` pins it with the empty case: a gate that has heard
nothing at all answers None.

What the peephole says about its own power
------------------------------------------
Read off the owner's VD1 on 25 December 2026, from the cloud's own
capability report rather than from Imou's catalogue. Of the seven events and
five properties it declares, four bear on this question:

``power.mode.changed``  "用电模式切换" -- the supply mode changed. The moment
                        a charge begins or ends, and therefore the moment
                        anything this side remembers about the mode stopped
                        being true.
``power.battery.full``  the full-battery alarm.
``power.battery.low``   the low-battery alarm.
``power.battery.info``  "电量信息（电池分类）" -- charge information by battery
                        category, read-only. Measured at the webhook the
                        same afternoon, it is the *only* property this
                        peephole reports of its own accord: once a minute,
                        free, no cloud call and no wake-up spent, in rows of
                        ``category``, ``type`` and ``elecPercent``.

Not one of them has been *seen* to say "on charge", so not one of them
blocks. The two battery alarms are the tempting pair -- both arrived while
the device really was charging -- and ``power.battery.full`` is the more
tempting still, since a battery only fills on a charger. It is not acted on
all the same: nothing says the device does not repeat it while it sits at a
hundred percent, and a peephole that went blind every time its battery was
full would be a worse fault than the one this replaces.

What is left, then, is to learn it. ``power.battery.info`` already arrives
every minute and is already thrown away; ``_learn`` below writes down its
shape, once per distinct shape, with nothing in the line that could be a
secret. The next charge therefore produces the one reading nobody has: what
``type`` and ``category`` are worth on a peephole that is off its mount.
Filling ``CHARGE_FIELD`` with that is the whole of turning this on.

And charging is not the same as being off the door -- the owner said so
himself, and he is right. Nothing in the capability report answers the
second question at all: no tamper event, no dismount event, no mount state.
This file does not pretend otherwise.

A word for whoever fills that table in
--------------------------------------
Nothing a push says can refuse anything today, because both tables are
empty: the only thing that shuts this gate is a failure measured on this
side, which nobody outside can forge. The moment ``CHARGE_SAYS`` or
``CHARGE_FIELD`` holds a value, that changes -- a push claiming a charge
becomes a way to blind the front door, for whoever can post one. What
guards the webhook is its unguessable id (see push.py, which says so
plainly and means it), and a caller who has that can already fire motion.
It is still a step up in what a forged push is worth, and it deserves to be
weighed rather than discovered.

What we measure ourselves
-------------------------
The other half needs no cooperation from the device. A run of the local
pipeline that produces no picture at all is a measurement, and two of them
in a row is the peephole, not the moment. That is a positive signal in
exactly the sense above -- it is something that happened, not something
unknown -- and it is what carries the owner's request today: while the
peephole cannot show the door, recordings stop and the live view refuses at
once and in words, and the first run that does produce a picture opens the
gate again with nothing to press.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Any

from .const import GATE_FAILURES, GATE_SHUT_FOR

_LOGGER = logging.getLogger(__name__)

# Imou's v2 wording puts supply and battery alike under this prefix, so it is
# what marks a push as belonging to this file rather than to motion.
POWER_PREFIX = "power."
# The supply mode changed. Declared by this device; see the file docstring.
EVENT_MODE_CHANGED = "power.mode.changed"
# The one property the peephole reports unasked, once a minute while awake.
PROP_BATTERY_INFO = "power.battery.info"

# What a power message has been *seen* to mean: the name, and whether it says
# the peephole is on a charger. Empty on purpose, and the emptiness is a
# measurement rather than an oversight -- see the file docstring for what
# arrived and why none of it is acted on. A name invented from the shape of
# the others would, on the day it happened to be wrong, blind the front door.
CHARGE_SAYS: dict[str, bool] = {}

# And the same for the battery rows: which field of a row says whether it is
# charging, and what each of its values means. None until somebody has seen a
# row from a peephole that really is on charge -- the library this
# integration builds on keeps ``elecPercent`` and throws ``category`` and
# ``type`` away, so nobody has. Setting this is the whole of turning the
# charge half on; ``_learn`` below is what produces the reading to set it
# from.
CHARGE_FIELD: tuple[str, dict[Any, bool]] | None = None

# How deep and how wide a shape is written out. A battery report is three
# fields in a handful of rows; anything far past that is a device saying
# something this was not written for, and a log line is not the place to
# find that out at full length.
MAX_DEPTH = 3
MAX_ITEMS = 6
# Whole numbers inside this are written down as themselves. Nothing that
# needs keeping out of a log -- a play token, a URL, a password, a device id
# -- can be one, and the difference between ``type: 0`` and ``type: 1`` is
# the entire question this is here to settle.
PLAIN_NUMBERS = 1000
# What a name coming off the wire may be made of, and how much of it is
# kept. Everything Imou names is lower-case words joined by dots.
NAME_LETTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)
MAX_NAME = 48
# How many distinct shapes are remembered before the slate is wiped. A
# peephole has a handful; a device that invents a new one every minute would
# otherwise grow this without bound for as long as Home Assistant runs.
# Wiping rather than stopping, so that a long-lived instance still learns
# something new -- which does mean a push that is different every time can
# go on producing a line each. That is the same bargain the unhandled-push
# warning in push.py already makes, against the same unguessable address,
# and this one at least says nothing for a shape already seen.
MAX_SHAPES = 32


class Refused(Exception):
    """The peephole was not asked, and this is what to tell whoever asked.

    Carries a sentence meant for a person, because the only thing that ever
    reached the owner before was a spinner that died at twenty-eight seconds
    and a 5XX in a worker's log.
    """

    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


def plainly(name: Any) -> str:
    """A name from the cloud, cut down to what may safely go in a log line.

    Property names and keys arrive from outside, and a log is read by people
    and by machines that split it on newlines. Anything outside the alphabet
    a property name is made of becomes a question mark, and a name longer
    than any real one keeps only its beginning: a forged push cannot then
    write a line of its own into the log, nor pad one out of the window.
    """
    text = str(name)[:MAX_NAME]
    return "".join(letter if letter in NAME_LETTERS else "?" for letter in text)


def describe(value: Any, depth: int = 0) -> str:
    """What a value is shaped like, with nothing in it that could be a secret.

    Keys always, and a value only where it cannot be one: a bool, or a whole
    number small enough that no token, address or password could be it.
    Everything else is named by its kind. This is written to be pasted into a
    bug thread by somebody who has just charged their peephole.
    """
    if depth >= MAX_DEPTH:
        return "..."
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and -PLAIN_NUMBERS < value < PLAIN_NUMBERS:
        return str(value)
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, Mapping):
        # Sorted by the name as written, and the name is written out rather
        # than used to look the value up again: a key need not be a string,
        # and a report keyed on numbers would otherwise raise in the middle
        # of a push.
        pairs = sorted(value.items(), key=lambda pair: str(pair[0]))
        inside = ", ".join(
            f"{plainly(name)}={describe(held, depth + 1)}"
            for name, held in pairs[:MAX_ITEMS]
        )
        more = ", ..." if len(value) > MAX_ITEMS else ""
        return f"{{{inside}{more}}}"
    if isinstance(value, (list, tuple)):
        inside = ", ".join(describe(item, depth + 1) for item in value[:MAX_ITEMS])
        more = ", ..." if len(value) > MAX_ITEMS else ""
        return f"[{inside}{more}]"
    return type(value).__name__


def charging_from(info: Any) -> bool | None:
    """Whether battery rows say the peephole is on a charger, if they say.

    None whenever the rows do not answer -- which is every row there is until
    ``CHARGE_FIELD`` is filled from a real charging peephole, and still None
    afterwards for a row that lacks the field or carries a value nobody has
    seen. A row that says it is charging wins over rows that say nothing: a
    device with two batteries charges one at a time.
    """
    if CHARGE_FIELD is None or not isinstance(info, (list, tuple)):
        return None
    field, meanings = CHARGE_FIELD
    answer: bool | None = None
    for row in info:
        if not isinstance(row, Mapping) or field not in row:
            continue
        value = row[field]
        if isinstance(value, bool):
            # True equals 1 in Python and a table keyed on 1 answers to it,
            # so a device that started sending a flag where a number used to
            # be would be read as the number somebody recorded -- and would
            # shut the door on a value nobody has ever seen. The library this
            # builds on turns bools away in the same place, for the same
            # reason.
            continue
        said = meanings.get(value)
        if said:
            return True
        if said is not None:
            answer = False
    return answer


class Gate:
    """Whether anything should be asked of this peephole right now.

    One per config entry. Everything it knows arrives from somewhere else --
    the push webhook tells it what the device said, the local pipeline tells
    it what actually came out -- and the only question it answers is
    ``excuse()``: a sentence when there is a reason not to ask, and None,
    always None, when there is merely no reason to think there is one.
    """

    def __init__(self, clock=time.monotonic) -> None:
        # Injected so the tests can sweep the clock rather than sleep on it.
        self._clock = clock
        self._charging: bool | None = None
        self._failures = 0
        self._shut_until = 0.0
        self._why = ""
        self._shapes: set[str] = set()

    # -- what the device says ------------------------------------------- #

    @property
    def charging(self) -> bool | None:
        """True, False, or None for "nobody has said". None never blocks."""
        return self._charging

    def heard(self, msg_type: str, payload: Mapping[str, Any]) -> bool:
        """Take in one push. True when it belonged to the power domain.

        The caller uses the answer to stop treating a power message as an
        unhandled one: both battery alarms were logged as unhandled every
        time they arrived, which is how the only word we ever got about a
        charge went into the log and no further.
        """
        if not msg_type.startswith(POWER_PREFIX):
            return False
        said = CHARGE_SAYS.get(msg_type)
        if said is not None:
            self._charging = said
        elif msg_type == EVENT_MODE_CHANGED:
            # The supply moved. Whatever was believed about it is now about
            # the supply before this message, so it is dropped rather than
            # carried: not knowing never blocks, believing wrongly does.
            self._charging = None
        self._learn(msg_type, payload.get("outputData"))
        return True

    def reported(self, properties: Mapping[str, Any]) -> None:
        """Take in a property report -- the free, once-a-minute one."""
        if PROP_BATTERY_INFO not in properties:
            return
        info = properties[PROP_BATTERY_INFO]
        said = charging_from(info)
        if said is not None:
            self._charging = said
        self._learn(PROP_BATTERY_INFO, info)

    def _learn(self, name: str, value: Any) -> None:
        """Write down, once, the shape of something about power.

        Said out loud rather than at debug, and once per distinct shape
        rather than once per message: the battery report arrives every minute
        and a line a minute buries everything worth reading, while a shape
        that has never been seen before is exactly the thing somebody wants
        to find in the log after charging their peephole.
        """
        shape = describe(value)
        seen = f"{plainly(name)} {shape}"
        if seen in self._shapes:
            return
        if len(self._shapes) >= MAX_SHAPES:
            self._shapes.clear()
        self._shapes.add(seen)
        _LOGGER.warning(
            "VD1: the peephole said %s = %s. Shapes are noted once each; a "
            "new one while it is on charge is the reading this integration "
            "needs in order to tell charging from not",
            plainly(name),
            shape,
        )

    # -- what we measured ourselves ------------------------------------- #

    def start_failed(self, phase: str) -> None:
        """A run of the pipeline came to nothing. Say where it died."""
        self._failures += 1
        if self._failures < GATE_FAILURES:
            return
        already = self._shut_until > self._clock()
        self._shut_until = self._clock() + GATE_SHUT_FOR
        self._why = (
            f"the peephole answered but sent no pictures, {self._failures} "
            f"runs in a row (the last stalled while {phase})."
        )
        if not already:
            # Once per shutting, not once per refusal: thirty-three refusals
            # a minute is what this exists to put an end to.
            _LOGGER.warning(
                "VD1: %s Nothing will be asked of it for %.0f s",
                self._why,
                GATE_SHUT_FOR,
            )

    def pictures_arrived(self) -> None:
        """A run produced a picture. Whatever was wrong is not wrong now."""
        if self._failures or self._shut_until:
            _LOGGER.debug("VD1: pictures again, the peephole is asked of as usual")
        self._failures = 0
        self._shut_until = 0.0
        self._why = ""

    # -- the answer ------------------------------------------------------ #

    def excuse(self) -> str | None:
        """Why not to ask anything of the peephole, or None to go ahead.

        None is the answer to every question this gate cannot answer, and
        that is the point of it. Nothing here may return a sentence out of
        ignorance: both branches below need something that was measured.
        """
        if self._charging:
            return (
                "the peephole is on its charger, so there is no camera at "
                "the door until it is back on its mount."
            )
        left = self._shut_until - self._clock()
        if left > 0:
            return f"{self._why} It is left alone for another {left:.0f} s."
        return None

    def check(self) -> None:
        """Raise ``Refused`` if there is a reason not to ask. Else nothing."""
        why = self.excuse()
        if why is not None:
            raise Refused(why)
