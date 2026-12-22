"""What an hour awake costs this battery, read off what was actually seen.

Nobody measured this peephole's consumption, and a figure nobody measured has
no business on the very screen that warns about the danger. So the integration
watches the battery fall over the periods it holds the device awake itself,
and reports what those falls add up to -- or reports that it cannot tell yet.

Every reading carries the awake seconds counted up to it, so each interval
knows how much of itself was awake. Nothing is spread, shared out or assumed:
an interval that was mostly asleep is not read as evidence about being awake,
it is dropped. Saying nothing is cheap here; saying the wrong thing is not.

Pure on purpose: no hass, no clock, no I/O. Everything arrives as arguments,
so the rules above can be read, and argued with, in one place. The words
around the figure belong to the page: this side of the wire does not know
which language the browser speaks.
"""

from __future__ import annotations

from datetime import datetime
from math import isfinite

# Five, because the gentlest and the steepest are set aside before the ends
# are read (see the end of ``battery_cost``), and three falls still have to
# be left to read them from.
MIN_OBSERVATIONS = 5
SECONDS_PER_HOUR = 3600.0
# An interval has to carry at least this much awake time to be read as a
# measurement of being awake. The cloud is polled every thirty minutes, so a
# shorter interval can hardly hold two independent readings -- and a percent
# derived from voltage sags under load and recovers on sleep, while readings
# are taken as a hold opens and as it closes. Over a few minutes the sag is
# all one would measure: the fall would be kept and the recovery thrown away
# as a charge, which is how a device that costs two percent an hour comes out
# at ninety.
MIN_AWAKE_SECONDS = 1800.0
# And at least this much of the interval has to have been awake. Without it,
# two minutes awake inside ten hours of sleep still charges the whole night's
# fall to those two minutes -- which is how the old figure managed to grow by
# a hundredfold as continuous recording was switched *off*.
MIN_AWAKE_SHARE = 0.8
# A device that emptied a full battery in under an hour awake would never have
# shipped. Such a figure is a misread percent, not a measurement, and it is
# dropped rather than clamped: a clamp would print an invented number.
MAX_RATE = 100.0
# Below one percent an hour a single decimal rounds the measurement away --
# to nought, which reads as free -- so figures under it are shown finer.
FINE_BELOW = 1.0
# How many of the most recent observations the range is drawn from. A range
# over everything ever seen can only widen, and would end up describing a
# device under settings that were changed months ago; a dozen is enough that
# one odd reading is not the whole answer, and at half an hour of awake time
# apiece it is already several hours of evidence.
RECENT_OBSERVATIONS = 12


def battery_cost(
    samples: list[tuple[datetime, int, float]],
) -> tuple[float, float] | None:
    """How much battery an hour awake costs, as ``(low, high)`` percent.

    Each sample is ``(when, percent, awake seconds counted so far)``, oldest
    first, so the awake time inside an interval is the difference between its
    two ends. ``None`` means there is not enough to say -- the caller then has
    to say so, not print a zero.
    """
    rates: list[float] = []
    for (began, before, awake_before), (ended, after, awake_after) in zip(
        samples, samples[1:]
    ):
        elapsed = (ended - began).total_seconds()
        awake = awake_after - awake_before
        drop = before - after
        # A battery that rose was on a charger: that interval measures the
        # charger, not the device, so it is left out rather than read as a
        # negative drain -- and left out rather than averaged in as a nil
        # hour, which would be a claim nothing supports. A reading that did
        # not move is left out for its own reason: the sensor only moves one
        # percent at a time, so "unchanged" means "less than it can show",
        # which is not "nothing", and counting it as nought would pin the low
        # end of every range to zero.
        if drop <= 0:
            continue
        # A quantity that is not a number fails every comparison below, so it
        # would sail through the gates rather than be stopped by them.
        if not (isfinite(elapsed) and isfinite(awake)):
            continue
        if elapsed <= 0 or awake < MIN_AWAKE_SECONDS:
            continue
        if awake / elapsed < MIN_AWAKE_SHARE:
            continue
        rate = drop / (awake / SECONDS_PER_HOUR)
        if rate > MAX_RATE:
            continue
        rates.append(rate)

    recent = sorted(rates[-RECENT_OBSERVATIONS:])
    if len(recent) < MIN_OBSERVATIONS:
        return None
    # The gentlest and the steepest are set aside before the ends are read.
    # A gauge that lags under a constant load and then steps several percent
    # at once -- ordinary behaviour, not an exotic input -- leaves one
    # interval far too slow and one far too fast, and either of them alone
    # would otherwise become an end of the printed range. The slow one is the
    # reassuring end, and reassuring-and-wrong is the one direction this
    # screen may not fail in.
    middle = recent[1:-1]
    # What is left is not a confidence interval, and not the spread of the
    # device either: with a whole-percent gauge read every half hour, most of
    # the width is the gauge's own steps, so a device that truly costs 3 %
    # an hour prints about 2 to 4. What the range is good for is that the
    # truth falls inside it to within the gauge's own step -- setting the
    # ends aside buys that at the price of a hair's clipping. That is all
    # the page claims, and all it may.
    return _shown(middle[0]), _shown(middle[-1])


def _shown(rate: float) -> float:
    """As many decimals as the figure needs, and no sentinel in sight.

    A twentieth of a percent an hour is a real measurement -- a device left
    ready overnight may well cost that little -- and rounding it down to 0.0
    would read as free, while rounding it up to a tenth would print more than
    twice what was seen. Neither is this function's to do: it says the figure
    it has, and the page says the words around it.
    """
    return round(rate, 2) if rate < FINE_BELOW else round(rate, 1)
