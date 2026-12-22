"""Ce qu'une heure éveillée coûte à la batterie : une fourchette, ou rien.

Cet écran est justement celui qui met en garde contre un danger : il n'a pas
le droit de mentir. Tant que les relevés ne suffisent pas à le dire, la
fonction ne donne aucun chiffre — un intervalle passé à dormir n'est jamais
une mesure de ce que coûte l'éveil, et un soubresaut de la jauge n'est jamais
un bout de la fourchette.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from homeassistant.util import dt as dt_util

from custom_components.imou_vd1_local.estimate import (
    MAX_RATE,
    MIN_AWAKE_SECONDS,
    MIN_AWAKE_SHARE,
    MIN_OBSERVATIONS,
    RECENT_OBSERVATIONS,
    battery_cost,
)

START = datetime(2026, 12, 20, 8, 0, tzinfo=dt_util.UTC)
HOUR = 3600.0
HALF = MIN_AWAKE_SECONDS  # la demi-heure éveillée minimale d'un intervalle
# Un intervalle ordinaire : un pour cent perdu sur une demi-heure d'éveil
# continu, soit 2 %/h.
PLAIN = (1, HALF, HALF)


def readings(*steps: tuple[float, int, float]) -> list[tuple[datetime, int, float]]:
    """(secondes écoulées, pourcentage restant, secondes éveillées cumulées)."""
    return [(START + timedelta(seconds=s), level, awake) for s, level, awake in steps]


def run(
    *intervals: tuple[int, float, float], start: int = 100
) -> list[tuple[datetime, int, float]]:
    """Des relevés construits d'intervalles (chute, éveil, temps écoulé)."""
    steps: list[tuple[float, int, float]] = [(0.0, start, 0.0)]
    when = awake = 0.0
    level = start
    for drop, awake_inside, elapsed in intervals:
        when, awake, level = when + elapsed, awake + awake_inside, level - drop
        steps.append((when, level, awake))
    return readings(*steps)


STEADY = run(*[PLAIN] * MIN_OBSERVATIONS)


def test_cost_is_none_below_five_observations():
    # Under five there is nothing left to read once the gentlest and the
    # steepest have been set aside, and a figure drawn from what remains
    # would still be shown as though it had been measured.
    assert MIN_OBSERVATIONS == 5
    assert battery_cost(run(*[PLAIN] * 4)) is None
    assert battery_cost(run(*[PLAIN] * 5)) == (2.0, 2.0)


def test_cost_is_a_range_from_the_observed_drops():
    # One percent per awake hour, half-hour, two hours, forty minutes, and
    # two percent per half-hour: the gentlest and the steepest are set aside.
    got = battery_cost(
        run(
            (1, HOUR, HOUR),
            (1, HALF, HALF),
            (1, 2 * HOUR, 2 * HOUR),
            (1, 2400, 2400),
            (2, HALF, HALF),
        )
    )
    assert got == (1.0, 2.0)


def test_cost_is_none_without_a_single_usable_reading():
    # The "this peephole has no battery" case belongs to the page, which gets
    # has_battery from the entries command. Here there is simply nothing to
    # compare, and the only honest answer is to say nothing.
    assert battery_cost([]) is None
    assert battery_cost(readings((0, 80, 0))) is None
    assert battery_cost(readings(*[(0, 80 - i, 0) for i in range(8)])) is None


def test_awake_seconds_that_are_not_a_number_are_not_a_measurement():
    # nan fails every comparison, so a gate written as a test on it lets it
    # through rather than stopping it.
    nan = float("nan")
    steps = [(0.0, 100, 0.0)] + [(i * HALF, 100 - i, nan) for i in range(1, 8)]
    assert battery_cost(readings(*steps)) is None


def test_a_battery_that_rose_is_not_a_drain():
    # Two charges, not one: setting the ends aside swallows a lone oddity,
    # so a single charge here would leave the test saying nothing at all.
    got = battery_cost(
        run(*[PLAIN] * 3, (-6, HALF, HALF), *[PLAIN] * 2, (-6, HALF, HALF), *[PLAIN] * 2)
    )
    # Read as a fall of its own size the high end would be 12; read as a
    # negative drain the low end would be -12, and the page would print a
    # negative percentage. Averaged in as a nil hour it would be 0.0. A
    # charge measures the charger, and is simply not an observation.
    assert got == (2.0, 2.0)


def test_a_reading_that_did_not_move_is_not_a_nil_cost():
    # The sensor moves one percent at a time: "unchanged" means "less than it
    # can show", which would drag every low end to zero if it were counted.
    got = battery_cost(run(*[(0, HALF, HALF), PLAIN] * 5))
    assert got == (2.0, 2.0)


# -- un intervalle endormi n'est pas une mesure de l'éveil ---------------------


def test_a_fall_across_a_long_sleep_is_not_charged_to_the_awake_minutes():
    # Half an hour awake inside each three-hour stretch. The fall is mostly
    # the night's; charging it to the half-hour would say 6 %/h for a device
    # that may well cost one. Awake only one sixth of the time: not a
    # measurement of being awake, so there is no figure.
    assert battery_cost(run(*[(1, HALF, 3 * HOUR)] * 6)) is None


def test_the_duty_cycle_cannot_move_the_figure():
    # The same device, the same fall per awake half-hour, recorded once
    # back-to-back and once with idle time between the holds. A figure that
    # measured the duty cycle would differ; this one may not.
    sparse = 2250  # half an hour awake out of each: the most sleep allowed
    assert HALF / sparse == MIN_AWAKE_SHARE
    assert battery_cost(run(*[(1, HALF, sparse)] * 5)) == battery_cost(STEADY)


def test_a_sleep_after_an_awake_hour_cannot_undercut_what_was_observed():
    # Five percent an hour was observed five times over. Then thirty hours
    # asleep lose three percent more: read as awake drain that is 0.1 %/h,
    # and the page would print it as the reassuring end of the range. Two
    # such nights, so that setting one end aside is not what hides them.
    got = battery_cost(run(*[(5, HOUR, HOUR)] * 5, *[(3, 0, 30 * HOUR)] * 2))
    assert got == (5.0, 5.0)


def test_a_hold_too_short_to_tell_a_sag_from_a_fall_is_not_counted():
    # Two minutes of load each time: the percent sags under the camera and
    # recovers once it sleeps, so the fall is kept and the recovery thrown
    # away as a charge. Three of those used to read as a confident 30 %/h.
    assert battery_cost(run(*[(1, 120, 120), (-1, 0, HOUR)] * 5)) is None


def test_the_coverage_floor_is_where_it_says_it_is():
    assert HALF / 2250 == MIN_AWAKE_SHARE  # exactly at the floor: a measurement
    assert battery_cost(run(*[(1, HALF, 2250)] * 5)) == (2.0, 2.0)
    assert HALF / 2300 < MIN_AWAKE_SHARE  # just under it: not one
    assert battery_cost(run(*[(1, HALF, 2300)] * 5)) is None


def test_observations_are_counted_after_the_gates_not_before():
    # Nine readings, but only four intervals were awake: a rule that counted
    # readings instead of observations would answer from four falls.
    assert battery_cost(run(*[PLAIN] * 4, *[(1, 0, HALF)] * 4)) is None


# -- un soubresaut de la jauge n'est pas un bout de la fourchette --------------


def test_a_gauge_that_steps_many_points_at_once_does_not_own_the_high_end():
    # Twenty points in one fully awake half-hour: 38 %/h, which is the gauge
    # catching up with itself, not the camera drinking the battery.
    assert battery_cost(run(*[PLAIN] * 5, (19, HALF, HALF))) == (2.0, 2.0)


def test_a_gauge_that_lagged_and_then_caught_up_owns_neither_end():
    # Stuck for hours (one slow interval), then nine points at once (one fast
    # one). The slow end is the dangerous one: 0.3 %/h would be printed as
    # the reassuring side for a device costing two.
    got = battery_cost(run(*[PLAIN] * 5, (1, 12000, 12000), (9, HALF, HALF)))
    assert got == (2.0, 2.0)


def test_one_poll_reporting_nothing_left_does_not_own_the_range():
    # Zero is a legal percent and exactly what a failing gauge reports, so no
    # bound on the reading can refuse it; the next poll undoes it, and that
    # recovery is discarded as a charge. Only setting the ends aside helps.
    got = battery_cost(run(*[PLAIN] * 5, (73, HOUR, HOUR), (-73, 0, HOUR), start=78))
    assert got == (2.0, 2.0)


def test_a_rate_no_battery_could_sustain_is_dropped_not_shown():
    # Two of them, so that setting one end aside cannot be what hides them.
    got = battery_cost(run(*[PLAIN] * 5, *[(90, HALF, HALF), (-90, 0, HOUR)] * 2))
    assert got == (2.0, 2.0)
    assert MAX_RATE == 100.0


def test_the_range_is_drawn_from_the_recent_observations():
    # Two steep falls long ago, then gentle ones. A range over all of history
    # could only ever widen, and would still be describing settings that were
    # changed since. The counts below are written out rather than taken from
    # the constant: a test that scales with the window cannot see it move.
    def steep_then(gentle: int):
        return battery_cost(run(*[(5, HALF, HALF)] * 2, *[PLAIN] * gentle))

    assert RECENT_OBSERVATIONS == 12
    assert steep_then(12) == (2.0, 2.0)  # both steep ones have fallen out
    assert steep_then(10) == (2.0, 10.0)  # one is still inside the window


# -- ce qui est montré ---------------------------------------------------------


def test_a_fall_too_small_for_one_decimal_is_shown_finer_not_rounded_away():
    # One percent over twenty-five awake hours is 0.04 %/h. Nought would read
    # as free; a tenth would be two and a half times what was measured.
    day = 25 * HOUR
    assert battery_cost(run(*[(1, day, day)] * 5)) == (0.04, 0.04)


def test_the_figures_are_rounded_for_a_human():
    # 3600/2300 is 1.5652…, 3600/1900 is 1.8947…: neither is something to
    # read off a screen. Below one an hour, a single decimal would say 0.5
    # for everything between 0.45 and 0.55, so those are shown finer.
    coarse = battery_cost(
        run((1, 2500, 2500), (1, 2300, 2300), (1, 2000, 2000), (1, 1900, 1900), PLAIN)
    )
    assert coarse == (1.6, 1.9)
    fine = battery_cost(
        run(
            (1, 12000, 12000),
            (1, 7000, 7000),
            (1, 6000, 6000),
            (1, 5000, 5000),
            (1, 4000, 4000),
        )
    )
    assert fine == (0.51, 0.72)


def test_a_steady_fall_is_said_as_one_figure_twice():
    # No made-up margin around it: two equal ends are the plain truth.
    assert battery_cost(STEADY) == (2.0, 2.0)
