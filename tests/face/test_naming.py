"""Which of the enrolled people a face is, and the gap between two bars.

No model and no store: vectors in, a name or nobody out. What is pinned
here is mostly what it refuses to claim.
"""

from __future__ import annotations

import numpy as np
import pytest

from custom_components.imou_vd1_local.face import naming
from custom_components.imou_vd1_local.face.naming import Named, closest

CERTAIN, DOUBT = 0.75, 0.55


def facing(angle: float) -> np.ndarray:
    """A unit vector, so that two of them have a cosine between them."""
    return np.array([np.cos(angle), np.sin(angle), 0.0], dtype=np.float32)


HERE = facing(0.0)


def like(score: float) -> np.ndarray:
    """A vector whose cosine with ``HERE`` is ``score``."""
    return facing(float(np.arccos(score)))


def test_the_closest_enrolled_person_wins():
    named, best = closest(
        HERE, {"maman": [like(0.60)], "papa": [like(0.88)]}, CERTAIN, DOUBT
    )

    assert named == Named(
        person_id="papa", similarity=pytest.approx(0.88), certain=True
    )
    assert best == pytest.approx(0.88)


def test_several_reads_of_one_face_are_answered_in_the_middle():
    """The same question, asked of every read, middle answer kept.

    Not the best of them: the best of several draws climbs with every
    extra draw, which is a slow way to let a stranger in. The median
    sits where one draw sits, with less scatter -- it stops one unlucky
    frame deciding, and cannot reach where a single read could not.
    """
    reads = [like(0.60), like(0.62), like(0.58), like(0.95), like(0.20)]

    named, best = naming.closest_of(reads, {"maman": [HERE]}, CERTAIN, DOUBT)

    assert best == pytest.approx(0.60, abs=1e-5), "the best read decided alone"
    assert named == Named(
        person_id="maman", similarity=pytest.approx(0.60, abs=1e-5), certain=False
    )


def test_a_face_in_the_box_that_is_not_the_person_named_names_nobody():
    """Four reads of somebody known and a box around somebody else.

    Everything a run publishes about where the face was -- the box, the
    landmarks, the instant, the picture offered to be enrolled from --
    describes the first read's frame. A name reached over its head would
    put one person's name on another's picture.
    """
    reads = [like(0.20), like(0.90), like(0.88), like(0.91)]

    named, best = naming.closest_of(reads, {"maman": [HERE]}, CERTAIN, DOUBT)

    assert named is None, "a name was put to the face in the box over its head"
    assert best == pytest.approx(0.89, abs=1e-5)


def test_a_first_read_that_is_merely_unlucky_still_names():
    """The whole reason to read a run several times is that one read is
    noisy. The face in the box is held to ``doubt``, not to being good.
    """
    reads = [like(DOUBT + 0.01), like(0.90), like(0.88), like(0.91)]

    named, _best = naming.closest_of(reads, {"maman": [HERE]}, CERTAIN, DOUBT)

    assert named is not None and named.certain


def test_a_read_nothing_judged_never_carries_a_name_to_certainty():
    """The attack: somebody who resembles a resident a little, holding
    that resident's photograph up while the exposure is still settling.

    The judged reads say "maybe". The unjudged ones say "certainly".
    The answer is maybe.
    """
    judged = [like(0.60), like(0.58)]
    unjudged = [like(0.95), like(0.96), like(0.97)]

    named, best = naming.closest_of(
        judged + unjudged, {"maman": [HERE]}, CERTAIN, DOUBT, judged=2
    )

    assert named is not None and not named.certain, (
        "a frame nobody judged carried a name to certainty"
    )
    assert best == pytest.approx(0.95, abs=1e-5), "the score itself is still said"


def test_a_read_nothing_judged_may_still_lower_an_answer():
    """Agreeing and lowering are both allowed; only carrying is not."""
    judged = [like(0.90), like(0.92)]
    unjudged = [like(0.20), like(0.22), like(0.21)]

    named, _best = naming.closest_of(
        judged + unjudged, {"maman": [HERE]}, CERTAIN, DOUBT, judged=2
    )

    assert named is None, "an unjudged read could not pull the answer down"


def test_every_read_judged_is_answered_as_it_always_was():
    judged = [like(0.90), like(0.92), like(0.88)]

    named, _best = naming.closest_of(judged, {"maman": [HERE]}, CERTAIN, DOUBT)

    assert named is not None and named.certain


def test_one_read_is_answered_exactly_as_it_always_was():
    """A worker one version back sends a single read, and nothing about
    the two bars it is weighed against has changed.
    """
    named, best = naming.closest_of([like(0.88)], {"papa": [HERE]}, CERTAIN, DOUBT)

    assert named == Named(
        person_id="papa", similarity=pytest.approx(0.88), certain=True
    )
    assert best == pytest.approx(0.88)


def test_a_person_is_scored_at_their_best_photograph():
    """Three enrolments, one of them bad, is still the same person.

    The whole reason to keep several is that one of them will be the one
    that looks like today; averaging them would punish a household for
    enrolling somebody in a hat.
    """
    named, _ = closest(
        HERE, {"maman": [like(0.10), like(0.92), like(0.20)]}, CERTAIN, DOUBT
    )

    assert named.similarity == pytest.approx(0.92)


def test_nobody_close_enough_is_nobody_and_the_best_is_still_said():
    # "No match" and "no match, and the closest was 0.50" are the same
    # answer and very different news.
    named, best = closest(HERE, {"maman": [like(0.50)]}, CERTAIN, DOUBT)

    assert named is None
    assert best == pytest.approx(0.50)


def test_a_match_between_the_two_bars_is_a_doubt_and_says_so():
    named, _ = closest(HERE, {"maman": [like(0.65)]}, CERTAIN, DOUBT)

    assert named is not None
    assert named.person_id == "maman"
    assert not named.certain


def test_exactly_on_a_bar_counts_as_over_it():
    # A bar is a bar, not a gap, at both ends.
    named, _ = closest(HERE, {"maman": [like(CERTAIN)]}, CERTAIN, DOUBT)
    assert named.certain

    named, _ = closest(HERE, {"maman": [like(DOUBT)]}, CERTAIN, DOUBT)
    assert named is not None and not named.certain


def test_nobody_enrolled_is_nobody_and_no_score():
    named, best = closest(HERE, {}, CERTAIN, DOUBT)

    assert named is None and best == 0.0


def test_a_person_with_no_photographs_is_never_the_answer():
    named, best = closest(HERE, {"maman": []}, CERTAIN, DOUBT)

    assert named is None and best == 0.0


@pytest.mark.parametrize(
    "stored",
    [
        np.array([2.0, 0.0, 0.0], dtype=np.float32),  # not normalised
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),  # not one-dimensional
        np.array([1.0, 0.0], dtype=np.float32),  # a different length
        np.array([np.nan, 0.0, 0.0], dtype=np.float32),
    ],
)
def test_a_stored_vector_that_cannot_be_compared_is_left_out(stored):
    """It is not scored at all, rather than scored badly.

    These come off a disk. One of the wrong shape must not raise in the
    middle of a run, and must not quietly answer "far away" either --
    which would read as "not this person" about somebody it could not
    look at.
    """
    named, best = closest(HERE, {"maman": [stored, like(0.90)]}, CERTAIN, DOUBT)

    assert named is not None and named.person_id == "maman"
    assert best == pytest.approx(0.90)


def test_a_person_with_nothing_comparable_at_all_is_nobody():
    named, best = closest(
        HERE,
        {"maman": [np.array([2.0, 0.0, 0.0], dtype=np.float32)]},
        CERTAIN,
        DOUBT,
    )

    assert named is None and best == 0.0


def test_the_answer_does_not_depend_on_the_order_people_were_added():
    one = closest(HERE, {"a": [like(0.80)], "b": [like(0.80)]}, CERTAIN, DOUBT)
    two = closest(HERE, {"b": [like(0.80)], "a": [like(0.80)]}, CERTAIN, DOUBT)

    assert one[0].person_id == two[0].person_id


# -- who, and whether they were there ----------------------------------------


def known(certain: bool = True) -> Named:
    return Named(person_id="maman", similarity=0.9, certain=certain)


@pytest.mark.parametrize(
    "named, liveness, expected",
    [
        (known(), "live", naming.KNOWN_LIVE),
        (known(), "spoof", naming.KNOWN_SPOOF),
        (known(), "undetermined", naming.KNOWN_UNSURE),
        (None, "live", naming.STRANGER_LIVE),
        (None, "spoof", naming.STRANGER_SPOOF),
        (None, "undetermined", naming.STRANGER_UNSURE),
    ],
)
def test_the_answer_is_both_questions_at_once(named, liveness, expected):
    assert naming.outcome(named, liveness) == expected


def test_a_photograph_of_somebody_known_is_never_said_like_somebody_known():
    """The attack, and the reason the liveness layer exists at all.

    Somebody holding a picture of the person who lives here is not a near
    miss of "known". If these two ever answer alike, the photograph is a
    key.
    """
    assert naming.outcome(known(), "spoof") != naming.outcome(known(), "live")


def test_a_resemblance_worth_asking_about_is_not_known():
    # "Probably maman" is a sentence for a person to weigh, not a state
    # for anything to act on.
    assert naming.outcome(known(certain=False), "live") == naming.STRANGER_LIVE


def test_no_face_at_all_is_nobody_whatever_else_was_said():
    assert naming.outcome(known(), "live", judged=False) == naming.NOBODY
    assert naming.outcome(None, "spoof", judged=False) == naming.NOBODY


def test_people_but_never_one_alone_is_not_nobody():
    """An empty doorstep and two people on it are different news.

    Reporting a crowd as "nobody" would hide a second person standing
    behind the first, which is one of the ways a face is made to answer
    for another.
    """
    assert naming.outcome(None, "live", judged=False, crowded=3) == naming.SEVERAL
    assert naming.outcome(known(), "live", judged=False, crowded=1) == naming.SEVERAL
    assert naming.outcome(None, "live", judged=False, crowded=0) == naming.NOBODY


def test_a_liveness_nobody_recognises_is_undecided_not_safe():
    # Never the kindest of the ones it knows: a word this did not expect
    # is a word it cannot weigh.
    assert naming.outcome(known(), "excellent") == naming.KNOWN_UNSURE
    assert naming.outcome(None, "") == naming.STRANGER_UNSURE


# -- a name the spoof model would not vouch for -------------------------------


def test_a_name_nothing_vouched_for_is_never_called_living():
    """The warning worth keeping, without the certainty that is not there.

    The frame a name is read off is scored on its own account. When it
    fails that, the run may still have measured a living person over its
    whole length -- so refusing the name outright announced a resident as
    a stranger, and announced a photograph of a resident as a stranger
    too. Both are worse answers than the truth: somebody who looks like
    this person, and a frame nothing would vouch for.
    """
    her = naming.Named(person_id="p1", similarity=0.9, certain=True)

    assert naming.outcome(her, "live", vouched=False) == naming.KNOWN_UNSURE
    assert naming.outcome(her, "live") == naming.KNOWN_LIVE


def test_an_accusation_survives_the_doubt_it_is_made_of():
    """"A picture of maman is at your door" is the sentence that matters.

    Degrading it to "somebody unknown" would throw away the one warning
    an attack in progress gives.
    """
    her = naming.Named(person_id="p1", similarity=0.9, certain=True)

    assert naming.outcome(her, "spoof", vouched=False) == naming.KNOWN_SPOOF


def test_a_run_with_no_name_is_not_doubted_for_the_name_it_has_not_got():
    """The doubt is about one frame, and only a name comes off one frame.

    A run refused an identity on geometry -- two people, a hole in the
    track, a picture repeated -- vouches for nothing because it never
    named anybody. Reading that as doubt about the *run* would quietly
    stop "a real person nobody knows is at the door" from being said
    whenever two people stand on the step.
    """
    assert naming.outcome(None, "live", vouched=False) == naming.STRANGER_LIVE
    assert naming.outcome(None, "undetermined", vouched=False) == (
        naming.STRANGER_UNSURE
    )
    # And a doubt still cannot lift one.
    assert naming.outcome(None, "spoof", vouched=False) == (
        naming.STRANGER_SPOOF
    )
