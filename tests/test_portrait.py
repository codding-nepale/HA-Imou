"""The gate a photograph has to pass before anybody is enrolled from it.

Every test here works on a synthetic portrait, because the models are not
published yet and a fixture of a real person's face is biometric data that
has no business in a repository. The detector and the embedder are therefore
stood in for: what is under test is the measuring, the bars and -- as much as
anything -- what the gate says when it cannot measure at all.

For every photograph that is accepted there is the twin it must refuse, and
each bar is swept across rather than probed at one lucky value.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from custom_components.imou_vd1_local import portrait as portrait_module
from custom_components.imou_vd1_local.portrait import (
    Models,
    SAME_PERSON,
    judge,
    measure,
)
from custom_components.imou_vd1_local.vision.detect import Face
from faces import WIDE, FakeDetector, FakeEmbedder, blur, cover, draw, jpeg, unit


def _models(frame=None, face=None, *, vector=None, **kwargs) -> Models:
    faces = () if face is None else (face,)
    return Models(
        detector=FakeDetector(*faces, **kwargs),
        embedder=FakeEmbedder(vector, **kwargs),
    )


def _verdict(frame, face, *, known=(), models=None):
    return judge(jpeg(frame), models or _models(frame, face), known=known).verdict


def _names(verdict) -> set[str]:
    return set(verdict.failed)


# -- the photograph that is good enough ----------------------------------------


def test_a_good_portrait_is_accepted_and_every_check_is_reported():
    frame, face = draw()
    portrait = judge(jpeg(frame), _models(frame, face))
    assert portrait.verdict.accepted, portrait.verdict.failed
    assert portrait.verdict.checked is True
    assert portrait.verdict.why is None
    # The reading behind each verdict, not only the verdict: a bar that was
    # applied to nothing is a bar that stopped applying.
    for check in portrait.verdict.checks:
        assert check.value is not None, check.name
    assert {check.name for check in portrait.verdict.checks} >= {
        "one_face", "in_frame", "size", "turn", "tilt", "sharp", "lit", "even",
        "eyes", "mouth",
    }
    assert portrait.image is not None and portrait.image.dtype == np.uint8
    assert portrait.embedding is not None


# -- when the gate cannot check at all -----------------------------------------


def test_with_no_models_the_gate_says_so_and_accepts_nothing():
    """The honest answer, and the one this install will give for a while.

    Nothing is published under the model URLs yet, so this is not an edge
    case: it is what every installation does today. A photograph quietly
    accepted here would be an unchecked face in the household's list.
    """
    frame, face = draw()
    portrait = judge(jpeg(frame), None)
    assert portrait.verdict.checked is False
    assert portrait.verdict.why == "no_models"
    assert portrait.verdict.accepted is False
    assert portrait.verdict.checks == ()
    assert portrait.image is None and portrait.embedding is None


def test_a_detector_that_fails_is_reported_as_a_gate_that_could_not_check():
    frame, face = draw()
    portrait = judge(jpeg(frame), _models(frame, face, blow_up=True))
    assert portrait.verdict.checked is False
    assert portrait.verdict.why == "engine_failed"
    assert portrait.verdict.accepted is False


def test_an_embedder_that_fails_is_reported_the_same_way():
    frame, face = draw()
    models = Models(detector=FakeDetector(face), embedder=FakeEmbedder(blow_up=True))
    portrait = judge(jpeg(frame), models)
    assert portrait.verdict.why == "engine_failed"
    assert portrait.verdict.accepted is False


@pytest.mark.parametrize("known", [(), ("one",)])
@pytest.mark.parametrize(
    "answer",
    [
        np.full(128, 0.5, np.float32),  # a vector, but not of length 1
        np.zeros(128, np.float32),  # no direction at all
        np.full((2, 64), 0.1, np.float32),  # not a vector
        np.array([np.nan, 1.0], np.float32),
        np.zeros(0, np.float32),
    ],
)
def test_a_vector_that_is_not_a_vector_is_never_kept_as_an_identity(answer, known):
    """The embedder answers, but with something no threshold means anything on.

    Caught whether or not there is something to compare it against: the
    first photograph of a person has nothing to compare with, and that is
    exactly when a vector nobody checked would be written down as them.
    """
    frame, face = draw()
    models = Models(detector=FakeDetector(face), embedder=FakeEmbedder(answer))
    stored = [unit(1.0)] if known else []
    portrait = judge(jpeg(frame), models, known=stored)
    assert portrait.verdict.accepted is False
    assert portrait.verdict.why == "engine_failed"
    assert portrait.embedding is None


@pytest.mark.parametrize(
    "data, why",
    [
        (b"", "not_an_image"),
        (b"not a picture at all", "not_an_image"),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "not_an_image"),
        # A perfectly valid picture of nothing much: too small to hold a face.
        (None, "too_small"),
    ],
)
def test_what_is_not_a_photograph_is_refused_by_name(data, why):
    frame, face = draw()
    if data is None:
        data = jpeg(np.zeros((8, 8, 3), dtype=np.uint8))
    portrait = judge(data, _models(frame, face))
    assert portrait.verdict.checked is False
    assert portrait.verdict.why == why
    assert portrait.image is None


@pytest.mark.parametrize("kind", ["BMP", "GIF", "TIFF", "PPM", "ICO", "TGA"])
def test_a_format_the_page_does_not_offer_never_reaches_its_decoder(kind):
    """Swept across formats, because the decoder reached is the parameter.

    Pillow is pinned by Home Assistant core, with known advisories open
    against the version this runs on, and the pin is not ours to move. We
    cannot patch a decoder, so the only lever left is which of the forty-odd
    of them a browser's payload can reach at all. Each of these is a real
    picture that Pillow would happily have opened.
    """
    frame, face = draw(width=320, height=320, face_width=200)
    buffer = io.BytesIO()
    Image.fromarray(frame[..., ::-1]).save(buffer, kind)
    offered = buffer.getvalue()
    # It really is a picture, and big enough to hold a face: the refusal is
    # about which decoder it would reach, not about the bytes being junk.
    opened = Image.open(io.BytesIO(offered))
    assert opened.format == kind and min(opened.size) >= 112

    portrait = judge(offered, _models(frame, face))

    assert portrait.verdict.checked is False
    assert portrait.verdict.why == "not_an_image"
    assert portrait.image is None and portrait.embedding is None


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP"])
def test_the_three_formats_the_page_offers_are_read(kind):
    """The twin: narrowing the decoders must not refuse what is wanted."""
    frame, face = draw()
    buffer = io.BytesIO()
    Image.fromarray(frame[..., ::-1]).save(buffer, kind)
    portrait = judge(buffer.getvalue(), _models(frame, face))
    assert portrait.verdict.checked is True
    assert portrait.verdict.why is None


def test_a_picture_too_big_to_decode_safely_is_refused_without_decoding_it():
    """A few hundred bytes that claim a hundred megapixels.

    Decoding one is minutes of processor time and gigabytes of memory in
    Home Assistant's own process, so the size is read from the header and
    refused before a single pixel is turned into anything.
    """
    buffer = io.BytesIO()
    Image.new("L", (6000, 6000), 90).save(buffer, "PNG", compress_level=1)
    assert len(buffer.getvalue()) < 200_000  # small enough to arrive
    frame, face = draw()
    portrait = judge(buffer.getvalue(), _models(frame, face))
    assert portrait.verdict.why == "too_large"
    assert portrait.verdict.accepted is False


# -- one face, and no other ----------------------------------------------------


@pytest.mark.parametrize("count", [0, 2, 3])
def test_a_photograph_that_is_not_one_face_is_refused(count):
    frame, face = draw()
    models = Models(
        detector=FakeDetector(*[face] * count), embedder=FakeEmbedder()
    )
    verdict = judge(jpeg(frame), models).verdict
    assert verdict.checked is True
    assert verdict.accepted is False
    assert "one_face" in _names(verdict)
    assert [c.value for c in verdict.checks if c.name == "one_face"] == [count]
    # Nothing else is claimed: with no single face there is nothing to
    # measure, and a page listing ten more faults would be inventing them.
    assert len(verdict.checks) == 1


def test_one_face_is_what_passes():
    frame, face = draw()
    assert "one_face" not in _names(_verdict(frame, face))


# -- the face has to be whole, and big enough ----------------------------------


@pytest.mark.parametrize("left", [-120, -60, -1])
def test_a_face_running_off_the_edge_cannot_be_judged(left):
    frame, face = draw(centre=(left + WIDE // 2, 320))
    verdict = _verdict(frame, face)
    assert "in_frame" in _names(verdict)


def test_a_face_that_ends_inside_the_frame_passes_that_check():
    frame, face = draw()
    assert "in_frame" not in _names(_verdict(frame, face))


@pytest.mark.parametrize("face_width", [40, 72, 96, 110])
def test_a_face_too_small_to_read_is_refused(face_width):
    frame, face = draw(face_width=face_width)
    assert "size" in _names(_verdict(frame, face))


@pytest.mark.parametrize("face_width", [120, 200, 320])
def test_a_face_wide_enough_passes_that_check(face_width):
    frame, face = draw(face_width=face_width)
    assert "size" not in _names(_verdict(frame, face))


# -- facing the camera ---------------------------------------------------------


@pytest.mark.parametrize("shift", [0.30, 0.45, 0.70, -0.30, -0.55])
def test_a_head_turned_away_is_refused(shift):
    frame, face = draw(nose_shift=shift)
    assert "turn" in _names(_verdict(frame, face)), shift


@pytest.mark.parametrize("shift", [0.0, 0.08, -0.08, 0.15, -0.15])
def test_a_head_facing_the_camera_passes_that_check(shift):
    frame, face = draw(nose_shift=shift)
    assert "turn" not in _names(_verdict(frame, face)), shift


@pytest.mark.parametrize("tilt", [20.0, 35.0, -22.0, -40.0])
def test_a_head_on_its_side_is_refused(tilt):
    frame, face = draw(tilt=tilt)
    assert "tilt" in _names(_verdict(frame, face)), tilt


@pytest.mark.parametrize("tilt", [0.0, 5.0, -5.0, 11.0, -11.0])
def test_a_head_near_upright_passes_that_check(tilt):
    frame, face = draw(tilt=tilt)
    assert "tilt" not in _names(_verdict(frame, face)), tilt


def test_landmarks_on_top_of_each_other_are_a_measure_that_cannot_be_taken():
    """No eye line, no scale: every measure built on it is unreadable.

    It must be said as unreadable rather than scored, or a degenerate face
    would sail through the checks that depend on the distance between the
    eyes -- by dividing by nothing at all.
    """
    frame, face = draw()
    flat = Face(
        box=face.box, score=face.score, landmarks=np.zeros((5, 2), np.float32)
    )
    verdict = _verdict(frame, flat)
    assert verdict.accepted is False
    unreadable = [c.name for c in verdict.checks if c.value is None]
    assert {"turn", "tilt", "eyes", "mouth"} <= set(unreadable)


# -- sharp, and lit ------------------------------------------------------------


@pytest.mark.parametrize("radius", [2.0, 3.5, 6.0, 10.0])
def test_a_blurred_face_is_refused(radius):
    frame, face = draw()
    assert "sharp" in _names(_verdict(blur(frame, radius), face)), radius


@pytest.mark.parametrize(
    "spoil",
    [
        lambda frame, face: blur(frame, 6.0),
        lambda frame, face: cover(frame, face, "eyes"),
        lambda frame, face: np.clip(frame * 0.15, 0, 255).astype(np.uint8),
    ],
)
def test_a_photograph_that_was_refused_is_handed_back_for_nothing(spoil):
    """Refused is refused: there is nothing to keep, so nothing comes back.

    The caller stores what it is given. A gate that said no and handed over
    the picture anyway would be one mistaken `if` away from storing it.
    """
    frame, face = draw()
    portrait = judge(jpeg(spoil(frame, face)), _models(frame, face))
    assert portrait.verdict.accepted is False
    assert portrait.image is None
    assert portrait.embedding is None


@pytest.mark.parametrize("radius", [0.0, 0.4, 0.8])
def test_a_face_in_focus_passes_that_check(radius):
    frame, face = draw()
    blurred = frame if radius == 0.0 else blur(frame, radius)
    assert "sharp" not in _names(_verdict(blurred, face)), radius


@pytest.mark.parametrize("scale", [0.12, 0.2, 2.2, 3.0])
def test_a_face_crushed_to_black_or_burnt_to_white_is_refused(scale):
    frame, face = draw()
    spoilt = np.clip(frame.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    assert "lit" in _names(_verdict(spoilt, face)), scale


@pytest.mark.parametrize("scale", [0.75, 1.0, 1.25])
def test_a_face_within_the_scale_passes_that_check(scale):
    frame, face = draw()
    lit = np.clip(frame.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    assert "lit" not in _names(_verdict(lit, face)), scale


def _side_light(frame: np.ndarray, face: Face, dim: float) -> np.ndarray:
    """Dim one side of the face and leave the other, as a lamp beside it does."""
    x, _, box_width, _ = face.box
    cols = np.arange(frame.shape[1], dtype=np.float32)
    ramp = dim + (1.0 - dim) * np.clip((cols - x) / max(box_width - 1, 1), 0, 1)
    return np.clip(frame * ramp[None, :, None], 0, 255).astype(np.uint8)


@pytest.mark.parametrize("dim", [0.25, 0.4, 0.55])
def test_a_face_lit_from_one_side_only_is_refused(dim):
    frame, face = draw()
    assert "even" in _names(_verdict(_side_light(frame, face, dim), face)), dim


@pytest.mark.parametrize("dim", [0.85, 0.95, 1.0])
def test_a_face_lit_from_both_sides_passes_that_check(dim):
    frame, face = draw()
    assert "even" not in _names(_verdict(_side_light(frame, face, dim), face)), dim


# -- what is over the eyes and over the mouth ----------------------------------


def test_something_flat_over_the_eyes_is_told_as_a_suspicion_about_the_eyes():
    frame, face = draw()
    verdict = _verdict(cover(frame, face, "eyes"), face)
    assert "eyes" in _names(verdict)
    assert "mouth" not in _names(verdict)


def test_something_flat_over_the_mouth_is_told_as_a_suspicion_about_the_mouth():
    frame, face = draw()
    verdict = _verdict(cover(frame, face, "mouth"), face)
    assert "mouth" in _names(verdict)
    assert "eyes" not in _names(verdict)


def test_an_uncovered_face_passes_both():
    frame, face = draw()
    assert not ({"eyes", "mouth"} & _names(_verdict(frame, face)))


# -- the same person, and somebody else ----------------------------------------


@pytest.mark.parametrize("cosine", [0.0, 0.1, 0.3, 0.35])
def test_a_photograph_of_somebody_else_is_refused(cosine):
    """The net that catches an accessory the eye check missed.

    A sample that matches nobody already enrolled under that name is either
    the wrong person or a sample so poor it is nobody at all. Either way it
    drags the stored identity toward the middle of face-space, which is
    where confusions between people are manufactured.
    """
    frame, face = draw()
    angle = float(np.arccos(cosine))
    offered = unit(np.cos(angle), np.sin(angle))
    verdict = _verdict(frame, face, known=[unit(1.0)], models=_models(frame, face, vector=offered))
    assert "agrees" in _names(verdict), cosine


@pytest.mark.parametrize("cosine", [0.45, 0.7, 1.0])
def test_another_photograph_of_the_same_person_is_accepted(cosine):
    frame, face = draw()
    angle = float(np.arccos(cosine))
    offered = unit(np.cos(angle), np.sin(angle))
    verdict = _verdict(frame, face, known=[unit(1.0)], models=_models(frame, face, vector=offered))
    assert verdict.accepted, verdict.failed


def test_the_first_photograph_of_a_person_has_nothing_to_agree_with():
    frame, face = draw()
    verdict = _verdict(frame, face, known=[])
    assert "agrees" not in {check.name for check in verdict.checks}
    assert verdict.accepted


def test_a_sample_is_held_against_the_closest_of_the_ones_already_kept():
    """One photograph at an angle is not the whole person.

    Held against the mean of what is stored, a second good sample from the
    other side would be refused for not resembling the first. Held against
    the closest, each new angle only has to resemble one that was accepted.
    """
    frame, face = draw()
    far, near = unit(0.0, 1.0), unit(1.0, 0.0)
    verdict = _verdict(frame, face, known=[far, near], models=_models(frame, face, vector=near))
    assert "agrees" not in _names(verdict)


def test_the_same_person_bar_is_the_one_opencv_publishes_for_this_model():
    """Not a number somebody here invented: SFace's own operating point."""
    assert SAME_PERSON == pytest.approx(0.363)


# -- the parts, measured on their own ------------------------------------------


def test_measure_reads_the_frame_and_not_the_models():
    """``measure`` is the pure half: a frame, a face, and numbers out."""
    frame, face = draw()
    checks = {check.name: check for check in measure(frame, face)}
    assert checks["size"].value == face.box[2]
    assert checks["sharp"].value > checks["sharp"].bar
    assert 0.0 <= checks["lit"].value <= 255.0


def test_a_sharper_photograph_always_reads_as_sharper():
    """The measure has to order the sweep, not merely clear the bar once."""
    frame, face = draw()
    readings = [
        next(c.value for c in measure(blur(frame, radius), face) if c.name == "sharp")
        for radius in (0.0, 1.0, 2.0, 4.0, 8.0)
    ]
    assert readings == sorted(readings, reverse=True), readings


def test_every_bar_the_gate_applies_is_written_down_in_one_place():
    """A bar nobody can find is a bar nobody can calibrate."""
    frame, face = draw()
    for check in measure(frame, face):
        assert check.bar is not None, check.name
    assert portrait_module.GATE_VERSION >= 1


# -- the frame enrolled has to be the face that was judged --------------------


def test_a_frame_fetched_again_must_carry_the_face_that_was_judged():
    """The one thing a second look at a recording cannot assume.

    What the engine judged was a frame it decoded itself. What gets
    enrolled is that moment fetched again from the file, at full size, by
    a seek. If the seek lands somewhere else -- another person in shot, a
    clip whose clock does not start at zero -- the sample kept would be a
    face the run never said anything about, with the run's liveness
    attached to it.
    """
    frame, face = draw()
    somebody_else = unit(0.0, 1.0)
    verdict = judge(
        jpeg(frame),
        _models(frame, face, vector=unit(1.0, 0.0)),
        must_match=somebody_else,
    ).verdict

    assert "same_sighting" in _names(verdict)
    assert not verdict.accepted


def test_the_same_face_fetched_again_passes():
    frame, face = draw()
    same = unit(1.0, 0.0)
    portrait = judge(jpeg(frame), _models(frame, face, vector=same), must_match=same)

    assert portrait.verdict.accepted, portrait.verdict.failed
    assert "same_sighting" in {check.name for check in portrait.verdict.checks}


def test_nothing_to_match_against_asks_nothing():
    frame, face = draw()
    verdict = judge(jpeg(frame), _models(frame, face)).verdict

    assert "same_sighting" not in {check.name for check in verdict.checks}
