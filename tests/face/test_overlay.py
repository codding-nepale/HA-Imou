"""The debug overlay: what the engine saw, drawn where it saw it."""

from __future__ import annotations

import io
import sys
import time
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from custom_components.imou_vd1_local.const import (
    CONF_FACE_DEBUG,
    FACE_OVERLAY_SECONDS,
)
from custom_components.imou_vd1_local.face import overlay
from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.verdict import (
    LIVE,
    SPOOF,
    UNDETERMINED,
    Verdict,
)

GREY = 100


def picture(width: int = 2880, height: int = 1620) -> np.ndarray:
    return np.full((height, width, 3), GREY, np.uint8)


def face(x: int, y: int, width: int, height: int) -> Face:
    return Face((x, y, width, height), 0.9, np.zeros((5, 2)))


def verdict(name: str = LIVE, score: float = 0.87) -> Verdict:
    return Verdict(name, score, "why", {}, {}, {}, 100, 7.0)


def changed(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Which pixels differ."""
    return (before != after).any(axis=2)


def test_a_box_drawn_at_engine_scale_lands_on_the_face_in_the_still():
    still = picture()
    # A face found at 100..200 x 100..220 of a 640-wide frame is at four and
    # a half times that in the 2880-wide still.
    drawn = overlay.draw(
        still, [face(100, 100, 100, 120)], verdict(), None, 4.5
    )
    marked = changed(still, drawn)
    for row, column in ((725, 450), (725, 899), (989, 675)):
        assert marked[row, column], (row, column)
    # Round the face and not over it, and nothing where an unscaled box goes.
    assert not marked[500:980, 470:880].any()
    assert not marked[60:260, 60:260].any()
    # Nothing outside the box but the label above it.
    assert not marked[1000:].any()
    assert not marked[:, :440].any()


def test_the_scale_is_the_one_given_and_not_read_off_the_sizes():
    still = picture()
    drawn = overlay.draw(still, [face(100, 100, 100, 120)], verdict(), None, 1.0)
    marked = changed(still, drawn)
    assert marked[160, 100] and marked[219, 150]
    assert not marked[300:].any()


def test_the_verdict_and_the_name_are_drawn_where_they_can_be_read():
    still = picture()
    box = face(100, 100, 100, 120)
    unnamed = overlay.draw(still, [box], verdict(), None, 4.5)
    named = overlay.draw(still, [box], verdict(), "Alice", 4.5)

    above = changed(still, unnamed)[:450]
    rows = np.flatnonzero(above.any(axis=1))
    # Letters of a size a person reads on a 2880-wide picture, on a plate.
    assert rows.max() - rows.min() >= 45
    plate = unnamed[rows.min() : rows.max() + 1, 450:700]
    assert (plate < 40).all(axis=2).any(), "no dark plate"
    assert (plate == overlay.COLOURS[LIVE]).all(axis=2).any(), "no letters"
    # A name adds a line.
    assert changed(still, named)[:450].sum() > above.sum()
    assert not np.array_equal(unnamed, named)


@pytest.mark.parametrize("name", [LIVE, SPOOF, UNDETERMINED])
def test_each_word_has_its_colour_and_says_its_own(name):
    still = picture(640, 360)
    drawn = overlay.draw(still, [face(200, 100, 80, 80)], verdict(name), None, 1.0)
    assert tuple(drawn[180 - 1, 240]) == overlay.COLOURS[name]
    others = [one for one in (LIVE, SPOOF, UNDETERMINED) if one != name]
    for other in others:
        assert not np.array_equal(
            drawn,
            overlay.draw(
                still, [face(200, 100, 80, 80)], verdict(other), None, 1.0
            ),
        )


@pytest.mark.parametrize("name", [LIVE, SPOOF, UNDETERMINED])
def test_the_word_is_spelled_and_not_a_row_of_question_marks(name):
    # The same words typed as a name, which are also the second line, must
    # come out dot for dot as the verdict's own line above them.
    still = picture(640, 360)
    drawn = overlay.draw(
        still, [face(200, 200, 80, 80)], verdict(name), f"{name} 0.87", 1.0
    )

    def letters(colour) -> np.ndarray:
        dots = (drawn == colour).all(axis=2)[:199]
        return dots[dots.any(axis=1)][:, dots.any(axis=0)]

    assert np.array_equal(
        letters(overlay.COLOURS[name]), letters((255, 255, 255))
    )
    # The second line is not itself the question marks.
    marks = overlay.draw(
        still,
        [face(200, 200, 80, 80)],
        verdict(name),
        "?" * len(name) + " 0.87",
        1.0,
    )
    assert not np.array_equal(drawn, marks)


def test_the_label_of_a_face_at_the_top_stays_inside_the_picture():
    still = picture(640, 360)
    drawn = overlay.draw(still, [face(560, 0, 80, 80)], verdict(), "Alice", 1.0)
    rows, columns = np.nonzero((drawn == overlay.COLOURS[LIVE]).all(axis=2))
    # The letters went inside the box, and are whole on the right.
    assert ((rows > 4) & (rows < 70)).any()
    assert columns.max() < 640
    assert columns.min() < 560, "the label was cut instead of moved left"


def test_several_faces_are_boxed_and_none_is_given_the_verdict_or_the_name():
    # Nothing says which of them was judged, so none is said to be.
    still = picture(640, 360)
    small, large = face(50, 200, 40, 40), face(300, 200, 100, 100)
    drawn = overlay.draw(still, [small, large], verdict(SPOOF), "Alice", 1.0)
    marked = changed(still, drawn)
    assert marked[220, 50] and marked[250, 300]
    assert not marked[:199].any()
    assert not (drawn == overlay.COLOURS[SPOOF]).all(axis=2).any()
    assert np.array_equal(
        drawn,
        overlay.draw(still, [small, large], verdict(LIVE), None, 1.0),
    )


def test_the_age_is_written_beside_the_verdict():
    still = picture(640, 360)
    box = [face(200, 200, 80, 80)]

    def said(age, name=None) -> np.ndarray:
        return overlay.draw(
            still, box, verdict(), name, 1.0, age=age
        )

    assert changed(still, said(40.0))[:199].sum() > changed(
        still, said(None)
    )[:199].sum()
    assert not np.array_equal(said(40.0), said(90.0))
    # The very characters, in the dots the name line is written in.
    drawn = said(40.0, "LIVE 0.87 -40S")

    def letters(colour) -> np.ndarray:
        dots = (drawn == colour).all(axis=2)[:199]
        return dots[dots.any(axis=1)][:, dots.any(axis=0)]

    assert np.array_equal(
        letters(overlay.COLOURS[LIVE]), letters((255, 255, 255))
    )


def test_the_age_is_written_where_several_faces_are_boxed():
    # Old boxes must look old, whether or not one of them carries a verdict.
    still = picture(640, 360)
    boxes = [face(50, 200, 40, 40), face(300, 200, 100, 100)]
    fresh = overlay.draw(still, boxes, verdict(), None, 1.0)
    aged = overlay.draw(still, boxes, verdict(), None, 1.0, age=40.0)
    assert changed(fresh, aged)[:30, :80].any()
    assert not changed(fresh, aged)[40:].any()


def test_no_face_draws_nothing():
    still = picture(640, 360)
    drawn = overlay.draw(still, [], verdict(), "Alice", 1.0)
    assert np.array_equal(still, drawn) and drawn is not still


def test_a_name_with_accents_is_drawn_without_them():
    still = picture(640, 360)
    box = [face(200, 100, 80, 80)]
    assert np.array_equal(
        overlay.draw(still, box, verdict(), "Hélène", 1.0),
        overlay.draw(still, box, verdict(), "HELENE", 1.0),
    )


def test_the_picture_handed_in_is_not_modified_in_place():
    still = picture(640, 360)
    still.flags.writeable = False
    drawn = overlay.draw(still, [face(10, 10, 50, 50)], verdict(), "A", 1.0)
    assert (still == GREY).all()
    assert drawn is not still and not np.shares_memory(still, drawn)


@pytest.mark.parametrize(
    ("box", "untouched"),
    [
        # Off the left and the top: nothing may come out on the far edges.
        ((-40, -40, 100, 100), (slice(200, None), slice(400, None))),
        # Off the right and the bottom: nothing may come out on the near ones.
        ((600, 320, 100, 100), (slice(0, 200), slice(0, 200))),
    ],
)
def test_a_box_partly_outside_the_picture_is_clipped_not_wrapped(box, untouched):
    still = picture(640, 360)
    drawn = overlay.draw(still, [face(*box)], verdict(), None, 1.0)
    marked = changed(still, drawn)
    assert marked.any()
    rows, columns = untouched
    assert not marked[rows].any()
    assert not marked[:, columns].any()


@pytest.mark.parametrize("box", [(-200, -200, 100, 100), (700, 400, 50, 50)])
def test_a_box_wholly_outside_the_picture_leaves_no_outline(box):
    still = picture(640, 360)
    drawn = overlay.draw(still, [face(*box)], verdict(), None, 1.0)
    assert np.array_equal(still, drawn)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_a_scale_that_is_no_scale_is_refused(scale):
    with pytest.raises(ValueError):
        overlay.draw(picture(64, 36), [], verdict(), None, scale)


# -- The camera path: the setting is read there -------------------------------


@pytest.fixture
def camera(monkeypatch):
    """The camera module, which reaches for turbojpeg that is absent here."""
    jpeg = types.ModuleType("turbojpeg")
    jpeg.TurboJPEG = MagicMock
    monkeypatch.setitem(sys.modules, "turbojpeg", jpeg)
    from custom_components.imou_vd1_local import camera

    return camera


def jpeg() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (640, 360), (GREY, GREY, GREY)).save(out, "JPEG")
    return out.getvalue()


def a_camera(camera, hass, options: dict, *, waking: bool = False):
    coordinator = MagicMock()
    coordinator.device_id = "DEVICE"
    coordinator.config_entry = SimpleNamespace(entry_id="E", options=options)
    stream = SimpleNamespace(
        is_waking=waking, is_streaming=False, wake_progress=40
    )
    made = camera.VD1Camera(
        SimpleNamespace(coordinator=coordinator, stream=stream)
    )
    made.hass = hass
    made._last_image = jpeg()
    return made


def see(made, captured: float | None = None) -> None:
    made.show_sighting(
        [face(200, 100, 100, 100)],
        verdict(SPOOF),
        "Alice",
        1.0,
        time.monotonic() if captured is None else captured,
    )


async def test_nothing_is_drawn_when_the_setting_is_off(
    camera, hass, monkeypatch
):
    # Watched rather than inferred from the answer: a drawing that fails also
    # gives the picture back as it was.
    drawing = MagicMock(return_value=b"drawn")
    monkeypatch.setattr(camera.VD1Camera, "_draw_sighting", drawing)
    name = "custom_components.imou_vd1_local.face.overlay"
    monkeypatch.delitem(sys.modules, name)
    monkeypatch.delattr(name)
    for options in ({}, {CONF_FACE_DEBUG: False}):
        made = a_camera(camera, hass, options)
        see(made)
        assert await made.async_camera_image() is made._last_image
    drawing.assert_not_called()
    # Not so much as imported, which would bring numpy with it.
    assert name not in sys.modules
    # And the watch is on the right door.
    made = a_camera(camera, hass, {CONF_FACE_DEBUG: True})
    see(made)
    assert await made.async_camera_image() == b"drawn"


async def test_the_setting_draws_on_what_is_served_and_keeps_the_frame(camera, hass):
    made = a_camera(camera, hass, {CONF_FACE_DEBUG: True})
    kept = made._last_image
    assert await made.async_camera_image() is kept  # nothing seen yet

    see(made)
    served = await made.async_camera_image()
    assert made._last_image is kept
    shown = np.asarray(Image.open(io.BytesIO(served)).convert("RGB"))
    red, green, blue = (int(one) for one in shown[150, 201])
    # A spoof is red, which tells the channels were not swapped on the way.
    assert red > 180 and green < 80 and blue < 80



async def test_the_assistants_are_never_shown_the_overlay(camera, hass):
    # A voice assistant asking for a doorbell picture did not ask who it is.
    made = a_camera(camera, hass, {CONF_FACE_DEBUG: True})
    see(made)
    assistant = camera.VD1AssistantCamera(made._runtime, made)
    assert await assistant.async_camera_image() is made._last_image
    assert await made.async_camera_image() != made._last_image


async def test_the_age_is_from_the_capture_and_the_stay_from_the_showing(
    camera, hass, monkeypatch
):
    now = [1000.0]
    monkeypatch.setattr(camera.time, "monotonic", lambda: now[0])
    drawing = MagicMock(return_value=b"drawn")
    monkeypatch.setattr(camera.VD1Camera, "_draw_sighting", drawing)
    made = a_camera(camera, hass, {CONF_FACE_DEBUG: True})
    # Judged long after it was taken: still shown, and said to be old.
    see(made, captured=960.0)
    now[0] += 5.0
    assert await made.async_camera_image() == b"drawn"
    assert drawing.call_args.args[-1] == 45.0


async def test_an_old_sighting_is_let_go(camera, hass, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(camera.time, "monotonic", lambda: now[0])
    made = a_camera(camera, hass, {CONF_FACE_DEBUG: True})
    see(made)
    now[0] += FACE_OVERLAY_SECONDS + 0.1
    assert await made.async_camera_image() is made._last_image
    assert made._sighting is None


async def test_the_loading_screen_carries_no_box(camera, hass):
    made = a_camera(camera, hass, {CONF_FACE_DEBUG: True}, waking=True)
    see(made)
    served = await made.async_camera_image()
    shown = np.asarray(Image.open(io.BytesIO(served)).convert("RGB"))
    assert int(shown[150, 201, 0]) < 180


async def test_a_picture_that_cannot_be_read_is_served_as_it_is(camera, hass, caplog):
    made = a_camera(camera, hass, {CONF_FACE_DEBUG: True})
    made._last_image = b"not a picture"
    see(made)
    with caplog.at_level("DEBUG"):
        assert await made.async_camera_image() == b"not a picture"
    assert "Alice" not in caplog.text
