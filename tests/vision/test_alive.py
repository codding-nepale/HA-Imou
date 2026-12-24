"""Is it a living face, with the two networks stood in for by fixed arrays.

What is under test is everything around the networks: the crop each is fed,
how their answers become one score, and what is refused. A liveness score
that is quietly wrong is worse than none, so every way of failing must say so.

The frames are ramps, blue counting the columns and green the rows, so a pixel
of a crop says where in the frame it was read from. The two models differ in
everything a bundle can say about them, so that one's setting used for the
other shows.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from custom_components.imou_vd1_local.vision.alive import Liveness
from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.errors import VisionError

RED = 7


def _ramps(width: int, height: int) -> np.ndarray:
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[..., 0] = np.arange(width)
    frame[..., 1] = np.arange(height)[:, None]
    frame[..., 2] = RED
    return frame


FRAME = _ramps(200, 120)

NEAR = {"size": [12, 20], "crop_scale": 2.0, "color_order": "bgr", "real_class": 1}
WIDE = {"size": [16, 8], "crop_scale": 3.0, "color_order": "bgr", "real_class": 1}


def _logits(*probabilities: float) -> list[float]:
    """What a network answers for these, well away from probabilities."""
    return [math.log(p) + 5 for p in probabilities]


class _Engine:
    """An engine whose network answers the same whatever it is shown."""

    inputs = ["input"]

    def __init__(
        self,
        output: Any = None,
        *,
        meta: dict[str, Any] = NEAR,
        error: Exception | None = None,
    ) -> None:
        self.meta = meta
        self.error = error
        self.fed: list[dict[str, np.ndarray]] = []
        if output is None:
            output = _logits(0.15, 0.8, 0.05)
        self.outputs = {"prob": np.array([output], dtype=np.float32)}

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self.fed.append(feeds)
        if self.error is not None:
            raise self.error
        return self.outputs


def _face(box: tuple[Any, ...] = (80, 40, 20, 30)) -> Face:
    return Face(box=box, score=0.9, landmarks=np.zeros((5, 2), np.float32))


def _pair(**kwargs: Any) -> dict[str, _Engine]:
    return {
        "near": _Engine(meta=NEAR),
        "wide": _Engine(_logits(0.3, 0.6, 0.1), meta=WIDE),
        **kwargs,
    }


def _blob(engine: _Engine) -> np.ndarray:
    """The one blob the engine was fed, ``(3, height, width)``."""
    (feeds,) = engine.fed
    blob = feeds["input"]
    width, height = engine.meta["size"]
    assert blob.shape == (1, 3, height, width)
    assert blob.dtype == np.float32
    assert blob.flags.c_contiguous
    return blob[0]


def _assert_reads(
    engine: _Engine, cols: tuple[int, int], rows: tuple[int, int]
) -> None:
    """That the engine saw these columns and rows of the frame, both ends
    included, resized bilinearly to its own size.
    """
    blue, green, red = _blob(engine)
    width, height = engine.meta["size"]

    def centres(first: int, last: int, length: int) -> np.ndarray:
        count = last - first + 1
        at = (np.arange(length) + 0.5) * count / length - 0.5
        return first + np.clip(at, 0, count - 1)

    assert_allclose(blue, np.tile(centres(*cols, width), (height, 1)), atol=1e-4)
    assert_allclose(
        green, np.tile(centres(*rows, height)[:, None], (1, width)), atol=1e-4
    )
    assert_allclose(red, RED)


def test_each_model_sees_the_crop_at_its_own_scale_and_size():
    engines = _pair()
    Liveness(engines).score(FRAME, _face())
    # The box is 20x30 about (90, 55): twice that, and three times.
    _assert_reads(engines["near"], cols=(70, 110), rows=(25, 85))
    _assert_reads(engines["wide"], cols=(60, 120), rows=(10, 100))


def test_each_model_is_fed_its_own_colour_order():
    engines = _pair(wide=_Engine(meta={**WIDE, "color_order": "rgb"}))
    Liveness(engines).score(FRAME, _face())
    assert_allclose(_blob(engines["near"])[2], RED)
    first, green, last = _blob(engines["wide"])
    assert_allclose(first, RED)
    assert last.min() > 60 and green.max() < 101


@pytest.mark.parametrize(
    ("box", "cols", "rows"),
    [
        ((0, 0, 20, 30), (0, 40), (0, 60)),
        ((-10, -15, 20, 30), (0, 40), (0, 60)),
        ((190, 100, 20, 30), (159, 199), (59, 119)),
    ],
    ids=["against the top left", "off the top left", "off the bottom right"],
)
def test_a_crop_running_off_the_frame_is_shifted_back_into_it(box, cols, rows):
    # As the models' own cropping does it: they were never shown a border.
    engines = _pair()
    Liveness(engines).score(FRAME, _face(box))
    _assert_reads(engines["near"], cols, rows)


@pytest.mark.parametrize(
    ("frame", "box", "cols", "rows"),
    [
        # 60 rows of face in 120 of frame: 119/60 is all there is room for.
        (FRAME, (80, 30, 40, 60), (60, 139), (0, 119)),
        # The same the other way round, the width deciding.
        (_ramps(120, 200), (30, 80, 60, 40), (0, 119), (60, 139)),
    ],
    ids=["too tall", "too wide"],
)
def test_a_scale_the_frame_has_no_room_for_is_cut_down(frame, box, cols, rows):
    engines = {"wide": _Engine(meta=WIDE)}
    Liveness(engines).score(frame, _face(box))
    _assert_reads(engines["wide"], cols, rows)


def test_the_score_is_the_mean_of_the_models_real_probabilities():
    score = Liveness(_pair()).score(FRAME, _face())
    assert type(score) is float
    assert score == pytest.approx((0.8 + 0.6) / 2)


def test_which_answer_means_real_is_each_bundles_to_say():
    engines = _pair(
        wide=_Engine(_logits(0.3, 0.6, 0.1), meta={**WIDE, "real_class": 2})
    )
    score = Liveness(engines).score(FRAME, _face())
    assert score == pytest.approx((0.8 + 0.1) / 2)


@pytest.mark.parametrize(
    ("logits", "expected"),
    [
        ([0.0, 1000.0, 0.0], 1.0),
        ([1000.0, -1000.0, 1000.0], 0.0),
        ([-50.0, -50.0, -50.0], 1 / 3),
    ],
    ids=["certainly real", "certainly not", "no idea"],
)
def test_a_score_always_lands_between_zero_and_one(logits, expected):
    score = Liveness({"near": _Engine(logits)}).score(FRAME, _face())
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(expected)


@pytest.mark.parametrize("name", ["near", "wide"])
@pytest.mark.parametrize(
    "error", [ValueError("boom"), RuntimeError("boom"), VisionError("boom")]
)
def test_one_model_failing_does_not_silently_halve_the_score(name, error):
    engines = _pair()
    engines[name].error = error
    with pytest.raises(VisionError, match=f"'{name}'") as raised:
        Liveness(engines).score(FRAME, _face())
    assert raised.value.__cause__ is error


@pytest.mark.parametrize("name", ["near", "wide"])
@pytest.mark.parametrize(
    "outputs",
    [
        {},
        {"a": np.zeros((1, 3)), "b": np.zeros((1, 3))},
        {"a": np.zeros((2, 3))},
        {"a": np.zeros((1, 3, 1))},
        {"a": np.zeros((1, 1))},
        {"a": np.array([[0.0, math.nan, 0.0]])},
        {"a": np.array([[0.0, math.inf, 0.0]])},
        {"a": np.array([[-math.inf, 0.0, 0.0]])},
    ],
    ids=[
        "no output",
        "two outputs",
        "two rows",
        "a map",
        "no real class",
        "NaN",
        "endless",
        "endlessly not",
    ],
)
def test_an_answer_that_is_no_verdict_is_refused_naming_the_model(name, outputs):
    engines = _pair()
    engines[name].outputs = outputs
    with pytest.raises(VisionError, match=f"'{name}'"):
        Liveness(engines).score(FRAME, _face())


def test_a_single_value_is_no_verdict_however_low():
    # Its softmax is 1 whatever it says: every photograph would be alive.
    engine = _Engine([-30.0], meta={**NEAR, "real_class": 0})
    with pytest.raises(VisionError, match="'near'"):
        Liveness({"near": engine}).score(FRAME, _face())


@pytest.mark.parametrize("name", ["near", "wide"])
@pytest.mark.parametrize("key", ["size", "crop_scale", "color_order", "real_class"])
def test_a_bundle_lacking_a_setting_is_refused_at_once_by_name(name, key):
    engines = _pair()
    engines[name].meta = {k: v for k, v in engines[name].meta.items() if k != key}
    with pytest.raises(ValueError, match=f"'{name}'.*no '{key}'"):
        Liveness(engines)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("color_order", "BGR"),
        ("crop_scale", 0),
        ("crop_scale", -2.7),
        ("crop_scale", math.nan),
        ("crop_scale", math.inf),
        ("real_class", -1),
        ("real_class", 1.0),
        ("real_class", True),
        ("crop_scale", None),
        ("crop_scale", [2.7]),
        ("crop_scale", True),
        ("crop_scale", "2.7"),
        ("size", 80),
        ("size", None),
        ("size", "80"),
        ("size", [80]),
        ("size", [80, 80, 3]),
        ("size", [0, 80]),
        ("size", [80, -1]),
        ("size", [80.0, 80]),
        ("size", [80, True]),
    ],
)
def test_a_setting_that_means_nothing_is_refused_by_name(key, value):
    engines = _pair(wide=_Engine(meta={**WIDE, key: value}))
    with pytest.raises(ValueError, match=f"'wide'.*{key}"):
        Liveness(engines)


def test_an_ensemble_of_no_models_is_refused():
    with pytest.raises(ValueError, match="no models"):
        Liveness({})


def test_a_model_taken_out_of_the_callers_dict_is_still_asked():
    engines = _pair()
    liveness = Liveness(engines)
    del engines["wide"]
    assert liveness.score(FRAME, _face()) == pytest.approx(0.7)


@pytest.mark.parametrize(
    "box",
    [
        (200, 40, 20, 30),
        (-20, 40, 20, 30),
        (80, 120, 20, 30),
        (80, -30, 20, 30),
    ],
    ids=["right", "left", "below", "above"],
)
def test_a_face_wholly_outside_the_frame_is_refused(box):
    # Shifting the crop back in would judge whatever else is standing there.
    engines = _pair()
    with pytest.raises(ValueError, match="outside the frame"):
        Liveness(engines).score(FRAME, _face(box))
    assert not engines["near"].fed


@pytest.mark.parametrize(
    "box",
    [
        (80, 40, 0, 30),
        (80, 40, 20, -30),
        (math.nan, 40, 20, 30),
        (80, 40, math.inf, 30),
    ],
    ids=["no width", "negative height", "NaN", "endless width"],
)
def test_a_box_that_is_no_box_is_refused(box):
    with pytest.raises(ValueError, match="must have a size"):
        Liveness(_pair()).score(FRAME, _face(box))


def test_a_frame_of_the_wrong_dtype_is_the_callers_mistake():
    with pytest.raises(ValueError, match="frame dtype"):
        Liveness(_pair()).score(FRAME.astype(np.float32), _face())
