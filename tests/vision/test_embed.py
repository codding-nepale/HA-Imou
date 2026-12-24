"""Turning a face into a vector, with the network stood in for by a fixed array.

What is under test is everything around the network: the crop it is fed, how
the face was brought upright into it, and what is refused on the way out.

The frames are ramps, blue counting the columns and green the rows, so a pixel
of the crop says where in the frame it was read from. Neither the frame nor the
crop is square, and no two of the five points mirror each other.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.embed import Embedder, similarity

WIDTH, HEIGHT = 40, 48  # of the crop
# Right eye, left eye, nose, right and left corners of the mouth, in the crop.
REFERENCE = np.array(
    [[10.0, 14.0], [27.0, 16.0], [21.0, 25.0], [12.0, 33.0], [29.0, 36.0]]
)
META = {
    "size": [WIDTH, HEIGHT],
    "reference_points": REFERENCE.tolist(),
    "color_order": "bgr",
}
STUB_FEATURES = 6
RED = 7

FRAME = np.empty((120, 200, 3), dtype=np.uint8)
FRAME[..., 0] = np.arange(200)
FRAME[..., 1] = np.arange(120)[:, None]
FRAME[..., 2] = RED

# The crop's own pixel grid: the column and the row of each pixel.
U, V = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))


class _Engine:
    """An engine whose network answers the same whatever it is shown."""

    inputs = ["data"]

    def __init__(
        self, output: Any = None, *, meta: dict[str, Any] = META
    ) -> None:
        self.meta = meta
        self.fed: list[dict[str, np.ndarray]] = []
        if output is None:
            output = [3.0, 4.0, 0.0, 0.0, 0.0, 0.0]
        self.outputs = {"fc1": np.array([output], dtype=np.float32)}

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self.fed.append(feeds)
        return self.outputs


def _face(landmarks: Any, box: tuple[int, int, int, int] = (50, 30, 60, 70)) -> Face:
    return Face(box=box, score=0.9, landmarks=np.array(landmarks, np.float32))


def _turned(degrees: float, scale: float = 1.6) -> np.ndarray:
    """The 2x2 matrix that grows by ``scale`` and turns by ``degrees``."""
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    return scale * np.array([[cos, -sin], [sin, cos]])


def _crop(landmarks: Any, frame: np.ndarray = FRAME, **meta: Any) -> np.ndarray:
    """What the network is fed for these landmarks, ``(3, height, width)``."""
    engine = _Engine(meta={**META, **meta})
    Embedder(engine).vector(frame, _face(landmarks))
    (feeds,) = engine.fed
    assert feeds["data"].dtype == np.float32
    assert feeds["data"].shape == (1, 3, HEIGHT, WIDTH)
    return feeds["data"][0]


VALID = REFERENCE + (60, 30)


@pytest.mark.parametrize("degrees", [0, 30, -100, 180])
def test_the_crop_is_aligned_on_the_five_points_before_it_is_read(degrees):
    # A face as the reference has it, but larger, turned and moved. Undoing
    # that means crop pixel (u, v) is read from where (u, v) was carried to.
    matrix = _turned(degrees)
    shift = np.array([100.0, 60.0]) - matrix @ [19.5, 23.5]
    blue, green, red = _crop(REFERENCE @ matrix.T + shift)
    x = matrix[0, 0] * U + matrix[0, 1] * V + shift[0]
    y = matrix[1, 0] * U + matrix[1, 1] * V + shift[1]
    assert_allclose(blue, x, atol=1e-3)
    assert_allclose(green, y, atol=1e-3)
    assert_allclose(red, RED, atol=1e-3)


def test_a_face_no_similarity_fits_is_neither_sheared_nor_stretched():
    # Stretched across and sheared: an affine transform would undo both and
    # show the network a face of other proportions than the one there.
    landmarks = REFERENCE @ np.array([[2.0, 0.0], [0.5, 1.2]]) + (50, 30)
    # The best similarity from the crop's points to these, by Umeyama's way.
    from_mean, to_mean = REFERENCE.mean(axis=0), landmarks.mean(axis=0)
    centred, moved = REFERENCE - from_mean, landmarks - to_mean
    forward = moved.T @ centred
    u, _, vt = np.linalg.svd(forward)
    rotation = u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt
    # Fitted the other way, landmarks onto reference, as the crop is defined.
    scale = np.trace(rotation.T @ forward) / (moved**2).sum()
    inverse = rotation / scale
    pixels = np.stack([U, V], axis=-1) - from_mean
    expected = pixels @ inverse.T + to_mean
    blue, green, _ = _crop(landmarks)
    assert_allclose(blue, expected[..., 0], atol=1e-3)
    assert_allclose(green, expected[..., 1], atol=1e-3)


@pytest.mark.parametrize(
    ("order", "channels"), [("bgr", (0, 1, 2)), ("rgb", (2, 1, 0))]
)
def test_the_network_is_fed_the_bundles_colour_order(order, channels):
    crop = _crop(VALID, color_order=order)
    for channel, source in zip(crop, channels):
        assert_array_equal(channel, _crop(VALID)[source])
    # Red is the constant, so it says which end it went in at.
    assert_array_equal(crop[2 if order == "bgr" else 0], RED)


def test_a_face_off_the_top_left_is_padded_with_black():
    # Crop pixel (u, v) is read from (u - 12.5, v - 9.25).
    face = _face(REFERENCE - (12.5, 9.25), box=(-20, -15, 100, 100))
    engine = _Engine()
    vector = Embedder(engine).vector(FRAME, face)
    assert vector.ndim == 1 and vector.size == STUB_FEATURES
    blue, green, red = engine.fed[0]["data"][0]
    assert red.shape == (HEIGHT, WIDTH)
    assert_array_equal(red[:, :12], 0)
    assert_array_equal(red[:9], 0)
    # Halfway between the frame's first column and the black beside it.
    assert_allclose(red[10:, 12], RED / 2)
    assert_allclose(red[10:, 13:], RED)
    assert_allclose(blue[10:, 13:], U[10:, 13:] - 12.5)
    assert_allclose(green[10:, 13:], V[10:, 13:] - 9.25)


def test_a_face_off_the_bottom_right_is_padded_with_black():
    # Crop pixel (u, v) is read from (u + 175.5, v + 90.25); the last column
    # of the frame is 199 and its last row 119.
    blue, green, red = _crop(REFERENCE + (175.5, 90.25))
    assert_array_equal(red[:, 25:], 0)
    assert_array_equal(red[30:], 0)
    assert_allclose(red[:29, :24], RED)
    # Halfway past the last column, and a quarter of the way past the last row.
    assert_allclose(red[:29, 24], RED / 2)
    assert_allclose(red[29, :24], RED * 0.75)
    assert_allclose(blue[:29, :24], U[:29, :24] + 175.5)
    assert_allclose(green[:29, :24], V[:29, :24] + 90.25)


# A point far enough out to overflow an integer only warns, so warnings count.
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "shift", [(500, 30), (60, -300), (1e30, 30)], ids=["right", "above", "afar"]
)
def test_a_face_with_nothing_of_the_frame_in_it_is_refused(shift):
    # Every such crop is the same black, and would match every other.
    with pytest.raises(ValueError, match="outside the frame"):
        _crop(REFERENCE + shift)


@pytest.mark.parametrize(
    "landmarks",
    [
        [*VALID[:4].tolist(), [math.nan, 50.0]],
        [*VALID[:4].tolist(), [math.inf, 50.0]],
        [[80.0, 60.0]] * 5,
        VALID[:4],
        VALID.T,
    ],
    ids=["NaN", "endless", "all one point", "four", "transposed"],
)
def test_landmarks_nothing_can_be_aligned_on_are_refused(landmarks):
    with pytest.raises(ValueError, match="landmarks"):
        _crop(landmarks)


def test_a_frame_of_the_wrong_dtype_is_refused_by_name():
    with pytest.raises(ValueError, match="frame dtype"):
        _crop(VALID, FRAME.astype(np.float32))


def test_a_vector_comes_back_normalised():
    vector = Embedder(_Engine()).vector(FRAME, _face(VALID))
    assert vector.dtype == np.float32
    assert vector.shape == (STUB_FEATURES,)
    assert_allclose(vector, [0.6, 0.8, 0, 0, 0, 0], rtol=1e-6)


@pytest.mark.parametrize("value", [1e30, 1e-30], ids=["huge", "tiny"])
def test_a_vector_of_any_magnitude_is_normalised(value):
    # Its square leaves single precision, one way or the other.
    engine = _Engine([value] * 4)
    vector = Embedder(engine).vector(FRAME, _face(VALID))
    assert_allclose(vector, [0.5] * 4, rtol=1e-6)


@pytest.mark.parametrize(
    "output",
    [[0.0] * 6, [1.0, math.nan, 0.0], [1.0, -math.inf, 0.0]],
    ids=["all zeros", "NaN", "endless"],
)
def test_a_degenerate_vector_is_refused_rather_than_normalised(output):
    with pytest.raises(ValueError, match="degenerate"):
        Embedder(_Engine(output)).vector(FRAME, _face(VALID))


@pytest.mark.parametrize(
    "outputs",
    [
        {},
        {"fc1": np.ones((1, 4)), "other": np.ones((1, 4))},
        {"fc1": np.ones((2, 4))},
        {"fc1": np.ones((1, 4, 2))},
    ],
    ids=["none", "two outputs", "two vectors", "a map"],
)
def test_an_answer_that_is_not_one_vector_is_refused(outputs):
    engine = _Engine()
    engine.outputs = outputs
    with pytest.raises(ValueError, match="one vector"):
        Embedder(engine).vector(FRAME, _face(VALID))


@pytest.mark.parametrize("key", ["size", "reference_points", "color_order"])
def test_a_bundle_lacking_a_setting_is_refused_by_name(key):
    meta = {k: v for k, v in META.items() if k != key}
    with pytest.raises(ValueError, match=f"no '{key}'"):
        Embedder(_Engine(meta=meta))


@pytest.mark.parametrize(
    "points",
    [
        REFERENCE[:4].tolist(),
        REFERENCE.T.tolist(),
        [*REFERENCE[:4].tolist(), [math.nan, 1.0]],
        [[20.0, 20.0]] * 5,
    ],
    ids=["four", "transposed", "NaN", "all one point"],
)
def test_reference_points_nothing_can_be_aligned_to_are_refused(points):
    with pytest.raises(ValueError, match="reference_points"):
        Embedder(_Engine(meta={**META, "reference_points": points}))


def test_an_unknown_colour_order_is_refused_by_name():
    with pytest.raises(ValueError, match="color_order"):
        Embedder(_Engine(meta={**META, "color_order": "RGB"}))


def _unit(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def test_similarity_of_a_vector_with_itself_is_one():
    vector = Embedder(_Engine()).vector(FRAME, _face(VALID))
    assert similarity(vector, vector) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("other", "cosine"),
    [((1.0, 0.0), 0.6), ((0.8, -0.6), 0.0), ((-0.6, -0.8), -1.0)],
)
def test_similarity_is_the_cosine_of_the_angle_between(other, cosine):
    value = similarity(_unit(0.6, 0.8), _unit(*other))
    assert type(value) is float
    assert value == pytest.approx(cosine, abs=1e-6)


def test_similarity_never_leaves_the_range_of_a_cosine():
    # Within what counts as normalised, yet a hair long.
    long = np.array([1.00001, 0.0])
    assert similarity(long, long) == 1.0
    assert similarity(long, -long) == -1.0


@pytest.mark.parametrize(
    "vector",
    [
        _unit(3.0, 4.0),
        _unit(0.3, 0.4),
        _unit(0.0, 0.0),
        _unit(math.nan, 0.0),
        np.array([[0.6, 0.8]]),
    ],
    ids=["long", "short", "zero", "NaN", "two dimensions"],
)
def test_similarity_refuses_a_vector_that_is_not_normalised(vector):
    good = _unit(1.0, 0.0)
    with pytest.raises(ValueError, match="normalised"):
        similarity(vector, good)
    with pytest.raises(ValueError, match="normalised"):
        similarity(good, vector)


def test_similarity_refuses_vectors_of_two_lengths():
    with pytest.raises(ValueError, match="length"):
        similarity(_unit(1.0, 0.0), _unit(1.0, 0.0, 0.0))
