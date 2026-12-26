"""Finding faces, with the network stood in for by fixed arrays.

What is under test is everything around the network: what it is fed, how its
grid cells are decoded, which detections are kept, in what order, and in whose
pixels they come back. So neither the network's input nor any frame here is
square, and no frame is the network's size.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from custom_components.imou_vd1_local.vision.detect import Detector

SIZE = (96, 64)  # width, height
META = {
    "size": [96, 64],
    "strides": [8, 16, 32],
    "score_threshold": 0.5,
    "nms_threshold": 0.3,
    "color_order": "bgr",
}

# Reaches the network at a quarter of its size, 96x32, with 16 rows of padding
# above and below.
WIDE = np.zeros((128, 384, 3), dtype=np.uint8)
# Reaches it at a quarter too, 32x64, with 32 columns of padding either side.
TALL = np.zeros((256, 128, 3), dtype=np.uint8)

# Five points no two of which can be swapped unnoticed, as the network writes
# them: in strides, from the corner of the cell.
RAW_LANDMARKS = [0.0, 0.25, 1.0, 0.5, 0.5, 1.0, 0.25, 1.5, 1.25, 1.75]


class _Engine:
    """An engine whose network answers the same whatever it is shown."""

    inputs = ["input"]

    def __init__(self, *hits: dict[str, Any], meta: dict[str, Any] = META) -> None:
        self.meta = meta
        self.numpy_asked = 0
        self.plain = self
        self.fed: list[dict[str, np.ndarray]] = []
        self.outputs: dict[str, np.ndarray] = {}
        for stride in (8, 16, 32):
            cells = (SIZE[0] // stride) * (SIZE[1] // stride)
            for head, width in (("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10)):
                self.outputs[f"{head}_{stride}"] = np.zeros(
                    (1, cells, width), dtype=np.float32
                )
        for hit in hits:
            stride = hit["stride"]
            cell = hit["row"] * (SIZE[0] // stride) + hit["col"]
            for head in ("cls", "obj", "bbox", "kps"):
                self.outputs[f"{head}_{stride}"][0, cell] = hit[head]

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self.fed.append(feeds)
        return self.outputs

    def numpy_only(self) -> "_Engine":
        # A stand-in for the real one: a second engine over the same bundle.
        self.numpy_asked += 1
        return self.plain


def _hit(
    stride: int,
    col: int,
    row: int,
    *,
    size: tuple[float, float] = (1.0, 1.0),
    offset: tuple[float, float] = (0.0, 0.0),
    cls: float = 0.81,
    obj: float = 1.0,
) -> dict[str, Any]:
    """A cell that sees a face, ``size`` strides big, centred ``offset`` off."""
    return {
        "stride": stride,
        "col": col,
        "row": row,
        "cls": cls,
        "obj": obj,
        "bbox": [*offset, math.log(size[0]), math.log(size[1])],
        "kps": RAW_LANDMARKS,
    }


def _faces(frame: np.ndarray, *hits: dict[str, Any], **kwargs: Any) -> list[Any]:
    return Detector(_Engine(*hits), SIZE).faces(frame, **kwargs)


# Column 3, row 2 at stride 16: centred on (3.5, 2.25) strides, that is (56, 36)
# in the network's pixels, 2 strides wide and 1 tall: (40, 28, 32, 16).
ONE = _hit(16, 3, 2, size=(2.0, 1.0), offset=(0.5, 0.25))


def test_a_frame_with_no_detection_yields_no_face():
    assert _faces(WIDE) == []


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((128, 384), dtype=np.uint8),
        np.zeros((128, 384, 4), dtype=np.uint8),
        np.zeros((0, 384, 3), dtype=np.uint8),
        np.zeros((1, 128, 384, 3), dtype=np.uint8),
        None,
    ],
    ids=["grey", "with alpha", "empty", "batched", "missing"],
)
def test_a_frame_of_the_wrong_shape_is_refused_by_name(frame):
    with pytest.raises(ValueError, match="frame shape"):
        _faces(frame)


def test_a_frame_of_the_wrong_dtype_is_refused_by_name():
    with pytest.raises(ValueError, match="frame dtype"):
        _faces(WIDE.astype(np.float32))


@pytest.mark.parametrize(
    ("frame", "box"),
    [
        # x = (40 - 0) * 4, y = (28 - 16) * 4
        (WIDE, (160, 48, 128, 64)),
        # x = (40 - 32) * 4, y = (28 - 0) * 4
        (TALL, (32, 112, 128, 64)),
    ],
    ids=["padded above and below", "padded at the sides"],
)
def test_coordinates_come_back_in_the_frames_own_pixels(frame, box):
    (face,) = _faces(frame, ONE)
    assert face.box == box
    assert all(type(value) is int for value in face.box)


def test_each_axis_is_scaled_back_by_what_it_was_really_shrunk_by():
    # 200x3 fits at .48, which leaves 1.44 rows: one is what there is. So it
    # went in at .48 across but a third down, with 31 rows above it.
    (face,) = _faces(np.zeros((3, 200, 3), dtype=np.uint8), ONE)
    # (40, 28)-(72, 44): x / .48, (y - 31) * 3.
    assert face.box == (83, -9, 67, 48)
    assert_allclose(
        face.landmarks,
        [[100, 15], [400 / 3, 27], [350 / 3, 51], [325 / 3, 75], [425 / 3, 87]],
        rtol=1e-6,
    )


def test_the_five_landmarks_come_back_in_the_documented_order():
    (face,) = _faces(WIDE, ONE)
    # Right eye, left eye, nose, right and left corners of the mouth. Each is
    # (raw + cell) * 16 in the network's pixels, then off the padding and
    # times 4: x = (raw + 3) * 64, y = (raw + 2) * 64 - 64.
    assert_allclose(
        face.landmarks,
        [[192, 80], [256, 96], [224, 128], [208, 160], [272, 176]],
    )
    assert face.landmarks.shape == (5, 2)


def test_each_stride_has_its_own_grid_laid_row_by_row():
    # The last cell of the finest and of the coarsest grid, each in turn.
    (fine,) = _faces(WIDE, _hit(8, 11, 7))
    (coarse,) = _faces(WIDE, _hit(32, 2, 1))
    # Centre (88, 56), side 8; centre (64, 32), side 32.
    assert fine.box == (336, 144, 32, 32)
    assert coarse.box == (192, 0, 128, 128)


def test_a_box_running_off_the_frame_is_returned_as_decoded():
    (face,) = _faces(TALL, _hit(32, 0, 0, size=(2.0, 3.0)))
    # Centre (0, 0) in the network's pixels, 64 by 96: left of the padding and
    # above the frame.
    assert face.box == (-256, -192, 256, 384)


def test_the_score_is_the_geometric_mean_of_the_two_heads_held_to_one():
    (face,) = _faces(WIDE, _hit(16, 3, 2, cls=0.81, obj=0.64))
    assert face.score == pytest.approx(0.72)
    (face,) = _faces(WIDE, _hit(16, 3, 2, cls=1.5, obj=0.64))
    assert face.score == pytest.approx(0.8)
    assert _faces(WIDE, _hit(16, 3, 2, cls=-0.5, obj=-0.9)) == []


def test_the_threshold_is_the_bundles_unless_the_caller_gives_one():
    faint = _hit(16, 3, 2, cls=0.16)  # scores 0.4, under the bundle's 0.5
    assert _faces(WIDE, faint) == []
    assert len(_faces(WIDE, faint, threshold=0.3)) == 1
    assert _faces(WIDE, ONE, threshold=0.95) == []  # ONE scores 0.9


def test_a_bundle_without_a_threshold_is_refused_only_when_one_is_needed():
    meta = {k: v for k, v in META.items() if k != "score_threshold"}
    detector = Detector(_Engine(ONE, meta=meta), SIZE)
    assert len(detector.faces(WIDE, threshold=0.5)) == 1
    with pytest.raises(ValueError, match="score_threshold"):
        detector.faces(WIDE)


@pytest.mark.parametrize(
    "key", ["size", "strides", "nms_threshold", "color_order"]
)
def test_a_bundle_lacking_what_every_frame_needs_is_refused_at_once(key):
    meta = {k: v for k, v in META.items() if k != key}
    with pytest.raises(ValueError, match=key):
        Detector(_Engine(meta=meta), SIZE)


def test_an_input_size_the_strides_do_not_divide_is_refused():
    with pytest.raises(ValueError, match="stride"):
        Detector(_Engine(meta={**META, "size": [96, 48]}), (96, 48))


def test_outputs_that_do_not_fit_the_input_size_are_refused_by_name():
    with pytest.raises(ValueError, match="cls_8"):
        Detector(_Engine(meta={**META, "size": [64, 64]}), (64, 64)).faces(WIDE)


def test_a_size_other_than_the_bundles_runs_on_numpy():
    # The same two sides the other way round, and both divide by every stride.
    # The graph does not care -- its reshapes are `[1, -1, k]` -- but a fixed
    # session would refuse, fail once, and be given up for every other caller
    # of that engine. So this one asks for numpy up front.
    engine = _Engine()
    engine.plain = _Engine()

    detector = Detector(engine, (64, 96))

    assert engine.numpy_asked == 1
    assert detector._engine is engine.plain


def test_the_bundles_own_size_keeps_whatever_backend_it_had():
    engine = _Engine()
    engine.plain = _Engine()

    detector = Detector(engine, SIZE)

    assert engine.numpy_asked == 0
    assert detector._engine is engine


@pytest.mark.parametrize("order", ["BGR", "gbr", None])
def test_an_unknown_colour_order_is_refused_by_name(order):
    meta = {**META, "color_order": order}
    with pytest.raises(ValueError, match="color_order"):
        Detector(_Engine(meta=meta), SIZE)


@pytest.mark.parametrize(
    "hit",
    [
        {**_hit(8, 1, 3, cls=1.0), "bbox": [0.0, 0.0, math.nan, 0.0]},
        # exp of this overflows single precision.
        {**_hit(8, 1, 3, cls=1.0), "bbox": [0.0, 0.0, 0.0, 1000.0]},
        {**_hit(8, 1, 3, cls=1.0), "kps": [*RAW_LANDMARKS[:9], math.nan]},
    ],
    ids=["no width", "endless height", "no landmark"],
)
def test_a_detection_that_is_not_finite_stops_the_frame_by_name(hit):
    # Surer than the good face beside it, so that dropping it quietly or
    # letting it suppress the other would both show.
    with pytest.raises(ValueError, match="not finite"):
        _faces(WIDE, ONE, hit)


def test_overlapping_detections_of_one_face_collapse_to_the_surest():
    # The surer of the two is the smaller and comes later in the grid, so
    # that neither size nor position can stand in for the score.
    larger = _hit(16, 2, 2, size=(2.0, 2.0), cls=0.64)
    surer = _hit(16, 3, 2, size=(2.0, 1.5), offset=(-0.5, 0.0), cls=0.81)
    (face,) = _faces(WIDE, larger, surer)
    assert face.score == pytest.approx(0.9)
    assert face.box == (96, 16, 128, 96)


def test_how_much_overlap_makes_one_face_is_the_bundles_to_say():
    # 32x32 each, 16 apart: they share a third of their union.
    pair = (_hit(16, 2, 2, size=(2.0, 2.0)), _hit(16, 3, 2, size=(2.0, 2.0)))
    lenient = _Engine(*pair, meta={**META, "nms_threshold": 0.4})
    strict = _Engine(*pair, meta={**META, "nms_threshold": 0.3})
    assert len(Detector(lenient, SIZE).faces(WIDE)) == 2
    assert len(Detector(strict, SIZE).faces(WIDE)) == 1


def test_two_separate_faces_both_survive_and_the_larger_comes_first():
    # The larger is the less sure and the later in the grid, so that only
    # its area can put it first.
    small = _hit(8, 1, 3, cls=0.81)
    large = _hit(16, 4, 2, size=(2.0, 1.5), cls=0.49)
    faces = _faces(WIDE, small, large)
    assert [face.box for face in faces] == [(192, 16, 128, 96), (16, 16, 32, 32)]


def test_faces_of_one_size_come_surest_first():
    faint = _hit(8, 1, 2, cls=0.49)
    sure = _hit(8, 8, 2, cls=0.81)
    faces = _faces(WIDE, faint, sure)
    assert [face.score for face in faces] == [pytest.approx(0.9), pytest.approx(0.7)]


@pytest.mark.parametrize(
    ("order", "fed"),
    [("bgr", (10, 120, 250)), ("rgb", (250, 120, 10))],
)
def test_the_network_is_fed_the_letterboxed_frame_in_its_own_colour_order(
    order, fed
):
    # Blue 10, green 120, red 250, as every frame is.
    frame = np.empty((256, 128, 3), dtype=np.uint8)
    frame[:] = (10, 120, 250)
    engine = _Engine(meta={**META, "color_order": order})
    Detector(engine, SIZE).faces(frame)
    (feeds,) = engine.fed
    blob = feeds["input"]
    assert blob.dtype == np.float32
    assert blob.shape == (1, 3, 64, 96)
    # The pixels unscaled, in the middle.
    for channel, value in enumerate(fed):
        assert_array_equal(blob[0, channel, :, 32:64], value)
    assert_array_equal(blob[..., :32], 0)
    assert_array_equal(blob[..., 64:], 0)


def test_shrinking_blends_neighbouring_pixels_along_both_axes():
    # Twice the network's size, in two by two tiles of four distinct values:
    # every pixel the network gets is the mean of one tile.
    frame = np.tile(
        np.array([[0, 40], [80, 200]], dtype=np.uint8), (64, 96)
    )[..., None].repeat(3, axis=2)
    engine = _Engine()
    Detector(engine, SIZE).faces(frame)
    assert_array_equal(engine.fed[0]["input"], 80)


def test_a_sliver_of_a_frame_still_reaches_the_network():
    assert _faces(np.zeros((1, 1000, 3), dtype=np.uint8)) == []


@pytest.mark.parametrize(
    "heads",
    [{"cls": math.nan}, {"obj": math.nan}, {"cls": math.inf}],
    ids=["no cls", "no obj", "endless cls"],
)
def test_a_score_that_is_not_finite_stops_the_frame_by_name(heads):
    # Beside a good face, which must not come back as if all were well.
    with pytest.raises(ValueError, match="not finite"):
        _faces(WIDE, ONE, {**_hit(8, 1, 3), **heads})
