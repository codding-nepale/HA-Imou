"""Pooling, normalisation and matrix products, checked against sums by hand.

Each of these answers plausibly when it reads the wrong axis, drops a
constant or swaps a pair. So windows, strides, images and matrices are
never square or symmetric along the thing a test is about.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from custom_components.imou_vd1_local.vision.ops import OPS


def _f32(values: object) -> np.ndarray:
    return np.array(values, dtype=np.float32)


# 1x1x4x5: taller windows than these, or swapped strides, give another shape.
_GRID = [
    [
        [
            [9, 1, 2, 3, 4],
            [5, 6, 7, 8, 0],
            [1, 2, 30, 4, 5],
            [6, 5, 4, 3, 44],
        ]
    ]
]


def test_max_pooling_takes_the_largest_of_each_window():
    attrs = {"kernel_shape": [2, 3], "strides": [1, 2]}
    out = OPS["MaxPool"](_f32(_GRID), attrs=attrs)
    # Two rows by three columns, one down and two across. Top left is the
    # largest of 9 1 2 / 5 6 7, its neighbour of 2 3 4 / 7 8 0, and so on.
    assert_array_equal(out, [[[[9, 8], [30, 30], [30, 44]]]])


def test_average_pooling_takes_the_mean_of_each_window():
    attrs = {"kernel_shape": [2, 3], "strides": [1, 2]}
    out = OPS["AveragePool"](_f32(_GRID), attrs=attrs)
    # The six sums are 30 24 / 51 54 / 48 90.
    assert_array_equal(out, [[[[5, 4], [8.5, 9], [8, 15]]]])


@pytest.mark.parametrize("op", ["MaxPool", "AveragePool"])
def test_pooling_moves_by_one_unless_told_otherwise(op):
    out = OPS[op](_f32([[[[2, 2, 2]]]]), attrs={"kernel_shape": [1, 2]})
    assert_array_equal(out, [[[[2, 2]]]])


@pytest.mark.parametrize("op", ["MaxPool", "AveragePool"])
def test_pooling_keeps_images_and_channels_apart(op):
    # 2 images of 2 channels, each a single value four times over.
    x = _f32([1, 2, 3, 4]).reshape(2, 2, 1, 1) * np.ones((1, 1, 2, 2), np.float32)
    out = OPS[op](x, attrs={"kernel_shape": [2, 2]})
    assert_array_equal(out, [[[[1]], [[2]]], [[[3]], [[4]]]])


def test_max_pooling_never_picks_its_own_padding():
    x = _f32([[[[-5, -6], [-7, -8]]]])
    # top 0, left 1, bottom 2, right 3: all four differ. Everything is below
    # zero, so padding with zeros would win every window it reaches.
    attrs = {"kernel_shape": [3, 4], "pads": [0, 1, 2, 3]}
    out = OPS["MaxPool"](x, attrs=attrs)
    assert_array_equal(out, [[[[-5, -5, -6], [-7, -7, -8]]]])


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        # Left out, the padding is not counted: top left is the four real
        # values, 120 / 4, and top right only 24 and 48.
        ({}, [[30, 30, 36], [42, 42, 48]]),
        ({"count_include_pad": 0}, [[30, 30, 36], [42, 42, 48]]),
        # Counted, every window is divided by its twelve places.
        ({"count_include_pad": 1}, [[10, 10, 6], [7, 7, 4]]),
    ],
)
def test_average_pooling_counts_its_padding_only_when_told_to(extra, expected):
    x = _f32([[[[12, 24], [36, 48]]]])
    attrs = {"kernel_shape": [3, 4], "pads": [0, 1, 2, 3], **extra}
    out = OPS["AveragePool"](x, attrs=attrs)
    assert_array_equal(out, [[expected]])


@pytest.mark.parametrize("op", ["MaxPool", "AveragePool"])
def test_pooling_accepts_the_defaults_written_out(op):
    attrs = {
        "kernel_shape": [1, 2],
        "auto_pad": "NOTSET",
        "ceil_mode": 0,
        "dilations": [1, 1],
    }
    out = OPS[op](_f32([[[[2, 2]]]]), attrs=attrs)
    assert_array_equal(out, [[[[2]]]])


def test_max_pooling_accepts_the_default_storage_order_written_out():
    attrs = {"kernel_shape": [1, 2], "storage_order": 0}
    out = OPS["MaxPool"](_f32([[[[2, 3]]]]), attrs=attrs)
    assert_array_equal(out, [[[[3]]]])


def test_max_pooling_refuses_the_other_storage_order():
    attrs = {"kernel_shape": [1, 2], "storage_order": 1}
    with pytest.raises(ValueError, match="MaxPool: unsupported storage_order 1"):
        OPS["MaxPool"](_f32([[[[2, 3]]]]), attrs=attrs)


@pytest.mark.parametrize("op", ["MaxPool", "AveragePool"])
@pytest.mark.parametrize(
    ("attrs", "message"),
    [
        ({}, "kernel_shape"),
        ({"auto_pad": "SAME_UPPER"}, "auto_pad 'SAME_UPPER'"),
        ({"ceil_mode": 1}, "ceil_mode"),
        ({"dilations": [2, 1]}, "dilations"),
        # A slice would take this as "backwards" and mirror the image.
        ({"strides": [1, -1]}, "strides"),
        # A window wholly on padding has neither a largest value nor a mean.
        ({"pads": [2, 0, 0, 0]}, "pads"),
        ({"pads": [0, 2, 0, 0]}, "pads"),
        ({"pads": [0, 0, 2, 0]}, "pads"),
        ({"pads": [0, 0, 0, 2]}, "pads"),
    ],
)
def test_a_pooling_node_it_cannot_honour_is_refused(op, attrs, message):
    if attrs:
        attrs = {"kernel_shape": [2, 2], **attrs}
    with pytest.raises(ValueError, match=message):
        OPS[op](np.zeros((1, 1, 3, 3), dtype=np.float32), attrs=attrs)


def test_global_average_pooling_averages_over_height_and_width():
    # 1x2x2x3: channels, height and width all matter differently.
    x = _f32([[[[1, 2, 3], [4, 5, 9]], [[10, 20, 30], [40, 50, 90]]]])
    out = OPS["GlobalAveragePool"](x, attrs={})
    # 24 / 6 and 240 / 6, each left as a 1x1 image.
    assert_array_equal(out, [[[[4]], [[40]]]])


def test_batch_normalisation_uses_the_running_statistics():
    # 1x2x2x2. Height equals the channel count, so statistics laid along the
    # rows would broadcast without complaint.
    x = _f32([[[[1, 3], [5, -1]], [[2, 5], [-1, 8]]]])
    scale, bias = _f32([4, 9]), _f32([100, 200])
    mean, var = _f32([1, 2]), _f32([3, 8])
    out = OPS["BatchNormalization"](
        x, scale, bias, mean, var, attrs={"epsilon": 1.0, "momentum": 0.9}
    )
    # The roots are sqrt(3 + 1) = 2 and sqrt(8 + 1) = 3. First channel:
    # (x - 1) / 2 * 4 + 100. Second: (x - 2) / 3 * 9 + 200.
    assert_allclose(
        out,
        [[[[100, 104], [108, 96]], [[200, 209], [191, 218]]]],
        rtol=1e-6,
    )


def test_batch_normalisation_has_the_onnx_epsilon_by_default():
    one, zero = _f32([1]), _f32([0])
    x = _f32([[[[1]]]])
    out = OPS["BatchNormalization"](x, one, zero, zero, zero, attrs={})
    # 1 / sqrt(0 + 1e-5)
    assert_allclose(out, [[[[316.22777]]]], rtol=1e-6)


@pytest.mark.parametrize("position", range(4))
def test_batch_normalisation_refuses_a_statistic_short_of_channels(position):
    # One value would be spread over both channels and answered.
    statistics = [_f32([1, 1]) for _ in range(4)]
    statistics[position] = _f32([1])
    x = np.zeros((1, 2, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="channels"):
        OPS["BatchNormalization"](x, *statistics, attrs={})


def test_batch_normalisation_refuses_to_train():
    one = _f32([1])
    x = np.zeros((1, 1, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="training_mode"):
        OPS["BatchNormalization"](x, one, one, one, one, attrs={"training_mode": 1})
    OPS["BatchNormalization"](x, one, one, one, one, attrs={"training_mode": 0})


def test_gemm_honours_its_transpose_flags():
    # The product wanted is of [[1, 2, 3], [4, 5, 6]] (2x3) with
    # [[1, 0, 2, 0], [0, 1, 0, 3], [1, 1, 0, 0]] (3x4). Both are handed over
    # transposed.
    a = _f32([[1, 4], [2, 5], [3, 6]])
    b = _f32([[1, 0, 1], [0, 1, 1], [2, 0, 0], [0, 3, 0]])
    c = _f32([[1, 2, 3, 4], [5, 6, 7, 8]])
    out = OPS["Gemm"](
        a, b, c, attrs={"transA": 1, "transB": 1, "alpha": 2.0, "beta": 10.0}
    )
    # The product is [[4, 5, 2, 6], [10, 11, 8, 15]]; twice that, plus ten
    # times c.
    assert_array_equal(out, [[18, 30, 34, 52], [70, 82, 86, 110]])


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({}, [[19, 22], [43, 50]]),
        ({"transA": 1}, [[26, 30], [38, 44]]),
        ({"transB": 1}, [[17, 23], [39, 53]]),
    ],
)
def test_gemm_turns_only_the_matrix_it_is_told_to(attrs, expected):
    # Square and lopsided: turning the wrong one gives other numbers, not an
    # error.
    out = OPS["Gemm"](_f32([[1, 2], [3, 4]]), _f32([[5, 6], [7, 8]]), attrs=attrs)
    assert_array_equal(out, expected)


def test_gemm_takes_a_left_out_bias_as_nothing():
    a, b = _f32([[1, 2]]), _f32([[3], [4]])
    assert_array_equal(OPS["Gemm"](a, b, attrs={}), [[11]])
    assert_array_equal(OPS["Gemm"](a, b, None, attrs={"beta": 10.0}), [[11]])


def test_gemm_spreads_a_flat_bias_over_the_rows():
    a, b = _f32([[1], [2]]), _f32([[1, 10, 100]])
    out = OPS["Gemm"](a, b, _f32([1, 2, 3]), attrs={})
    assert_array_equal(out, [[2, 12, 103], [3, 22, 203]])


def test_gemm_refuses_a_bias_that_would_enlarge_the_answer():
    a, b = _f32([[1]]), _f32([[1]])
    with pytest.raises(ValueError):
        OPS["Gemm"](a, b, _f32([1, 2]), attrs={})


def test_gemm_refuses_anything_but_matrices():
    # Transposing three axes reverses them all, which is not what is meant.
    cube = np.ones((2, 2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="Gemm"):
        OPS["Gemm"](cube, cube, attrs={"transA": 1})


def test_matmul_multiplies_in_order_and_broadcasts_over_batches():
    a = _f32([[[1, 2, 3], [4, 5, 6]]])  # 1x2x3
    b = _f32([[[1], [0], [0]], [[0], [0], [1]]])  # 2x3x1
    out = OPS["MatMul"](a, b, attrs={})
    # The first of the two picks a's first column, the second its last.
    assert_array_equal(out, [[[1], [4]], [[3], [6]]])


@pytest.mark.parametrize(
    ("op", "inputs", "attrs"),
    [
        ("MaxPool", [[[[[1.0]]]]], {"kernel_shape": [1, 1]}),
        ("AveragePool", [[[[[1.0]]]]], {"kernel_shape": [1, 1]}),
        ("GlobalAveragePool", [[[[[1.0]]]]], {}),
        ("BatchNormalization", [[[1.0]], [1.0], [1.0], [1.0], [1.0]], {}),
        ("Gemm", [[[1.0]], [[1.0]]], {}),
        ("MatMul", [[[1.0]], [[1.0]]], {}),
    ],
)
def test_these_operators_answer_in_single_precision(op, inputs, attrs):
    arrays = [np.array(values) for values in inputs]
    assert OPS[op](*arrays, attrs=attrs).dtype == np.float32
