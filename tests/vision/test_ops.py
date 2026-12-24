"""The operators a converted model is run with, checked against sums done by hand."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from custom_components.imou_vd1_local.vision.ops import OPS


def _f32(values: object) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _ints(*values: int) -> np.ndarray:
    """Shapes, pads and slice bounds reach an operator as int64 tensors."""
    return np.array(values, dtype=np.int64)


def test_relu_zeroes_what_is_negative_and_leaves_the_rest():
    out = OPS["Relu"](_f32([-3.0, 0.0, 2.5]), attrs={})
    assert_array_equal(out, [0.0, 0.0, 2.5])


def test_prelu_scales_the_negative_side_per_channel():
    x = _f32([[[[-2.0]], [[-4.0]]]])  # 1x2x1x1
    out = OPS["PRelu"](x, _f32([0.1, 0.25]), attrs={})
    assert_allclose(out, [[[[-0.2]], [[-1.0]]]])


def test_prelu_keeps_a_slope_on_its_channel_in_a_wide_image():
    # As wide as it has channels, so a slope taken along the width would
    # broadcast without complaint and be wrong.
    x = _f32([[[[-2.0, -4.0]], [[-8.0, 6.0]]]])  # 1x2x1x2
    out = OPS["PRelu"](x, _f32([0.5, 0.25]), attrs={})
    assert_array_equal(out, [[[[-1.0, -2.0]], [[-2.0, 6.0]]]])


def test_prelu_takes_a_slope_already_shaped_for_the_channels():
    x = _f32([[[[-2.0]], [[-4.0]]]])
    out = OPS["PRelu"](x, _f32([[[0.5]], [[0.25]]]), attrs={})
    assert_array_equal(out, [[[[-1.0]], [[-1.0]]]])


def test_sigmoid_maps_to_probabilities_without_overflowing():
    # 1.0986123 is ln 3, whose sigmoid is 3 / (3 + 1).
    x = _f32([-1000.0, 0.0, 1.0986123, 1000.0])
    with np.errstate(over="raise"):
        out = OPS["Sigmoid"](x, attrs={})
    assert_allclose(out, [0.0, 0.5, 0.75, 1.0])


def test_softmax_is_taken_on_the_named_axis_and_is_stable():
    x = _f32([[1000.0, 1000.0]])  # overflows naively
    assert_allclose(OPS["Softmax"](x, attrs={"axis": 1}), [[0.5, 0.5]])


def test_softmax_along_the_first_axis_shares_out_each_column():
    # Both columns are (0, ln 3) and each row is level, so any other axis
    # would answer in halves.
    x = _f32([[0.0, 0.0], [1.0986123, 1.0986123]])
    out = OPS["Softmax"](x, attrs={"axis": 0})
    assert_allclose(out, [[0.25, 0.25], [0.75, 0.75]], rtol=1e-6)


def test_softmax_without_an_axis_takes_the_last_one():
    x = _f32([[[0.0, 1.0986123]], [[0.0, 1.0986123]]])  # 2x1x2
    out = OPS["Softmax"](x, attrs={})
    assert_allclose(out, [[[0.25, 0.75]], [[0.25, 0.75]]], rtol=1e-6)


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("Add", [[12.0, 24.0], [32.0, 44.0]]),
        ("Sub", [[8.0, 16.0], [28.0, 36.0]]),
        ("Mul", [[20.0, 80.0], [60.0, 160.0]]),
        ("Div", [[5.0, 5.0], [15.0, 10.0]]),
    ],
)
def test_arithmetic_keeps_its_operand_order_and_broadcasts(op, expected):
    a = _f32([[10.0, 20.0], [30.0, 40.0]])
    b = _f32([2.0, 4.0])
    assert_array_equal(OPS[op](a, b, attrs={}), expected)


def test_concat_joins_any_number_of_inputs_along_its_axis():
    out = OPS["Concat"](
        _f32([[1.0], [2.0]]),
        _f32([[3.0], [4.0]]),
        _f32([[5.0], [6.0]]),
        attrs={"axis": 1},
    )
    assert_array_equal(out, [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])


def test_concat_on_the_first_axis_stacks_the_rows():
    out = OPS["Concat"](_f32([[1.0, 2.0]]), _f32([[3.0, 4.0]]), attrs={"axis": 0})
    assert_array_equal(out, [[1.0, 2.0], [3.0, 4.0]])


def test_reshape_reads_a_minus_one_as_the_remainder():
    out = OPS["Reshape"](np.zeros((2, 3, 4), np.float32), _ints(2, -1), attrs={})
    assert out.shape == (2, 12)


def test_reshape_reads_a_zero_as_the_dimension_it_already_had():
    out = OPS["Reshape"](np.zeros((2, 3, 4), np.float32), _ints(0, -1, 2), attrs={})
    assert out.shape == (2, 6, 2)


def test_reshape_refuses_a_zero_with_no_dimension_to_copy():
    with pytest.raises(ValueError, match="dimension"):
        OPS["Reshape"](np.zeros((2, 3), np.float32), _ints(2, 3, 0), attrs={})


def test_reshape_takes_a_zero_literally_when_told_to():
    out = OPS["Reshape"](
        np.zeros((0, 3), np.float32), _ints(3, 0), attrs={"allowzero": 1}
    )
    assert out.shape == (3, 0)


def test_transpose_reorders_the_axes_as_named():
    x = _f32([[[1.0, 2.0], [3.0, 4.0]]])  # 1x2x2
    out = OPS["Transpose"](x, attrs={"perm": [2, 0, 1]})
    assert_array_equal(out, [[[1.0, 3.0]], [[2.0, 4.0]]])


def test_transpose_without_an_order_reverses_the_axes():
    out = OPS["Transpose"](np.zeros((2, 3, 4), np.float32), attrs={})
    assert out.shape == (4, 3, 2)


@pytest.mark.parametrize(
    ("attrs", "shape"),
    [
        ({}, (2, 60)),
        ({"axis": 0}, (1, 120)),
        ({"axis": 2}, (6, 20)),
        ({"axis": -1}, (24, 5)),
    ],
)
def test_flatten_folds_into_two_dimensions_around_its_axis(attrs, shape):
    out = OPS["Flatten"](np.zeros((2, 3, 4, 5), np.float32), attrs=attrs)
    assert out.shape == shape


def test_clip_holds_values_between_its_bounds():
    out = OPS["Clip"](_f32([-1.0, 3.0, 9.0]), _f32(0.0), _f32(6.0), attrs={})
    assert_array_equal(out, [0.0, 3.0, 6.0])


def test_clip_leaves_open_the_side_whose_bound_was_omitted():
    x = _f32([-1.0, 3.0, 9.0])
    assert_array_equal(OPS["Clip"](x, None, _f32(6.0), attrs={}), [-1.0, 3.0, 6.0])
    assert_array_equal(OPS["Clip"](x, _f32(0.0), attrs={}), [0.0, 3.0, 9.0])


def test_slice_takes_its_bounds_on_the_axes_it_names():
    x = _f32([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]])
    out = OPS["Slice"](x, _ints(1), _ints(3), _ints(1), attrs={})
    assert_array_equal(out, [[1.0, 2.0], [5.0, 6.0]])


def test_slice_without_axes_or_steps_starts_from_the_first_axis():
    x = _f32([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    out = OPS["Slice"](x, _ints(1), _ints(100), attrs={})
    assert_array_equal(out, [[2.0, 3.0], [4.0, 5.0]])


def test_slice_walks_backwards_to_the_very_start_on_a_negative_step():
    # Exporters write "to the beginning" as the smallest int64.
    x = _f32([0.0, 1.0, 2.0, 3.0])
    lowest = np.iinfo(np.int64).min
    out = OPS["Slice"](x, _ints(-1), _ints(lowest), _ints(0), _ints(-2), attrs={})
    assert_array_equal(out, [3.0, 1.0])


def test_slice_refuses_bounds_that_do_not_pair_up():
    with pytest.raises(ValueError):
        OPS["Slice"](np.zeros((2, 2), np.float32), _ints(0, 0), _ints(1), attrs={})


def test_pad_reads_every_beginning_before_every_end():
    # One row above and two columns to the left, nothing after either.
    out = OPS["Pad"](_f32([[1.0, 2.0]]), _ints(1, 2, 0, 0), attrs={})
    assert_array_equal(out, [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0]])


def test_pad_fills_with_the_value_it_is_given():
    out = OPS["Pad"](_f32([1.0]), _ints(1, 1), _f32(7.0), attrs={"mode": "constant"})
    assert_array_equal(out, [7.0, 1.0, 7.0])


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("edge", [1.0, 1.0, 1.0, 2.0, 3.0]),
        ("reflect", [3.0, 2.0, 1.0, 2.0, 3.0]),
    ],
)
def test_pad_can_repeat_or_mirror_the_border(mode, expected):
    out = OPS["Pad"](_f32([1.0, 2.0, 3.0]), _ints(2, 0), attrs={"mode": mode})
    assert_array_equal(out, expected)


def test_pad_takes_widths_that_an_earlier_node_computed():
    # Whatever a node makes is single precision, the widths included.
    out = OPS["Pad"](_f32([1.0]), _f32([1.0, 2.0]), attrs={})
    assert_array_equal(out, [0.0, 1.0, 0.0, 0.0])


def test_pad_refuses_a_mode_it_does_not_know():
    with pytest.raises(ValueError, match="wrap"):
        OPS["Pad"](_f32([1.0]), _ints(1, 1), attrs={"mode": "wrap"})


def test_a_negative_axis_counts_from_the_end():
    a = _f32([[1.0], [2.0]])
    b = _f32([[3.0], [4.0]])
    assert_array_equal(
        OPS["Concat"](a, b, attrs={"axis": -1}), [[1.0, 3.0], [2.0, 4.0]]
    )

    x = _f32([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    out = OPS["Slice"](x, _ints(2), _ints(3), _ints(-1), attrs={})
    assert_array_equal(out, [[2.0], [5.0]])

    out = OPS["Softmax"](_f32([[0.0, 1.0986123]]), attrs={"axis": -1})
    assert_allclose(out, [[0.25, 0.75]], rtol=1e-6)


@pytest.mark.parametrize(
    ("op", "inputs"),
    [
        ("Relu", [[1.0]]),
        ("PRelu", [[1.0], [0.5]]),
        ("Sigmoid", [[1.0]]),
        ("Softmax", [[1.0]]),
        ("Add", [[1.0], [1.0]]),
        ("Sub", [[1.0], [1.0]]),
        ("Mul", [[1.0], [1.0]]),
        ("Div", [[1.0], [1.0]]),
        ("Concat", [[1.0], [1.0]]),
        ("Reshape", [[1.0], [1]]),
        ("Transpose", [[1.0]]),
        ("Flatten", [[[1.0]]]),
        ("Clip", [[1.0]]),
        ("Slice", [[1.0], [0], [1]]),
        ("Pad", [[1.0], [0, 0]]),
    ],
)
def test_every_operator_answers_in_single_precision(op, inputs):
    # Fed numpy's default double precision, which a careless operator would
    # pass straight on.
    arrays = [np.array(values) for values in inputs]
    attrs = {"axis": 0} if op == "Concat" else {}
    assert OPS[op](*arrays, attrs=attrs).dtype == np.float32


def test_clip_refuses_bounds_written_the_old_way():
    # Before opset 11 the bounds were attributes. Passing over them would
    # hand the input back unclipped.
    with pytest.raises(ValueError, match="Clip: unsupported attribute 'max', 'min'"):
        OPS["Clip"](_f32([9.0]), attrs={"min": 0.0, "max": 6.0})


@pytest.mark.parametrize("op", sorted(OPS))
def test_no_operator_passes_over_an_attribute_it_does_not_know(op):
    with pytest.raises(ValueError, match=f"{op}: unsupported attribute 'surprise'"):
        OPS[op](_f32([1.0]), attrs={"surprise": 1})


# How many of each operator's inputs it cannot do without, written out from
# ONNX rather than read off the code under test. Concat takes any number, all
# of them needed, so it is checked with two.
_REQUIRED = {
    "Relu": 1,
    "PRelu": 2,
    "Sigmoid": 1,
    "Softmax": 1,
    "Add": 2,
    "Sub": 2,
    "Mul": 2,
    "Div": 2,
    "Concat": 2,
    "Reshape": 2,
    "Transpose": 1,
    "Flatten": 1,
    "Clip": 1,
    "Slice": 3,
    "Pad": 2,
    "Conv": 2,
    "MaxPool": 1,
    "AveragePool": 1,
    "GlobalAveragePool": 1,
    "BatchNormalization": 5,
    "Gemm": 2,
    "MatMul": 2,
    # roi, scales and sizes are each optional in ONNX.
    "Resize": 1,
}


def test_every_operator_has_its_required_inputs_listed():
    assert set(_REQUIRED) == set(OPS)


@pytest.mark.parametrize(
    ("op", "slot"),
    [(op, slot) for op, count in _REQUIRED.items() for slot in range(count)],
)
def test_a_null_in_a_required_input_is_refused_by_name(op, slot):
    inputs: list = [_f32([[1.0]])] * _REQUIRED[op]
    inputs[slot] = None
    with pytest.raises(ValueError, match=f"{op}: input {slot} is required"):
        OPS[op](*inputs, attrs={})


@pytest.mark.parametrize("op", sorted(_REQUIRED))
def test_a_required_input_left_off_the_end_is_refused_by_name(op):
    # Concat has no fixed count, so only none at all is too few for it.
    given = 0 if op == "Concat" else _REQUIRED[op] - 1
    with pytest.raises(ValueError, match=f"{op}: input {given} is required"):
        OPS[op](*[_f32([[1.0]])] * given, attrs={})


def test_a_concat_without_its_axis_is_refused():
    with pytest.raises(ValueError, match="Concat: no axis"):
        OPS["Concat"](_f32([1.0]), _f32([2.0]), attrs={})


@pytest.mark.parametrize("op", sorted(OPS))
def test_a_null_attribute_is_refused_rather_than_read_as_every_axis(op):
    with pytest.raises(ValueError, match=f"{op}: null attribute 'axis'"):
        OPS[op](_f32([1.0]), attrs={"axis": None})
