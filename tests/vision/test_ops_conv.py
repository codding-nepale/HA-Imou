"""Convolution, checked against sums done by hand.

A convolution that reads its pads, strides or groups the wrong way round
still answers with plausible numbers. So nothing here is square, symmetric
or repeated along the thing a test is about: getting it wrong has to change
the answer.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from custom_components.imou_vd1_local.vision.ops import OPS


def _f32(values: object) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def test_a_plain_convolution_matches_a_hand_computed_result():
    x = _f32([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]])
    w = _f32([[[[1, 2], [3, 4]]]])
    out = OPS["Conv"](x, w, attrs={"kernel_shape": [2, 2]})
    # Top left: 1*1 + 2*2 + 4*3 + 5*4 = 37, and so on across and down. The
    # kernel is read as written, neither flipped nor transposed.
    assert_array_equal(out, [[[[37, 47], [67, 77]]]])
    assert out.dtype == np.float32


def test_a_kernel_wider_than_tall_is_laid_across_the_width():
    x = _f32([[[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]]])  # 1x1x3x4
    w = _f32([[[[1, 0, 2], [0, 3, 0]]]])  # 1x1x2x3
    out = OPS["Conv"](x, w, None, attrs={})
    # Top left: 1*1 + 3*2 + 6*3 = 25. One to the right: 2 + 4*2 + 7*3 = 31.
    # One down: 5 + 7*2 + 10*3 = 49, then 6 + 8*2 + 11*3 = 55.
    assert_array_equal(out, [[[[25, 31], [49, 55]]]])


def test_every_channel_of_a_window_meets_its_own_weights():
    x = _f32([[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]])  # 1x2x2x2
    w = _f32([[[[1, 10], [100, 1000]], [[2, 20], [200, 2000]]]])  # 1x2x2x2
    out = OPS["Conv"](x, w, attrs={})
    # First channel: 1 + 20 + 300 + 4000 = 4321. Second: 10 + 120 + 1400
    # + 16000 = 17530.
    assert_array_equal(out, [[[[21851]]]])


def test_images_of_a_batch_and_output_channels_stay_apart():
    x = _f32([[[[1, 2, 3], [4, 5, 6]]], [[[6, 5, 4], [3, 2, 1]]]])  # 2x1x2x3
    # The first kernel picks a window's top left, the second its bottom right.
    w = _f32([[[[1, 0], [0, 0]]], [[[0, 0], [0, 1]]]])
    out = OPS["Conv"](x, w, attrs={})
    assert_array_equal(
        out,
        [
            [[[1, 2]], [[5, 6]]],
            [[[6, 5]], [[2, 1]]],
        ],
    )


def test_padding_is_applied_on_each_of_the_four_sides_as_given():
    x = _f32([[[[1, 2], [3, 4]]]])
    w = _f32([[[[1]]]])  # hands the padded image back
    # top 0, left 1, bottom 2, right 3: all four differ, so any two read in
    # each other's place move the image or change its size.
    out = OPS["Conv"](x, w, attrs={"pads": [0, 1, 2, 3]})
    assert_array_equal(
        out,
        [
            [
                [
                    [0, 1, 2, 0, 0, 0],
                    [0, 3, 4, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                ]
            ]
        ],
    )


def test_a_stride_of_two_takes_every_other_position():
    # Two down and three across, unequal so that neither can pass for the
    # other. The pixel at row r, column c is 7r + c.
    x = np.arange(35, dtype=np.float32).reshape(1, 1, 5, 7)
    w = _f32([[[[1, 2], [3, 4]]]])
    out = OPS["Conv"](x, w, attrs={"strides": [2, 3]})
    # A window starting on pixel p sums to p + 2(p+1) + 3(p+7) + 4(p+8)
    # = 10p + 55, and the windows start on pixels 0, 3, 14 and 17.
    assert_array_equal(out, [[[[55, 85], [195, 225]]]])


def test_a_grouped_convolution_keeps_its_groups_apart():
    x = _f32([1, 2, 3, 4]).reshape(1, 4, 1, 1)
    # Two groups of two channels in, two channels out each.
    w = _f32([[1, 10], [100, 1000], [2, 3], [5, 7]]).reshape(4, 2, 1, 1)
    out = OPS["Conv"](x, w, attrs={"group": 2})
    # The first two kernels see channels 1 and 2: 1 + 20 and 100 + 2000.
    # The last two see channels 3 and 4: 6 + 12 and 15 + 28.
    assert_array_equal(out.ravel(), [21, 2100, 18, 43])


def test_a_depthwise_convolution_is_a_group_per_channel():
    x = _f32(
        [[[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]]]
    )  # 1x3x2x2
    w = _f32(
        [[[[1, 0], [0, 0]]], [[[0, 10], [0, 0]]], [[[0, 0], [100, 0]]]]
    )  # 3x1x2x2
    out = OPS["Conv"](x, w, attrs={"group": 3})
    # Each kernel picks one pixel of its own channel: 1, 6*10 and 11*100.
    assert_array_equal(out, [[[[1]], [[60]], [[1100]]]])


def test_a_dilated_convolution_spreads_its_kernel():
    # The pixel at row r, column c is 5r + c.
    x = np.arange(20, dtype=np.float32).reshape(1, 1, 4, 5)
    w = _f32([[[[1, 2], [3, 4]]]])
    out = OPS["Conv"](x, w, attrs={"dilations": [2, 3]})
    # The four taps are two rows and three columns apart, so a window on
    # pixel p sums to p + 2(p+3) + 3(p+10) + 4(p+13) = 10p + 88, for the
    # windows on pixels 0, 1, 5 and 6.
    assert_array_equal(out, [[[[88, 98], [138, 148]]]])


def test_the_bias_is_added_once_per_output_channel():
    # As many images as channels, so a bias taken along the batch would
    # broadcast without complaint.
    x = _f32([[[[1, 2, 3]]], [[[4, 5, 6]]]])  # 2x1x1x3
    w = _f32([1, 10]).reshape(2, 1, 1, 1)
    out = OPS["Conv"](x, w, _f32([100, 200]), attrs={})
    assert_array_equal(
        out,
        [
            [[[101, 102, 103]], [[210, 220, 230]]],
            [[[104, 105, 106]], [[240, 250, 260]]],
        ],
    )


def test_an_auto_pad_of_notset_is_the_default_and_is_accepted():
    x = _f32([[[[1, 2], [3, 4]]]])
    w = _f32([[[[2]]]])
    out = OPS["Conv"](x, w, attrs={"auto_pad": "NOTSET"})
    assert_array_equal(out, [[[[2, 4], [6, 8]]]])


# Most of these would otherwise be answered: by dropping a channel or a
# kernel, by spreading one bias over every channel, by taking the weights'
# word over the node's, or by reading the image backwards.
@pytest.mark.parametrize(
    ("channels", "w_shape", "bias", "attrs", "message"),
    [
        (5, (2, 2, 1, 1), None, {"group": 2}, "channels"),
        (4, (3, 2, 1, 1), None, {"group": 2}, "kernels"),
        (1, (2, 1, 1, 1), [1.0], {}, "bias"),
        (1, (1, 1, 2, 3), None, {"kernel_shape": [3, 2]}, "kernel_shape"),
        (1, (1, 1, 1, 1), None, {"auto_pad": "SAME_UPPER"}, "auto_pad 'SAME_UPPER'"),
        (1, (1, 1, 1, 1), None, {"auto_pad": "SAME_LOWER"}, "auto_pad 'SAME_LOWER'"),
        (1, (1, 1, 1, 1), None, {"auto_pad": "VALID"}, "auto_pad 'VALID'"),
        (1, (1, 1, 1, 1), None, {"strides": [-1, 1]}, "strides"),
        (1, (1, 1, 1, 1), None, {"dilations": [1, -1]}, "dilations"),
    ],
)
def test_a_node_that_disagrees_with_its_tensors_is_refused(
    channels, w_shape, bias, attrs, message
):
    x = np.zeros((1, channels, 3, 3), dtype=np.float32)
    w = np.zeros(w_shape, dtype=np.float32)
    b = None if bias is None else _f32(bias)
    with pytest.raises(ValueError, match=message):
        OPS["Conv"](x, w, b, attrs=attrs)


def test_a_full_sized_feature_map_is_convolved_within_two_seconds():
    # Sums written out as Python loops take many times this, and this is
    # where that shows before a doorbell does.
    x = np.ones((1, 32, 160, 160), dtype=np.float32)
    w = np.ones((32, 32, 3, 3), dtype=np.float32)
    start = time.perf_counter()
    out = OPS["Conv"](x, w, attrs={"pads": [1, 1, 1, 1]})
    elapsed = time.perf_counter() - start
    assert out.shape == (1, 32, 160, 160)
    assert out[0, 0, 80, 80] == 288  # 32 channels of nine ones
    assert elapsed < 2.0
