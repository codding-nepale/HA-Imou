"""Resize, checked against pixels placed by hand.

A resize that samples the wrong source pixel still answers with the right
shape, and every box the detector reads off it moves by a fraction of a
cell. So the images here are not square, no two of their values are equal,
and the two axes are grown by different amounts where that can tell them
apart.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from custom_components.imou_vd1_local.vision.ops import OPS

# What YuNet's two nodes say, cubic_coeff_a and all: opset 11 exporters write
# it whatever the mode.
_YUNET = {
    "mode": "nearest",
    "coordinate_transformation_mode": "asymmetric",
    "nearest_mode": "floor",
    "cubic_coeff_a": -0.75,
}
# Opset 11 had to fill the slot ahead of scales, and did so with nothing.
_NO_ROI = np.zeros(0, dtype=np.float32)


def _f32(values: object) -> np.ndarray:
    return np.array(values, dtype=np.float32)


# 1x1x2x3
_IMAGE = _f32([[[[1, 2, 3], [4, 5, 6]]]])


def test_nearest_repeats_each_pixel_down_and_across_by_its_own_scale():
    # Four across: on anything shorter, aligning the corners reads the same
    # pixels.
    # In double precision, which is not to be passed on.
    x = np.array([[[[1, 2, 3, 4], [5, 6, 7, 8]]]], dtype=np.float64)
    out = OPS["Resize"](x, None, _f32([1, 1, 2, 3]), attrs=_YUNET)
    # Twice down, three times across.
    assert_array_equal(
        out,
        [
            [
                [
                    [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
                    [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
                    [5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8],
                    [5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8],
                ]
            ]
        ],
    )
    assert out.dtype == np.float32


def test_the_empty_roi_of_an_older_export_is_read_as_no_roi():
    out = OPS["Resize"](_IMAGE, _NO_ROI, _f32([1, 1, 2, 2]), attrs=_YUNET)
    assert_array_equal(
        out,
        [
            [
                [
                    [1, 1, 2, 2, 3, 3],
                    [1, 1, 2, 2, 3, 3],
                    [4, 4, 5, 5, 6, 6],
                    [4, 4, 5, 5, 6, 6],
                ]
            ]
        ],
    )


def test_images_and_channels_are_kept_apart():
    x = np.arange(8, dtype=np.float32).reshape(2, 2, 1, 2)
    out = OPS["Resize"](x, None, _f32([1, 1, 1, 2]), attrs=_YUNET)
    assert_array_equal(
        out,
        [[[[0, 0, 1, 1]], [[2, 2, 3, 3]]], [[[4, 4, 5, 5]], [[6, 6, 7, 7]]]],
    )


def test_a_mode_left_out_is_nearest_as_onnx_has_it():
    attrs = {k: v for k, v in _YUNET.items() if k != "mode"}
    out = OPS["Resize"](_IMAGE, None, _f32([1, 1, 1, 2]), attrs=attrs)
    assert_array_equal(out, [[[[1, 1, 2, 2, 3, 3], [4, 4, 5, 5, 6, 6]]]])


def _refused(message: str, *inputs: np.ndarray | None, attrs=_YUNET) -> None:
    # The whole message: a shorter pattern would be met by another refusal.
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        OPS["Resize"](*inputs, attrs=attrs)


# None stands for the attribute left out, which then means ONNX's default.
@pytest.mark.parametrize(
    ("key", "value", "said"),
    [
        ("mode", "linear", "unsupported mode 'linear'"),
        ("mode", "cubic", "unsupported mode 'cubic'"),
        *(
            (
                "coordinate_transformation_mode",
                value,
                f"unsupported coordinate_transformation_mode {value!r}",
            )
            for value in (
                "half_pixel",
                "pytorch_half_pixel",
                "align_corners",
                "tf_half_pixel_for_nn",
                "tf_crop_and_resize",
            )
        ),
        (
            "coordinate_transformation_mode",
            None,
            "unsupported coordinate_transformation_mode 'half_pixel'",
        ),
        *(
            ("nearest_mode", value, f"unsupported nearest_mode {value!r}")
            for value in ("ceil", "round_prefer_floor", "round_prefer_ceil")
        ),
        ("nearest_mode", None, "unsupported nearest_mode 'round_prefer_floor'"),
        ("cubic_coeff_a", -0.5, "unsupported cubic_coeff_a -0.5"),
        ("exclude_outside", 1, "unsupported attribute 'exclude_outside'"),
        ("antialias", 1, "unsupported attribute 'antialias'"),
        ("axes", [2, 3], "unsupported attribute 'axes'"),
    ],
)
def test_any_other_way_of_resizing_is_refused_by_name(key, value, said):
    attrs = {k: v for k, v in _YUNET.items() if k != key}
    if value is not None:
        attrs[key] = value
    _refused(f"Resize: {said}", _IMAGE, None, _f32([1, 1, 2, 2]), attrs=attrs)


def test_a_region_of_interest_is_refused():
    roi = _f32([0, 0, 0, 0, 1, 1, 1, 1])
    _refused(
        "Resize: unsupported input roi", _IMAGE, roi, _f32([1, 1, 2, 2])
    )


@pytest.mark.parametrize(
    "inputs",
    [
        (None, None, np.array([1, 1, 4, 6])),
        (_NO_ROI, _NO_ROI, np.array([1, 1, 4, 6])),
        (None, _f32([1, 1, 2, 2]), np.array([1, 1, 4, 6])),
    ],
    ids=["alone", "beside empty scales", "beside scales"],
)
def test_output_sizes_are_refused(inputs):
    _refused("Resize: unsupported input sizes", _IMAGE, *inputs)


@pytest.mark.parametrize("inputs", [(), (None,), (None, None)])
def test_a_resize_without_scales_is_refused(inputs):
    _refused("Resize: no scales", _IMAGE, *inputs)


@pytest.mark.parametrize(
    "scales",
    [
        [1, 1, 1.5, 2],
        [1, 1, 2, 1.5],
        [1, 1, 0.5, 2],
        [1, 1, 2, 0],
        [1, 1, -2, 2],
        [1, 1, np.nan, 2],
        [1, 1, 2, np.inf],
        [2, 1, 2, 2],
        [1, 2, 2, 2],
    ],
)
def test_only_whole_growth_of_height_and_width_is_done(scales):
    scales = _f32(scales)
    _refused(
        f"Resize: unsupported scales {scales.tolist()}", _IMAGE, None, scales
    )


@pytest.mark.parametrize("scales", [[2, 2], [1, 1, 2, 2, 2]])
def test_scales_that_are_not_one_per_axis_are_refused(scales):
    _refused(
        f"Resize: scales of shape ({len(scales)},) for an image of shape "
        "(1, 1, 2, 3)",
        _IMAGE,
        None,
        _f32(scales),
    )


# With a scale for each of four axes, so that only the image is at fault.
@pytest.mark.parametrize("shape", [(1, 2, 3), (1, 1, 2, 3, 1)])
def test_anything_but_a_batch_of_images_is_refused(shape):
    _refused(
        f"Resize: scales of shape (4,) for an image of shape {shape}",
        np.zeros(shape, dtype=np.float32),
        None,
        _f32([1, 1, 2, 2]),
    )
