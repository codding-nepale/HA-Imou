"""The operators a converted model's graph is run with, in numpy.

Each entry of ``OPS`` takes a node's input arrays positionally, in the
order ONNX lists them, then the node's attributes as ``attrs``. An
optional input a model left out may be passed as ``None`` or not at all,
so it is always one with a default. An attribute left out means what ONNX
says it means. An attribute an operator does not act on is refused, since
passing over it would give numbers that look right and are not.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

Attrs = dict[str, Any]

OPS: dict[str, Callable[..., np.ndarray]] = {}


def _operator(
    name: str, *honoured: str
) -> Callable[[Callable[..., Any]], Callable[..., np.ndarray]]:
    """File a function in ``OPS``, to be given only what it can act on.

    ``honoured`` names the attributes it reads. Any other is an error: older
    opsets wrote as attributes what are now inputs, a Clip's bounds among
    them, and one the conversion missed must stop the model here.

    Its answer is brought to single precision. numpy widens to double on the
    slightest excuse, which would double what every later node has to hold
    and compute. Both are seen to here, once, so that no operator has to
    remember them.
    """

    def register(function: Callable[..., Any]) -> Callable[..., np.ndarray]:
        def run(*inputs: np.ndarray | None, attrs: Attrs) -> np.ndarray:
            unknown = sorted(set(attrs).difference(honoured))
            if unknown:
                keys = ", ".join(map(repr, unknown))
                raise ValueError(f"{name}: unsupported attribute {keys}")
            return np.asarray(function(*inputs, attrs=attrs), dtype=np.float32)

        OPS[name] = run
        return run

    return register


@_operator("Relu")
def _relu(x: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    return np.maximum(x, 0)


@_operator("PRelu")
def _prelu(x: np.ndarray, slope: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    # numpy lines a flat slope up with the last axis, the width of an image,
    # where these models mean one slope per channel.
    if slope.ndim == 1:
        slope = slope.reshape((-1,) + (1,) * (x.ndim - 2))
    return np.where(x < 0, x * slope, x)


@_operator("Sigmoid")
def _sigmoid(x: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    # 1 / (1 + exp(-x)), by way of its logarithm: the plain form overflows
    # for a strongly negative x.
    return np.exp(-np.logaddexp(0, -x))


@_operator("Softmax", "axis")
def _softmax(x: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    axis = attrs.get("axis", -1)
    # Taking the largest value off changes no ratio and keeps exp() in range,
    # which a model's last layer would otherwise leave.
    scaled = np.exp(x - x.max(axis=axis, keepdims=True))
    return scaled / scaled.sum(axis=axis, keepdims=True)


@_operator("Add")
def _add(a: np.ndarray, b: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    return a + b


@_operator("Sub")
def _sub(a: np.ndarray, b: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    return a - b


@_operator("Mul")
def _mul(a: np.ndarray, b: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    return a * b


@_operator("Div")
def _div(a: np.ndarray, b: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    return a / b


@_operator("Concat", "axis")
def _concat(*inputs: np.ndarray, attrs: Attrs) -> np.ndarray:
    return np.concatenate(inputs, axis=attrs["axis"])


@_operator("Reshape", "allowzero")
def _reshape(x: np.ndarray, shape: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    target = [int(size) for size in shape]
    # A zero stands for "as it was", unless the model says it means zero.
    # numpy already reads -1 the way ONNX does.
    if not attrs.get("allowzero"):
        for axis, size in enumerate(target):
            if size == 0:
                if axis >= x.ndim:
                    raise ValueError(f"no dimension {axis} to copy from {x.shape}")
                target[axis] = x.shape[axis]
    return x.reshape(target)


@_operator("Transpose", "perm")
def _transpose(x: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    return x.transpose(attrs.get("perm"))


@_operator("Flatten", "axis")
def _flatten(x: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    axis = attrs.get("axis", 1)
    # Both sizes are spelled out: numpy cannot infer a -1 in an empty array.
    return x.reshape(math.prod(x.shape[:axis]), math.prod(x.shape[axis:]))


@_operator("Clip")
def _clip(
    x: np.ndarray,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
    *,
    attrs: Attrs,
) -> np.ndarray:
    return np.clip(
        x,
        -np.inf if low is None else low,
        np.inf if high is None else high,
    )


@_operator("Slice")
def _slice(
    x: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    axes: np.ndarray | None = None,
    steps: np.ndarray | None = None,
    *,
    attrs: Attrs,
) -> np.ndarray:
    if axes is None:
        axes = range(len(starts))
    if steps is None:
        steps = [1] * len(starts)
    index = [slice(None)] * x.ndim
    # Python's slices already clamp a bound that overshoots, which ONNX
    # relies on to say "to the end".
    for axis, start, end, step in zip(axes, starts, ends, steps, strict=True):
        index[int(axis)] = slice(int(start), int(end), int(step))
    return x[tuple(index)]


# ONNX's names for these are numpy's too.
_PAD_MODES = ("constant", "edge", "reflect")


@_operator("Pad", "mode")
def _pad(
    x: np.ndarray,
    pads: np.ndarray,
    value: np.ndarray | None = None,
    *,
    attrs: Attrs,
) -> np.ndarray:
    mode = attrs.get("mode", "constant")
    if mode not in _PAD_MODES:
        raise ValueError(f"unknown pad mode: {mode!r}")
    # ONNX writes every axis's beginning, then every axis's end; numpy wants
    # them in pairs.
    widths = np.asarray(pads, dtype=np.int64).reshape(2, x.ndim).T
    if mode == "constant":
        fill = 0 if value is None else np.asarray(value).item()
        return np.pad(x, widths, constant_values=fill)
    return np.pad(x, widths, mode=mode)


@_operator("Conv", "strides", "pads", "dilations", "group", "kernel_shape")
def _conv(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None = None,
    *,
    attrs: Attrs,
) -> np.ndarray:
    group = attrs.get("group", 1)
    channels_out, channels_in, *kernel = w.shape
    # Each of these would be answered rather than raise: channels or kernels
    # left over after the last group are simply never reached, and a short
    # bias is spread over every channel.
    if x.shape[1] != channels_in * group:
        raise ValueError(
            f"Conv: {x.shape[1]} channels, where the weights take "
            f"{channels_in} in each of {group} group(s)"
        )
    if channels_out % group:
        raise ValueError(f"Conv: {channels_out} kernels for {group} groups")
    if b is not None and b.shape != (channels_out,):
        raise ValueError(f"Conv: bias of shape {b.shape} for {channels_out} kernels")
    if list(attrs.get("kernel_shape", kernel)) != kernel:
        raise ValueError(
            f"Conv: kernel_shape {attrs['kernel_shape']}, weights of {kernel}"
        )

    height, width = kernel
    stride_y, stride_x = attrs.get("strides", (1, 1))
    step_y, step_x = attrs.get("dilations", (1, 1))
    # A slice takes a negative step as "backwards" and hands back a mirrored
    # image.
    if min(stride_y, stride_x, step_y, step_x) < 1:
        raise ValueError("Conv: strides and dilations must be at least 1")
    # Every axis's beginning, then every axis's end, as for Pad.
    top, left, bottom, right = attrs.get("pads", (0, 0, 0, 0))
    padded = np.pad(x, ((0, 0), (0, 0), (top, bottom), (left, right)))

    # im2col: every window the kernel will rest on is laid out as a row, so
    # that the sums are one matrix product per group, which numpy hands to
    # BLAS. Summing them in Python would be far too slow for the one core
    # this is given. A dilated kernel is a wider window read with gaps.
    span = (step_y * (height - 1) + 1, step_x * (width - 1) + 1)
    windows = sliding_window_view(padded, span, axis=(2, 3))
    windows = windows[:, :, ::stride_y, ::stride_x, ::step_y, ::step_x]
    # Images, output rows and output columns pick the row; input channels and
    # the kernel's own two axes, in the weights' order, the column.
    windows = windows.transpose(0, 2, 3, 1, 4, 5)
    images, rows, columns = windows.shape[:3]

    per_group = channels_out // group
    products = []
    for index in range(group):
        own = slice(index * channels_in, (index + 1) * channels_in)
        patches = windows[:, :, :, own].reshape(
            images * rows * columns, channels_in * height * width
        )
        kernels = w[index * per_group : (index + 1) * per_group]
        products.append(patches @ kernels.reshape(per_group, patches.shape[1]).T)

    out = np.concatenate(products, axis=1)
    out = out.reshape(images, rows, columns, channels_out).transpose(0, 3, 1, 2)
    return out if b is None else out + b.reshape(-1, 1, 1)
