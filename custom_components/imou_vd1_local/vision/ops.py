"""The operators a converted model's graph is run with, in numpy.

Each entry of ``OPS`` takes a node's input arrays positionally, in the
order ONNX lists them, then the node's attributes as ``attrs``. An
optional input a model left out may be passed as ``None`` or not at all,
so it is always one with a default. An attribute left out means what ONNX
says it means. An attribute an operator does not act on is refused, since
passing over it would give numbers that look right and are not. So is a
``None`` where an operator cannot do without an input, and a ``None`` as the
value of an attribute, which numpy tends to read as "every axis".
"""

from __future__ import annotations

import inspect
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

    Which inputs it cannot do without is read off the function: those with no
    default, and every one of a ``*inputs``.
    """

    def register(function: Callable[..., Any]) -> Callable[..., np.ndarray]:
        positional = [
            parameter
            for parameter in inspect.signature(function).parameters.values()
            if parameter.kind is not parameter.KEYWORD_ONLY
        ]
        variadic = any(p.kind is p.VAR_POSITIONAL for p in positional)
        required = sum(
            p.default is p.empty and p.kind is not p.VAR_POSITIONAL
            for p in positional
        )

        def run(*inputs: np.ndarray | None, attrs: Attrs) -> np.ndarray:
            for key, value in attrs.items():
                if value is None:
                    raise ValueError(f"{name}: null attribute {key!r}")
            unknown = sorted(set(attrs).difference(honoured))
            if unknown:
                keys = ", ".join(map(repr, unknown))
                raise ValueError(f"{name}: unsupported attribute {keys}")
            needed = max(len(inputs), 1) if variadic else required
            for slot in range(needed):
                if slot >= len(inputs) or inputs[slot] is None:
                    raise ValueError(f"{name}: input {slot} is required")
            return np.asarray(function(*inputs, attrs=attrs), dtype=np.float32)

        OPS[name] = run
        return run

    return register


def _default_only(name: str, attrs: Attrs, key: str, default: Any) -> None:
    """Let through an attribute that only spells out what ONNX assumes.

    Exporters write defaults in full, so refusing the attribute outright
    would turn away graphs no different from ones that run. Any other value
    asks for something that is not done here.
    """
    value = attrs.get(key, default)
    if value != default:
        raise ValueError(f"{name}: unsupported {key} {value!r}")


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
    # ONNX gives it no default.
    if "axis" not in attrs:
        raise ValueError("Concat: no axis")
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


@_operator(
    "Conv", "strides", "pads", "dilations", "group", "kernel_shape", "auto_pad"
)
def _conv(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None = None,
    *,
    attrs: Attrs,
) -> np.ndarray:
    # The other values work pads out from the input's size, which is the
    # conversion's job.
    _default_only("Conv", attrs, "auto_pad", "NOTSET")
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


_POOL_ATTRS = ("kernel_shape", "strides", "pads", "auto_pad", "ceil_mode", "dilations")


def _pooling(
    name: str, x: np.ndarray, attrs: Attrs, fill: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lay out the windows of a 2-D pooling over ``x``, padded with ``fill``.

    Returns them as (images, channels, rows, columns, height, width), along
    with a (rows, columns, height, width) mask that is true wherever a window
    rests on the image itself and not on padding.
    """
    _default_only(name, attrs, "auto_pad", "NOTSET")
    _default_only(name, attrs, "ceil_mode", 0)
    _default_only(name, attrs, "dilations", [1, 1])
    if "kernel_shape" not in attrs:
        raise ValueError(f"{name}: no kernel_shape")
    height, width = attrs["kernel_shape"]
    stride_y, stride_x = attrs.get("strides", (1, 1))
    if min(stride_y, stride_x) < 1:
        raise ValueError(f"{name}: strides must be at least 1")
    # Every axis's beginning, then every axis's end, as for Conv.
    top, left, bottom, right = attrs.get("pads", (0, 0, 0, 0))
    # Padding as wide as the window leaves some window nothing of the image.
    if max(top, bottom) >= height or max(left, right) >= width:
        raise ValueError(f"{name}: pads must be narrower than the kernel")

    edges = ((top, bottom), (left, right))
    padded = np.pad(x, ((0, 0), (0, 0), *edges), constant_values=fill)
    real = np.pad(np.ones(x.shape[2:], dtype=bool), edges)
    windows = sliding_window_view(padded, (height, width), axis=(2, 3))
    mask = sliding_window_view(real, (height, width))
    return windows[:, :, ::stride_y, ::stride_x], mask[::stride_y, ::stride_x]


@_operator("MaxPool", *_POOL_ATTRS, "storage_order")
def _max_pool(x: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    # It only orders the Indices output, but any value other than the default
    # asks for something that is not done here.
    _default_only("MaxPool", attrs, "storage_order", 0)
    # Padding must never be the largest; zero would beat every negative value.
    windows, _ = _pooling("MaxPool", x, attrs, -np.inf)
    return windows.max(axis=(-2, -1))


@_operator("AveragePool", *_POOL_ATTRS, "count_include_pad")
def _average_pool(x: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    windows, mask = _pooling("AveragePool", x, attrs, 0)
    sums = windows.sum(axis=(-2, -1))
    # Unless told to count it, padding is left out of the divisor too, so a
    # window over the edge is the mean of what it really covers.
    if attrs.get("count_include_pad", 0):
        return sums / math.prod(mask.shape[-2:])
    return sums / mask.sum(axis=(-2, -1))


@_operator("GlobalAveragePool")
def _global_average_pool(x: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    # Everything after images and channels is averaged away, each such axis
    # staying behind with a length of one.
    return x.mean(axis=tuple(range(2, x.ndim)), keepdims=True)


# momentum only steers how training updates the statistics, so inference has
# nothing to do with it; exporters write it all the same.
@_operator("BatchNormalization", "epsilon", "momentum", "training_mode")
def _batch_normalization(
    x: np.ndarray,
    scale: np.ndarray,
    b: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    *,
    attrs: Attrs,
) -> np.ndarray:
    _default_only("BatchNormalization", attrs, "training_mode", 0)
    # A single value would be spread over every channel without complaint.
    channels = x.shape[1]
    if any(each.shape != (channels,) for each in (scale, b, mean, var)):
        raise ValueError(
            "BatchNormalization: scale, B, mean and var must each hold one value "
            f"for each of {channels} channels"
        )
    per_channel = (-1,) + (1,) * (x.ndim - 2)
    scale, b, mean, var = (v.reshape(per_channel) for v in (scale, b, mean, var))
    # epsilon joins the variance under the root, as the model was trained.
    return (x - mean) / np.sqrt(var + attrs.get("epsilon", 1e-5)) * scale + b


@_operator("Gemm", "alpha", "beta", "transA", "transB")
def _gemm(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray | None = None,
    *,
    attrs: Attrs,
) -> np.ndarray:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Gemm: takes matrices, not {a.shape} and {b.shape}")
    if attrs.get("transA"):
        a = a.T
    if attrs.get("transB"):
        b = b.T
    out = attrs.get("alpha", 1.0) * (a @ b)
    if c is None:
        return out
    # C may be spread to the product's shape, never the product to C's.
    return out + attrs.get("beta", 1.0) * np.broadcast_to(c, out.shape)


@_operator("MatMul")
def _matmul(a: np.ndarray, b: np.ndarray, *, attrs: Attrs) -> np.ndarray:
    return a @ b


# The one way of resizing that is done here, and what ONNX assumes for each
# attribute left out, which for two of them is another way.
_RESIZE_AS = (
    ("mode", "nearest", "nearest"),
    ("coordinate_transformation_mode", "half_pixel", "asymmetric"),
    ("nearest_mode", "round_prefer_floor", "floor"),
)


@_operator("Resize", *(key for key, _, _ in _RESIZE_AS), "cubic_coeff_a")
def _resize(
    x: np.ndarray,
    roi: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    sizes: np.ndarray | None = None,
    *,
    attrs: Attrs,
) -> np.ndarray:
    # Another interpolation, or another rule for where a pixel is read from,
    # would move every box by a fraction of a cell and raise nothing.
    for key, onnx_default, done in _RESIZE_AS:
        value = attrs.get(key, onnx_default)
        if value != done:
            raise ValueError(f"Resize: unsupported {key} {value!r}")
    # Only cubic reads it, but exporters write it whatever the mode.
    _default_only("Resize", attrs, "cubic_coeff_a", -0.75)
    # Opset 11 had to fill the slot ahead of scales, and filled it with a
    # tensor of no values.
    if roi is not None and roi.size:
        raise ValueError("Resize: unsupported input roi")
    if sizes is not None:
        raise ValueError("Resize: unsupported input sizes")
    if scales is None:
        raise ValueError("Resize: no scales")
    if x.ndim != 4 or scales.shape != (4,):
        raise ValueError(
            f"Resize: scales of shape {scales.shape} for an image of shape {x.shape}"
        )
    batch, channels, down, across = scales.tolist()
    # An infinity or a NaN leaves a remainder that is not zero either.
    if (batch, channels) != (1, 1) or not all(
        side >= 1 and side % 1 == 0 for side in (down, across)
    ):
        raise ValueError(f"Resize: unsupported scales {scales.tolist()}")
    # With a whole scale, asymmetric and floor come to reading output pixel i
    # from input pixel i // scale: each pixel repeated that many times.
    return x.repeat(int(down), axis=2).repeat(int(across), axis=3)
