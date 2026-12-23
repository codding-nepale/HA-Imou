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
